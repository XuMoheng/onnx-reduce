"""Standalone logarithmic topological binary-chop reference SUT and external AI SUT hook."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from basecase_search.utils.onnx_tools import count_nodes

_INT_OR_BOOL_ELEM_TYPES = frozenset(
    {
        TensorProto.INT64,
        TensorProto.INT32,
        TensorProto.INT16,
        TensorProto.INT8,
        TensorProto.UINT64,
        TensorProto.UINT32,
        TensorProto.UINT16,
        TensorProto.UINT8,
        TensorProto.BOOL,
        TensorProto.STRING,
    }
)

_RESTRICTED_IO_ELEM_TYPES = frozenset(
    {
        TensorProto.INT64,
        TensorProto.UINT64,
        TensorProto.BOOL,
        TensorProto.STRING,
    }
)


def _extract_signature(signature_regex: str, stdout: str, stderr: str) -> str | None:
    if not signature_regex:
        return None
    combined = stdout if not stderr else (f"{stdout}\n{stderr}" if stdout else stderr)
    if not combined:
        return None
    match = re.search(signature_regex, combined)
    if match is None:
        return None
    if match.groups():
        for group in match.groups():
            if group is not None:
                return str(group)
    return str(match.group(0))


class _ProxyClient:
    """Client talking to the dual-mode proxy using either --worker JSONL or CLI invocations."""

    def __init__(
        self,
        *,
        test_command: str,
        signature_regex: str,
        work_dir: Path,
        persistent_worker: bool,
        max_calls: int,
        time_budget_seconds: float,
    ) -> None:
        self.command = tuple(shlex.split(test_command))
        self.signature_regex = signature_regex
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.persistent_worker = persistent_worker
        self.max_calls = int(max_calls)
        self.deadline = (
            time.monotonic() + float(time_budget_seconds) if time_budget_seconds > 0 else None
        )
        self.calls_made = 0
        self.target_signature: str | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._verdict_cache: dict[str, bool] = {}

    def __enter__(self) -> _ProxyClient:
        if self.persistent_worker:
            self._proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    @property
    def budget_remaining(self) -> bool:
        if self.max_calls > 0 and self.calls_made >= self.max_calls:
            return False
        if self.deadline is not None and time.monotonic() >= self.deadline:
            return False
        return True

    def _invoke_path(self, model_path: Path) -> tuple[int, str, str]:
        self.calls_made += 1
        if self.persistent_worker:
            if self._proc is None or self._proc.poll() is not None:
                self.close()
                self._proc = subprocess.Popen(
                    self.command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            assert self._proc.stdin is not None and self._proc.stdout is not None
            req = (json.dumps({"model": str(model_path.resolve())}) + "\n").encode("utf-8")
            self._proc.stdin.write(req)
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
            if not line:
                return 125, "", "worker EOF"
            payload = json.loads(line.decode("utf-8", errors="replace"))
            return (
                int(payload.get("returncode", 125)),
                str(payload.get("stdout", "")),
                str(payload.get("stderr", "")),
            )
        completed = subprocess.run(
            [*self.command, str(model_path.resolve())],
            capture_output=True,
            text=True,
            check=False,
        )
        return int(completed.returncode), completed.stdout, completed.stderr

    def check_baseline(self, input_model: Path) -> bool:
        code, stdout, stderr = self._invoke_path(input_model)
        if code in (0, 125):
            return False
        sig = _extract_signature(self.signature_regex, stdout, stderr)
        if self.signature_regex and sig is None:
            return False
        self.target_signature = sig
        raw = input_model.read_bytes()
        self._verdict_cache[hashlib.sha256(raw).hexdigest()] = True
        return True

    def check_proto(self, proto: onnx.ModelProto) -> bool:
        if not self.budget_remaining:
            return False
        try:
            onnx.checker.check_model(proto)
        except Exception:
            return False

        raw = proto.SerializeToString(deterministic=True)
        digest = hashlib.sha256(raw).hexdigest()
        if digest in self._verdict_cache:
            return self._verdict_cache[digest]

        cand_path = self.work_dir / f"cand_{self.calls_made + 1}.onnx"
        cand_path.write_bytes(raw)
        try:
            code, stdout, stderr = self._invoke_path(cand_path)
        finally:
            try:
                cand_path.unlink(missing_ok=True)
            except OSError:
                pass

        if code in (0, 125):
            verdict = False
        elif self.signature_regex:
            sig = _extract_signature(self.signature_regex, stdout, stderr)
            verdict = sig == self.target_signature
        else:
            verdict = True

        self._verdict_cache[digest] = verdict
        return verdict


def _concrete_shape_from_type(tproto: onnx.TypeProto) -> tuple[int, ...] | None:
    if not tproto.HasField("tensor_type"):
        return None
    tt = tproto.tensor_type
    if not tt.HasField("shape"):
        return None
    dims: list[int] = []
    for dim in tt.shape.dim:
        if dim.HasField("dim_value") and dim.dim_value > 0:
            dims.append(int(dim.dim_value))
        else:
            return None
    return tuple(dims)


def _elem_type_from_type(tproto: onnx.TypeProto) -> int:
    if tproto.HasField("tensor_type"):
        return int(tproto.tensor_type.elem_type)
    return TensorProto.UNDEFINED


def _collect_subgraph_outer_reads(graph: onnx.GraphProto) -> set[str]:
    """Return tensor names read inside ``graph`` that are not defined inside ``graph``."""
    defined: set[str] = set()
    for vi in graph.input:
        defined.add(vi.name)
    for init in graph.initializer:
        defined.add(init.name)
    outer_reads: set[str] = set()
    for node in graph.node:
        for inp in node.input:
            if inp and inp not in defined:
                outer_reads.add(inp)
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                for name in _collect_subgraph_outer_reads(attr.g):
                    if name and name not in defined:
                        outer_reads.add(name)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for sub in attr.graphs:
                    for name in _collect_subgraph_outer_reads(sub):
                        if name and name not in defined:
                            outer_reads.add(name)
        for out in node.output:
            if out:
                defined.add(out)
    for out in graph.output:
        if out.name and out.name not in defined:
            outer_reads.add(out.name)
    return outer_reads


def _node_reads(node: onnx.NodeProto) -> list[str]:
    reads: list[str] = [inp for inp in node.input if inp]
    for attr in node.attribute:
        if attr.type == onnx.AttributeProto.GRAPH:
            reads.extend(_collect_subgraph_outer_reads(attr.g))
        elif attr.type == onnx.AttributeProto.GRAPHS:
            for sub in attr.graphs:
                reads.extend(_collect_subgraph_outer_reads(sub))
    return reads


def _infer_value_types_and_consts(
    model: onnx.ModelProto,
) -> tuple[dict[str, onnx.TypeProto], dict[str, np.ndarray]]:
    """Run in-memory shape inference and lightweight shape/int constant propagation."""
    work = copy.deepcopy(model)
    try:
        work = onnx.shape_inference.infer_shapes(work, check_type=True, strict_mode=False)
    except Exception:
        pass

    value_types: dict[str, onnx.TypeProto] = {}
    for vi in list(work.graph.input) + list(work.graph.value_info) + list(work.graph.output):
        if vi.name and vi.HasField("type"):
            value_types[vi.name] = copy.deepcopy(vi.type)

    const_values: dict[str, np.ndarray] = {}
    for init in work.graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.size <= 4096:
            const_values[init.name] = arr
        if init.name not in value_types:
            value_types[init.name] = helper.make_tensor_type_proto(
                init.data_type,
                list(init.dims),
            )

    for node in work.graph.node:
        val = _try_eval_shape_or_const_node(node, value_types, const_values)
        if val is not None and len(node.output) == 1 and node.output[0]:
            out_name = node.output[0]
            if val.size <= 4096:
                const_values[out_name] = val
                if out_name not in value_types:
                    t_proto = numpy_helper.from_array(val)
                    value_types[out_name] = helper.make_tensor_type_proto(
                        t_proto.data_type,
                        list(val.shape),
                    )
    return value_types, const_values


def _get_attr(node: onnx.NodeProto, name: str) -> onnx.AttributeProto | None:
    for attr in node.attribute:
        if attr.name == name:
            return attr
    return None


def _try_eval_shape_or_const_node(
    node: onnx.NodeProto,
    value_types: dict[str, onnx.TypeProto],
    const_values: dict[str, np.ndarray],
) -> np.ndarray | None:
    """Fast pure-NumPy evaluation for common ONNX shape/constant arithmetic nodes."""
    op = node.op_type
    try:
        if op == "Constant":
            t_attr = _get_attr(node, "value")
            if t_attr is not None and t_attr.type == onnx.AttributeProto.TENSOR:
                return numpy_helper.to_array(t_attr.t)
            ints_attr = _get_attr(node, "value_ints")
            if ints_attr is not None:
                return np.asarray(list(ints_attr.ints), dtype=np.int64)
            int_attr = _get_attr(node, "value_int")
            if int_attr is not None:
                return np.asarray(int(int_attr.i), dtype=np.int64)
            return None

        if op == "Shape":
            if not node.input or node.input[0] not in value_types:
                return None
            shape = _concrete_shape_from_type(value_types[node.input[0]])
            if shape is None:
                return None
            arr = np.asarray(shape, dtype=np.int64)
            start_attr = _get_attr(node, "start")
            end_attr = _get_attr(node, "end")
            start = int(start_attr.i) if start_attr is not None else 0
            end = int(end_attr.i) if end_attr is not None else len(shape)
            return arr[start:end]

        if any(inp not in const_values for inp in node.input if inp):
            return None

        if op == "Gather":
            data = const_values[node.input[0]]
            indices = const_values[node.input[1]]
            axis_attr = _get_attr(node, "axis")
            axis = int(axis_attr.i) if axis_attr is not None else 0
            return np.take(data, indices, axis=axis)

        if op == "Unsqueeze":
            data = const_values[node.input[0]]
            if len(node.input) >= 2 and node.input[1]:
                axes = [int(x) for x in const_values[node.input[1]].reshape(-1)]
            else:
                axes_attr = _get_attr(node, "axes")
                if axes_attr is None:
                    return None
                axes = [int(x) for x in axes_attr.ints]
            out = data
            for ax in sorted(ax if ax >= 0 else ax + out.ndim + len(axes) for ax in axes):
                out = np.expand_dims(out, axis=ax)
            return out

        if op == "Squeeze":
            data = const_values[node.input[0]]
            if len(node.input) >= 2 and node.input[1]:
                axes = tuple(int(x) for x in const_values[node.input[1]].reshape(-1))
                return np.squeeze(data, axis=axes)
            axes_attr = _get_attr(node, "axes")
            if axes_attr is not None:
                return np.squeeze(data, axis=tuple(int(x) for x in axes_attr.ints))
            return np.squeeze(data)

        if op == "Concat":
            axis_attr = _get_attr(node, "axis")
            axis = int(axis_attr.i) if axis_attr is not None else 0
            arrs = [const_values[inp] for inp in node.input if inp]
            return np.concatenate(arrs, axis=axis)

        if op == "Cast":
            to_attr = _get_attr(node, "to")
            if to_attr is None:
                return None
            np_dtype = helper.tensor_dtype_to_np_dtype(int(to_attr.i))
            return const_values[node.input[0]].astype(np_dtype)

        if op == "Add":
            return const_values[node.input[0]] + const_values[node.input[1]]
        if op == "Sub":
            return const_values[node.input[0]] - const_values[node.input[1]]
        if op == "Mul":
            return const_values[node.input[0]] * const_values[node.input[1]]
        if op == "Div":
            a = const_values[node.input[0]]
            b = const_values[node.input[1]]
            if np.issubdtype(a.dtype, np.integer) and np.issubdtype(b.dtype, np.integer):
                return np.trunc(a / b).astype(a.dtype)
            return a / b
        if op == "Reshape":
            data = const_values[node.input[0]]
            shape = tuple(int(x) for x in const_values[node.input[1]].reshape(-1))
            return np.reshape(data, shape)
        if op == "Identity":
            return const_values[node.input[0]].copy()
        if op == "Slice":
            data = const_values[node.input[0]]
            starts = [int(x) for x in const_values[node.input[1]].reshape(-1)]
            ends = [int(x) for x in const_values[node.input[2]].reshape(-1)]
            axes = (
                [int(x) for x in const_values[node.input[3]].reshape(-1)]
                if len(node.input) >= 4 and node.input[3]
                else list(range(len(starts)))
            )
            steps = (
                [int(x) for x in const_values[node.input[4]].reshape(-1)]
                if len(node.input) >= 5 and node.input[4]
                else [1] * len(starts)
            )
            slices = [slice(None)] * data.ndim
            for s, e, ax, st in zip(starts, ends, axes, steps, strict=True):
                slices[ax] = slice(s, e, st)
            return data[tuple(slices)]
    except Exception:
        return None
    return None


def _make_value_info_for_tensor(
    name: str,
    value_types: dict[str, onnx.TypeProto],
    *,
    is_output: bool = False,
) -> onnx.ValueInfoProto | None:
    vi = onnx.ValueInfoProto()
    vi.name = name
    if name in value_types:
        vi.type.CopyFrom(value_types[name])
        if is_output and vi.type.HasField("tensor_type"):
            tt = vi.type.tensor_type
            if not tt.HasField("shape") or len(tt.shape.dim) == 0:
                return None
            if all(d.dim_value <= 0 and not d.dim_param for d in tt.shape.dim):
                return None
        return vi
    return None


def _build_submodel_from_indices(
    base_model: onnx.ModelProto,
    selected_indices: Sequence[int],
    value_types: dict[str, onnx.TypeProto],
    const_values: dict[str, np.ndarray],
    *,
    allowed_outputs: set[str] | None = None,
) -> onnx.ModelProto | None:
    """Extract a valid submodel containing ``selected_indices`` from ``base_model.graph.node``."""
    if not selected_indices:
        return None
    orig_graph = base_model.graph
    selected_set = set(selected_indices)
    selected_nodes = [copy.deepcopy(orig_graph.node[i]) for i in selected_indices]

    orig_inits = {init.name: init for init in orig_graph.initializer}
    orig_inputs = {vi.name: vi for vi in orig_graph.input}
    orig_output_names = [vi.name for vi in orig_graph.output]
    orig_output_set = set(orig_output_names)

    produced_by_selected: set[str] = set()
    for node in selected_nodes:
        for out in node.output:
            if out:
                produced_by_selected.add(out)

    # Identify outputs that escape to original graph outputs or downstream nodes.
    consumed_outside: set[str] = set()
    for idx, node in enumerate(orig_graph.node):
        if idx in selected_set:
            continue
        for name in _node_reads(node):
            if name in produced_by_selected:
                consumed_outside.add(name)

    candidate_outputs: list[str] = []
    seen_out: set[str] = set()
    for out_name in orig_output_names:
        if out_name in produced_by_selected and out_name not in seen_out:
            candidate_outputs.append(out_name)
            seen_out.add(out_name)
    for node in selected_nodes:
        for out_name in node.output:
            if out_name and out_name in consumed_outside and out_name not in seen_out:
                candidate_outputs.append(out_name)
                seen_out.add(out_name)

    if allowed_outputs is not None:
        candidate_outputs = [name for name in candidate_outputs if name in allowed_outputs]

    # Avoid exposing newly created int64/bool/string tensors as graph outputs.
    filtered_outputs: list[str] = []
    for name in candidate_outputs:
        if name in orig_output_set:
            filtered_outputs.append(name)
            continue
        tproto = value_types.get(name)
        if tproto is not None and _elem_type_from_type(tproto) in _RESTRICTED_IO_ELEM_TYPES:
            continue
        filtered_outputs.append(name)

    if not filtered_outputs:
        # Fallback to last non-restricted output of selected nodes.
        for node in reversed(selected_nodes):
            for out_name in node.output:
                if not out_name:
                    continue
                tproto = value_types.get(out_name)
                if tproto is not None and _elem_type_from_type(tproto) in _RESTRICTED_IO_ELEM_TYPES:
                    continue
                filtered_outputs.append(out_name)
                break
            if filtered_outputs:
                break
    if not filtered_outputs:
        return None

    # Local backward DCE over selected_nodes so dead parallel nodes vanish immediately.
    producer_map: dict[str, int] = {}
    for pos, node in enumerate(selected_nodes):
        for out in node.output:
            if out:
                producer_map[out] = pos

    live_positions: set[int] = set()
    queue = list(filtered_outputs)
    visited_tensors: set[str] = set(queue)
    while queue:
        tensor_name = queue.pop()
        pos = producer_map.get(tensor_name)
        if pos is None or pos in live_positions:
            continue
        live_positions.add(pos)
        for inp_name in _node_reads(selected_nodes[pos]):
            if inp_name and inp_name not in visited_tensors:
                visited_tensors.add(inp_name)
                queue.append(inp_name)

    if not live_positions:
        return None
    live_nodes = [selected_nodes[pos] for pos in sorted(live_positions)]

    live_produced: set[str] = set()
    for node in live_nodes:
        for out in node.output:
            if out:
                live_produced.add(out)

    # Collect required external inputs in deterministic order.
    external_inputs: list[str] = []
    seen_ext: set[str] = set()
    for node in live_nodes:
        for inp in _node_reads(node):
            if inp and inp not in live_produced and inp not in seen_ext:
                external_inputs.append(inp)
                seen_ext.add(inp)

    new_inputs: list[onnx.ValueInfoProto] = []
    new_inits: list[onnx.TensorProto] = []
    init_names: set[str] = set()

    for name in external_inputs:
        if name in orig_inits:
            new_inits.append(copy.deepcopy(orig_inits[name]))
            init_names.add(name)
            continue
        if name in orig_inputs:
            new_inputs.append(copy.deepcopy(orig_inputs[name]))
            continue

        # Materialize known integer/bool shape or control constants as initializers
        # to avoid triggering frontend int64/bool IO gates.
        tproto = value_types.get(name)
        elem_type = _elem_type_from_type(tproto) if tproto is not None else TensorProto.UNDEFINED
        if name in const_values and (
            elem_type in _INT_OR_BOOL_ELEM_TYPES
            or np.issubdtype(const_values[name].dtype, np.integer)
            or const_values[name].dtype == np.bool_
        ):
            new_inits.append(numpy_helper.from_array(const_values[name], name=name))
            init_names.add(name)
            continue

        vi = _make_value_info_for_tensor(name, value_types, is_output=False)
        if vi is None:
            return None
        new_inputs.append(vi)

    new_outputs: list[onnx.ValueInfoProto] = []
    for name in filtered_outputs:
        if name not in live_produced:
            continue
        if name in orig_output_set:
            for orig_out in orig_graph.output:
                if orig_out.name == name:
                    new_outputs.append(copy.deepcopy(orig_out))
                    break
        else:
            vi = _make_value_info_for_tensor(name, value_types, is_output=True)
            if vi is None:
                return None
            new_outputs.append(vi)

    if not new_outputs:
        return None

    new_vi: list[onnx.ValueInfoProto] = []
    boundary_names = {vi.name for vi in new_inputs} | {vi.name for vi in new_outputs} | init_names
    for vi in orig_graph.value_info:
        if vi.name in live_produced and vi.name not in boundary_names:
            new_vi.append(copy.deepcopy(vi))

    new_model = copy.deepcopy(base_model)
    graph = new_model.graph
    del graph.node[:]
    del graph.input[:]
    del graph.output[:]
    del graph.initializer[:]
    del graph.value_info[:]
    graph.node.extend(live_nodes)
    graph.input.extend(new_inputs)
    graph.output.extend(new_outputs)
    graph.initializer.extend(new_inits)
    graph.value_info.extend(new_vi)
    return new_model


def _try_simplify_if_subgraphs(
    model: onnx.ModelProto,
    client: _ProxyClient,
) -> onnx.ModelProto:
    """Try pruning untaken or redundant nodes inside ``If`` subgraphs."""
    best = model
    for node_idx, node in enumerate(best.graph.node):
        if node.op_type != "If" or not client.budget_remaining:
            continue
        for branch_attr_name in ("then_branch", "else_branch"):
            branch_attr = _get_attr(node, branch_attr_name)
            if branch_attr is None or branch_attr.type != onnx.AttributeProto.GRAPH:
                continue
            sub_graph = branch_attr.g
            if len(sub_graph.node) == 0:
                continue

            # Attempt 1: replace entire branch with minimal Constant outputs (for untaken branch).
            cand = copy.deepcopy(best)
            cand_attr = _get_attr(cand.graph.node[node_idx], branch_attr_name)
            assert cand_attr is not None
            cand_sub = cand_attr.g
            del cand_sub.node[:]
            del cand_sub.initializer[:]
            del cand_sub.value_info[:]
            for out_vi in cand_sub.output:
                shape = _concrete_shape_from_type(out_vi.type) or (1,)
                elem_type = _elem_type_from_type(out_vi.type)
                if elem_type == TensorProto.UNDEFINED:
                    elem_type = TensorProto.FLOAT
                np_dtype = helper.tensor_dtype_to_np_dtype(elem_type)
                arr = np.zeros(shape, dtype=np_dtype)
                cand_sub.initializer.append(numpy_helper.from_array(arr, name=out_vi.name))
            if client.check_proto(cand):
                best = cand
                continue

            # Attempt 2: drop nodes one-by-one inside active branch if small enough.
            changed = True
            while changed and client.budget_remaining:
                changed = False
                cur_attr = _get_attr(best.graph.node[node_idx], branch_attr_name)
                assert cur_attr is not None
                cur_sub = cur_attr.g
                if len(cur_sub.node) <= 1:
                    break
                sub_val_types: dict[str, onnx.TypeProto] = {}
                for vi in (
                    list(best.graph.input)
                    + list(best.graph.value_info)
                    + list(cur_sub.input)
                    + list(cur_sub.value_info)
                    + list(cur_sub.output)
                ):
                    if vi.name and vi.HasField("type"):
                        sub_val_types[vi.name] = vi.type
                for drop_i in range(len(cur_sub.node)):
                    if not client.budget_remaining:
                        break
                    keep_nodes = [
                        copy.deepcopy(n) for j, n in enumerate(cur_sub.node) if j != drop_i
                    ]
                    produced = {o for n in keep_nodes for o in n.output if o}
                    if any(
                        out_vi.name not in produced
                        and out_vi.name not in {init.name for init in cur_sub.initializer}
                        for out_vi in cur_sub.output
                    ):
                        continue
                    cand2 = copy.deepcopy(best)
                    cand2_attr = _get_attr(cand2.graph.node[node_idx], branch_attr_name)
                    assert cand2_attr is not None
                    del cand2_attr.g.node[:]
                    cand2_attr.g.node.extend(keep_nodes)
                    if client.check_proto(cand2):
                        best = cand2
                        changed = True
                        break
    return best


class IdealBinaryChopRefSUT:
    """Logarithmic topological interval binary-chop + shape-constant materialization reducer."""

    def __init__(self, name: str = "ref-binary-chop") -> None:
        self.name = name

    def reduce(
        self,
        input_model: Path,
        test_command: str,
        signature_regex: str,
        output_model: Path,
        work_dir: Path,
        persistent_worker: bool,
        max_calls: int,
        time_budget_seconds: float,
    ) -> int:
        input_path = Path(input_model)
        output_path = Path(output_model)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        work_dir_path = Path(work_dir)
        work_dir_path.mkdir(parents=True, exist_ok=True)

        with _ProxyClient(
            test_command=test_command,
            signature_regex=signature_regex,
            work_dir=work_dir_path,
            persistent_worker=persistent_worker,
            max_calls=max_calls,
            time_budget_seconds=time_budget_seconds,
        ) as client:
            if not client.check_baseline(input_path):
                shutil.copy2(input_path, output_path)
                return 1

            best_model = onnx.load(str(input_path))
            best_nodes = count_nodes(best_model)[0]

            # Stage A: Topological interval binary chop on the main graph.
            best_model = self._interval_binary_chop(best_model, client)
            best_nodes = count_nodes(best_model)[0]

            # Stage B: Output pruning + subset DDMin to drop parallel/coupled dead branches.
            best_model = self._prune_outputs(best_model, client)
            best_model = self._subset_ddmin(best_model, client)
            best_model = _try_simplify_if_subgraphs(best_model, client)

            final_nodes = count_nodes(best_model)[0]
            if final_nodes <= best_nodes:
                onnx.save(best_model, str(output_path))
            else:
                shutil.copy2(input_path, output_path)
        return 0

    def _interval_binary_chop(
        self,
        model: onnx.ModelProto,
        client: _ProxyClient,
    ) -> onnx.ModelProto:
        best = model
        n = len(best.graph.node)
        if n <= 1 or not client.budget_remaining:
            return best

        value_types, const_values = _infer_value_types_and_consts(best)
        lo = 0
        hi = n
        best_slice: onnx.ModelProto | None = None

        def _try_range(start: int, end: int) -> onnx.ModelProto | None:
            if start < 0 or end > n or start >= end or not client.budget_remaining:
                return None
            cand = _build_submodel_from_indices(
                best,
                range(start, end),
                value_types,
                const_values,
            )
            if cand is None:
                return None
            if client.check_proto(cand):
                return cand
            return None

        # Phase A1: Rapid halving to bracket the minimal failing interval.
        mid = (lo + hi) // 2
        while hi - lo > 1 and client.budget_remaining:
            mid = (lo + hi) // 2
            left_hit = _try_range(lo, mid)
            if left_hit is not None:
                hi = mid
                best_slice = left_hit
                continue
            right_hit = _try_range(mid, hi)
            if right_hit is not None:
                lo = mid
                best_slice = right_hit
                continue
            break

        # Phase A2: Binary search largest `lo` in [lo, hi - 1] such that [lo, hi) reproduces.
        left_lo = lo
        left_hi = min(mid, hi - 1) if (hi - lo > 1) else lo
        if left_lo == left_hi and hi - lo > 1:
            left_hi = hi - 1
        while left_lo < left_hi and client.budget_remaining:
            probe = (left_lo + left_hi + 1) // 2
            hit = _try_range(probe, hi)
            if hit is not None:
                left_lo = probe
                best_slice = hit
            else:
                left_hi = probe - 1
        lo = left_lo

        # Phase A3: Binary search smallest `hi` in [lo + 1, hi] such that [lo, hi) reproduces.
        right_lo = lo + 1
        right_hi = hi
        while right_lo < right_hi and client.budget_remaining:
            probe = (right_lo + right_hi) // 2
            hit = _try_range(lo, probe)
            if hit is not None:
                right_hi = probe
                best_slice = hit
            else:
                right_lo = probe + 1

        if best_slice is not None and count_nodes(best_slice)[0] < count_nodes(best)[0]:
            return best_slice
        return best

    def _prune_outputs(
        self,
        model: onnx.ModelProto,
        client: _ProxyClient,
    ) -> onnx.ModelProto:
        best = model
        if len(best.graph.output) <= 1 or not client.budget_remaining:
            return best
        value_types, const_values = _infer_value_types_and_consts(best)
        all_indices = list(range(len(best.graph.node)))
        out_names = [vi.name for vi in best.graph.output]

        # Try single output isolation first (fast win for multi-head models).
        for out_name in out_names:
            if not client.budget_remaining:
                break
            cand = _build_submodel_from_indices(
                best,
                all_indices,
                value_types,
                const_values,
                allowed_outputs={out_name},
            )
            if cand is not None and client.check_proto(cand):
                return cand
        return best

    def _subset_ddmin(
        self,
        model: onnx.ModelProto,
        client: _ProxyClient,
    ) -> onnx.ModelProto:
        best = model
        n = len(best.graph.node)
        if n <= 1 or not client.budget_remaining:
            return best

        granularity = 2
        while client.budget_remaining:
            n = len(best.graph.node)
            if n <= 1:
                break
            value_types, const_values = _infer_value_types_and_consts(best)
            granularity = min(granularity, n)
            chunk_size = max(1, (n + granularity - 1) // granularity)
            made_progress = False

            # Try complements (dropping one chunk at a time).
            for start in range(0, n, chunk_size):
                if not client.budget_remaining:
                    break
                end = min(n, start + chunk_size)
                keep: Iterable[int] = [i for i in range(n) if i < start or i >= end]
                keep_list = list(keep)
                if not keep_list:
                    continue
                cand = _build_submodel_from_indices(
                    best,
                    keep_list,
                    value_types,
                    const_values,
                )
                if cand is None or count_nodes(cand)[0] >= count_nodes(best)[0]:
                    continue
                if client.check_proto(cand):
                    best = cand
                    granularity = max(2, granularity - 1)
                    made_progress = True
                    break

            if made_progress:
                continue
            if granularity >= n:
                break
            granularity = min(n, granularity * 2)

        return best


class ExternalCommandSUT:
    """Generic ``ReducerSUT`` hook for plugging external AI agent or script reducers."""

    def __init__(self, name: str, command_template: str) -> None:
        if not name:
            raise ValueError("ExternalCommandSUT name must be non-empty")
        if not command_template:
            raise ValueError("ExternalCommandSUT command_template must be non-empty")
        self.name = name
        self.command_template = command_template

    def reduce(
        self,
        input_model: Path,
        test_command: str,
        signature_regex: str,
        output_model: Path,
        work_dir: Path,
        persistent_worker: bool,
        max_calls: int,
        time_budget_seconds: float,
    ) -> int:
        work_dir_path = Path(work_dir)
        work_dir_path.mkdir(parents=True, exist_ok=True)
        Path(output_model).parent.mkdir(parents=True, exist_ok=True)

        env = dict(os.environ)
        env.update(
            {
                "BCS_INPUT_MODEL": str(Path(input_model).resolve()),
                "BCS_TEST_COMMAND": test_command,
                "BCS_SIGNATURE_REGEX": signature_regex,
                "BCS_OUTPUT_MODEL": str(Path(output_model).resolve()),
                "BCS_WORK_DIR": str(work_dir_path.resolve()),
                "BCS_PERSISTENT_WORKER": "1" if persistent_worker else "0",
                "BCS_MAX_CALLS": str(int(max_calls)),
                "BCS_TIME_BUDGET_SECONDS": str(float(time_budget_seconds)),
            }
        )
        formatted = self.command_template.format(
            input_model=shlex.quote(str(Path(input_model).resolve())),
            test_command=shlex.quote(test_command),
            signature_regex=shlex.quote(signature_regex),
            output_model=shlex.quote(str(Path(output_model).resolve())),
            work_dir=shlex.quote(str(work_dir_path.resolve())),
            persistent_worker="1" if persistent_worker else "0",
            max_calls=int(max_calls),
            time_budget_seconds=float(time_budget_seconds),
        )
        hard_timeout = (
            max(float(time_budget_seconds) + 30.0, 60.0) if time_budget_seconds > 0 else None
        )
        try:
            completed = subprocess.run(
                shlex.split(formatted),
                env=env,
                capture_output=True,
                text=True,
                timeout=hard_timeout,
                check=False,
            )
            (work_dir_path / "sut_stdout.log").write_text(completed.stdout, encoding="utf-8")
            (work_dir_path / "sut_stderr.log").write_text(completed.stderr, encoding="utf-8")
            return int(completed.returncode)
        except subprocess.TimeoutExpired:
            return 124
