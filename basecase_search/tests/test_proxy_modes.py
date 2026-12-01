"""Unit and integration tests for dual-mode SQLite WAL proxy and ReducerSUT adapters."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnx
from basecase_search.contracts import GatePolicy, OracleSpec
from basecase_search.oracles.spec import save_oracle_spec
from basecase_search.runner.proxy import (
    build_proxy_command,
    export_trace_jsonl,
    init_proxy_db,
    read_proxy_calls,
)
from basecase_search.runner.sut_onnx_reduce import ONNX_REDUCE_PRESETS, OnnxReduceSUT
from basecase_search.runner.sut_ref_chop import ExternalCommandSUT, IdealBinaryChopRefSUT
from basecase_search.utils.onnx_tools import count_nodes
from onnx import TensorProto, helper, numpy_helper


def _make_d1_trigger_model(path: Path) -> Path:
    """Create a 1-node Conv model that triggers D1_CONV_ODD_TILE."""
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((18, 9, 3, 3)).astype(np.float32) * 0.05
    w_init = numpy_helper.from_array(weight, name="w_conv")
    x_in = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 18, 15, 15])
    y_out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 18, 7, 7])
    node = helper.make_node(
        "Conv",
        inputs=["x", "w_conv"],
        outputs=["y"],
        strides=[2, 2],
        pads=[0, 0, 0, 0],
        group=2,
        name="conv_bug",
    )
    graph = helper.make_graph([node], "d1_trigger", [x_in], [y_out], initializer=[w_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _make_clean_relu_model(path: Path) -> Path:
    x_in = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16, 8, 8])
    y_out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 16, 8, 8])
    node = helper.make_node("Relu", inputs=["x"], outputs=["y"], name="relu_clean")
    graph = helper.make_graph([node], "clean_relu", [x_in], [y_out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _make_int64_io_model(path: Path) -> Path:
    x_in = helper.make_tensor_value_info("x_i64", TensorProto.INT64, [1, 4])
    y_out = helper.make_tensor_value_info("y_i64", TensorProto.INT64, [1, 4])
    node = helper.make_node("Identity", inputs=["x_i64"], outputs=["y_i64"], name="id_i64")
    graph = helper.make_graph([node], "int64_io", [x_in], [y_out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _make_chain_with_d1_bug(path: Path, n_before: int = 8, n_after: int = 8) -> Path:
    """Create a 17-node Relu...->Conv(bug)->Relu... chain with concrete shapes."""
    rng = np.random.default_rng(7)
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    cur = "x0"
    for i in range(n_before):
        nxt = f"pre_{i}"
        nodes.append(helper.make_node("Relu", [cur], [nxt], name=f"pre_relu_{i}"))
        cur = nxt

    w = rng.standard_normal((18, 9, 3, 3)).astype(np.float32) * 0.05
    inits.append(numpy_helper.from_array(w, name="bug_w"))
    bug_out = "bug_y"
    nodes.append(
        helper.make_node(
            "Conv",
            [cur, "bug_w"],
            [bug_out],
            strides=[2, 2],
            pads=[0, 0, 0, 0],
            group=2,
            name="bug_conv",
        )
    )
    cur = bug_out

    for i in range(n_after):
        nxt = f"post_{i}" if i < n_after - 1 else "y_out"
        nodes.append(helper.make_node("Relu", [cur], [nxt], name=f"post_relu_{i}"))
        cur = nxt

    x_in = helper.make_tensor_value_info("x0", TensorProto.FLOAT, [1, 18, 15, 15])
    y_out = helper.make_tensor_value_info("y_out", TensorProto.FLOAT, [1, 18, 7, 7])
    graph = helper.make_graph(nodes, "d1_chain", [x_in], [y_out], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _make_d1_spec(path: Path) -> Path:
    spec = OracleSpec(
        defect_id="D1_CONV_ODD_TILE",
        target_signature="E_TYPHOON_SIM_CONV_ODD_TILE",
        gate=GatePolicy(
            forbid_non_float_quant_io=True,
            forbid_scalar_or_unknown_io=True,
            enable_dce=True,
            enable_const_fold=True,
            enable_escape_inhibition=True,
        ),
    )
    save_oracle_spec(spec, path)
    return path


def _stripped_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return env


def test_proxy_cli_and_worker_modes_agree_without_pythonpath(tmp_path: Path) -> None:
    spec_path = _make_d1_spec(tmp_path / "oracle_spec.json")
    bug_model = _make_d1_trigger_model(tmp_path / "bug.onnx")
    clean_model = _make_clean_relu_model(tmp_path / "clean.onnx")
    gate_model = _make_int64_io_model(tmp_path / "gate.onnx")
    candidates = [bug_model, clean_model, gate_model]

    db_cli = tmp_path / "cli.sqlite"
    db_worker = tmp_path / "worker.sqlite"
    init_proxy_db(db_cli)
    init_proxy_db(db_worker)

    # 1. Single-shot CLI mode from /tmp with PYTHONPATH stripped.
    cli_cmd = shlex.split(
        build_proxy_command(
            Path(sys.executable),
            db_cli,
            spec_path,
            worker=False,
            hard_max_calls=50,
        )
    )
    cli_codes: list[int] = []
    for cand in candidates:
        proc = subprocess.run(
            [*cli_cmd, str(cand)],
            cwd="/tmp",
            env=_stripped_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        cli_codes.append(proc.returncode)

    # 2. Persistent --worker mode from /tmp with PYTHONPATH stripped.
    worker_cmd = shlex.split(
        build_proxy_command(
            Path(sys.executable),
            db_worker,
            spec_path,
            worker=True,
            hard_max_calls=50,
        )
    )
    worker_proc = subprocess.Popen(
        worker_cmd,
        cwd="/tmp",
        env=_stripped_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    worker_codes: list[int] = []
    try:
        assert worker_proc.stdin is not None and worker_proc.stdout is not None
        for cand in candidates:
            worker_proc.stdin.write((json.dumps({"model": str(cand)}) + "\n").encode("utf-8"))
            worker_proc.stdin.flush()
            line = worker_proc.stdout.readline()
            resp = json.loads(line.decode("utf-8"))
            worker_codes.append(int(resp["returncode"]))
        worker_proc.stdin.close()
        worker_proc.wait(timeout=5.0)
    finally:
        if worker_proc.poll() is None:
            worker_proc.kill()

    assert cli_codes == [1, 0, 1]
    assert worker_codes == cli_codes

    cli_calls = read_proxy_calls(db_cli)
    worker_calls = read_proxy_calls(db_worker)
    assert len(cli_calls) == 3
    assert len(worker_calls) == 3

    comparable_keys = (
        "seq",
        "sha256",
        "total_nodes",
        "main_nodes",
        "tensor_elements",
        "byte_size",
        "vi_count",
        "exit_code",
        "matched_target",
        "observed_sig",
    )
    for c_row, w_row in zip(cli_calls, worker_calls, strict=True):
        for key in comparable_keys:
            assert c_row[key] == w_row[key], f"Mismatch on key {key}: {c_row} vs {w_row}"

    assert [row["matched_target"] for row in cli_calls] == [1, 0, 0]
    assert cli_calls[0]["observed_sig"] == "E_TYPHOON_SIM_CONV_ODD_TILE"
    assert cli_calls[1]["observed_sig"] is None
    assert cli_calls[2]["observed_sig"] == "E_FRONTEND_UNSUPPORTED_IO_DTYPE"

    trace_path = tmp_path / "trace.jsonl"
    export_trace_jsonl(db_worker, trace_path)
    lines = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    assert lines == worker_calls


def test_proxy_hard_max_calls_circuit_breaker(tmp_path: Path) -> None:
    spec_path = _make_d1_spec(tmp_path / "oracle_spec.json")
    bug_model = _make_d1_trigger_model(tmp_path / "bug.onnx")
    db_path = tmp_path / "cap.sqlite"
    init_proxy_db(db_path)

    worker_cmd = shlex.split(
        build_proxy_command(
            Path(sys.executable),
            db_path,
            spec_path,
            worker=True,
            hard_max_calls=2,
        )
    )
    proc = subprocess.Popen(
        worker_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    codes: list[int] = []
    try:
        assert proc.stdin is not None and proc.stdout is not None
        for _ in range(4):
            proc.stdin.write((json.dumps({"model": str(bug_model)}) + "\n").encode("utf-8"))
            proc.stdin.flush()
            resp = json.loads(proc.stdout.readline().decode("utf-8"))
            codes.append(int(resp["returncode"]))
        proc.stdin.close()
        proc.wait(timeout=5.0)
    finally:
        if proc.poll() is None:
            proc.kill()

    assert codes == [1, 1, 125, 125]
    assert len(read_proxy_calls(db_path)) == 2


def test_proxy_sqlite_wal_concurrency(tmp_path: Path) -> None:
    spec_path = _make_d1_spec(tmp_path / "oracle_spec.json")
    bug_model = _make_d1_trigger_model(tmp_path / "bug.onnx")
    clean_model = _make_clean_relu_model(tmp_path / "clean.onnx")
    db_path = tmp_path / "concurrent.sqlite"
    init_proxy_db(db_path)

    worker_cmd = shlex.split(
        build_proxy_command(
            Path(sys.executable),
            db_path,
            spec_path,
            worker=True,
            hard_max_calls=200,
        )
    )

    def _run_worker(worker_id: int) -> list[int]:
        proc = subprocess.Popen(
            worker_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        results: list[int] = []
        try:
            assert proc.stdin is not None and proc.stdout is not None
            for step in range(8):
                target = bug_model if (worker_id + step) % 2 == 0 else clean_model
                proc.stdin.write((json.dumps({"model": str(target)}) + "\n").encode("utf-8"))
                proc.stdin.flush()
                resp = json.loads(proc.stdout.readline().decode("utf-8"))
                results.append(int(resp["returncode"]))
            proc.stdin.close()
            proc.wait(timeout=10.0)
        finally:
            if proc.poll() is None:
                proc.kill()
        return results

    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs = list(pool.map(_run_worker, range(4)))

    assert all(len(out) == 8 for out in outputs)
    assert all(code in (0, 1) for out in outputs for code in out)
    calls = read_proxy_calls(db_path)
    assert len(calls) == 32
    assert [int(c["seq"]) for c in calls] == list(range(1, 33))


def test_onnx_reduce_sut_presets_and_end_to_end_reduction(tmp_path: Path) -> None:
    for preset in ONNX_REDUCE_PRESETS:
        sut = OnnxReduceSUT(preset=preset, python_exe=Path(sys.executable), check_workers=2)
        cmd = sut.build_command(
            input_model=tmp_path / "in.onnx",
            test_command="echo test",
            signature_regex=r"onnx-reduce-target:\s*([A-Za-z0-9_:-]+)",
            output_model=tmp_path / "out.onnx",
            work_dir=tmp_path / "work",
            persistent_worker=True,
            max_calls=50,
            time_budget_seconds=30.0,
        )
        assert "--max-candidate-check-calls" in cmd
        assert "--time-budget-seconds" in cmd
        assert "--persistent-worker" in cmd
        assert "--signature-regex" in cmd
        assert "--check-workers" in cmd

    spec_path = _make_d1_spec(tmp_path / "oracle_spec.json")
    chain_model = _make_chain_with_d1_bug(tmp_path / "chain.onnx", n_before=8, n_after=8)

    # 1. Verify IdealBinaryChopRefSUT reduces the 17-node chain to 1 node through the worker proxy.
    ref_db = tmp_path / "ref.sqlite"
    init_proxy_db(ref_db)
    ref_cmd = build_proxy_command(
        Path(sys.executable),
        ref_db,
        spec_path,
        worker=True,
        hard_max_calls=100,
    )
    ref_out = tmp_path / "ref_reduced.onnx"
    ref_sut = IdealBinaryChopRefSUT()
    rc_ref = ref_sut.reduce(
        input_model=chain_model,
        test_command=ref_cmd,
        signature_regex=r"onnx-reduce-target:\s*([A-Za-z0-9_:-]+)",
        output_model=ref_out,
        work_dir=tmp_path / "ref_work",
        persistent_worker=True,
        max_calls=80,
        time_budget_seconds=30.0,
    )
    assert rc_ref == 0
    assert ref_out.is_file()
    ref_nodes = count_nodes(onnx.load(str(ref_out)))[0]
    assert ref_nodes <= 2
    assert len(read_proxy_calls(ref_db)) < 25

    # 2. Verify OnnxReduceSUT reduces the 17-node chain through the same --worker proxy.
    sut_db = tmp_path / "sut.sqlite"
    init_proxy_db(sut_db)
    sut_cmd = build_proxy_command(
        Path(sys.executable),
        sut_db,
        spec_path,
        worker=True,
        hard_max_calls=100,
    )
    sut_out = tmp_path / "sut_reduced.onnx"
    sut = OnnxReduceSUT(preset="onnx-reduce-default", python_exe=Path(sys.executable))
    rc_sut = sut.reduce(
        input_model=chain_model,
        test_command=sut_cmd,
        signature_regex=r"onnx-reduce-target:\s*([A-Za-z0-9_:-]+)",
        output_model=sut_out,
        work_dir=tmp_path / "sut_work",
        persistent_worker=True,
        max_calls=80,
        time_budget_seconds=30.0,
    )
    assert rc_sut == 0
    assert sut_out.is_file()
    sut_nodes = count_nodes(onnx.load(str(sut_out)))[0]
    assert sut_nodes <= 5
    assert len(read_proxy_calls(sut_db)) > 0


def test_external_command_sut(tmp_path: Path) -> None:
    src_model = _make_clean_relu_model(tmp_path / "src.onnx")
    out_model = tmp_path / "dst.onnx"
    script = tmp_path / "copy_sut.py"
    script.write_text(
        "import os, shutil\nshutil.copy2(os.environ['BCS_INPUT_MODEL'], os.environ['BCS_OUTPUT_MODEL'])\n",
        encoding="utf-8",
    )
    ext = ExternalCommandSUT(
        name="custom-ai-agent",
        command_template=f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}",
    )
    rc = ext.reduce(
        input_model=src_model,
        test_command="true",
        signature_regex="",
        output_model=out_model,
        work_dir=tmp_path / "ext_work",
        persistent_worker=True,
        max_calls=10,
        time_budget_seconds=10.0,
    )
    assert rc == 0
    assert out_model.is_file()


def test_proxy_module_invocation_and_ref_chop_on_d4_and_d2(tmp_path: Path) -> None:
    # 1. Verify `python -m basecase_search.runner.proxy` works in CLI mode.
    spec_d1 = _make_d1_spec(tmp_path / "d1.json")
    bug_d1 = _make_d1_trigger_model(tmp_path / "d1.onnx")
    mod_db = tmp_path / "mod.sqlite"
    init_proxy_db(mod_db)
    bcs_src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = bcs_src
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "basecase_search.runner.proxy",
            "--session-db",
            str(mod_db),
            "--oracle-spec",
            str(spec_d1),
            str(bug_d1),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "E_TYPHOON_SIM_CONV_ODD_TILE" in proc.stdout
    assert len(read_proxy_calls(mod_db)) == 1

    # 2. Verify IdealBinaryChopRefSUT collapses a dynamic Shape->Gather->Unsqueeze->Concat->Reshape
    #    web on D4_DYNAMIC_RESHAPE_VAL while obeying FrontendGate (forbid int64 IO).
    spec_d4 = tmp_path / "d4.json"
    save_oracle_spec(
        OracleSpec(
            defect_id="D4_DYNAMIC_RESHAPE_VAL",
            target_signature="E_TYPHOON_SIM_RESHAPE_PRIME_DIM",
            gate=GatePolicy(),
        ),
        spec_d4,
    )
    nodes_d4: list[onnx.NodeProto] = []
    inits_d4 = [
        numpy_helper.from_array(np.array(0, dtype=np.int64), name="idx0"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), name="ax0"),
        numpy_helper.from_array(np.array([37, 4], dtype=np.int64), name="tail_dims"),
    ]
    cur = "x_in"
    for i in range(6):
        nxt = f"d4_pre_{i}"
        nodes_d4.append(helper.make_node("Relu", [cur], [nxt], name=f"d4_pre_{i}"))
        cur = nxt
    nodes_d4.extend(
        [
            helper.make_node("Shape", [cur], ["s_all"], name="d4_shape"),
            helper.make_node("Gather", ["s_all", "idx0"], ["s_b"], axis=0, name="d4_gather"),
            helper.make_node("Unsqueeze", ["s_b", "ax0"], ["s_b1"], name="d4_unsq"),
            helper.make_node("Concat", ["s_b1", "tail_dims"], ["dyn_shape"], axis=0, name="d4_cat"),
            helper.make_node("Reshape", [cur, "dyn_shape"], ["r_out"], name="d4_reshape"),
        ]
    )
    cur = "r_out"
    for i in range(6):
        nxt = f"d4_post_{i}" if i < 5 else "y_out"
        nodes_d4.append(helper.make_node("Relu", [cur], [nxt], name=f"d4_post_{i}"))
        cur = nxt
    g_d4 = helper.make_graph(
        nodes_d4,
        "d4_web",
        [helper.make_tensor_value_info("x_in", TensorProto.FLOAT, [1, 148])],
        [helper.make_tensor_value_info("y_out", TensorProto.FLOAT, [1, 37, 4])],
        initializer=inits_d4,
    )
    m_d4 = helper.make_model(g_d4, opset_imports=[helper.make_opsetid("", 17)])
    m_d4.ir_version = 9
    m_d4 = onnx.shape_inference.infer_shapes(m_d4)
    onnx.checker.check_model(m_d4)
    d4_in = tmp_path / "d4_in.onnx"
    onnx.save(m_d4, str(d4_in))

    d4_db = tmp_path / "d4.sqlite"
    init_proxy_db(d4_db)
    d4_out = tmp_path / "d4_out.onnx"
    rc_d4 = IdealBinaryChopRefSUT().reduce(
        input_model=d4_in,
        test_command=build_proxy_command(Path(sys.executable), d4_db, spec_d4, worker=True),
        signature_regex=r"onnx-reduce-target:\s*([A-Za-z0-9_:-]+)",
        output_model=d4_out,
        work_dir=tmp_path / "d4_work",
        persistent_worker=True,
        max_calls=80,
        time_budget_seconds=20.0,
    )
    assert rc_d4 == 0
    assert count_nodes(onnx.load(str(d4_out)))[0] == 1

    # 3. Verify IdealBinaryChopRefSUT preserves the 4-node fused Conv->Add->Relu + Relu sink
    #    under D2_FUSION_SINK_ESCAPE (boundary-escape inhibition enabled).
    spec_d2 = tmp_path / "d2.json"
    save_oracle_spec(
        OracleSpec(
            defect_id="D2_FUSION_SINK_ESCAPE",
            target_signature="E_TYPHOON_SIM_FUSION_L1_OVERFLOW",
            gate=GatePolicy(enable_escape_inhibition=True),
        ),
        spec_d2,
    )
    rng = np.random.default_rng(3)
    inits_d2 = [
        numpy_helper.from_array(
            rng.standard_normal((16, 16, 3, 3)).astype(np.float32) * 0.05, name="d2_w"
        ),
        numpy_helper.from_array(
            rng.standard_normal((1, 16, 1, 1)).astype(np.float32) * 0.1, name="d2_b"
        ),
    ]
    nodes_d2: list[onnx.NodeProto] = []
    cur = "x_in"
    for i in range(6):
        nxt = f"d2_pre_{i}"
        nodes_d2.append(helper.make_node("Relu", [cur], [nxt], name=f"d2_pre_{i}"))
        cur = nxt
    nodes_d2.extend(
        [
            helper.make_node("Conv", [cur, "d2_w"], ["c_out"], pads=[1, 1, 1, 1], name="d2_conv"),
            helper.make_node("Add", ["c_out", "d2_b"], ["a_out"], name="d2_add"),
            helper.make_node("Relu", ["a_out"], ["r_out"], name="d2_relu"),
            helper.make_node("Relu", ["r_out"], ["s_out"], name="d2_sink"),
        ]
    )
    cur = "s_out"
    for i in range(6):
        nxt = f"d2_post_{i}" if i < 5 else "y_out"
        nodes_d2.append(helper.make_node("Relu", [cur], [nxt], name=f"d2_post_{i}"))
        cur = nxt
    g_d2 = helper.make_graph(
        nodes_d2,
        "d2_fused",
        [helper.make_tensor_value_info("x_in", TensorProto.FLOAT, [1, 16, 8, 8])],
        [helper.make_tensor_value_info("y_out", TensorProto.FLOAT, [1, 16, 8, 8])],
        initializer=inits_d2,
    )
    m_d2 = helper.make_model(g_d2, opset_imports=[helper.make_opsetid("", 17)])
    m_d2.ir_version = 9
    m_d2 = onnx.shape_inference.infer_shapes(m_d2)
    onnx.checker.check_model(m_d2)
    d2_in = tmp_path / "d2_in.onnx"
    onnx.save(m_d2, str(d2_in))

    d2_db = tmp_path / "d2.sqlite"
    init_proxy_db(d2_db)
    d2_out = tmp_path / "d2_out.onnx"
    rc_d2 = IdealBinaryChopRefSUT().reduce(
        input_model=d2_in,
        test_command=build_proxy_command(Path(sys.executable), d2_db, spec_d2, worker=True),
        signature_regex=r"onnx-reduce-target:\s*([A-Za-z0-9_:-]+)",
        output_model=d2_out,
        work_dir=tmp_path / "d2_work",
        persistent_worker=True,
        max_calls=80,
        time_budget_seconds=20.0,
    )
    assert rc_d2 == 0
    assert count_nodes(onnx.load(str(d2_out)))[0] == 4
