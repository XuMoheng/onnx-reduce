"""Synthetic ONNX SLA projections and optional real persistent-worker measurements.

Projections assume ideal worker utilization. First minimum uses accounted checks
at acceptance from the progress log. The hard gate exits 1 on any failing row.
"""

import argparse
import json
import math
import sys
from contextlib import nullcontext
from itertools import product
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx.reference import ReferenceEvaluator

from onnx_reduce.engine import EngineConfig, ReductionEngine
from onnx_reduce.failure_check.contract import FailureCheckResult as F
from onnx_reduce.failure_check.contract import make_failure_check_config
from onnx_reduce.failure_check.worker import PersistentWorkerRunner
from onnx_reduce.model import OnnxModel

# Expected recursive nodes, tensor elements, initializers, inputs, outputs and attributes.
METRICS = ("node_count", "tensor_elements", "initializer_count", "input_count", "output_count")
CASES = {
    "single": (1500, (1, 1, 0, 1, 1, 0), 16),
    "double": (300, (2, 1, 0, 1, 1, 0), 120),
    "residual": (200, (3, 1, 0, 1, 1, 0), 32),
    "shape": (500, (1, 6, 1, 1, 1, 0), 32),
    "cleanup": (201, (1, 1, 0, 1, 1, 0), 40),
    "large-weight": (1, (1, 1, 0, 1, 1, 0), 25),
    "locked": (200, (200, 1, 0, 1, 1, 0), 600),
}


def make_model(case):
    size = CASES[case][0]
    shape = (2, 2) if case == "shape" else (1,)
    nodes, weights = [], []

    def add(op, inputs, output, **attrs):
        nodes.append(h.make_node(op, inputs, [output], name=output, **attrs))
        return output

    current = "x"
    while len(nodes) < size:
        i = len(nodes)
        if case == "residual" and i == size // 2:
            side = add("Relu", [current], "side")
            other = add("Sigmoid", [current], "other")
            current = add("Add", [side, other], "merge")
        elif case == "shape" and i == size // 2:
            dims = add("Shape", [current], "dims")
            first = add("Gather", [dims, "index"], "first")
            target = add("Concat", [first, "width"], "target", axis=0)
            current = add("Reshape", [current, target], "reshaped")
            weights.extend(
                h.make_tensor(n, T.INT64, [1], [v]) for n, v in [("index", 0), ("width", 2)]
            )
        elif case == "cleanup" and i != size // 2:
            current = add("Elu", [current], f"v{i}", alpha=1.0)
        else:
            op = "Identity"
            if case in {"single", "cleanup", "large-weight"} and i == size // 2:
                op = "Relu"
            if case == "double":
                op = {size // 4: "Relu", 3 * size // 4: "Sigmoid"}.get(i, op)
            current = add(op, [current], f"v{i}")
    if case == "cleanup":
        weights.extend(h.make_tensor(f"w{i}", T.FLOAT, [1], [1.0]) for i in range(500))
    if case == "large-weight":
        weights.append(h.make_tensor("big", T.UINT8, [50 << 20], bytes(50 << 20), raw=True))
    x, y = (h.make_tensor_value_info(n, T.FLOAT, shape) for n in ("x", current))
    return h.make_model(
        h.make_graph(nodes, case, [x], [y], weights), opset_imports=[h.make_opsetid("", 17)]
    )


def reproduces(case, path):
    proto = onnx.load(path)
    graph = proto.graph
    if case == "locked":
        return len(graph.node) == CASES[case][0]
    producers = {out: node for node in graph.node for out in node.output}
    pending = [v.name for v in graph.output]
    live = set()
    while pending:
        name = pending.pop()
        if name in producers and name not in live:
            live.add(name)
            pending.extend(producers[name].input)
    ops = {producers[name].op_type for name in live}
    if case == "double":
        return {"Relu", "Sigmoid"} <= ops
    if case == "residual":
        return any(
            producers[n].op_type == "Add"
            and all(v in producers for v in producers[n].input)
            and {producers[v].op_type for v in producers[n].input} == {"Relu", "Sigmoid"}
            for n in live
        )
    if case == "shape":
        reshape = next((producers[n] for n in live if producers[n].op_type == "Reshape"), None)
        if reshape is None or reshape.input[1] in {v.name for v in graph.input}:
            return False
        feeds = {
            v.name: np.ones([d.dim_value for d in v.type.tensor_type.shape.dim], np.float32)
            for v in graph.input
        }
        try:
            values = ReferenceEvaluator(proto).run(None, feeds, intermediate=True)
        except (TypeError, ValueError, RuntimeError):
            return False
        return tuple(values[reshape.input[1]]) == values[reshape.output[0]].shape == (2, 2)
    return "Relu" in ops


def synthetic_check(case):
    return SimpleNamespace(
        run=lambda path: F.INTERESTING if reproduces(case, path) else F.NOT_INTERESTING
    )


def measure_case(case, scheduler, args, directory):
    _, minimum, cap = CASES[case]
    source = OnnxModel(make_model(case))
    runner = nullcontext(synthetic_check(case))
    if args.real_worker:
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", case]
        worker_config = make_failure_check_config(
            command,
            timeout_seconds=10,
            crash_is_interesting=False,
            timeout_is_interesting=False,
            persistent_worker=True,
        )
        runner = PersistentWorkerRunner(worker_config)
    config = EngineConfig(
        scheduler=scheduler,
        check_workers=args.check_workers,
        collect_performance=True,
        cleanup_rejected_candidates=True,
        max_candidate_check_calls=cap - 2,
    )
    started = perf_counter()
    with runner as check:
        reduced, report = ReductionEngine(config=config).run(source, check, directory)
    wall = perf_counter() - started
    payload = report.to_dict()
    external = payload["performance"]["stages"]["external_check"]["exclusive_seconds"]
    # Parallel stage times are summed across workers, so wall subtraction is an estimate.
    self_seconds = max(0, wall - external / args.check_workers)
    cost_metrics = itemgetter(*METRICS)
    attrs = sum(len(n.attribute) for n in reduced.candidate_snapshot().graph.node)
    actual = (*cost_metrics(payload["final"]), attrs)
    smallest = actual == minimum
    costs = (p for p in payload["performance"]["progress"] if p["stage"] != "final")
    hits = (p["failure_check_calls"] for p in costs if cost_metrics(p["cost"]) == minimum[:-1])
    artifact, calls = report.artifact_recheck, report.failure_check_calls
    minimality = report.minimality["status"]
    quality = smallest and minimality == "pass_fixed_point" and report.stop_reason == "fixed_point"
    quality &= reduced.validate("strict").valid and artifact["outcome"] == "interesting"
    quality &= artifact["read_back_validated"] and not artifact["cache_hit"] and calls <= cap
    projections = {s: self_seconds + calls * s / args.check_workers for s in args.assumptions}
    worst = max(*projections.values(), wall if args.real_worker else 0)
    return {
        "case": case,
        "scheduler": scheduler,
        "original": payload["original"],
        "final": payload["final"],
        "expected": minimum,
        "actual": actual,
        "first_min_calls": next(hits, None) if smallest else None,
        "total_calls": calls,
        "self_seconds": self_seconds,
        "wall_seconds": wall,
        "projected_seconds": projections,
        "stop_reason": report.stop_reason,
        "minimality": minimality,
        "minimum_ok": smallest,
        "sla_target": quality and worst <= args.target_seconds,
        "sla_limit": quality and worst <= args.limit_seconds,
        "prepared": source.node_count < 1000 or self_seconds < 10,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedulers", default="legacy,stateful,staged")
    parser.add_argument("--check-workers", type=int, choices=(1, 4), default=1)
    parser.add_argument(
        "--assumed-check-seconds",
        dest="assumptions",
        type=lambda s: tuple(map(float, s.split(","))),
        default="0.5,1.0,2.0",
    )
    parser.add_argument("--target-seconds", type=float, default=120)
    parser.add_argument("--limit-seconds", type=float, default=300)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--real-worker", action="store_true")
    parser.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        for line in sys.stdin:
            hit = reproduces(args.worker, json.loads(line)["model"])
            print(json.dumps({"returncode": int(hit)}), flush=True)
        return 0
    schedulers = tuple(dict.fromkeys(s.strip() for s in args.schedulers.split(",")))
    if not set(schedulers) <= {"legacy", "stateful", "staged"}:
        parser.error("choose legacy,stateful,staged")
    durations = (*args.assumptions, args.limit_seconds, args.target_seconds)
    if not (all(0 < s < math.inf for s in durations) and args.target_seconds <= args.limit_seconds):
        parser.error("durations must be positive and finite with target <= limit")

    labels = " ".join(f"{s:g}s" for s in args.assumptions)
    header = "case/scheduler           nodes (min)       first calls    self    wall"
    thresholds = f"SLA_{args.target_seconds:g}s SLA_{args.limit_seconds:g}s"
    print(header, labels, thresholds, "minimum minimality")
    rows = []
    with TemporaryDirectory(prefix="onnx-reduce-sla-") as temporary:
        for case, scheduler in product(CASES, schedulers):
            row = measure_case(case, scheduler, args, Path(temporary) / case / scheduler)
            rows.append(row)
            old, new, expected = row["original"], row["final"], row["expected"]
            nodes = f"{old['node_count']}->{new['node_count']} ({expected[0]})"
            times = " ".join(f"{s:.2f}" for s in row["projected_seconds"].values())
            keys = ("sla_target", "sla_limit", "minimum_ok")
            flags = " ".join("PASS" if row[k] else "FAIL" for k in keys)
            print(
                f"{case + '/' + scheduler:24} {nodes:17} {row['first_min_calls'] or '-':>5} "
                f"{row['total_calls']:5} {row['self_seconds']:7.2f} {row['wall_seconds']:7.2f} "
                f"{times} {flags} {row['minimality']}",
                flush=True,
            )
    if args.json_out:
        args.json_out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return int(any(not (r["sla_limit"] and r["prepared"]) for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
