"""Public synthetic multi-trigger case and cross-scenario comparison matrix.

Run before/after with: .venv/bin/python benchmarks/operator_families.py OUTPUT
No private models or numerical backend are needed; this is a structural oracle.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import onnx  # noqa: E402
from onnx import TensorProto, helper  # noqa: E402

from benchmarks.reduction import NodeCountCheck, ReluCheck, make_model  # noqa: E402
from onnx_reduce.engine import EngineConfig, ReductionEngine  # noqa: E402
from onnx_reduce.failure_check.contract import FailureCheckResult  # noqa: E402
from onnx_reduce.model import OnnxModel  # noqa: E402


def distributed_model(*, prefix="", filler="Tanh", size=66):
    anchors = {0, size // 4, size // 2, 3 * size // 4, size - 1}

    def name(index):
        return prefix + ("x" if index < 0 else "y" if index == size - 1 else f"v{index}")

    def value(index):
        return helper.make_tensor_value_info(name(index), TensorProto.FLOAT, [1])

    nodes = [
        helper.make_node("Sigmoid" if i in anchors else filler, [name(i - 1)], [name(i)])
        for i in range(size)
    ]
    return helper.make_model(
        helper.make_graph(
            nodes,
            "distributed",
            [value(-1)],
            [value(size - 1)],
            value_info=[value(i) for i in range(size - 1)],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )


class ConnectedSigmoids:
    """Five connected triggers, independent of node/value names or filler ops."""

    def run(self, path):
        graph = onnx.load(path).graph
        producers = {out: node for node in graph.node for out in node.output}
        name = graph.output[0].name
        count = 0
        while name in producers:
            node = producers[name]
            count += node.op_type == "Sigmoid"
            name = node.input[0]
        return FailureCheckResult.INTERESTING if count == 5 else FailureCheckResult.NOT_INTERESTING


def run_matrix(destination):
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    for scheduler in ("legacy", "staged"):
        for case in ("distributed", "locked", "chain", "gated"):
            budgets = (1, 16, 60, 500) if case == "distributed" else (1, 16, 100)
            if case == "locked":
                budgets += (None,)
            for budget in budgets:
                proto = (
                    distributed_model()
                    if case in {"distributed", "locked"}
                    else make_model(case, 30)
                )
                check = (
                    ConnectedSigmoids()
                    if case == "distributed"
                    else NodeCountCheck(66)
                    if case == "locked"
                    else ReluCheck(case, 30)
                )
                label = f"{case}-{scheduler}-{budget}"
                started = time.perf_counter()
                _, report = ReductionEngine(
                    config=EngineConfig(
                        scheduler=scheduler,
                        max_candidate_check_calls=budget,
                        collect_performance=True,
                    )
                ).run(OnnxModel.from_proto(proto), check, destination / label)
                record = {
                    "case": case,
                    "scheduler": scheduler,
                    "budget": budget,
                    "wall_seconds": time.perf_counter() - started,
                    "report": report.to_dict(),
                }
                records.append(record)
                print(label, report.final.node_count, report.failure_check_calls, flush=True)
    (destination / "results.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    run_matrix(Path(sys.argv[1]))
