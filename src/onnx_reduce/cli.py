"""Command-line entry point for onnx-reduce."""

from __future__ import annotations

import argparse
import logging
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from onnx_reduce import __version__
from onnx_reduce.config import (
    CheckConfig,
    EngineConfig,
    ExecutionConfig,
    ExperimentConfig,
    SearchConfig,
)
from onnx_reduce.failure_check.contract import make_failure_check_config
from onnx_reduce.failure_check.runner import FailureCheckError, FailureCheckRunner
from onnx_reduce.failure_check.worker import PersistentWorkerRunner
from onnx_reduce.model import OnnxModel
from onnx_reduce.runtime.engine import ReductionEngine, ReductionError
from onnx_reduce.storage import write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="onnx-reduce",
        description=(
            "Reduce an ONNX model while preserving a user-defined failure. "
            "The candidate model path is appended to the test command's arguments. "
            "Exit code 0 means pass (failure absent); ordinary nonzero exits mean failure "
            "(125 is inconclusive by default)."
        ),
    )
    parser.add_argument("model", type=Path, help="ONNX model to reduce")
    parser.add_argument("--test", required=True, help="test command (0=pass, nonzero=failure)")
    parser.add_argument(
        "-o", "--output", required=True, type=Path, help="path for the reduced model"
    )
    parser.add_argument(
        "--objective",
        choices=("nodes", "bytes", "tensors"),
        default="nodes",
        help="minimize recursive nodes, serialized bytes, or tensor elements",
    )
    parser.add_argument(
        "--combination-depth",
        type=int,
        default=2,
        choices=(1, 2, 3),
        help="maximum compound search depth (default: 2)",
    )
    parser.add_argument(
        "--combination-limit",
        type=int,
        default=256,
        help="maximum candidates per compound family per base; 0 disables",
    )
    parser.add_argument("--report", type=Path, help="write a JSON summary to this path")
    parser.add_argument("--timeout", type=float, default=60.0, help="per-test timeout in seconds")
    parser.add_argument(
        "--validation-mode",
        choices=("strict", "structural", "permissive"),
        default="strict",
        help="candidate validation mode (custom domains automatically use structural checks)",
    )
    parser.add_argument(
        "--max-candidate-check-calls",
        type=int,
        help="maximum candidate failure check calls",
    )
    parser.add_argument(
        "--check-workers",
        type=int,
        default=1,
        help="parallel candidate checks in feedback-independent scans (default: 1)",
    )
    parser.add_argument(
        "--persistent-worker",
        action="store_true",
        help=(
            "run --test as a persistent JSON-lines worker process "
            '({"model": path} -> {"returncode": int, "stdout": str, "stderr": str})'
        ),
    )
    parser.add_argument(
        "--cleanup-rejected-candidates",
        action="store_true",
        help="delete rejected/discarded candidate model files after evaluation to save disk space",
    )
    parser.add_argument(
        "--time-budget-seconds",
        type=float,
        help="soft wall-clock search budget; final recheck always runs",
    )
    parser.add_argument(
        "--work-dir", type=Path, help="retain run logs/checkpoints here (default: OUTPUT.work)"
    )
    parser.add_argument(
        "--scheduler",
        choices=("legacy", "stateful", "staged"),
        default="legacy",
        help="candidate scheduling strategy (stateful and staged are experimental)",
    )
    parser.add_argument(
        "--goal",
        choices=("fast", "complete"),
        help="staged search goal (default: complete); fast never proves minimality",
    )
    parser.add_argument(
        "--finalize-from",
        type=Path,
        metavar="RUN_DIR",
        help="finalize a verified previous output; restore its target and verify check configuration",
    )
    experiments = parser.add_argument_group("experimental comparisons")
    experiments.add_argument(
        "--model-edit-mode",
        choices=("ir", "auto"),
        default="ir",
        help="candidate editing (auto enables conservative protobuf edits)",
    )
    experiments.add_argument(
        "--search-policy",
        choices=("restart", "cursor"),
        default="restart",
        help="staged heuristic continuation policy",
    )
    experiments.add_argument(
        "--history-order",
        choices=("off", "defer"),
        default="off",
        help="staged cursor: defer old rejections without skipping them",
    )
    experiments.add_argument(
        "--direction-order",
        choices=("fixed", "adaptive"),
        default="fixed",
        help="staged cursor: region delete/keep ordering",
    )
    experiments.add_argument(
        "--no-validation-cache",
        action="store_true",
        help="disable checker/domain metadata caches for comparisons",
    )
    experiments.add_argument(
        "--no-checkpoint-reuse",
        action="store_true",
        help="rewrite checkpoints, for storage comparisons",
    )
    parser.add_argument(
        "--performance", action="store_true", help="collect stage timings and resource counters"
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="disable per-run preparation and verdict caches"
    )
    parser.add_argument(
        "--target-mode",
        choices=("baseline", "script"),
        default="baseline",
        help="match baseline termination, or trust script interestingness only",
    )
    parser.add_argument(
        "--signature-regex",
        help="match baseline signature in stdout/stderr (capture groups if present)",
    )
    parser.add_argument(
        "--inconclusive-code",
        action="append",
        type=int,
        default=[],
        help="exit code judged inconclusive (repeatable; default: 125)",
    )
    parser.add_argument(
        "--no-crash-interesting",
        action="store_true",
        help="judge signal-terminated tests not interesting instead of interesting",
    )
    parser.add_argument(
        "--timeout-interesting",
        action="store_true",
        help="judge timeouts interesting (for hang bugs)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="enable debug logging")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(message)s",
        stream=sys.stderr,
    )
    logger = logging.getLogger("onnx-reduce")

    try:
        engine_config = EngineConfig(
            search=SearchConfig(
                scheduler=args.scheduler,
                combination_depth=args.combination_depth,
                combination_limit=args.combination_limit,
                goal=args.goal,
                finalize_from=str(args.finalize_from.resolve()) if args.finalize_from else None,
            ),
            execution=ExecutionConfig(
                objective=args.objective,
                max_candidate_check_calls=args.max_candidate_check_calls,
                check_workers=args.check_workers,
                time_budget_seconds=args.time_budget_seconds,
                cache_enabled=not args.no_cache,
                collect_performance=args.performance,
                cleanup_rejected_candidates=args.cleanup_rejected_candidates,
            ),
            checking=CheckConfig(
                validation_mode=args.validation_mode,
                target_mode=args.target_mode,
                signature_regex=args.signature_regex,
            ),
            experiments=ExperimentConfig(
                model_edit_mode=args.model_edit_mode,
                search_policy=args.search_policy,
                history_order=args.history_order,
                direction_order=args.direction_order,
                checkpoint_reuse=not args.no_checkpoint_reuse,
                validation_cache_enabled=not args.no_validation_cache,
            ),
        )
        if args.report:
            for model_path in (args.model, args.output):
                if args.report.resolve() == model_path.resolve() or (
                    args.report.exists()
                    and model_path.exists()
                    and args.report.samefile(model_path)
                ):
                    raise ValueError("--report must not overwrite the input or output model")
        inconclusive_exit_codes = tuple(args.inconclusive_code or (125,))
        failure_check_config = make_failure_check_config(
            args.test,
            timeout_seconds=args.timeout,
            crash_is_interesting=not args.no_crash_interesting,
            timeout_is_interesting=args.timeout_interesting,
            inconclusive_exit_codes=inconclusive_exit_codes,
            persistent_worker=args.persistent_worker,
        )
        failure_check_runner: FailureCheckRunner | PersistentWorkerRunner = (
            PersistentWorkerRunner(failure_check_config)
            if args.persistent_worker
            else FailureCheckRunner(failure_check_config)
        )
        model = OnnxModel.load(args.model)
        engine = ReductionEngine(
            config=engine_config,
            progress=logger.info,
        )
        workdir = args.work_dir or args.output.with_name(args.output.name + ".work")
        logger.info("retaining logs and checkpoints under %s", workdir)
        try:
            _, report = engine.run(model, failure_check_runner, workdir, output_path=args.output)
        finally:
            if isinstance(failure_check_runner, PersistentWorkerRunner):
                failure_check_runner.close()
        payload = report.to_dict()
        if args.report:
            write_json(args.report, payload)
        logger.info(
            "wrote %s: %d/%d nodes, stop_reason=%s",
            args.output,
            payload["final"]["node_count"],
            payload["original"]["node_count"],
            payload["stop_reason"],
        )
        return 1 if report.stop_reason == "unstable_check" else 0
    except KeyboardInterrupt:
        print(
            "onnx-reduce: interrupted; inspect the run directory for checkpoint.json "
            "(available after the initial successful check); final output may be unverified",
            file=sys.stderr,
        )
        return 130
    except (FailureCheckError, ReductionError, ValueError, OSError, re.error) as exc:
        print(f"onnx-reduce: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
