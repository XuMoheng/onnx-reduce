"""Unified command-line interface for basecase_search (suite / bench / hunt / ablate / inspect)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import onnx

from basecase_search.contracts import EvaluationMetrics, ReducerSUT, SearchCase
from basecase_search.corpus.grafting import build_preset_suite
from basecase_search.eval.grader import compute_pain_score
from basecase_search.eval.report import CaseEvalRecord, render_markdown_report, write_reports
from basecase_search.hunter.ablation import resolve_python_exe, run_causal_ablation, run_sut_on_case
from basecase_search.hunter.distiller import distill_case_shell, export_vault_bundle
from basecase_search.hunter.evolutionary import run_evolutionary_hunt
from basecase_search.oracles.spec import load_oracle_spec
from basecase_search.runner.proxy import export_trace_jsonl
from basecase_search.runner.sut_onnx_reduce import ONNX_REDUCE_PRESETS, OnnxReduceSUT
from basecase_search.runner.sut_ref_chop import ExternalCommandSUT, IdealBinaryChopRefSUT
from basecase_search.utils.onnx_tools import count_nodes


def build_sut(name: str, *, check_workers: int = 1, python_exe: Path | None = None) -> ReducerSUT:
    """Instantiate a ``ReducerSUT`` from a preset name or ``external:<name>=<cmd>`` spec."""
    if name in ONNX_REDUCE_PRESETS:
        return OnnxReduceSUT(
            preset=name,
            python_exe=python_exe or resolve_python_exe(),
            check_workers=check_workers,
        )
    if name in {"ref-binary-chop", "ref", "ideal-binary-chop"}:
        return IdealBinaryChopRefSUT(name="ref-binary-chop")
    if name.startswith("external:"):
        spec = name.removeprefix("external:")
        if "=" not in spec:
            raise ValueError("External SUT must have format 'external:<name>=<command_template>'")
        ext_name, cmd_template = spec.split("=", 1)
        return ExternalCommandSUT(name=ext_name.strip(), command_template=cmd_template.strip())
    supported = ", ".join(
        [*sorted(ONNX_REDUCE_PRESETS), "ref-binary-chop", "external:<name>=<cmd>"]
    )
    raise ValueError(f"Unknown SUT {name!r}; expected one of: {supported}")


def load_suite_cases(suite_dir: Path) -> list[SearchCase]:
    """Load ``SearchCase`` entries from a suite directory (manifest or folder discovery)."""
    root = Path(suite_dir)
    manifest_path = root / "suite_manifest.json"
    if manifest_path.is_file():
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = raw.get("cases", []) if isinstance(raw, dict) else raw
        cases: list[SearchCase] = []
        for entry in entries:
            case = SearchCase.from_dict(entry)
            # Re-resolve relative paths if the suite directory moved.
            if not case.input_model_path.is_file():
                alt = root / case.case_id / "input.onnx"
                if alt.is_file():
                    case = SearchCase(
                        case_id=case.case_id,
                        host_kind=case.host_kind,
                        defect_id=case.defect_id,
                        seed=case.seed,
                        input_model_path=alt.resolve(),
                        ground_truth_model_path=(
                            root / case.case_id / "ground_truth.onnx"
                        ).resolve(),
                        initial_nodes=case.initial_nodes,
                        ground_truth_nodes=case.ground_truth_nodes,
                        oracle_spec_path=(root / case.case_id / "oracle_spec.json").resolve(),
                        applied_obfuscations=case.applied_obfuscations,
                    )
            cases.append(case)
        return cases

    discovered: list[SearchCase] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        case = _try_load_case_dir(child)
        if case is not None:
            discovered.append(case)
    return discovered


def _try_load_case_dir(case_dir: Path) -> SearchCase | None:
    root = Path(case_dir)
    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("case"), dict):
            case = SearchCase.from_dict(raw["case"])
            if case.input_model_path.is_file() and case.oracle_spec_path.is_file():
                return case
            alt_in = root / "input.onnx"
            alt_gt = root / "ground_truth.onnx"
            alt_spec = root / "oracle_spec.json"
            if alt_in.is_file() and alt_spec.is_file():
                return SearchCase(
                    case_id=case.case_id,
                    host_kind=case.host_kind,
                    defect_id=case.defect_id,
                    seed=case.seed,
                    input_model_path=alt_in.resolve(),
                    ground_truth_model_path=alt_gt.resolve(),
                    initial_nodes=case.initial_nodes,
                    ground_truth_nodes=case.ground_truth_nodes,
                    oracle_spec_path=alt_spec.resolve(),
                    applied_obfuscations=case.applied_obfuscations,
                )

    input_path = root / "input.onnx"
    gt_path = root / "ground_truth.onnx"
    spec_path = root / "oracle_spec.json"
    if not (input_path.is_file() and gt_path.is_file() and spec_path.is_file()):
        return None
    spec = load_oracle_spec(spec_path)
    v0 = count_nodes(onnx.load(str(input_path)))[0]
    v_star = count_nodes(onnx.load(str(gt_path)))[0]
    return SearchCase(
        case_id=root.name,
        host_kind="unknown",
        defect_id=spec.defect_id,
        seed=0,
        input_model_path=input_path.resolve(),
        ground_truth_model_path=gt_path.resolve(),
        initial_nodes=v0,
        ground_truth_nodes=v_star,
        oracle_spec_path=spec_path.resolve(),
        applied_obfuscations=(),
    )


def _cmd_suite(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = build_preset_suite(preset=args.preset, out_dir=out_dir, seed=args.seed)
    manifest = {
        "preset": args.preset,
        "seed": int(args.seed),
        "case_count": len(cases),
        "cases": [case.to_dict() for case in cases],
    }
    manifest_path = out_dir / "suite_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Generated {len(cases)} verified cases for preset={args.preset!r} -> {out_dir}")
    print("| Case ID | Host | Defect | V0 | V* | Obfuscations |")
    print("| :--- | :--- | :--- | ---: | ---: | :--- |")
    for c in cases:
        obfs = ",".join(c.applied_obfuscations) if c.applied_obfuscations else "-"
        print(
            f"| `{c.case_id}` | `{c.host_kind}` | `{c.defect_id}` | "
            f"{c.initial_nodes} | {c.ground_truth_nodes} | {obfs} |"
        )
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    suite_dir = Path(args.suite).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = load_suite_cases(suite_dir)
    if not cases:
        print(f"No valid cases found in {suite_dir}", file=sys.stderr)
        return 2
    if args.limit is not None and args.limit > 0:
        cases = cases[: args.limit]

    sut_names: list[str] = list(args.sut) if args.sut else ["onnx-reduce-default"]
    if args.compare_ref and "ref-binary-chop" not in sut_names:
        sut_names.append("ref-binary-chop")

    suts = [build_sut(name, check_workers=args.check_workers) for name in sut_names]
    persistent_worker = not args.no_persistent_worker

    records: list[CaseEvalRecord] = []
    for sut in suts:
        for idx, case in enumerate(cases, start=1):
            run_dir = out_dir / "runs" / sut.name / case.case_id
            metrics, _, db_path = run_sut_on_case(
                case=case,
                sut=sut,
                work_dir=run_dir,
                max_calls=args.max_calls,
                persistent_worker=persistent_worker,
                time_budget_seconds=args.time_budget,
            )
            export_trace_jsonl(db_path, run_dir / "trace.jsonl")
            rec = CaseEvalRecord.from_metrics(
                case_id=case.case_id,
                host_kind=case.host_kind,
                defect_id=case.defect_id,
                sut_name=sut.name,
                metrics=metrics,
                applied_obfuscations=case.applied_obfuscations,
            )
            (run_dir / "eval_record.json").write_text(
                json.dumps(rec.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            records.append(rec)
            cif_str = "INF" if not math.isfinite(metrics.cif_hit) else f"{metrics.cif_hit:.2f}"
            k_str = str(metrics.calls_to_le5) if metrics.calls_to_le5 is not None else "INF"
            print(
                f"[{sut.name}] ({idx}/{len(cases)}) {case.case_id}: "
                f"V0={metrics.initial_nodes} -> V_fin={metrics.final_nodes} (V*={metrics.ground_truth_nodes}) "
                f"K<=5={k_str} total={metrics.total_calls} CIF={cif_str} "
                f"grade={metrics.sub_grade} pain={rec.pain_score:.1f}",
                flush=True,
            )

    summary_path, report_path = write_reports(
        records,
        out_dir,
        title=f"basecase_search Benchmark Report ({suite_dir.name})",
    )
    print("")
    print(render_markdown_report(records, title=f"basecase_search Benchmark ({suite_dir.name})"))
    print(f"Summary JSON: {summary_path}")
    print(f"Report MD:    {report_path}")
    return 0


def _cmd_hunt(args: argparse.Namespace) -> int:
    vault_dir = Path(args.vault).resolve()
    sut = build_sut(args.sut, check_workers=args.check_workers)
    persistent_worker = not args.no_persistent_worker

    result = run_evolutionary_hunt(
        sut=sut,
        vault_dir=vault_dir,
        generations=args.generations,
        population_size=args.population,
        max_calls=args.max_calls,
        time_budget_seconds=args.time_budget,
        seed=args.seed,
        max_vault_exports=args.max_vault,
        run_ablation=not args.no_ablate,
        run_distillation=not args.no_distill,
        persistent_worker=persistent_worker,
    )
    print(
        f"Hunt finished: evaluated={result.evaluated_count} across "
        f"{result.generations} generation(s), exported {len(result.vault_bundles)} vault bundle(s)."
    )
    for bpath in result.vault_bundles:
        manifest_file = bpath / "manifest.json"
        if manifest_file.is_file():
            m = json.loads(manifest_file.read_text(encoding="utf-8"))
            print(
                f"  - {m['bundle_id']}: grade={m['sub_grade']} "
                f"V0={m['case']['initial_nodes']} -> V_fin={m['metrics']['final_nodes']} "
                f"(V*={m['case']['ground_truth_nodes']}) pain={m['pain_score']} "
                f"cause={m.get('primary_cause')}"
            )
    print(f"Summary JSON: {result.summary_path}")
    print(f"Report MD:    {result.report_path}")
    print(f"Evolution:    {result.evolution_log_path}")
    return 0


def _cmd_ablate(args: argparse.Namespace) -> int:
    case_dir = Path(args.case).resolve()
    case = _try_load_case_dir(case_dir)
    if case is None:
        print(
            f"Could not load SearchCase from {case_dir} "
            "(expected input.onnx, ground_truth.onnx, oracle_spec.json)",
            file=sys.stderr,
        )
        return 2

    sut = build_sut(args.sut, check_workers=args.check_workers)
    persistent_worker = not args.no_persistent_worker
    out_dir = Path(args.out).resolve() if args.out else (case_dir / "ablation_run")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = case_dir / "manifest.json"
    manifest_data: dict[str, Any] | None = None
    if manifest_path.is_file():
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            manifest_data = loaded

    baseline_metrics: EvaluationMetrics | None = None
    reduced_path: Path | None = None
    db_path: Path | None = None

    if (
        args.reuse_baseline
        and manifest_data is not None
        and manifest_data.get("sut_name") == sut.name
        and isinstance(manifest_data.get("metrics"), dict)
    ):
        baseline_metrics = EvaluationMetrics.from_dict(manifest_data["metrics"])
        cand_reduced = case_dir / "sut_reduced.onnx"
        if cand_reduced.is_file():
            reduced_path = cand_reduced
        cand_trace = case_dir / "trace.jsonl"
        if cand_trace.is_file():
            db_path = cand_trace

    if baseline_metrics is None:
        baseline_metrics, reduced_path, db_path = run_sut_on_case(
            case=case,
            sut=sut,
            work_dir=out_dir / "baseline",
            max_calls=args.max_calls,
            persistent_worker=persistent_worker,
            time_budget_seconds=args.time_budget,
        )

    distill_summary: dict[str, Any] | None = None
    active_case = case
    active_metrics = baseline_metrics
    active_reduced = reduced_path
    active_db = db_path

    if args.distill and case.host_kind != "unknown":
        genome_info = (
            manifest_data.get("extra", {}).get("genome", {})
            if isinstance(manifest_data, dict)
            else {}
        )
        depth_ratio = float(genome_info.get("depth_ratio", 0.55))
        scale_nodes = int(genome_info.get("scale_nodes", case.initial_nodes))
        assert active_reduced is not None and active_db is not None
        distill_res = distill_case_shell(
            case=active_case,
            baseline_metrics=active_metrics,
            baseline_reduced_path=active_reduced,
            baseline_db_path=active_db,
            sut=sut,
            work_dir=out_dir / "distill",
            initial_scale_nodes=scale_nodes,
            depth_ratio=depth_ratio,
            obfuscations=active_case.applied_obfuscations,
            max_calls=args.max_calls,
            persistent_worker=persistent_worker,
            time_budget_seconds=args.time_budget,
        )
        active_case = distill_res.case
        active_metrics = distill_res.metrics
        active_reduced = distill_res.reduced_model_path
        active_db = distill_res.db_path
        distill_summary = distill_res.to_summary_dict()

    ablation_report = run_causal_ablation(
        case=active_case,
        baseline_metrics=active_metrics,
        sut=sut,
        work_dir=out_dir / "probes",
        max_calls=args.max_calls,
        persistent_worker=persistent_worker,
        time_budget_seconds=args.time_budget,
        sut_reduced_path=active_reduced,
    )

    report_json_path = out_dir / "ablation_report.json"
    report_json_path.write_text(
        json.dumps(ablation_report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    if args.export_vault is not None:
        export_vault_bundle(
            vault_dir=Path(args.export_vault).resolve(),
            bundle_id=active_case.case_id,
            case=active_case,
            sut_name=sut.name,
            metrics=active_metrics,
            reduced_model_path=active_reduced,
            db_path=active_db,
            ablation_report=ablation_report,
            distillation_summary=distill_summary,
            max_calls=args.max_calls,
            persistent_worker=persistent_worker,
        )

    print(
        f"Case `{active_case.case_id}` ({sut.name}): baseline={active_metrics.sub_grade} "
        f"(V0={active_metrics.initial_nodes} -> V_fin={active_metrics.final_nodes}, "
        f"V*={active_metrics.ground_truth_nodes}, calls={active_metrics.total_calls}, "
        f"pain={compute_pain_score(active_metrics):.1f})"
    )
    print(
        f"Primary Cause: {ablation_report['primary_cause']} ({ablation_report['diagnosis_mode']})"
    )
    print("| Probe | Applied | Improved | Pain Delta | Details |")
    print("| :--- | :---: | :---: | ---: | :--- |")
    probes = ablation_report.get("probes", {})
    if isinstance(probes, dict):
        for pname, pinfo in probes.items():
            if not isinstance(pinfo, dict):
                continue
            applied = "Y" if pinfo.get("applied") else "N"
            improved = "Y" if pinfo.get("improved") else "N"
            delta = float(pinfo.get("pain_delta", 0.0))
            detail = str(pinfo.get("improvement_summary") or pinfo.get("skipped_reason") or "")
            print(f"| `{pname}` | {applied} | {improved} | {delta:+.1f} | {detail} |")
    print(f"Ablation JSON: {report_json_path}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    vault_dir = Path(args.vault).resolve()
    if not vault_dir.is_dir():
        print(f"Vault directory not found: {vault_dir}", file=sys.stderr)
        return 2
    bundles: list[dict[str, Any]] = []
    for child in sorted(vault_dir.iterdir()):
        mf = child / "manifest.json"
        if child.is_dir() and mf.is_file():
            bundles.append(json.loads(mf.read_text(encoding="utf-8")))
    if not bundles:
        print(f"No vault bundles found under {vault_dir}")
        return 0
    print("| Bundle ID | SUT | Host | Defect | V0 | V* | V_final | Calls | Pain | Grade | Cause |")
    print("| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |")
    for m in bundles:
        c = m.get("case", {})
        met = m.get("metrics", {})
        print(
            f"| `{m.get('bundle_id')}` | `{m.get('sut_name')}` | `{c.get('host_kind')}` | "
            f"`{c.get('defect_id')}` | {c.get('initial_nodes')} | {c.get('ground_truth_nodes')} | "
            f"{met.get('final_nodes')} | {met.get('total_calls')} | {m.get('pain_score')} | "
            f"`{m.get('sub_grade')}` | `{m.get('primary_cause')}` |"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="basecase_search",
        description="Blue-zone adversarial ONNX reduction benchmark, hunter, and causal ablator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # suite
    p_suite = sub.add_parser("suite", help="Generate a verified preset benchmark suite.")
    p_suite.add_argument(
        "--preset",
        choices=("quick", "core", "stress"),
        default="core",
        help="Suite preset size and difficulty (default: core)",
    )
    p_suite.add_argument("--seed", type=int, default=0, help="Deterministic generation seed")
    p_suite.add_argument("--out", type=Path, required=True, help="Output suite directory")
    p_suite.set_defaults(func=_cmd_suite)

    # bench
    p_bench = sub.add_parser("bench", help="Benchmark one or more SUTs on a generated suite.")
    p_bench.add_argument("--suite", type=Path, required=True, help="Suite directory path")
    p_bench.add_argument(
        "--sut",
        action="append",
        help=(
            "SUT preset (repeatable): onnx-reduce-default, onnx-reduce-staged, "
            "onnx-reduce-staged-fast, onnx-reduce-cursor, ref-binary-chop, or external:name=cmd"
        ),
    )
    p_bench.add_argument(
        "--compare-ref",
        action="store_true",
        help="Also run IdealBinaryChopRefSUT for logarithmic baseline comparison",
    )
    p_bench.add_argument(
        "--max-calls", type=int, default=400, help="Per-case candidate call budget"
    )
    p_bench.add_argument(
        "--time-budget",
        type=float,
        default=120.0,
        help="Per-case wall-clock budget in seconds",
    )
    p_bench.add_argument("--check-workers", type=int, default=1, help="Parallel SUT check workers")
    p_bench.add_argument(
        "--no-persistent-worker",
        action="store_true",
        help="Use per-candidate subprocess proxy mode instead of --persistent-worker",
    )
    p_bench.add_argument("--limit", type=int, default=None, help="Optional cap on number of cases")
    p_bench.add_argument("--out", type=Path, required=True, help="Output directory for reports")
    p_bench.set_defaults(func=_cmd_bench)

    # hunt
    p_hunt = sub.add_parser("hunt", help="Run evolutionary adversarial search for high-Pain cases.")
    p_hunt.add_argument(
        "--sut",
        default="onnx-reduce-default",
        help="Target SUT preset (default: onnx-reduce-default)",
    )
    p_hunt.add_argument(
        "--generations", type=int, default=10, help="Number of evolution generations"
    )
    p_hunt.add_argument("--population", type=int, default=24, help="Population size per generation")
    p_hunt.add_argument("--max-calls", type=int, default=300, help="Per-evaluation call budget")
    p_hunt.add_argument("--time-budget", type=float, default=90.0, help="Per-eval time budget (s)")
    p_hunt.add_argument("--seed", type=int, default=0, help="Random seed")
    p_hunt.add_argument(
        "--max-vault", type=int, default=8, help="Max top distinct bundles to export"
    )
    p_hunt.add_argument("--check-workers", type=int, default=1, help="Parallel SUT check workers")
    p_hunt.add_argument("--no-ablate", action="store_true", help="Skip 4-probe causal ablation")
    p_hunt.add_argument("--no-distill", action="store_true", help="Skip host shell distillation")
    p_hunt.add_argument(
        "--no-persistent-worker",
        action="store_true",
        help="Disable persistent worker mode",
    )
    p_hunt.add_argument("--vault", type=Path, required=True, help="Output vault directory")
    p_hunt.set_defaults(func=_cmd_hunt)

    # ablate
    p_ablate = sub.add_parser(
        "ablate",
        help="Run 4-probe causal ablation (and optional shell distillation) on a single case.",
    )
    p_ablate.add_argument(
        "--case",
        type=Path,
        required=True,
        help="Path to a vault bundle or suite case directory",
    )
    p_ablate.add_argument(
        "--sut",
        default="onnx-reduce-default",
        help="SUT preset to evaluate (default: onnx-reduce-default)",
    )
    p_ablate.add_argument("--max-calls", type=int, default=250, help="Per-probe call budget")
    p_ablate.add_argument(
        "--time-budget", type=float, default=120.0, help="Per-probe time budget (s)"
    )
    p_ablate.add_argument("--check-workers", type=int, default=1, help="Parallel SUT check workers")
    p_ablate.add_argument(
        "--reuse-baseline",
        action="store_true",
        help="Reuse baseline metrics from manifest.json if SUT matches",
    )
    p_ablate.add_argument(
        "--distill",
        action="store_true",
        help="Also binary-search down host scale before ablating",
    )
    p_ablate.add_argument(
        "--export-vault",
        type=Path,
        default=None,
        help="Optional vault directory to export the triaged bundle into",
    )
    p_ablate.add_argument(
        "--no-persistent-worker",
        action="store_true",
        help="Disable persistent worker mode",
    )
    p_ablate.add_argument("--out", type=Path, default=None, help="Output directory for probe logs")
    p_ablate.set_defaults(func=_cmd_ablate)

    # inspect
    p_inspect = sub.add_parser("inspect", help="Display a summary table of exported vault bundles.")
    p_inspect.add_argument("--vault", type=Path, required=True, help="Vault directory path")
    p_inspect.set_defaults(func=_cmd_inspect)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
