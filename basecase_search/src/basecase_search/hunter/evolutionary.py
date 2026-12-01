"""PainScore-driven evolutionary adversarial bad-case hunter for basecase_search."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from basecase_search.contracts import EvaluationMetrics, ReducerSUT, SearchCase
from basecase_search.corpus.defects import DEFECT_IDS
from basecase_search.corpus.grafting import graft_case
from basecase_search.corpus.hosts import HOST_ARCH_IDS
from basecase_search.corpus.obfuscators import OBFUSCATOR_IDS
from basecase_search.corpus.stress_topos import STRESS_TOPO_IDS
from basecase_search.eval.grader import compute_pain_score, grade_rank
from basecase_search.eval.report import CaseEvalRecord, write_reports
from basecase_search.hunter.ablation import run_causal_ablation, run_sut_on_case
from basecase_search.hunter.distiller import distill_case_shell, export_vault_bundle

ALL_HOST_KINDS: tuple[str, ...] = (*STRESS_TOPO_IDS, *HOST_ARCH_IDS)


@dataclass(frozen=True)
class Genome:
    """Adversarial test-case configuration evolved to maximize SUT PainScore."""

    host_kind: str
    defect_id: str
    depth_ratio: float
    obfuscations: tuple[str, ...]
    scale_nodes: int
    seed: int

    def normalized_key(self) -> tuple[object, ...]:
        return (
            self.host_kind,
            self.defect_id,
            round(self.depth_ratio, 2),
            self.obfuscations,
            int(self.scale_nodes),
            int(self.seed),
        )

    def short_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha1(payload).hexdigest()[:8]

    def to_dict(self) -> dict[str, Any]:
        return {
            "host_kind": self.host_kind,
            "defect_id": self.defect_id,
            "depth_ratio": round(float(self.depth_ratio), 3),
            "obfuscations": list(self.obfuscations),
            "scale_nodes": int(self.scale_nodes),
            "seed": int(self.seed),
        }


@dataclass(frozen=True)
class EvaluatedIndividual:
    """Evaluated evolutionary individual with trace and PainScore."""

    genome: Genome
    case: SearchCase
    metrics: EvaluationMetrics
    pain_score: float
    reduced_model_path: Path
    db_path: Path
    generation: int


@dataclass
class EvolutionaryHuntResult:
    """Summary of an evolutionary adversarial hunting campaign."""

    sut_name: str
    generations: int
    population_size: int
    evaluated_count: int
    best_individuals: list[EvaluatedIndividual]
    vault_bundles: list[Path]
    summary_path: Path
    report_path: Path
    evolution_log_path: Path


def _clamp_depth(value: float) -> float:
    return round(max(0.30, min(0.78, value)), 2)


def _clamp_scale(value: int, min_scale: int, max_scale: int) -> int:
    return max(min_scale, min(max_scale, int(value)))


def _build_initial_population(
    *,
    population_size: int,
    host_kinds: Sequence[str],
    defect_ids: Sequence[str],
    obfuscator_pool: Sequence[str],
    min_scale: int,
    max_scale: int,
    rng: random.Random,
    base_seed: int,
) -> list[Genome]:
    """Generate an orthogonal seed population spanning defects, hosts, and obfuscators."""
    pop: list[Genome] = []
    seen: set[tuple[object, ...]] = set()
    depths = (0.38, 0.50, 0.62, 0.72)

    for idx in range(population_size):
        host = host_kinds[idx % len(host_kinds)]
        defect = defect_ids[idx % len(defect_ids)]
        depth = depths[idx % len(depths)]
        n_obf = 0 if idx < max(2, len(defect_ids) // 2) and idx % 3 == 0 else rng.randint(1, 3)
        n_obf = min(n_obf, len(obfuscator_pool))
        obfs = tuple(rng.sample(list(obfuscator_pool), k=n_obf)) if n_obf > 0 else ()
        scale = _clamp_scale(rng.randrange(min_scale, max_scale + 1, 20), min_scale, max_scale)
        genome = Genome(
            host_kind=host,
            defect_id=defect,
            depth_ratio=depth,
            obfuscations=obfs,
            scale_nodes=scale,
            seed=base_seed + idx,
        )
        key = genome.normalized_key()
        if key not in seen:
            seen.add(key)
            pop.append(genome)
    return pop


def _mutate_genome(
    parent: Genome,
    *,
    host_kinds: Sequence[str],
    defect_ids: Sequence[str],
    obfuscator_pool: Sequence[str],
    min_scale: int,
    max_scale: int,
    rng: random.Random,
) -> Genome:
    """Apply 1-2 adversarial mutations to a parent genome."""
    host = parent.host_kind
    defect = parent.defect_id
    depth = parent.depth_ratio
    obfs = list(parent.obfuscations)
    scale = parent.scale_nodes
    seed = parent.seed

    num_ops = rng.choice((1, 1, 2))
    mutation_choices = [
        "obf_add",
        "obf_swap",
        "obf_drop",
        "depth",
        "scale",
        "host",
        "defect",
        "seed",
    ]
    for _ in range(num_ops):
        op = rng.choice(mutation_choices)
        if op == "obf_add" and obfuscator_pool:
            unused = [o for o in obfuscator_pool if o not in obfs]
            if unused and len(obfs) < min(4, len(obfuscator_pool)):
                obfs.append(rng.choice(unused))
            elif obfs:
                obfs[rng.randrange(len(obfs))] = rng.choice(obfuscator_pool)
        elif op == "obf_swap" and obfuscator_pool:
            if obfs:
                idx = rng.randrange(len(obfs))
                unused = [o for o in obfuscator_pool if o not in obfs]
                if unused:
                    obfs[idx] = rng.choice(unused)
            else:
                obfs.append(rng.choice(obfuscator_pool))
        elif op == "obf_drop":
            if obfs:
                obfs.pop(rng.randrange(len(obfs)))
        elif op == "depth":
            depth = _clamp_depth(depth + rng.choice((-0.12, -0.06, 0.06, 0.12)))
        elif op == "scale":
            scale = _clamp_scale(scale + rng.choice((-60, -40, 40, 60, 80)), min_scale, max_scale)
        elif op == "host" and len(host_kinds) > 1:
            host = rng.choice(host_kinds)
        elif op == "defect" and len(defect_ids) > 1:
            defect = rng.choice(defect_ids)
        elif op == "seed":
            seed = seed + rng.randint(1, 97)

    # Deduplicate obfuscators preserving order.
    dedup_obfs: list[str] = []
    for o in obfs:
        if o not in dedup_obfs:
            dedup_obfs.append(o)

    return Genome(
        host_kind=host,
        defect_id=defect,
        depth_ratio=depth,
        obfuscations=tuple(dedup_obfs),
        scale_nodes=scale,
        seed=seed,
    )


def _crossover_genomes(a: Genome, b: Genome, rng: random.Random) -> Genome:
    combined_obfs: list[str] = []
    for obf in (*a.obfuscations, *b.obfuscations):
        if obf not in combined_obfs:
            combined_obfs.append(obf)
    if len(combined_obfs) > 3:
        combined_obfs = rng.sample(combined_obfs, k=3)
    return Genome(
        host_kind=a.host_kind if rng.random() < 0.5 else b.host_kind,
        defect_id=a.defect_id if rng.random() < 0.5 else b.defect_id,
        depth_ratio=_clamp_depth((a.depth_ratio + b.depth_ratio) / 2.0),
        obfuscations=tuple(combined_obfs),
        scale_nodes=(a.scale_nodes + b.scale_nodes) // 2,
        seed=a.seed if rng.random() < 0.5 else b.seed,
    )


def _tournament_select(
    pool: Sequence[EvaluatedIndividual],
    rng: random.Random,
    k: int = 3,
) -> EvaluatedIndividual:
    sample_k = min(k, len(pool))
    contenders = rng.sample(list(pool), k=sample_k)
    return max(contenders, key=lambda ind: (ind.pain_score, -grade_rank(ind.metrics.grade)))


def run_evolutionary_hunt(
    *,
    sut: ReducerSUT,
    vault_dir: Path,
    work_dir: Path | None = None,
    generations: int = 6,
    population_size: int = 12,
    max_calls: int = 250,
    time_budget_seconds: float = 90.0,
    seed: int = 0,
    host_kinds: Sequence[str] | None = None,
    defect_ids: Sequence[str] | None = None,
    obfuscator_pool: Sequence[str] | None = None,
    min_scale_nodes: int = 120,
    max_scale_nodes: int = 320,
    max_vault_exports: int = 8,
    run_ablation: bool = True,
    run_distillation: bool = True,
    persistent_worker: bool = True,
    python_exe: Path | None = None,
) -> EvolutionaryHuntResult:
    """Run evolutionary adversarial search to uncover, triage, and package SUT bad cases."""
    vault_root = Path(vault_dir)
    vault_root.mkdir(parents=True, exist_ok=True)
    hunt_work = Path(work_dir) if work_dir is not None else vault_root / "_hunt_work"
    hunt_work.mkdir(parents=True, exist_ok=True)

    hosts = tuple(host_kinds) if host_kinds is not None else ALL_HOST_KINDS
    defects = tuple(defect_ids) if defect_ids is not None else DEFECT_IDS
    obfs_pool = tuple(obfuscator_pool) if obfuscator_pool is not None else OBFUSCATOR_IDS
    rng = random.Random(seed)

    population = _build_initial_population(
        population_size=max(2, int(population_size)),
        host_kinds=hosts,
        defect_ids=defects,
        obfuscator_pool=obfs_pool,
        min_scale=min_scale_nodes,
        max_scale=max_scale_nodes,
        rng=rng,
        base_seed=seed,
    )

    evaluated_cache: dict[tuple[object, ...], EvaluatedIndividual] = {}
    all_evaluated: list[EvaluatedIndividual] = []
    generation_logs: list[dict[str, Any]] = []

    for gen in range(max(1, int(generations))):
        gen_evaluated: list[EvaluatedIndividual] = []
        for slot, genome in enumerate(population):
            key = genome.normalized_key()
            if key in evaluated_cache:
                gen_evaluated.append(evaluated_cache[key])
                continue

            case_id = (
                f"g{gen:02d}_{slot:02d}_{genome.defect_id.split('_')[0]}_{genome.short_hash()}"
            )
            eval_dir = hunt_work / f"gen_{gen:02d}" / case_id
            case_dir = eval_dir / "case"
            try:
                case = graft_case(
                    case_id=case_id,
                    host_kind=genome.host_kind,
                    defect_id=genome.defect_id,
                    out_dir=case_dir,
                    scale_nodes=genome.scale_nodes,
                    depth_ratio=genome.depth_ratio,
                    obfuscations=genome.obfuscations,
                    seed=genome.seed,
                )
            except Exception:
                # Fallback without obfuscations if a particular combo cannot graft cleanly.
                try:
                    case = graft_case(
                        case_id=case_id,
                        host_kind=genome.host_kind,
                        defect_id=genome.defect_id,
                        out_dir=case_dir,
                        scale_nodes=genome.scale_nodes,
                        depth_ratio=genome.depth_ratio,
                        obfuscations=(),
                        seed=genome.seed,
                    )
                except Exception:
                    continue

            metrics, reduced_path, db_path = run_sut_on_case(
                case=case,
                sut=sut,
                work_dir=eval_dir / "run",
                max_calls=max_calls,
                persistent_worker=persistent_worker,
                time_budget_seconds=time_budget_seconds,
                python_exe=python_exe,
            )
            ind = EvaluatedIndividual(
                genome=genome,
                case=case,
                metrics=metrics,
                pain_score=compute_pain_score(metrics),
                reduced_model_path=reduced_path,
                db_path=db_path,
                generation=gen,
            )
            evaluated_cache[key] = ind
            all_evaluated.append(ind)
            gen_evaluated.append(ind)

        if not gen_evaluated:
            break

        gen_sorted = sorted(
            gen_evaluated,
            key=lambda ind: (grade_rank(ind.metrics.grade), -ind.pain_score),
        )
        p0_cnt = sum(1 for ind in gen_evaluated if ind.metrics.grade == "P0")
        p1_cnt = sum(1 for ind in gen_evaluated if ind.metrics.grade == "P1")
        generation_logs.append(
            {
                "generation": gen,
                "population_evaluated": len(gen_evaluated),
                "p0_count": p0_cnt,
                "p1_count": p1_cnt,
                "max_pain_score": round(max(ind.pain_score for ind in gen_evaluated), 3),
                "mean_pain_score": round(
                    sum(ind.pain_score for ind in gen_evaluated) / len(gen_evaluated),
                    3,
                ),
                "top_case_id": gen_sorted[0].case.case_id,
                "top_grade": gen_sorted[0].metrics.sub_grade,
            }
        )

        if gen + 1 >= generations:
            break

        # Build next generation: elitism + tournament mutation/crossover.
        elite_count = min(max(2, population_size // 4), len(gen_sorted))
        next_pop: list[Genome] = [ind.genome for ind in gen_sorted[:elite_count]]
        seen_next = {g.normalized_key() for g in next_pop}

        attempts = 0
        while len(next_pop) < population_size and attempts < population_size * 10:
            attempts += 1
            parent_a = _tournament_select(gen_evaluated, rng)
            if len(gen_evaluated) >= 2 and rng.random() < 0.25:
                parent_b = _tournament_select(gen_evaluated, rng)
                child = _crossover_genomes(parent_a.genome, parent_b.genome, rng)
            else:
                child = parent_a.genome
            child = _mutate_genome(
                child,
                host_kinds=hosts,
                defect_ids=defects,
                obfuscator_pool=obfs_pool,
                min_scale=min_scale_nodes,
                max_scale=max_scale_nodes,
                rng=rng,
            )
            ckey = child.normalized_key()
            if ckey not in seen_next:
                seen_next.add(ckey)
                next_pop.append(child)

        population = next_pop

    # Rank all evaluated individuals worst-first.
    ranked_all = sorted(
        all_evaluated,
        key=lambda ind: (
            grade_rank(ind.metrics.grade),
            -ind.pain_score,
            ind.case.case_id,
        ),
    )

    # Select top distinct P0/P1 bad cases for distillation + ablation + vault export.
    bad_candidates = [ind for ind in ranked_all if ind.metrics.grade in ("P0", "P1")]
    selected_for_vault: list[EvaluatedIndividual] = []
    seen_pairs: set[tuple[str, str]] = set()
    for ind in bad_candidates:
        pair = (ind.genome.defect_id, ind.genome.host_kind)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        selected_for_vault.append(ind)
        if len(selected_for_vault) >= max_vault_exports:
            break
    # If fewer than max_vault_exports distinct pairs, fill with next highest-pain bad cases.
    if len(selected_for_vault) < max_vault_exports:
        selected_ids = {ind.case.case_id for ind in selected_for_vault}
        for ind in bad_candidates:
            if ind.case.case_id in selected_ids:
                continue
            selected_for_vault.append(ind)
            selected_ids.add(ind.case.case_id)
            if len(selected_for_vault) >= max_vault_exports:
                break

    vault_bundles: list[Path] = []
    vault_index: list[dict[str, Any]] = []
    for idx, ind in enumerate(selected_for_vault, start=1):
        target_case = ind.case
        target_metrics = ind.metrics
        target_reduced = ind.reduced_model_path
        target_db = ind.db_path
        distill_summary: dict[str, Any] | None = None

        if run_distillation and ind.genome.scale_nodes > 80:
            distill_res = distill_case_shell(
                case=target_case,
                baseline_metrics=target_metrics,
                baseline_reduced_path=target_reduced,
                baseline_db_path=target_db,
                sut=sut,
                work_dir=hunt_work / "distill" / f"rank_{idx:02d}_{target_case.case_id}",
                initial_scale_nodes=ind.genome.scale_nodes,
                depth_ratio=ind.genome.depth_ratio,
                obfuscations=ind.genome.obfuscations,
                max_calls=max_calls,
                persistent_worker=persistent_worker,
                time_budget_seconds=time_budget_seconds,
                python_exe=python_exe,
            )
            target_case = distill_res.case
            target_metrics = distill_res.metrics
            target_reduced = distill_res.reduced_model_path
            target_db = distill_res.db_path
            distill_summary = distill_res.to_summary_dict()

        ablation_report: dict[str, object] | None = None
        if run_ablation:
            ablation_report = run_causal_ablation(
                case=target_case,
                baseline_metrics=target_metrics,
                sut=sut,
                work_dir=hunt_work / "ablate" / f"rank_{idx:02d}_{target_case.case_id}",
                max_calls=max_calls,
                persistent_worker=persistent_worker,
                time_budget_seconds=time_budget_seconds,
                python_exe=python_exe,
                sut_reduced_path=target_reduced,
            )

        defect_tag = target_case.defect_id.split("_", 1)[0]
        host_tag = target_case.host_kind.split("_", 1)[0]
        if target_case.host_kind.startswith("Host_"):
            host_tag = target_case.host_kind.removeprefix("Host_").split("_", 1)[0]
        bundle_id = f"{target_metrics.grade}_{defect_tag}_{host_tag}_{idx:03d}"

        bundle_path = export_vault_bundle(
            vault_dir=vault_root,
            bundle_id=bundle_id,
            case=target_case,
            sut_name=sut.name,
            metrics=target_metrics,
            reduced_model_path=target_reduced,
            db_path=target_db,
            ablation_report=ablation_report,
            distillation_summary=distill_summary,
            max_calls=max_calls,
            persistent_worker=persistent_worker,
            extra_metadata={
                "genome": ind.genome.to_dict(),
                "generation": ind.generation,
            },
        )
        vault_bundles.append(bundle_path)
        vault_index.append(
            {
                "bundle_id": bundle_id,
                "bundle_path": str(bundle_path),
                "grade": target_metrics.grade,
                "sub_grade": target_metrics.sub_grade,
                "pain_score": round(compute_pain_score(target_metrics), 3),
                "initial_nodes": target_case.initial_nodes,
                "ground_truth_nodes": target_case.ground_truth_nodes,
                "final_nodes": target_metrics.final_nodes,
                "total_calls": target_metrics.total_calls,
                "primary_cause": (
                    ablation_report.get("primary_cause") if ablation_report is not None else None
                ),
            }
        )

    eval_records = [
        CaseEvalRecord.from_metrics(
            case_id=ind.case.case_id,
            host_kind=ind.case.host_kind,
            defect_id=ind.case.defect_id,
            sut_name=sut.name,
            metrics=ind.metrics,
            applied_obfuscations=ind.case.applied_obfuscations,
            notes=f"gen={ind.generation} scale={ind.genome.scale_nodes}",
        )
        for ind in ranked_all
    ]
    summary_path, report_path = write_reports(
        eval_records,
        vault_root,
        title=f"basecase_search Evolutionary Hunt Report ({sut.name})",
    )

    evolution_log_path = vault_root / "hunt_evolution.json"
    evolution_log_path.write_text(
        json.dumps(
            {
                "sut_name": sut.name,
                "generations_requested": generations,
                "population_size": population_size,
                "evaluated_count": len(all_evaluated),
                "generation_logs": generation_logs,
                "vault_bundles": vault_index,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    return EvolutionaryHuntResult(
        sut_name=sut.name,
        generations=len(generation_logs),
        population_size=population_size,
        evaluated_count=len(all_evaluated),
        best_individuals=ranked_all[: max(10, max_vault_exports)],
        vault_bundles=vault_bundles,
        summary_path=summary_path,
        report_path=report_path,
        evolution_log_path=evolution_log_path,
    )
