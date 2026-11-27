"""Later strategies get real execution before heuristic plateau/finalization."""

from onnx_reduce.edits import Candidate, DeleteNodes
from onnx_reduce.model import OnnxModel
from onnx_reduce.search.staged import StagedScheduler
from onnx_reduce.search.types import CandidateFeedback
from tests.helpers import chain_model


class Rejecting:
    name = "rejecting"

    def generate(self, model):
        for _ in range(1000):
            yield Candidate(())


class Later:
    name = "later"

    def generate(self, model):
        yield Candidate((DeleteNodes((0,)),))


def test_later_pass_is_reached_before_first_pass_plateau():
    model = OnnxModel.from_proto(chain_model(80, 40))
    scheduler = StagedScheduler([Rejecting(), Later()], model)
    attempts = []
    for _ in range(9):
        attempt = scheduler.next_attempt(model)
        attempts.append(attempt)
        scheduler.observe(attempt, CandidateFeedback("not_interesting", model.cost()))
    assert attempts[-1].reduction_pass.name == "later"
    assert all(a.stage == "fine" for a in attempts)


def test_acceptance_does_not_reset_turn_and_starve_other_pass():
    model = OnnxModel.from_proto(chain_model(80, 40))
    scheduler = StagedScheduler([Rejecting(), Later()], model)
    for _ in range(8):
        attempt = scheduler.next_attempt(model)
        changed = model.apply_candidate(Candidate((DeleteNodes((0,)),)))
        scheduler.observe(
            attempt, CandidateFeedback("accepted", model.cost(), changed.cost()), changed
        )
        model = changed
    assert scheduler.next_attempt(model).reduction_pass.name == "later"


def test_deep_search_precedes_proof_and_still_requires_current_coverage():
    model = OnnxModel.from_proto(chain_model(3, 1))
    scheduler = StagedScheduler([Later()], model)
    stages = []
    while (attempt := scheduler.next_attempt(model)) is not None:
        stages.append(attempt.stage)
        scheduler.observe(attempt, CandidateFeedback("not_interesting", model.cost()))
    assert stages == ["fine", "deep", "finalization"]
    assert scheduler.coverage().completed
    assert scheduler.to_dict()["pass_states"]["coarse/later"] == "no_candidates"


def test_invalid_candidates_do_not_prematurely_trigger_plateau():
    class MostlyInvalid:
        name = "mostly_invalid"

        def generate(self, model):
            for _ in range(100):
                yield Candidate((DeleteNodes((0,)),))

    model = OnnxModel.from_proto(chain_model(8, 4))
    scheduler = StagedScheduler([MostlyInvalid()], model)
    scheduler.no_progress_limit = 4
    # Feed 8 local invalid rejections (> no_progress_limit=4); pass must NOT plateau yet.
    for _ in range(8):
        attempt = scheduler.next_attempt(model)
        assert attempt is not None and attempt.stage == "fine"
        scheduler.observe(attempt, CandidateFeedback("invalid", model.cost()))
    next_attempt = scheduler.next_attempt(model)
    assert next_attempt is not None and next_attempt.stage == "fine"
    # Feeding 4 real non-cached rejections now triggers plateau deterministically.
    for i in range(4):
        if i > 0:
            next_attempt = scheduler.next_attempt(model)
        assert next_attempt is not None and next_attempt.stage == "fine"
        scheduler.observe(next_attempt, CandidateFeedback("not_interesting", model.cost()))
    assert scheduler.to_dict()["pass_states"]["fine/mostly_invalid"] == "visited"
    # Next pull advances out of fine because the pass hit effective plateau.
    after = scheduler.next_attempt(model)
    assert after is not None and after.stage == "deep"


def test_staged_regions_extract_reduces_live_module_under_dce_checker(tmp_path):
    from onnx_reduce.engine import EngineConfig, ReductionEngine
    from onnx_reduce.failure_check.contract import FailureCheckResult
    from onnx_reduce.passes.delete_nodes import DeleteNodesPass
    from tests.search.test_regions import annotated_chain

    class LiveModuleCheck:
        """Simulates a backend with DCE: only live nodes reaching outputs matter."""

        def run(self, path):
            model = OnnxModel.load(path)
            dead = set(model.dead_node_indices())
            live_names = {
                node.name for i, node in enumerate(model.to_proto().graph.node) if i not in dead
            }
            return (
                FailureCheckResult.INTERESTING
                if {"n0", "n2", "n4", "n6"}.issubset(live_names)
                else FailureCheckResult.NOT_INTERESTING
            )

    reduced, report = ReductionEngine(
        [DeleteNodesPass()], config=EngineConfig(scheduler="staged", goal="fast")
    ).run(OnnxModel.from_proto(annotated_chain()), LiveModuleCheck(), tmp_path)
    assert {n.name for n in reduced.to_proto().graph.node} == {"n0", "n2", "n4", "n6"}
    assert reduced.dead_node_indices() == ()
    assert report.artifact_recheck["outcome"] == "interesting"
