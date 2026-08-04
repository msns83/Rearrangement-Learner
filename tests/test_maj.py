import pytest
import torch

from rearranger.environment.specs import Indices
from rearranger.planners.BARG.data_generation import make_teacher_problem
from rearranger.planners.BARG.models import checkpoint_payload
from rearranger.planners.MAJ import MAJ, MAJHeuristicNet
from rearranger.planners.planning_utils import env_cost


def test_maj_network_shape():
    model = MAJHeuristicNet(hidden_dim=16)
    prediction = model(
        torch.randn(3, 4, 16),
        torch.tensor(
            [
                [True, True, False, False],
                [True, True, True, False],
                [True, True, True, True],
            ]
        ),
        torch.randn(3, 6),
    )
    assert prediction.shape == (3,)
    assert (prediction >= 0).all()


def test_maj_fallback_finds_valid_plan_without_optimality_claim():
    env, _ = make_teacher_problem(43, 2, (4, 4), "blocked")
    result = MAJ(env, device="cpu").solve(
        time_limit=3,
        buffers_per_object=6,
        heuristic_weight=1.5,
    )
    assert result.plan is not None
    assert result.model_status == "untrained-fallback"
    assert not result.optimality_proven
    assert env_cost(env, result.plan, log=False) == pytest.approx(result.cost)


def test_maj_checkpoint_round_trip(tmp_path):
    model = MAJHeuristicNet(hidden_dim=16)
    path = tmp_path / "maj_heuristic.pt"
    torch.save(
        checkpoint_payload(
            model,
            "maj_heuristic",
            {"target_scale": 2.0},
            13,
            {"loss": 0.5},
        ),
        path,
    )
    env, _ = make_teacher_problem(47, 2, (3, 3), "easy")
    planner = MAJ(env, checkpoint=path, device="cpu", require_checkpoint=True)
    assert planner.model_status == "trained"
    assert planner.normalization["target_scale"] == 2.0


def test_maj_zero_timeout_is_not_a_false_success_or_proof():
    env, _ = make_teacher_problem(53, 2, (4, 4), "blocked")
    result = MAJ(env, device="cpu").solve(time_limit=0)
    assert result.plan is None
    assert result.cost is None
    assert result.termination_reason == "timeout"
    assert not result.optimality_proven


def test_maj_rejects_stacked_scene_clearly():
    env, _ = make_teacher_problem(59, 2, (4, 4), "easy")
    env.initial_objects_state[0, Indices.RELATION.start + 1] = 1
    env.current_objects_state[0, Indices.RELATION.start + 1] = 1
    with pytest.raises(ValueError, match="move-only"):
        MAJ(env, device="cpu").solve(time_limit=1)

