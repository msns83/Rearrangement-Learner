import math

import pytest
import torch

from rearranger.environment.scene_manager import state_to_hashable
from rearranger.environment.utils import copy_state
from rearranger.planners.BARG import BARG, BufferRankNet, HeuristicNet
from rearranger.planners.BARG.data_generation import ExactMoveTeacher, make_teacher_problem
from rearranger.planners.BARG.dataset import (
    BARGDataset,
    assert_root_split_integrity,
    load_dataset,
    save_dataset,
)
from rearranger.planners.planning_utils import env_cost
from rearranger.planners.Strap import Strap


def test_network_shapes_and_invalid_buffer_masking():
    buffer_model = BufferRankNet(hidden_channels=8)
    spatial = torch.randn(2, 8, 7, 9)
    valid = torch.ones(2, 7, 9, dtype=torch.bool)
    valid[:, 0, :] = False
    scores = buffer_model(spatial, valid, torch.randn(2, 9))
    assert scores.shape == (2, 7, 9)
    assert torch.isinf(scores[:, 0, :]).all()
    assert torch.isfinite(scores[:, 1:, :]).all()

    heuristic_model = HeuristicNet(hidden_dim=16)
    objects = torch.randn(2, 4, 16)
    object_mask = torch.tensor([[True, True, False, False], [True, True, True, True]])
    residual = heuristic_model(objects, object_mask, torch.randn(2, 6))
    assert residual.shape == (2,)
    assert (residual >= 0).all()


def test_dataset_serialization_and_root_split(tmp_path):
    env, _ = make_teacher_problem(5, 2, (3, 3), "easy")
    state = env.get_state()
    record = {
        "problem_id": "p0",
        "split": "train",
        "state": copy_state(state),
        "sentinel": torch.tensor([1, 2, 3]),
    }
    path = save_dataset(
        tmp_path / "dataset.pt",
        [record],
        [{"problem_id": "p0", "split": "train"}],
        {"purpose": "test"},
    )
    payload = load_dataset(path)
    assert_root_split_integrity(payload)
    dataset = BARGDataset(path, split="train")
    assert len(dataset) == 1
    assert torch.equal(dataset[0]["sentinel"], torch.tensor([1, 2, 3]))


def test_state_hash_includes_manipulator_and_teacher_cache():
    env, _ = make_teacher_problem(7, 2, (3, 3), "easy")
    state = env.get_state()
    moved_manipulator = copy_state(state)
    moved_manipulator["manipulator"] = torch.tensor([0, 0])
    assert state_to_hashable(state) != state_to_hashable(moved_manipulator)

    teacher = ExactMoveTeacher(env)
    first = teacher.solve(state, time_limit=5, max_expansions=5000)
    second = teacher.solve(state, time_limit=5, max_expansions=5000)
    assert first.exact
    assert second.exact
    assert second.elapsed_time == 0.0
    assert first.value == pytest.approx(second.value)


def test_barg_plan_is_valid_and_matches_exhaustive_oracle():
    env, _ = make_teacher_problem(17, 2, (4, 4), "blocked")
    root = copy_state(env.get_state())
    oracle = ExactMoveTeacher(env).solve(root, time_limit=10, max_expansions=10000)
    assert oracle.exact

    env.set_state(copy_state(root))
    result = BARG(env, device="cpu").solve(
        time_limit=10, mode="proof", initial_width=4, max_expansions=10000
    )
    assert result.plan is not None
    assert result.optimality_proven
    assert result.optimality_gap == pytest.approx(0.0)
    assert result.cost == pytest.approx(oracle.value)
    assert env_cost(env, result.plan, log=False) == pytest.approx(result.cost)


def test_timeout_reports_bounds_without_false_proof():
    env, _ = make_teacher_problem(19, 2, (4, 4), "blocked")
    result = BARG(env, device="cpu").solve(time_limit=0.0, mode="anytime")
    assert result.plan is None
    assert result.cost is None
    assert math.isfinite(result.lower_bound)
    assert math.isinf(result.upper_bound)
    assert math.isinf(result.optimality_gap)
    assert not result.optimality_proven
    assert result.termination_reason == "timeout"


def test_strap_import_and_basic_behavior_still_work():
    torch.manual_seed(29)
    env, _ = make_teacher_problem(29, 2, (4, 4), "easy")
    plan, steps, elapsed = Strap(env).solve(num_buffers=2, time_limit=3)
    assert plan is not None
    assert steps > 0
    assert elapsed >= 0
    assert env_cost(env, plan, log=False) is not None

