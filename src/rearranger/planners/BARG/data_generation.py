"""Generate small, bounded BARG teacher datasets.

Example:
    PYTHONPATH=src python -m rearranger.planners.BARG.data_generation \
        --output artifacts/barg/datasets/smoke.pt --num-problems 2 --grid-size 4 4
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import heapq
import itertools
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from rearranger.environment.scene_manager import EnvironmentManager, state_to_hashable
from rearranger.environment.specs import Indices
from rearranger.environment.utils import copy_state

from .BARG import BARG, analytical_anchor
from .dataset import save_dataset


@dataclass
class TeacherResult:
    value: float
    lower_bound: float
    upper_bound: float
    exact: bool
    plan: Optional[List[int]]
    expanded_states: List[Dict[str, torch.Tensor]]
    expanded_nodes: int
    elapsed_time: float


def _copy_states(states: Sequence[Dict[str, torch.Tensor]]) -> List[Dict[str, torch.Tensor]]:
    return [copy_state(state) for state in states]


class ExactMoveTeacher:
    """Slow exhaustive A* teacher with exact geometry and a safe anchor."""

    def __init__(self, env) -> None:
        self.env = env
        # No checkpoints: deterministic analytical action ranking.
        self.action_generator = BARG(env, device="cpu")
        self.exact_cache: Dict[tuple, TeacherResult] = {}

    def solve(
        self,
        start_state: Dict[str, torch.Tensor],
        time_limit: float = 10.0,
        max_expansions: Optional[int] = None,
    ) -> TeacherResult:
        start_time = time.monotonic()
        deadline = start_time + max(float(time_limit), 0.0)
        start_state = copy_state(start_state)
        start_hash = state_to_hashable(start_state)
        cached = self.exact_cache.get(start_hash)
        if cached is not None:
            return TeacherResult(
                cached.value,
                cached.lower_bound,
                cached.upper_bound,
                True,
                list(cached.plan) if cached.plan is not None else None,
                _copy_states(cached.expanded_states),
                cached.expanded_nodes,
                0.0,
            )

        if self.env.is_terminal_state(start_state):
            result = TeacherResult(0.0, 0.0, 0.0, True, [], [], 0, time.monotonic() - start_time)
            self.exact_cache[start_hash] = result
            return result

        counter = itertools.count()
        root_h = analytical_anchor(self.env, start_state)
        open_heap = [(root_h, next(counter), 0.0, start_hash, start_state)]
        best_g = {start_hash: 0.0}
        states = {start_hash: start_state}
        parent: Dict[tuple, Tuple[tuple, int]] = {}
        upper_bound = float("inf")
        best_goal_hash: Optional[tuple] = None
        expanded_states: List[Dict[str, torch.Tensor]] = []

        def clean() -> None:
            while open_heap and open_heap[0][2] > best_g.get(open_heap[0][3], float("inf")) + 1e-9:
                heapq.heappop(open_heap)

        def plan_to(goal_hash: tuple) -> List[int]:
            actions: List[int] = []
            cursor = goal_hash
            while cursor != start_hash:
                cursor, action = parent[cursor]
                actions.append(action)
            actions.reverse()
            return actions

        exact = False
        while open_heap:
            clean()
            if not open_heap:
                break
            lower = open_heap[0][0]
            if math.isfinite(upper_bound) and upper_bound <= lower + 1e-9:
                exact = True
                break
            if time.monotonic() >= deadline:
                break
            if max_expansions is not None and len(expanded_states) >= max_expansions:
                break
            _, _, g, current_hash, current = heapq.heappop(open_heap)
            if g > best_g.get(current_hash, float("inf")) + 1e-9:
                continue
            expanded_states.append(copy_state(current))
            actions = self.action_generator.ranked_actions(current)
            # Complete the whole expansion before exposing a frontier lower bound.
            for action in actions:
                action_type, start_obj, target_obj, coord = self.env.decode_action(action)
                self.env.set_state(copy_state(current))
                cost, successor = self.env._step(action_type, start_obj, target_obj, coord)
                new_g = g + float(cost)
                successor_hash = state_to_hashable(successor)
                if new_g + 1e-9 >= best_g.get(successor_hash, float("inf")):
                    continue
                best_g[successor_hash] = new_g
                states[successor_hash] = copy_state(successor)
                parent[successor_hash] = (current_hash, int(action))
                if self.env.is_terminal_state(successor):
                    if new_g < upper_bound:
                        upper_bound = new_g
                        best_goal_hash = successor_hash
                    continue
                h = analytical_anchor(self.env, successor)
                if new_g + h < upper_bound - 1e-9:
                    heapq.heappush(
                        open_heap,
                        (new_g + h, next(counter), new_g, successor_hash, copy_state(successor)),
                    )

        clean()
        frontier_lower = open_heap[0][0] if open_heap else float("inf")
        if best_goal_hash is not None and (not open_heap or upper_bound <= frontier_lower + 1e-9):
            exact = True
        plan = plan_to(best_goal_hash) if best_goal_hash is not None else None
        if exact and math.isfinite(upper_bound):
            lower_bound = upper_bound
            value = upper_bound
        else:
            lower_bound = min(frontier_lower, upper_bound)
            if not math.isfinite(lower_bound):
                lower_bound = root_h
            value = float("nan")
        result = TeacherResult(
            value=value,
            lower_bound=float(lower_bound),
            upper_bound=float(upper_bound),
            exact=bool(exact and math.isfinite(upper_bound)),
            plan=plan,
            expanded_states=expanded_states,
            expanded_nodes=len(expanded_states),
            elapsed_time=time.monotonic() - start_time,
        )
        if result.exact:
            self.exact_cache[start_hash] = TeacherResult(
                result.value,
                result.lower_bound,
                result.upper_bound,
                True,
                list(result.plan or []),
                _copy_states(result.expanded_states),
                result.expanded_nodes,
                result.elapsed_time,
            )
        return result


def _make_object_tensor(
    labels: Sequence[int], sizes: Sequence[int], coords: Sequence[Tuple[int, int]]
) -> torch.Tensor:
    n = len(labels)
    state = torch.zeros((n, n + 5), dtype=torch.long)
    state[:, 0] = torch.tensor(labels, dtype=torch.long)
    state[:, 1:3] = torch.tensor([[size, size] for size in sizes], dtype=torch.long)
    state[:, 3:5] = torch.tensor(coords, dtype=torch.long)
    return state


def _sample_non_overlapping(
    rng: random.Random,
    count: int,
    grid_size: Tuple[int, int],
    footprint: int,
    forbidden: Optional[set[Tuple[int, int]]] = None,
) -> List[Tuple[int, int]]:
    h, w = grid_size
    half = footprint // 2
    candidates = [(row, col) for row in range(half, h - half) for col in range(half, w - half)]
    rng.shuffle(candidates)
    occupied: set[Tuple[int, int]] = set()
    chosen: List[Tuple[int, int]] = []
    forbidden = forbidden or set()
    for coord in candidates:
        cells = {
            (row, col)
            for row in range(coord[0] - half, coord[0] + half + 1)
            for col in range(coord[1] - half, coord[1] + half + 1)
        }
        if coord in forbidden or cells & occupied:
            continue
        chosen.append(coord)
        occupied.update(cells)
        if len(chosen) == count:
            return chosen
    raise RuntimeError(
        f"Could not place {count} objects of footprint {footprint} on grid {grid_size}"
    )


def make_teacher_problem(
    seed: int,
    num_objects: int,
    grid_size: Tuple[int, int],
    stratum: str,
) -> Tuple[EnvironmentManager, Dict[str, object]]:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    min_side = min(grid_size)
    footprint = 3 if stratum in {"dense", "hard"} and min_side >= 7 else 1
    labels = [index % 12 for index in range(num_objects)]
    sizes = [footprint] * num_objects
    target_coords = _sample_non_overlapping(rng, num_objects, grid_size, footprint)
    if stratum in {"blocked", "hard"}:
        initial_coords = target_coords[1:] + target_coords[:1]
    else:
        target_set = set(target_coords)
        try:
            initial_coords = _sample_non_overlapping(
                rng, num_objects, grid_size, footprint, forbidden=target_set
            )
        except RuntimeError:
            initial_coords = target_coords[1:] + target_coords[:1]

    initial = _make_object_tensor(labels, sizes, initial_coords)
    target = _make_object_tensor(labels, sizes, target_coords)
    env = EnvironmentManager(
        num_objects=num_objects,
        grid_size=grid_size,
        mode="stationary",
        terminal_cost=True,
        phi="mix",
        verbose=False,
    )
    env.set_init_state(initial)
    env.set_final_state(target)
    env.reset()
    density = float(sum(size * size for size in sizes) / (grid_size[0] * grid_size[1]))
    metadata = {
        "seed": seed,
        "grid_size": tuple(grid_size),
        "object_count": num_objects,
        "stratum": stratum,
        "density": density,
        "footprint": footprint,
        "initial": initial,
        "target": target,
    }
    return env, metadata


def _split(index: int, count: int) -> str:
    # Assignment is by complete root problem. Small jobs still get a validation
    # problem when possible; larger jobs approximate an 80/10/10 split.
    if count >= 3 and index == count - 1:
        return "test"
    if count >= 2 and index == count - 2:
        return "validation"
    return "train"


def _path_states(env, root_state: Dict[str, torch.Tensor], plan: Optional[Sequence[int]]):
    states = [copy_state(root_state)]
    env.set_state(copy_state(root_state))
    for action in plan or []:
        _, successor = env.step(int(action))
        states.append(copy_state(successor))
    return states


def _unique_states(states: Sequence[Dict[str, torch.Tensor]], limit: int):
    unique: List[Dict[str, torch.Tensor]] = []
    seen = set()
    for state in states:
        key = state_to_hashable(state)
        if key in seen:
            continue
        seen.add(key)
        unique.append(copy_state(state))
        if len(unique) >= limit:
            break
    return unique


def build_state_record(
    env,
    teacher: ExactMoveTeacher,
    state: Dict[str, torch.Tensor],
    label: TeacherResult,
    problem_id: str,
    split: str,
    problem_metadata: Dict[str, object],
    collection_source: str,
    successor_time_limit: float,
    max_expansions: Optional[int],
) -> Dict[str, object]:
    # Dataset labels cover every geometry-valid move, including deliberately
    # bad moves of currently satisfied objects. The proof search itself omits
    # those strictly dominated moves in stationary move-only scenes.
    actions = teacher.action_generator.ranked_actions(state, include_satisfied=True)
    action_objects: List[int] = []
    coords: List[torch.Tensor] = []
    immediate_costs: List[float] = []
    q_values: List[float] = []
    q_lower: List[float] = []
    q_upper: List[float] = []
    q_exact: List[bool] = []
    successor_hashes: List[tuple] = []
    for action in actions:
        action_type, obj, target_obj, coord = env.decode_action(action)
        env.set_state(copy_state(state))
        immediate, successor = env._step(action_type, obj, target_obj, coord)
        successor_label = teacher.solve(successor, successor_time_limit, max_expansions)
        lower = float(immediate) + successor_label.lower_bound
        upper = float(immediate) + successor_label.upper_bound
        exact = successor_label.exact
        action_objects.append(obj)
        coords.append(coord.clone())
        immediate_costs.append(float(immediate))
        q_lower.append(lower)
        q_upper.append(upper)
        q_exact.append(exact)
        q_values.append(upper if exact else float("nan"))
        successor_hashes.append(state_to_hashable(successor))

    empty_coords = torch.empty((0, 2), dtype=torch.long)
    return {
        "problem_id": problem_id,
        "split": split,
        "seed": int(problem_metadata["seed"]),
        "stratum": problem_metadata["stratum"],
        "collection_source": collection_source,
        "density": float(problem_metadata["density"]),
        "grid_size": tuple(problem_metadata["grid_size"]),
        "object_count": int(problem_metadata["object_count"]),
        "state_hash": state_to_hashable(state),
        "state": copy_state(state),
        "target": env.target_objects_state.clone(),
        "target_table": env.target_table.clone(),
        "anchor": analytical_anchor(env, state),
        "value": float(label.value),
        "lower_bound": float(label.lower_bound),
        "upper_bound": float(label.upper_bound),
        "exact": bool(label.exact),
        "action_codes": torch.tensor(actions, dtype=torch.long),
        "action_objects": torch.tensor(action_objects, dtype=torch.long),
        "buffer_coords": torch.stack(coords) if coords else empty_coords,
        "immediate_costs": torch.tensor(immediate_costs, dtype=torch.float32),
        "q_values": torch.tensor(q_values, dtype=torch.float32),
        "q_lower_bounds": torch.tensor(q_lower, dtype=torch.float32),
        "q_upper_bounds": torch.tensor(q_upper, dtype=torch.float32),
        "q_exact": torch.tensor(q_exact, dtype=torch.bool),
        "successor_hashes": successor_hashes,
        "normalization": {
            "coordinate_scale": tuple(max(value - 1, 1) for value in env.grid_size),
            "cost_scale": 1.0,
            "normalization_factor": float(env.normalization_factor),
            "pickup_cost": float(env.pp_cost),
        },
    }


def generate_dataset(args: argparse.Namespace) -> Path:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    strata = ("easy", "blocked", "dense", "hard")
    records: List[Dict[str, object]] = []
    problems: List[Dict[str, object]] = []
    exact_roots = 0
    exact_records = 0
    for problem_index in range(args.num_problems):
        problem_seed = args.seed + problem_index * 1009
        count_span = args.max_objects - args.min_objects + 1
        num_objects = args.min_objects + (problem_index % count_span)
        stratum = strata[problem_index % len(strata)]
        env, metadata = make_teacher_problem(
            problem_seed, num_objects, tuple(args.grid_size), stratum
        )
        problem_id = f"problem-{problem_index:05d}-seed-{problem_seed}"
        split = _split(problem_index, args.num_problems)
        teacher = ExactMoveTeacher(env)
        root_state = copy_state(env.get_state())
        root_label = teacher.solve(root_state, args.teacher_time_limit, args.max_expansions)
        exact_roots += int(root_label.exact)

        path_candidates = _path_states(env, root_state, root_label.plan)
        path_hashes = {state_to_hashable(state) for state in path_candidates}
        off_path = [
            state for state in root_label.expanded_states
            if state_to_hashable(state) not in path_hashes
        ]
        # Interleave optimal and expanded off-path states so even small jobs
        # include near-optimal alternatives. Sparse Q labels on each state
        # provide bad-buffer hard negatives.
        tagged_candidates = [(path_candidates[0], "root")]
        path_tail = [(state, "optimal_path") for state in path_candidates[1:]]
        off_tail = [(state, "expanded_alternative") for state in off_path]
        for index in range(max(len(path_tail), len(off_tail))):
            if index < len(path_tail):
                tagged_candidates.append(path_tail[index])
            if index < len(off_tail):
                tagged_candidates.append(off_tail[index])
        selected_states = _unique_states(
            [state for state, _ in tagged_candidates], args.states_per_problem
        )
        source_by_hash = {
            state_to_hashable(state): source for state, source in tagged_candidates
        }
        for state in selected_states:
            label = teacher.solve(state, args.teacher_time_limit, args.max_expansions)
            record = build_state_record(
                env,
                teacher,
                state,
                label,
                problem_id,
                split,
                metadata,
                source_by_hash[state_to_hashable(state)],
                args.successor_time_limit,
                args.max_expansions,
            )
            exact_records += int(label.exact)
            records.append(record)

        problems.append(
            {
                "problem_id": problem_id,
                "split": split,
                **metadata,
                "root_exact": root_label.exact,
                "root_lower_bound": root_label.lower_bound,
                "root_upper_bound": root_label.upper_bound,
                "root_plan": root_label.plan,
                "teacher_elapsed_time": root_label.elapsed_time,
                "teacher_expanded_nodes": root_label.expanded_nodes,
            }
        )
        print(
            f"[{problem_index + 1}/{args.num_problems}] {problem_id} {stratum} "
            f"exact={root_label.exact} bounds=[{root_label.lower_bound:.4f}, "
            f"{root_label.upper_bound:.4f}] states={len(selected_states)}"
        )

    output = save_dataset(
        args.output,
        records,
        problems,
        metadata={
            "generator": "BARG exact move-only teacher",
            "seed": args.seed,
            "grid_size": tuple(args.grid_size),
            "min_objects": args.min_objects,
            "max_objects": args.max_objects,
            "exact_roots": exact_roots,
            "exact_records": exact_records,
            "record_count": len(records),
            "split_unit": "root_problem",
        },
    )
    print(
        f"Saved {len(records)} records from {args.num_problems} problems to {output} "
        f"(exact roots {exact_roots}/{args.num_problems}, exact records {exact_records}/{len(records)})"
    )
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/barg/datasets/smoke.pt"))
    parser.add_argument("--num-problems", type=int, default=2)
    parser.add_argument("--grid-size", type=int, nargs=2, default=(4, 4), metavar=("H", "W"))
    parser.add_argument("--min-objects", type=int, default=2)
    parser.add_argument("--max-objects", type=int, default=2)
    parser.add_argument("--states-per-problem", type=int, default=3)
    parser.add_argument("--teacher-time-limit", type=float, default=3.0)
    parser.add_argument("--successor-time-limit", type=float, default=0.5)
    parser.add_argument("--max-expansions", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=17)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> Path:
    args = build_parser().parse_args(argv)
    if not (2 <= args.min_objects <= args.max_objects <= 4):
        raise ValueError("Teacher generation currently supports 2--4 objects")
    return generate_dataset(args)


if __name__ == "__main__":
    main()
