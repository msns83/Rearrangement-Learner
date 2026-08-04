"""MAJ: a practical neural-heuristic rearrangement planner.

MAJ intentionally targets solution quality and speed rather than optimality.
It uses a learned cost-to-go estimate to order a bounded top-buffer search and
never reports an optimality proof.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import itertools
import math
from pathlib import Path
import time
from typing import Dict, List, Optional
import warnings

import torch

from rearranger.environment.scene_manager import state_to_hashable
from rearranger.environment.specs import Indices
from rearranger.environment.utils import copy_state
from rearranger.planners.BARG.BARG import analytical_anchor, unfinished_objects

from .models import MAJHeuristicNet, build_heuristic_features, choose_device, load_maj_checkpoint


@dataclass
class MAJResult:
    plan: Optional[List[int]]
    cost: Optional[float]
    elapsed_time: float
    expanded_nodes: int
    generated_actions: int
    time_to_first_solution: Optional[float]
    model_status: str
    termination_reason: str
    optimality_proven: bool = False

    @property
    def success(self) -> bool:
        return self.plan is not None

    def __iter__(self):
        # Compatibility with the project's traditional planner return shape.
        yield self.plan
        yield self.expanded_nodes
        yield self.elapsed_time


@dataclass
class _Node:
    state: Dict[str, torch.Tensor]
    state_hash: tuple
    g: float
    predicted_remaining: float
    parent: Optional["_Node"] = None
    action: Optional[int] = None
    depth: int = 0


def _reconstruct(node: _Node) -> List[int]:
    actions: List[int] = []
    while node.parent is not None:
        actions.append(int(node.action))
        node = node.parent
    actions.reverse()
    return actions


class MAJ:
    """Weighted neural best-first search with limited analytical buffers."""

    def __init__(
        self,
        env,
        heuristic_model: Optional[MAJHeuristicNet] = None,
        checkpoint: Optional[str | Path] = None,
        device: str = "auto",
        require_checkpoint: bool = False,
    ) -> None:
        self.env = env
        self.device = choose_device(device)
        self.heuristic_model = heuristic_model
        self.normalization: Dict[str, float] = {}
        self.checkpoint_loaded = False
        if checkpoint is not None:
            path = Path(checkpoint)
            if path.exists():
                self.heuristic_model, payload = load_maj_checkpoint(path, self.device)
                self.normalization = dict(payload.get("normalization", {}))
                self.checkpoint_loaded = True
            elif require_checkpoint:
                raise FileNotFoundError(
                    f"MAJ checkpoint not found: {path}. Train it with "
                    "`python -m rearranger.planners.MAJ.train`."
                )
            else:
                warnings.warn(
                    f"MAJ checkpoint not found: {path}; using analytical fallback.",
                    RuntimeWarning,
                )
        if self.heuristic_model is not None:
            self.heuristic_model.to(self.device).eval()

    def __str__(self) -> str:
        return "MAJ"

    @property
    def model_status(self) -> str:
        if self.checkpoint_loaded:
            return "trained"
        if self.heuristic_model is not None:
            return "external-model"
        return "untrained-fallback"

    def _check_supported_scene(self) -> None:
        for name, value in (
            ("initial", self.env.initial_objects_state),
            ("current", self.env.current_objects_state),
            ("target", self.env.target_objects_state),
        ):
            if value is not None and bool(value[:, Indices.RELATION].any()):
                raise ValueError(
                    f"MAJ currently supports move-only scenes; {name} scene contains stacks."
                )
        if getattr(self.env, "mode", "stationary") != "stationary":
            raise ValueError("MAJ currently supports stationary manipulator mode only.")

    def predict_remaining_cost(self, state: Dict[str, torch.Tensor]) -> float:
        anchor = analytical_anchor(self.env, state)
        if self.heuristic_model is None:
            return anchor
        objects, mask, global_features = build_heuristic_features(self.env, state, anchor)
        with torch.no_grad():
            residual = self.heuristic_model(
                objects.unsqueeze(0).to(self.device),
                mask.unsqueeze(0).to(self.device),
                global_features.unsqueeze(0).to(self.device),
            )[0]
        scale = float(self.normalization.get("target_scale", 1.0))
        prediction = anchor + float(residual.detach().cpu()) * scale
        return prediction if math.isfinite(prediction) else anchor

    def get_actions(
        self,
        state: Dict[str, torch.Tensor],
        buffers_per_object: int,
    ) -> List[int]:
        """Generate direct targets or a limited set of analytical buffers."""
        self.env.set_state(copy_state(state))
        direct: List[tuple[int, int]] = []
        buffers: List[tuple[float, int, int, int]] = []
        for obj in unfinished_objects(self.env, state):
            valid_mask = self.env.valid_center_mask(obj)
            target = self.env.target_objects_state[obj, Indices.COORD]
            tx, ty = int(target[0]), int(target[1])
            if bool(valid_mask[tx, ty]):
                direct.append((obj, int(self.env.encode_move(obj, target))))
                continue

            coords = valid_mask.nonzero(as_tuple=False)
            if coords.numel() == 0:
                continue
            scores = self.env.score(coords, obj)
            ranked = sorted(
                (
                    (float(scores[index]), obj, int(coord[0]), int(coord[1]))
                    for index, coord in enumerate(coords)
                ),
                key=lambda item: (item[0], item[1], item[2], item[3]),
            )
            buffers.extend(ranked[:buffers_per_object])

        direct.sort(key=lambda item: item[0])
        buffers.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        actions = [action for _, action in direct]
        actions.extend(
            int(self.env.encode_move(obj, torch.tensor([row, col], dtype=torch.long)))
            for _, obj, row, col in buffers
        )
        return actions

    def solve(
        self,
        time_limit: float = 5.0,
        buffers_per_object: int = 8,
        heuristic_weight: float = 1.5,
        stop_at_first_solution: bool = False,
        max_expansions: Optional[int] = None,
    ) -> MAJResult:
        """Return the best solution found without making an optimality claim."""
        if buffers_per_object < 1:
            raise ValueError("buffers_per_object must be positive")
        if heuristic_weight <= 0:
            raise ValueError("heuristic_weight must be positive")
        self._check_supported_scene()

        start = time.monotonic()
        deadline = start + max(float(time_limit), 0.0)
        root_state = copy_state(self.env.get_state())
        root_hash = state_to_hashable(root_state)
        if self.env.is_terminal_state(root_state):
            return MAJResult(
                [], 0.0, time.monotonic() - start, 0, 0, 0.0,
                self.model_status, "root-is-goal",
            )

        root = _Node(
            root_state,
            root_hash,
            0.0,
            self.predict_remaining_cost(root_state),
        )
        counter = itertools.count()
        queue = [(heuristic_weight * root.predicted_remaining, next(counter), root)]
        best_g = {root_hash: 0.0}
        best_goal: Optional[_Node] = None
        best_cost = float("inf")
        first_solution_time: Optional[float] = None
        expanded = 0
        generated = 0
        termination_reason = "frontier-exhausted"

        while queue:
            if time.monotonic() >= deadline:
                termination_reason = "timeout"
                break
            if max_expansions is not None and expanded >= max_expansions:
                termination_reason = "expansion-budget"
                break
            _, _, node = heapq.heappop(queue)
            if node.g > best_g.get(node.state_hash, float("inf")) + 1e-9:
                continue
            if node.g >= best_cost:
                continue
            expanded += 1
            for action in self.get_actions(node.state, buffers_per_object):
                if time.monotonic() >= deadline:
                    break
                generated += 1
                action_type, obj, target_obj, coord = self.env.decode_action(action)
                self.env.set_state(copy_state(node.state))
                step_cost, successor = self.env._step(action_type, obj, target_obj, coord)
                new_g = node.g + float(step_cost)
                if new_g >= best_cost:
                    continue
                successor_hash = state_to_hashable(successor)
                if new_g + 1e-9 >= best_g.get(successor_hash, float("inf")):
                    continue
                child = _Node(
                    copy_state(successor),
                    successor_hash,
                    new_g,
                    self.predict_remaining_cost(successor),
                    parent=node,
                    action=action,
                    depth=node.depth + 1,
                )
                best_g[successor_hash] = new_g
                if self.env.is_terminal_state(successor):
                    best_goal = child
                    best_cost = new_g
                    if first_solution_time is None:
                        first_solution_time = time.monotonic() - start
                    if stop_at_first_solution:
                        termination_reason = "first-solution"
                        queue.clear()
                        break
                else:
                    priority = new_g + heuristic_weight * child.predicted_remaining
                    heapq.heappush(queue, (priority, next(counter), child))

        plan = _reconstruct(best_goal) if best_goal is not None else None
        elapsed = time.monotonic() - start
        self.env.set_state(copy_state(root_state))
        return MAJResult(
            plan=plan,
            cost=best_cost if math.isfinite(best_cost) else None,
            elapsed_time=elapsed,
            expanded_nodes=expanded,
            generated_actions=generated,
            time_to_first_solution=first_solution_time,
            model_status=self.model_status,
            termination_reason=termination_reason,
        )

