"""Buffer-ranked anytime rearrangement graph search (BARG)."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import itertools
import math
from pathlib import Path
import time
from typing import Dict, Iterable, List, Optional, Tuple
import warnings

import torch

from rearranger.environment.scene_manager import state_to_hashable
from rearranger.environment.specs import Indices
from rearranger.environment.utils import copy_state

from .models import (
    BufferRankNet,
    HeuristicNet,
    build_buffer_features,
    build_heuristic_features,
    choose_device,
    load_model_checkpoint,
)


_EPS = 1e-9


@dataclass
class BARGResult:
    plan: Optional[List[int]]
    cost: Optional[float]
    elapsed_time: float
    expanded_nodes: int
    generated_actions: int
    time_to_first_solution: Optional[float]
    lower_bound: float
    upper_bound: float
    optimality_gap: float
    relative_gap: float
    optimality_proven: bool
    model_status: str
    termination_reason: str

    @property
    def success(self) -> bool:
        return self.plan is not None

    @property
    def trained(self) -> bool:
        return self.model_status in {"trained", "external-models"}

    def __iter__(self):
        """Retain the traditional ``plan, steps, elapsed`` unpacking shape."""
        yield self.plan
        yield self.expanded_nodes
        yield self.elapsed_time


@dataclass
class _SearchNode:
    state: Dict[str, torch.Tensor]
    state_hash: tuple
    g: float
    anchor_h: float
    learned_h: float
    parent: Optional["_SearchNode"] = None
    action: Optional[int] = None
    depth: int = 0
    ordered_actions: Optional[List[int]] = None
    next_action: int = 0
    widening_round: int = 0
    ticket: int = 0

    @property
    def anchor_key(self) -> float:
        return self.g + self.anchor_h

    @property
    def fast_key(self) -> float:
        return self.g + self.learned_h


def unfinished_objects(env, state: Dict[str, torch.Tensor]) -> List[int]:
    current = state["current"]
    target = env.target_objects_state
    return [index for index in range(current.size(0)) if not torch.equal(current[index], target[index])]


def analytical_anchor(env, state: Dict[str, torch.Tensor]) -> float:
    """Safe move-only lower bound used for BARG's proof queue.

    Every unfinished object requires at least one pickup and its carried path
    must be no shorter than the direct current-to-target distance. Manipulator
    approach and return costs are deliberately omitted.
    """

    remaining = unfinished_objects(env, state)
    if not remaining:
        return 0.0
    indices = torch.tensor(remaining, dtype=torch.long)
    current = state["current"][indices, Indices.COORD].float()
    target = env.target_objects_state[indices, Indices.COORD].float()
    distances = torch.norm(current - target, dim=1).sum().item()
    return len(remaining) * float(env.pp_cost) + distances * float(env.normalization_factor)


def reconstruct_plan(node: _SearchNode) -> List[int]:
    actions: List[int] = []
    while node.parent is not None:
        actions.append(int(node.action))
        node = node.parent
    actions.reverse()
    return actions


class BARG:
    """Anytime move-only planner with learned ordering and analytical proof.

    Neural predictions rank buffers and states, but are never used as lower
    bounds. Each partially widened node remains on the anchor frontier until
    all valid centers have been generated.
    """

    def __init__(
        self,
        env,
        buffer_model: Optional[BufferRankNet] = None,
        heuristic_model: Optional[HeuristicNet] = None,
        buffer_checkpoint: Optional[str | Path] = None,
        heuristic_checkpoint: Optional[str | Path] = None,
        device: str = "auto",
        require_checkpoints: bool = False,
    ) -> None:
        self.env = env
        self.device = choose_device(device)
        self.buffer_model = buffer_model
        self.heuristic_model = heuristic_model
        self.loaded_buffer_checkpoint = False
        self.loaded_heuristic_checkpoint = False
        self.buffer_normalization: Dict[str, float] = {}
        self.heuristic_normalization: Dict[str, float] = {}
        self.fallback_reasons: List[str] = []

        self.buffer_model = self._load_optional_model(
            buffer_checkpoint, "buffer_rank", self.buffer_model, require_checkpoints
        )
        self.heuristic_model = self._load_optional_model(
            heuristic_checkpoint, "heuristic", self.heuristic_model, require_checkpoints
        )
        if self.buffer_model is not None:
            self.buffer_model.to(self.device).eval()
        if self.heuristic_model is not None:
            self.heuristic_model.to(self.device).eval()

    def __str__(self) -> str:
        return "BARG"

    def _load_optional_model(self, checkpoint, expected_type, supplied_model, required):
        if checkpoint is None:
            if supplied_model is None:
                self.fallback_reasons.append(f"no {expected_type} checkpoint")
            return supplied_model
        path = Path(checkpoint)
        if not path.exists():
            message = f"BARG {expected_type} checkpoint not found: {path}"
            if required:
                raise FileNotFoundError(message + "; train one with `python -m rearranger.planners.BARG.train`." )
            warnings.warn(message + "; using analytical fallback.", RuntimeWarning)
            self.fallback_reasons.append(message)
            return supplied_model
        model, payload = load_model_checkpoint(path, self.device)
        if payload.get("model_type") != expected_type:
            raise ValueError(f"Checkpoint {path} is {payload.get('model_type')!r}, expected {expected_type!r}")
        if expected_type == "buffer_rank":
            self.loaded_buffer_checkpoint = True
            self.buffer_normalization = dict(payload.get("normalization", {}))
        else:
            self.loaded_heuristic_checkpoint = True
            self.heuristic_normalization = dict(payload.get("normalization", {}))
        return model

    @property
    def model_status(self) -> str:
        if self.loaded_buffer_checkpoint and self.loaded_heuristic_checkpoint:
            return "trained"
        if self.buffer_model is not None and self.heuristic_model is not None:
            return "external-models"
        if self.buffer_model is not None or self.heuristic_model is not None:
            return "partially-trained"
        return "untrained-fallback"

    def _check_move_only(self) -> None:
        for name, value in (
            ("initial", self.env.initial_objects_state),
            ("current", self.env.current_objects_state),
            ("target", self.env.target_objects_state),
        ):
            if value is not None and bool(value[:, Indices.RELATION].any()):
                raise ValueError(
                    f"BARG currently supports move-only scenes; {name} scene contains stacking relations."
                )
        if getattr(self.env, "mode", "stationary") != "stationary":
            raise ValueError("BARG currently supports stationary manipulator mode only.")

    def _predict_heuristic(self, state: Dict[str, torch.Tensor], anchor: float) -> float:
        if self.heuristic_model is None:
            return anchor
        object_features, object_mask, global_features = build_heuristic_features(self.env, state, anchor)
        with torch.no_grad():
            residual = self.heuristic_model(
                object_features.unsqueeze(0).to(self.device),
                object_mask.unsqueeze(0).to(self.device),
                global_features.unsqueeze(0).to(self.device),
            )[0]
        scale = float(self.heuristic_normalization.get("target_scale", 1.0))
        value = anchor + float(residual.detach().cpu()) * scale
        return value if math.isfinite(value) else anchor

    def _rank_object_buffers(
        self,
        state: Dict[str, torch.Tensor],
        obj: int,
        valid_mask: torch.Tensor,
    ) -> List[Tuple[float, int, int]]:
        coords = valid_mask.nonzero(as_tuple=False)
        if coords.numel() == 0:
            return []
        if self.buffer_model is None:
            scores = self.env.score(coords, obj).detach().cpu()
        else:
            spatial, obj_features = build_buffer_features(self.env, state, obj, valid_mask)
            with torch.no_grad():
                score_map = self.buffer_model(
                    spatial.unsqueeze(0).to(self.device),
                    valid_mask.unsqueeze(0).to(self.device),
                    obj_features.unsqueeze(0).to(self.device),
                )[0].detach().cpu()
            scores = score_map[coords[:, 0], coords[:, 1]]
            if not torch.isfinite(scores).all():
                finite = torch.isfinite(scores)
                fallback = self.env.score(coords, obj).detach().cpu()
                scores = torch.where(finite, scores, fallback)
        ranked = [
            (float(scores[index]), int(coord[0]), int(coord[1]))
            for index, coord in enumerate(coords)
        ]
        ranked.sort(key=lambda item: (item[0], item[1], item[2]))
        return ranked

    def ranked_actions(
        self,
        state: Dict[str, torch.Tensor],
        include_satisfied: bool = False,
    ) -> List[int]:
        """Return geometry-valid move actions in learned order.

        The direct target action is always placed before buffers when geometry
        says it is valid. All other valid centers are retained in ranked order.
        Objects already exactly satisfied are normally omitted: in move-only
        pick/place scenes with a collision-free target, moving one is strictly
        dominated. Dataset generation sets ``include_satisfied=True`` so its
        sparse action labels cover every environment-legal move.
        """

        self.env.set_state(copy_state(state))
        direct: List[Tuple[int, int]] = []
        buffers: List[Tuple[float, int, int, int]] = []
        objects: Iterable[int] = (
            range(state["current"].size(0))
            if include_satisfied
            else unfinished_objects(self.env, state)
        )
        for obj in objects:
            valid_mask = self.env.valid_center_mask(obj)
            target = self.env.target_objects_state[obj, Indices.COORD]
            tx, ty = int(target[0]), int(target[1])
            target_valid = bool(valid_mask[tx, ty])
            if target_valid:
                direct.append((obj, int(self.env.encode_move(obj, target))))

            for score, row, col in self._rank_object_buffers(state, obj, valid_mask):
                if target_valid and row == tx and col == ty:
                    continue
                buffers.append((score, obj, row, col))

        direct.sort(key=lambda item: item[0])
        buffers.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        actions = [action for _, action in direct]
        actions.extend(
            int(self.env.encode_move(obj, torch.tensor([row, col], dtype=torch.long)))
            for _, obj, row, col in buffers
        )
        return actions

    @staticmethod
    def _heap_entry(priority: float, sequence: int, node: _SearchNode):
        return (priority, sequence, node.ticket, node)

    def solve(
        self,
        time_limit: float = 10.0,
        mode: str = "anytime",
        initial_width: int = 8,
        growth_factor: int = 2,
        anchor_interval: int = 5,
        max_expansions: Optional[int] = None,
    ) -> BARGResult:
        """Search until timeout, first solution, or a valid optimality proof.

        ``mode='fast'`` stops at the first solution, ``'anytime'`` alternates
        learned and anchor priorities, and ``'proof'`` always selects the
        smallest analytical anchor key. Buffer widening is exhaustive in all
        modes; a timeout may of course arrive before exhaustion.
        """

        if mode not in {"fast", "anytime", "proof"}:
            raise ValueError("mode must be one of: fast, anytime, proof")
        if initial_width < 1 or growth_factor < 1 or anchor_interval < 1:
            raise ValueError("initial_width, growth_factor, and anchor_interval must be positive")
        self._check_move_only()

        start = time.monotonic()
        deadline = start + max(float(time_limit), 0.0)
        root_state = copy_state(self.env.get_state())
        root_hash = state_to_hashable(root_state)
        root_anchor = analytical_anchor(self.env, root_state)
        root = _SearchNode(
            root_state,
            root_hash,
            0.0,
            root_anchor,
            self._predict_heuristic(root_state, root_anchor),
        )

        if self.env.is_terminal_state(root_state):
            return BARGResult(
                [], 0.0, time.monotonic() - start, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0,
                True, self.model_status, "root-is-goal",
            )

        anchor_heap: List[tuple] = []
        fast_heap: List[tuple] = []
        sequence = itertools.count()
        best_nodes = {root_hash: root}
        best_g = {root_hash: 0.0}

        def is_active(node: _SearchNode, ticket: int) -> bool:
            return best_nodes.get(node.state_hash) is node and node.ticket == ticket

        def schedule(node: _SearchNode) -> None:
            node.ticket += 1
            serial = next(sequence)
            heapq.heappush(anchor_heap, self._heap_entry(node.anchor_key, serial, node))
            heapq.heappush(fast_heap, self._heap_entry(node.fast_key, serial, node))

        def clean(heap: List[tuple]) -> None:
            while heap and not is_active(heap[0][3], heap[0][2]):
                heapq.heappop(heap)

        def frontier_lb() -> float:
            clean(anchor_heap)
            return float(anchor_heap[0][0]) if anchor_heap else float("inf")

        schedule(root)
        best_goal: Optional[_SearchNode] = None
        upper_bound = float("inf")
        first_solution_time: Optional[float] = None
        expanded_hashes: set[tuple] = set()
        generated_actions = 0
        selections = 0
        optimality_proven = False
        termination_reason = "frontier-exhausted"

        while True:
            lb = frontier_lb()
            if math.isfinite(upper_bound) and upper_bound <= lb + _EPS:
                optimality_proven = True
                termination_reason = "optimality-proven"
                break
            if not anchor_heap:
                termination_reason = "frontier-exhausted"
                optimality_proven = best_goal is not None
                break
            if time.monotonic() >= deadline:
                termination_reason = "timeout"
                break
            if max_expansions is not None and len(expanded_hashes) >= max_expansions:
                termination_reason = "expansion-budget"
                break

            use_anchor = mode == "proof" or (mode == "anytime" and selections % anchor_interval == 0)
            heap = anchor_heap if use_anchor else fast_heap
            clean(heap)
            if not heap:
                heap = anchor_heap
                clean(heap)
            _, _, ticket, node = heapq.heappop(heap)
            if not is_active(node, ticket):
                continue
            # Invalidate the counterpart entry before doing this widening slice.
            node.ticket += 1
            selections += 1
            expanded_hashes.add(node.state_hash)

            if node.ordered_actions is None:
                node.ordered_actions = self.ranked_actions(node.state)
                if time.monotonic() >= deadline:
                    schedule(node)
                    termination_reason = "timeout"
                    break

            batch_size = initial_width * (growth_factor ** node.widening_round)
            stop = min(node.next_action + batch_size, len(node.ordered_actions))
            while node.next_action < stop:
                if time.monotonic() >= deadline:
                    break
                action = node.ordered_actions[node.next_action]
                node.next_action += 1
                generated_actions += 1
                action_type, start_obj, target_obj, coord = self.env.decode_action(action)
                self.env.set_state(copy_state(node.state))
                step_cost, child_state = self.env._step(action_type, start_obj, target_obj, coord)
                child_g = node.g + float(step_cost)
                child_hash = state_to_hashable(child_state)
                if child_g + _EPS >= best_g.get(child_hash, float("inf")):
                    continue

                child_anchor = analytical_anchor(self.env, child_state)
                if child_g + child_anchor >= upper_bound - _EPS:
                    continue
                child = _SearchNode(
                    copy_state(child_state),
                    child_hash,
                    child_g,
                    child_anchor,
                    self._predict_heuristic(child_state, child_anchor),
                    parent=node,
                    action=action,
                    depth=node.depth + 1,
                )
                best_g[child_hash] = child_g
                best_nodes[child_hash] = child
                if self.env.is_terminal_state(child_state):
                    upper_bound = child_g
                    best_goal = child
                    if first_solution_time is None:
                        first_solution_time = time.monotonic() - start
                    if mode == "fast":
                        termination_reason = "first-solution"
                        break
                else:
                    schedule(child)

            if termination_reason == "first-solution":
                if node.next_action < len(node.ordered_actions):
                    node.widening_round += 1
                    schedule(node)
                break
            if node.next_action < len(node.ordered_actions):
                node.widening_round += 1
                schedule(node)
            else:
                # Fully expanded: successors now represent every relevant path.
                if best_nodes.get(node.state_hash) is node:
                    del best_nodes[node.state_hash]

            if time.monotonic() >= deadline:
                termination_reason = "timeout"
                break

        raw_lb = frontier_lb()
        if math.isfinite(upper_bound):
            lower_bound = min(raw_lb, upper_bound)
            if optimality_proven:
                lower_bound = upper_bound
        else:
            lower_bound = raw_lb
        gap = (
            max(upper_bound - lower_bound, 0.0)
            if math.isfinite(upper_bound) and math.isfinite(lower_bound)
            else float("inf")
        )
        relative_gap = gap / max(abs(upper_bound), _EPS) if math.isfinite(gap) else float("inf")
        plan = reconstruct_plan(best_goal) if best_goal is not None else None
        elapsed = time.monotonic() - start
        self.env.set_state(copy_state(root_state))
        return BARGResult(
            plan=plan,
            cost=upper_bound if math.isfinite(upper_bound) else None,
            elapsed_time=elapsed,
            expanded_nodes=len(expanded_hashes),
            generated_actions=generated_actions,
            time_to_first_solution=first_solution_time,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            optimality_gap=gap,
            relative_gap=relative_gap,
            optimality_proven=optimality_proven,
            model_status=self.model_status,
            termination_reason=termination_reason,
        )
