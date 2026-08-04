import torch
from typing import Dict, List, Optional

from .MCTS import MCTS
from ...environment.utils import build_parent_of, Indices, get_object_above, get_object_below, get_object_base


class Labbe_SP(MCTS):
    def solve(self, c: float | int, static_stack:bool=False, verbose: bool = False, time_limit: int = 1000):
        self.static_stack = static_stack
        self.env.static_stack = static_stack
        self.tgt_parent = build_parent_of(self.env.target_objects_state)

        return self._solve(c, verbose, time_limit)

    def get_remaining_objs(self, state: Dict[str, torch.Tensor]) -> List[int]:
        """
        Objects whose aren't stacked on their target objects.
        Base objects whose current center != target center.
        """
        current_x, target_x = state['current'], self.env.target_objects_state

        # Build parent‐of maps once
        cur_parent = build_parent_of(current_x)

        # Stacking condition for objs that should be stacked
        cond_stacked = (self.tgt_parent >= 0) & (cur_parent == self.tgt_parent)

        # Base condition for objs that should be on the table
        cur_centers = current_x[:, Indices.COORD]
        tgt_centers = target_x[:, Indices.COORD]
        base_match = (cur_centers == tgt_centers).all(dim=1)  # [N]
        cond_base = (self.tgt_parent < 0) & (cur_parent < 0) & base_match

        # Satisfied = either stacking OK or base OK
        satisfied = cond_stacked | cond_base  # [N]

        # Remaining = those not satisfied
        rem = torch.nonzero(~satisfied, as_tuple=False).view(-1)  # [R]

        if rem.numel() == 0:
            return []

        # Shuffle the remaining indices
        perm = torch.randperm(rem.size(0))
        return rem[perm].tolist()

    def get_motion(self, k: int) -> Optional[int]:
        pass