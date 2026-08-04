import torch
import numpy as np
from typing import Dict, List, Optional

from .MCTS import MCTS
from ...environment.utils import build_parent_of, Indices, get_object_above, get_object_below, get_object_base

class Labbe_S(MCTS):
    # noinspection PyAttributeOutsideInit
    def solve(self, c:float|int=0.1, static_stack:bool=False, verbose:bool=False, time_limit:int=1000):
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
        """
        Moves object k to its target position or target stack,
        o.w. move away one of it's blocking objects.
        """
        # Non-empty objects cannot be moved in static_stack mode
        if self.static_stack:
            j = get_object_above(self.env.current_objects_state, k)
            if j is not None:
                return self.get_action_move_obj_away(j)

        i = get_object_below(self.env.target_objects_state, k)
        if i is not None:
            # Is target object empty?
            j = get_object_above(self.env.current_objects_state, i)
            if j is not None:
                return self.get_action_move_obj_away(j)
            return self.env.encode_stack(k, i)

        CK = self.env.current_objects_state[k, Indices.COORD]
        TK = self.env.target_objects_state[k, Indices.COORD]
        if torch.equal(TK, CK):
            j = get_object_below(self.env.current_objects_state, k)
            if j is None:
                raise ValueError(f'The obj {k} is already in its target position')

            if self.static_stack:
                return self.get_action_move_obj_away(k)
            else:
                j = get_object_base(self.env.current_objects_state, j)
                return self.get_action_move_obj_away(j)

        # Is target position free?
        if not self.env.is_invalid_center(TK, k):
            return self.env.encode_move(k, TK)

        # Move away one of its blocking objects
        blockers = self.env.find_blocking_objects(k)
        if len(blockers) == 0:
            raise ValueError(f'No obj is blocking the target position of {k}')
        for j in blockers:
            action_away = self.get_action_move_obj_away(j)
            if action_away is not None:
                return action_away
        return None

    def get_action_move_obj_away(self, k: int) -> Optional[int]:
        """
        Moves object k to its target position or target stack,
        o.w. moves it randomly or stacks it randomly.
        """

        if self.static_stack:
            j = get_object_above(self.env.current_objects_state, k)
            # TO DO: multiple stack
            if j is not None:
                return None

        i = get_object_below(self.env.target_objects_state, k)
        if i is not None:
            # Is target object empty?
            if get_object_above(self.env.current_objects_state, i) is None:
                return self.env.encode_stack(k, i)
        else:
            # Is target position free?
            TK = self.env.target_objects_state[k, Indices.COORD]
            if not self.env.is_invalid_center(TK, k):
                return self.env.encode_move(k, TK)

        # Move away k
        free_positions = self.env.get_empty_positions(ref_obj=k, n=1)
        free_objects = self.env.get_empty_objs(ref_obj=k, n=1)

        if len(free_objects) > 0 and free_positions.numel() > 0:
            if np.random.rand() < 0.5:
                # move to a random position
                return self.env.encode_move(k, free_positions[0])
            else:
                # stack on a random object
                return self.env.encode_stack(k, free_objects[0])
        elif len(free_objects) == 0 and free_positions.numel() > 0:
            # move to a random position
            return self.env.encode_move(k, free_positions[0])
        elif free_positions.numel() == 0 and len(free_objects) > 0:
            # stack on a random object
            return self.env.encode_stack(k, free_objects[0])
        return None

    def evaluate_state(self, state: Dict[str, torch.Tensor]) -> float:
        """
        Fraction of nodes satisfying the same two conditions:
        stacked correctly, or
        matched centers of base objects.
        """
        current_x, target_x = state['current'], self.env.target_objects_state

        cur_parent = build_parent_of(current_x)

        cur_centers = current_x[:, Indices.COORD]
        tgt_centers = target_x[:, Indices.COORD]
        base_match = (cur_centers == tgt_centers).all(dim=1)  # [N]

        cond_stacked = (self.tgt_parent >= 0) & (cur_parent == self.tgt_parent)
        cond_base = (self.tgt_parent < 0) & (cur_parent < 0) & base_match

        satisfied = cond_stacked | cond_base
        return satisfied.float().mean().item()