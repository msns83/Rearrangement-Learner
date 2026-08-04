import torch
from typing import Optional, Dict, List

from .MCTS import MCTS
from ...environment.utils import Indices


class Labbe_PP(MCTS):
    def solve(self, c:float|int, verbose:bool=False, time_limit:int=1000):
        return self._solve(c, verbose, time_limit)

    def get_remaining_objs(self, state: Dict[str, torch.Tensor]) -> List[int]:
        """
        Objects whose current center != target center.
        """

        current_x, target_x = state['current'], self.env.target_objects_state

        # All current vs. target centers: [N,2]
        cur_centers = current_x[:, Indices.COORD]
        tgt_centers = target_x[:, Indices.COORD]

        # Base condition for objs that should be on the table
        satisfied = (cur_centers == tgt_centers).all(dim=1)  # [N]

        # Remaining = those not satisfied
        rem = torch.nonzero(~satisfied, as_tuple=False).view(-1)  # [R]

        if rem.numel() == 0:
            return []

        # Shuffle the remaining indices
        perm = torch.randperm(rem.size(0))
        return rem[perm].tolist()

    def get_motion(self, k: int) -> Optional[int]:
        pass

    def get_action_move_obj_away(self, k: int) -> Optional[int]:
        pass