import torch
import numpy as np
from typing import List, Optional, Dict

from ...environment.utils import copy_state

class LabbeNode:
    node_counter = 0  # Static variable to assign unique IDs to each node

    def __init__(
            self,
            state: Dict[str, torch.Tensor],
            remaining_objs: List[int],
            obj: Optional[int] = None,
            parent = None,
            action: Optional[int] = None,
            c: float = 1.0,
            depth: int = 0,
            cost: float = 0.0
    ):
        self.state = state
        self.obj = obj
        self.parent = parent
        self.action = action
        self.remaining_objs = remaining_objs
        self.depth = depth
        self.children = {}
        self.cost = cost

        self.n = 0
        self.w = 0.0
        self.c = c

        self.id = LabbeNode.node_counter
        LabbeNode.node_counter += 1

    def get_state(self) -> Dict[str, torch.Tensor]:
        return copy_state(self.state)

    def is_fully_expanded(self) -> bool:
        return len(self.remaining_objs) == 0

    def ucb(self) -> float|int:
        expected_value = self.w / self.n
        exploration_term = self.c * float(np.sqrt(2 * np.log(self.parent.n) / self.n))

        return expected_value + exploration_term
