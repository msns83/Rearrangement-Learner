import torch
from typing import Dict, Optional
from ...environment.utils import copy_state

class AstarNode:
	def __init__(self,
			state: Dict[str, torch.Tensor],
			parent: Optional[int]=None,
			action: Optional[int]=None,
			g_cost: float=0.0,
			h_cost: float=0.0,
			depth: int=0
		):
		self.state = state
		self.parent = parent
		self.action = action
		self.g_cost = g_cost	# cost-to-come
		self.h_cost = h_cost	# cost-to-go
		self.total_cost = self.g_cost + self.h_cost
		self.depth = depth

	def __lt__(self, other):
		return self.total_cost < other.total_cost  # Lower cost first

	def get_state(self) -> Dict[str, torch.Tensor]:
		return copy_state(self.state)