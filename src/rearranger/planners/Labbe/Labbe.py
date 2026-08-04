import torch
from typing import List, Optional, Dict

from ...environment.utils import Indices
from .MCTS import MCTS
	
class Labbe(MCTS):

	def solve(self, c: float=0.1, verbose:bool=False, time_limit: int=1000):
		if torch.sum(self.env.initial_objects_state[:, Indices.RELATION]) > 0:
			raise ValueError('Initial scene has stacks in Non-stack mode')
		if torch.sum(self.env.target_objects_state[:, Indices.RELATION]) > 0:
			raise ValueError('Target scene has stacks in Non-stack mode')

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
		"""
		Move object k to its target position if it was free,
		o.w. move away one of its blocking objects
		"""
		CK = self.env.current_objects_state[k, Indices.COORD]
		TK = self.env.target_objects_state[k, Indices.COORD]
		if torch.equal(TK, CK):
			raise ValueError(f'The obj {k} is already in its target position')

		# Is target position free?
		if not self.env.is_invalid_center(TK, k):
			return self.env.encode_move(k, TK)

		# Move away one of its blocking objects
		occupants = self.env.find_blocking_objects(k)
		if len(occupants) == 0:
			raise ValueError('No obj is occupying the target position')
		for j in occupants:
			action_away = self.get_action_move_obj_away(j)
			if action_away is not None:
				return action_away
		return None

	def get_action_move_obj_away(self, k: int) -> Optional[int]:
		"""
		Moves object k to its target position,
		o.w. moves it randomly.
		"""
		# Is target position free?
		TK = self.env.target_objects_state[k, Indices.COORD]
		if not self.env.is_invalid_center(TK, k):
			return self.env.encode_move(k, TK) # TODO: check how it works

		# Move away k
		free_positions = self.env.get_empty_positions(ref_obj=k, n=1) # TODO: check how it works
		if free_positions.numel() > 0:
			# move to a random position
			return self.env.encode_move(k, free_positions[0])
		return None

	def evaluate_state(self, state: Dict[str, torch.Tensor]) -> float:
		"""
		Fraction of objects exactly at their target centers.
		"""
		current_x, target_x = state['current'], self.env.target_objects_state

		cur_centers = current_x[:, Indices.COORD]       
		tgt_centers = target_x[:, Indices.COORD]  

		satisfied = (cur_centers == tgt_centers).all(dim=1)  # [N]
		return satisfied.float().mean().item()




