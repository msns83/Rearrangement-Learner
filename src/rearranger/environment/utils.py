import torch
import random
from typing import Dict, Optional, Tuple, List
from .specs import *


def get_patch_slice(coor: List[int], size: List[int], grid_size: Tuple[int, int]):
	"""
	Calculates the slices for a rectangular patch given its center, size, and grid dimensions.
	Args:
		coor: (x, y) center coordinates of the object.
		size: (height, width) of the object.
		grid_size: (H, W) dimensions of the grid.
	Returns:
		A tuple of slices (x_slice, y_slice) that can be used to index a 2D tensor.
	"""
	x, y = coor
	hh, hw = size[0] // 2, size[1] // 2
	x0 = max(x - hh, 0)
	x1 = min(x + hh + 1, grid_size[0])
	y0 = max(y - hw, 0)
	y1 = min(y + hw + 1, grid_size[1])
	return slice(x0, x1), slice(y0, y1)

def generate_random_coordinates(
		grid_size: Tuple[int, int],
		sizes: torch.Tensor,
		side_assignments: Optional[List[str]]=None,
		max_attempts: int=100
	) -> Optional[List[torch.Tensor]]:
	"""
	Generate random coordinates for objects ensuring no collisions.

	Args:
		grid_size: Dimensions (height, width) of the grid.
		sizes: Tensor of (height, width) sizes for each object.
		max_attempts: Maximum number of attempts to place all objects.
		side_assignments: List of 'left' or 'right' for each object, influencing placement area.

	Returns:
		List of coordinates for the placed objects if successful, otherwise None.
	"""

	for _ in range(max_attempts):
		table = torch.zeros(grid_size, dtype=torch.long)
		H, W = grid_size
		success = True
		coords = []

		for i, size in enumerate(sizes):
			placed = False
			hh, hw = size[0] // 2, size[1] // 2
			for _ in range(max_attempts):
				x_min, x_max = hh, (H-1) - hh

				# Determine bounds based on side assignment
				if side_assignments is not None:
					if side_assignments[i] == 'left':
						# put the object on the left side of the table
						left_bound = ((W-1) // 3) - hw
						y_min, y_max = hw, left_bound
					else:
						# put the object on the right side of the table
						right_bound = ((W-1) * 2) // 3 + hw
						y_min, y_max = right_bound, (W-1) - hw
				else:
					y_min, y_max = hw, (W-1) - hw

				# Generate random coordinates for the object's center
				coor = torch.tensor([
					random.randint(x_min, x_max),
					random.randint(y_min, y_max)
				], dtype=torch.long)

				# Check if the placement is valid
				x_slice, y_slice = get_patch_slice(coor.tolist(), size.tolist(), grid_size)
				if table[x_slice, y_slice].sum() == 0:
					table[x_slice, y_slice] = i + 1
					coords.append(coor)
					placed = True
					break

			if not placed:
				success = False
				break  # Restart placement process

		if success:
			return coords  # Successfully placed all objects

	return None  # Failed to place all objects after max attempts

def is_stacked(objects_info: torch.Tensor, obj: int) -> bool:
	"""
	Checks if an object is currently stacked on top of another object.
	Returns True if 'obj' has an object below it, False otherwise.
	"""
	return get_object_below(objects_info, obj) is not None

def copy_state(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
	"""
	Creates a deep copy of the environment state dictionary.
	Args:
		state: The state dictionary to copy.
	Returns:
		A new state dictionary with cloned tensors.
	"""
	return {
		'current': state['current'].clone(),
		'table': state['table'].clone(),
		'manipulator': state['manipulator'].clone(),
	}

def build_parent_of(objects_info: torch.Tensor) -> torch.Tensor:
	"""
	For each object k, returns the object it sits on (parent), or -1 if none.
	x[:,RELATION] is one-hot rows: row[i,j]==1 means i sits on j.
	In this mapping, `parent_of[i] = j` means object `i` sits on object `j`.
	"""
	N = objects_info.size(0)
	rel  = objects_info[:, Indices.RELATION]            # [N,N]
	rows, cols = rel.nonzero(as_tuple=True)  # rows[k] is the child, cols[k] is the parent

	parent_of = torch.full((N,), -1, dtype=torch.long)
	parent_of[rows] = cols
	return parent_of

## Utility functions for object relations
def get_object_below(objects_info: torch.Tensor, obj: int) -> Optional[int]:
	"""
	Returns the index of the object directly below 'obj' in the stack, or None if it's a base object.
	x[:,RELATION] is one-hot rows: row[i,j]==1 means i sits on j.
	"""
	i = (objects_info[obj, Indices.RELATION] == 1).nonzero(as_tuple=True)[0]
	if len(i):
		return int(i.item())
	return None

def get_object_above(objects_info: torch.Tensor, obj: int) -> Optional[int]:
	"""
	Returns the index of the object directly above 'obj' in the stack, or None if nothing is stacked on it.
	x[:,RELATION] is one-hot rows: row[i,j]==1 means i sits on j.
	"""
	i = (objects_info[:, Indices.RELATION.start + obj] == 1).nonzero(as_tuple=True)[0]
	if len(i):
		return int(i.item())
	return None

def get_object_base(objects_info: torch.Tensor, obj: int) -> int:
	"""
	Recursively finds the base object of a stack, i.e., the lowest object in the stack.
	Returns the index of the base object.
	"""
	obj_below = get_object_below(objects_info, obj)
	while obj_below is not None:
		obj = obj_below
		obj_below = get_object_below(objects_info, obj)
	return obj