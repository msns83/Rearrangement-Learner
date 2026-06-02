import torch
from typing import Dict, Optional

class Indices:
	LABEL = slice(0, 1)
	SIZE = slice(1, 3)
	COORD = slice(3, 5)
	RELATION = slice(5, None)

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