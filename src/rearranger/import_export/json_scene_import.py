import os
import json
import torch
import random
from PIL import Image
from typing import Optional, Tuple, Dict, Any
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def scene_meta_to_x(scene_meta: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
	"""Convert JSON scene representation to tensor format"""
	def base_id_to_relation(base_id, num_objects):
		relation = [0] * num_objects
		if base_id is not None:
			relation[base_id] = 1
		return relation

	num_objects = scene_meta['num_objects']

	initial_x = torch.tensor([
		[
			obj['label'],
			*obj['size'],
			*obj['initial_pos'],
			*base_id_to_relation(obj.get('initial_base_id'), num_objects)
		]
		for obj in scene_meta['objects']
	], dtype=torch.long)

	target_x = torch.tensor([
		[
			obj['label'],
			*obj['size'],
			*obj['target_pos'],
			*base_id_to_relation(obj.get('target_base_id'), num_objects)
		]
		for obj in scene_meta['objects']
	], dtype=torch.long)

	return initial_x, target_x


def select_rearrangement_dir(dataset_dir: str, scene_id: Optional[int] = None) -> Tuple[str, int]:
	"""
	Selects a rearrangement directory either randomly or by a specific scene ID.

	This helper function centralizes the logic for finding and selecting a
	rearrangement directory from the dataset.
	"""
	if not os.path.exists(dataset_dir):
		raise FileNotFoundError(f"Dataset directory '{dataset_dir}' does not exist")

	# Find all valid rearrangement directories
	rearrangement_dirs = [
		item for item in os.listdir(dataset_dir)
		if os.path.isdir(os.path.join(dataset_dir, item)) and item.startswith('rearrangement_')
	]

	if not rearrangement_dirs:
		raise FileNotFoundError(
			f"No rearrangement directories found in '{dataset_dir}'")

	selected_dir_name = None
	if scene_id is not None:
		# Load a specific scene by ID
		target_dir = f"rearrangement_{scene_id:05d}"
		if target_dir not in rearrangement_dirs:
			raise FileNotFoundError(f"Rearrangement with scene ID {scene_id} not found")
		selected_dir_name = target_dir
		print(f"Loading specific rearrangement: {selected_dir_name}")
	else:
		# Select a directory at random
		selected_dir_name = random.choice(rearrangement_dirs)
		scene_id = int(selected_dir_name.split('_')[-1])
		print(f"Loading random rearrangement: {selected_dir_name}")

	# Return the full path to the selected directory and the scene ID
	full_path = os.path.join(dataset_dir, selected_dir_name)
	return full_path, scene_id


def load_rearrangement_meta(dataset_dir: str, scene_id: Optional[int] = None) -> Optional[dict]:
	"""
	Loads a rearrangement meta file either by scene ID or randomly.
	"""
	try:
		# Use the helper function to select the directory
		selected_dir_path, _ = select_rearrangement_dir(dataset_dir, scene_id)
	except FileNotFoundError as e:
		print(e)
		return None

	meta_file_path = os.path.join(selected_dir_path, 'meta.json')

	if not os.path.exists(meta_file_path):
		print(f"meta.json not found in {os.path.basename(selected_dir_path)}")
		return None

	# Load and return the meta file
	with open(meta_file_path, 'r') as f:
		meta_data = json.load(f)

	return meta_data


def visualize_rearrangement(dataset_dir: str, scene_id: Optional[int] = None, show_bbx=False):
	"""
	Visualizes the initial and target scenes of a rearrangement.
	"""
	def _draw_scene(ax, image_path, label_path, title):
		"""Inner function to draw a single scene with optional bounding boxes."""
		image = Image.open(image_path)
		ax.imshow(image)

		with open(label_path, 'r') as f:
			labels = json.load(f)

		if isinstance(labels, list):
			object_labels = labels
			viewpoint_id = 8
		else:
			object_labels = labels['objects']
			cam_info = labels['camera_info']
			viewpoint_id = cam_info['viewpoint_id']
		title += f" (Viewpoint ID: {viewpoint_id})"

		if show_bbx:
			for obj in object_labels:
				bbox = obj['bbox']
				xmin, ymin, xmax, ymax = bbox
				width, height = xmax - xmin, ymax - ymin

				rect = patches.Rectangle(
					(xmin, ymin), width, height,
					linewidth=2, edgecolor='yellow', facecolor='none'
				)
				ax.add_patch(rect)
				ax.text(xmin, ymin - 10,
				        f"{obj['obj_id']}_{obj['model_name']}", color='yellow', fontsize=8)

		ax.set_title(title)
		ax.axis('off')

	try:
		# Use the helper function to select the directory
		selected_dir_path, scene_id_val = select_rearrangement_dir(
			dataset_dir, scene_id)
	except FileNotFoundError as e:
		print(e)
		return

	initial_img = os.path.join(selected_dir_path, 'initial_image.png')
	target_img = os.path.join(selected_dir_path, 'target_image.png')
	initial_lbl = os.path.join(selected_dir_path, 'initial_labels.json')
	target_lbl = os.path.join(selected_dir_path, 'target_labels.json')

	if not all(os.path.exists(path) for path in [initial_img, target_img, initial_lbl, target_lbl]):
		print(f"One or more image/label files are missing in {selected_dir_path}.")
		return

	fig, axes = plt.subplots(1, 2, figsize=(12, 6))

	_draw_scene(axes[0], initial_img, initial_lbl, 'Initial Scene')
	_draw_scene(axes[1], target_img, target_lbl, 'Target Scene')

	fig.suptitle(f'Scene ID: {scene_id_val}')
	plt.tight_layout()
	plt.show()


def import_scene(scene_id=None, dataset_dir="."):
	# scene_id=None means random selection
	# If you want to load a specific scene, set scene_id to the desired value, e.g., scene_id = 960

	folder_path, scene_id = select_rearrangement_dir(
            dataset_dir, scene_id=scene_id)
	meta_data = load_rearrangement_meta(dataset_dir, scene_id=scene_id)

	print(f"Scene ID: {meta_data.get('scene_id', 'Unknown')}")
	print(f"Number of objects: {meta_data.get('num_objects', 'Unknown')}")
	print(f"Grid size: {meta_data.get('grid_size', 'Unknown')}")

	visualize_rearrangement(dataset_dir, scene_id=scene_id)
	initial_x, target_x = scene_meta_to_x(meta_data)
	num_objects = meta_data['num_objects']
	grid_size = tuple(meta_data['grid_size'])

	return initial_x, target_x, num_objects, grid_size
