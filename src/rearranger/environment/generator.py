import torch
import random
import numpy as np
from typing import Tuple, Dict, Optional, List
from .utils import Indices, get_object_below, OBJECTS, CATEGORY_STABILITY, is_stacked, generate_random_coordinates

def gen_state(
        num_objects:int,
        grid_size:Tuple[int,int],
        object_sizes: Dict[int, Tuple[int, int]],
        labels:Optional[List[int]]=None,
        stack_prob:float|int=0.6,
        max_attempts:int =50,
        use_sides:bool =False,
        prev_sides:Optional[List[str]]=None,
        switch_prob: float|int =0.5
)-> torch.LongTensor:
    """
    Creates a scene configuration (initial or target) with specified number of objects,
    grid size, and object properties, including potential stacking relationships.

    Args:
        num_objects: The total number of objects in the scene.
        grid_size: Dimensions (height, width) of the grid.
        object_sizes: A dictionary mapping object ID to its (height, width) size.
        labels: Optional list of integer labels for each object. If None, random labels are assigned.
        stack_prob: Probability of an object attempting to stack on another.
        max_attempts: Maximum attempts to generate a valid scene.
        use_sides: If True, objects might be assigned to 'left' or 'right' sides of the grid.
        prev_sides: If use_sides is True and prev_sides is provided, objects might switch sides.
        switch_prob: Probability of switching sides if prev_sides is used.

    Returns:
        A torch.LongTensor representing the scene state: [N, D] where D = 5 + N.
        Each row contains: [label, width, height, x_coord, y_coord, one-hot_relation_vector].
    """

    assert num_objects >= 1, "create_scene zero object in scene"

    # TODO: fail to create a scene fixture
    assert max_attempts != 0, "create_scene zero creation attempts"


    label_flag = True
    if labels is None:
        label_flag = False
        labels = [random.randint(0, len(object_sizes ) -1) for _ in range(num_objects)]

        if np.sum([object_sizes[labels[id]][0 ] *object_sizes[labels[id]][1] for id in range(num_objects)]) > grid_size[0] *grid_size[1]:
            print('The combined object sizes exceed grid capacity')
            return gen_state(
                num_objects,
                grid_size,
                object_sizes,
                labels=None,
                stack_prob=stack_prob,
                max_attempts=max_attempts-1
            )
    elif len(labels) != num_objects:
        raise ValueError('Number of labels must be equal to the number of objs')
    else:
        if np.sum([object_sizes[labels[id]][0]*object_sizes[labels[id]][1] for id in range(num_objects)]) > grid_size[0]*grid_size[1]:
            raise ValueError('The objects are too big!')

    # Determine the full dimension D of the object tensor
    # D = 1 (label) + 2 (size) + 2 (coord) + N (relation one-hot) = N + 5
    x_arr = torch.zeros((num_objects, num_objects +4), dtype=torch.long)
    x_arr = torch.cat([torch.tensor(labels, dtype=torch.long).reshape(-1, 1), x_arr], dim=1).to(torch.long)

    # Random label for each obj
    objs = list(range(num_objects))
    for obj in objs:
        x_arr[obj][Indices.LABEL] = labels[obj]
        x_arr[obj][Indices.SIZE] = torch.tensor(object_sizes[labels[obj]], dtype=torch.long)

    random.shuffle(objs)

    # Randomly create edges between objs based on stacking probability
    for obj in objs:
        if random.random() < stack_prob:
            obj1 = obj
            obj2 = obj1
            while obj2 == obj1:
                obj2 = random.randint(0, num_objects-1)

            # check if obj1 can stack on obj2
            label1 = int(x_arr[obj1, Indices.LABEL].item())
            label2 = int(x_arr[obj2, Indices.LABEL].item())
            cat1 = OBJECTS[label1]['category']
            cat2 = OBJECTS[label2]['category']
            if not cat2 in CATEGORY_STABILITY[cat1]:
                continue

            # Avoid stacking multiple objects on top of the same base
            if torch.sum(x_arr[:, Indices.RELATION.start + obj2]) >= 1:
                continue

            x_arr[obj1, Indices.RELATION.start + obj2] = 1

    base_objs = [i for i in range(num_objects) if not is_stacked(x_arr, i)]

    # For target scene: maybe switch side
    side_assignments = None
    if use_sides:
        if prev_sides is None:
            side_assignments_all = [random.choice(['left', 'right']) for _ in range(num_objects)]
        else:
            side_assignments_all = []
            for i in range(num_objects):
                if random.random() < switch_prob:
                    side = 'right' if prev_sides[i] == 'left' else 'left'
                    if i in base_objs:
                        print(f'{i} switched to {side}')
                else:
                    side = prev_sides[i]
                side_assignments_all.append(side)
        side_assignments = [side_assignments_all[i] for i in base_objs]

    # Allocate random positions to base objs
    base_sizes = x_arr[base_objs, Indices.SIZE]
    coords = generate_random_coordinates(grid_size, base_sizes, side_assignments=side_assignments, max_attempts= 2 *max_attempts)
    if coords is None:
        print("Appropriate coordination wasn't found - Trying again!")
        if label_flag:
            return gen_state(
                num_objects=num_objects,
                grid_size=grid_size,
                object_sizes=object_sizes,
                labels=labels,
                stack_prob=stack_prob,
                max_attempts=max_attempts-1,
                use_sides=use_sides,
                prev_sides=prev_sides,
                switch_prob=switch_prob,
            )
        else:
            return gen_state(
                num_objects=num_objects,
                grid_size=grid_size,
                object_sizes=object_sizes,
                labels=None,
                stack_prob=stack_prob,
                max_attempts=max_attempts-1,
                use_sides=use_sides,
                prev_sides=prev_sides,
                switch_prob=switch_prob,
            )

    unallocated_objs = list(range(num_objects))
    for i in base_objs:
        x_arr[i][Indices.COORD] = coords.pop(0).clone()
        unallocated_objs.remove(i)

    while len(unallocated_objs) > 0:
        i = unallocated_objs.pop(0)
        if not is_stacked(x_arr, i):
            raise ValueError('Unknown error in creating scene')
        target_obj = get_object_below(x_arr, i)
        if target_obj in unallocated_objs:
            unallocated_objs.append(i)
            continue
        x_arr[i][Indices.COORD] = x_arr[target_obj, Indices.COORD].clone()

    return x_arr