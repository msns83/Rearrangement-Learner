import torch
import heapq
import time
import tqdm
import typing
import numpy as np
from rearranger.environment.scene_manager import state_to_hashable
from rearranger.planners.planning_utils import BaseSearch, reconstruct_path
from ...environment.utils import (
    Indices, copy_state, build_parent_of, get_object_below, get_object_above, get_object_base
)


class BestFirstNode:
    node_counter = 0

    def __init__(self, state, remaining_objs, obj=None, parent=None, action=None, depth=0):
        self.state = state
        self.obj = obj
        self.parent = parent
        self.action = action
        self.w = 0.0
        self.remaining_objs = remaining_objs
        self.depth = depth
        self._key = state_to_hashable(self.state)

        self.id = BestFirstNode.node_counter
        BestFirstNode.node_counter += 1

    def __lt__(self, other):
        if not isinstance(other, BestFirstNode):
            raise TypeError
        return (- self.w) < (- other.w)

    def __eq__(self, other):
        if not isinstance(other, BestFirstNode):
            raise TypeError
        return self._key == other._key

    def __hash__(self):
        return hash(self._key)

    def get_state(self):
        return copy_state(self.state)

    def is_fully_expanded(self):
        return len(self.remaining_objs) == 0


class BestFirstSearch(BaseSearch):

    def __init__(self, env):
        super().__init__(env, BestFirstNode)

    def __str__(self):
        return "BestFirst"

    def get_remaining_objs(self, state: dict) -> list:
        raise NotImplementedError

    def expand(self, node):
        # Prevents further expansion if no actions remain
        if node.is_fully_expanded():
            return None

        # If the node is too deep, we stop expanding to avoid infinite loops
        # if node.depth > 2*self.env.N + 2:
        #     return -1

        action = self.get_motion(node.remaining_objs.pop())

        if action is None:
            return self.expand(node)

        action_type, start_obj, target_obj, coord = self.env.decode_action(
            action)

        _, child_state = self.env._step(
            action_type, start_obj, target_obj, coord)

        if torch.equal(child_state['current'], node.state['current']):
            raise ValueError('State has not changed')

        child_node = self.node_class(
            state=child_state,
            remaining_objs=self.get_remaining_objs(child_state),
            obj=start_obj,
            parent=node,
            action=action,
            depth=node.depth+1
        )

        return child_node

    def loop(self):
        steps = 0

        # Selection
        node = heapq.heappop(self.to_visit)
        if self.env.is_terminal_state(node.state):
            self.terminal_node = node
            return steps

            # Expansion
        while not node.is_fully_expanded():
            self.env.set_state(node.get_state())
            child_node = self.expand(node)

            # if(child_node == -1):
            #     break

            if (child_node is not None) and (child_node not in self.visited):
                self.visited.add(child_node)
                child_node.w = self.evaluate_state(child_node.state)
                heapq.heappush(self.to_visit, child_node)
                steps += 1

        return steps

    def _solve(self, verbose: int = 0, time_limit: int = 1000):
        start_time = time.time()
        self.terminal_node = None
        BestFirstNode.node_counter = 0
        steps = 0

        if self.env.is_terminal_state():
            print('The initial scene is already in the target state.')
            return [], steps, time.time()-start_time

        self.to_visit = []
        self.visited = set()

        root_state = self.env.get_state()
        self.root_node = self.node_class(
            state=root_state,
            remaining_objs=self.get_remaining_objs(root_state),
        )

        heapq.heappush(self.to_visit, self.root_node)
        self.visited.add(self.root_node)

        if verbose > 0:
            pbar = tqdm(total=None, unit='iterations')

        while self.terminal_node is None:
            # Check if the elapsed time has exceeded the limit
            if time.time()-start_time > time_limit:
                if verbose > 0:
                    pbar.close()  # type: ignore
                return None, steps, time.time()-start_time

            steps += self.loop()
            if verbose > 0:
                pbar.update(1)  # type: ignore

            if len(self.to_visit) == 0:
                print('No more actions to expand')
                if verbose > 0:
                    pbar.close()  # type: ignore
                return None, steps, time.time()-start_time

        if verbose > 0:
            pbar.close()  # type: ignore

        return reconstruct_path(self.terminal_node), steps, time.time()-start_time


class BestFirst_S(BestFirstSearch):

    def get_remaining_objs(self, state: dict) -> list:
        """
        • Objects whose aren't stacked on their target objects.
        • Base objects whose current center ≠ target center.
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
        satisfied = cond_stacked | cond_base       # [N]

        # Remaining = those not satisfied
        rem = torch.nonzero(~satisfied, as_tuple=False).view(-1)  # [R]

        if rem.numel() == 0:
            return []

        # Shuffle the remaining indices
        perm = torch.randperm(rem.size(0))
        return rem[perm].tolist()

    def get_action_move_obj_away(self, k: int) -> typing.Optional[int]:
        """
        Moves object k to it's target position or target stack,
        o.w. moves it randomly or stacks it randomly.
        """
        # Non-empty objects cannot be moved in static_stack mode
        if self.static_stack:
            j = get_object_above(self.env.current_objects_state, k)
            if j is not None:
                return None

        # Is target object empty?
        i = get_object_below(self.env.target_objects_state, k)
        if i is not None:
            if not get_object_above(self.env.current_objects_state, i):
                return self.env.encode_stack(k, i)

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

    def get_motion(self, k: int) -> typing.Optional[int]:
        """
        Moves object k to it's target position or target stack,
        o.w. move away one of it's blocking objects.
        """

        # Non-empty objects cannot be moved in static_stack mode
        if self.static_stack:
            j = get_object_above(self.env.current_objects_state, k)
            if j is not None:
                return self.get_action_move_obj_away(j)

        # Is target object empty?
        i = get_object_below(self.env.target_objects_state, k)
        if i is not None:
            j = get_object_above(self.env.current_objects_state, i)
            if j is not None:
                return self.get_action_move_obj_away(j)
            return self.env.encode_stack(k, i)

        CK = self.env.current_objects_state[k, Indices.COORD]
        TK = self.env.target_objects_state[k, Indices.COORD]
        if torch.equal(TK, CK):
            j = get_object_below(self.env.current_objects_state, k)
            if j is not None:
                j = get_object_base(self.env.current_objects_state, j)
                return self.get_action_move_obj_away(j)
            raise ValueError(f'The obj {k} is already in its target position')

        # Is target position free?
        if not self.env.is_invalid_center(TK, k):
            return self.env.encode_move(k, TK)

        # Move away one of its blocking objects
        occupying_nodes = self.env.find_blocking_objects(k)
        if len(occupying_nodes) == 0:
            raise ValueError('No node is occupying the target position')
        for j in occupying_nodes:
            action_away = self.get_action_move_obj_away(j)
            if action_away is not None:
                return action_away
        return None

    def evaluate_state(self, state) -> float:
        """
        Fraction of nodes satisfying the same two conditions:
        • stacked correctly, or
        • matched centers of base objects.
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

    def solve(self, static_stack: bool = False, verbose: int = 0, time_limit: int = 1000):
        self.static_stack = static_stack
        self.tgt_parent = build_parent_of(self.env.target_objects_state)
        return self._solve(verbose, time_limit)
