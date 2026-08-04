import time
import torch
import heapq
import numpy as np
from typing import List, Dict
from rearranger.planners.planning_utils import BaseSearch, reconstruct_path
from rearranger.planners.Labbe import Labbe_S
from rearranger.environment.scene_manager import Indices, build_parent_of, copy_state

class AN_Node:
    node_counter = 0

    def __init__(self, state, valid_actions, parent=None, action=None, step_cost=0.0, cost_to_come=0.0, depth=0):
        self.state = state
        self.parent = parent
        self.action = action
        self.children = {}
        self.cost = np.inf
        self.step_cost = step_cost
        self.cum_cost = cost_to_come
        self.unexpanded_actions = valid_actions
        self.depth = depth

        self.id = AN_Node.node_counter
        AN_Node.node_counter += 1

    def get_state(self):
        return copy_state(self.state)

    def is_fully_expanded(self):
        return len(self.unexpanded_actions) == 0
    
    def __lt__(self, other):
        return (self.cost) < (other.cost)


class BestN(BaseSearch):
    def __init__(self, env):
        super().__init__(env, AN_Node)

    def __str__(self):
        return "Astar_Network"

    def get_remaining_objs(self, state: Dict[str, torch.Tensor]) -> List[int]:
        """
        Objects whose aren't stacked on their target objects.
        Base objects whose current center ≠ target center.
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

    def get_valid_actions(self, state: Dict[str, torch.Tensor]) -> List[int]:
        """
        """
        # restore the env to this state
        self.env.set_state(copy_state(state))

        # which objects remain to be placed?
        rem = self.get_remaining_objs(state)

        # Which k are allowed (static_stack skips non‐empty actors)
        if self.static_stack:
            rem = torch.tensor(rem, dtype=torch.long)
            rel = self.env.current_objects_state[:, Indices.RELATION]
            empty_k = ~rel.any(dim=0)  # True if k has no one on top
            mask = empty_k[rem]
            ks = rem[mask].tolist()
        else:
            ks = rem

        valid_actions = []
        stack_nums = max(int(0.6 * self.num_buffers), 1)

        for k in ks:
            valid_stacks = []
            empty_objs = self.env.get_empty_objs(ref_obj=k, n=stack_nums)
            if len(empty_objs) > 0:
                M = len(empty_objs)
                starts = torch.full((M,), k, dtype=torch.long)
                targets = torch.tensor(empty_objs, dtype=torch.long)
                valid_stacks = self.env.encode_stack(starts, targets).tolist()

            valid_moves = []
            coords = self.env.get_empty_positions_with_target(
                ref_obj=k,
                n=self.num_buffers-len(valid_stacks),
                sort=self.score_sorting
            )

            if coords.numel() > 0:
                M = coords.size(0)
                starts = torch.full((M,), k, dtype=torch.long)
                valid_moves = self.env.encode_move(starts, coords).tolist()

            valid_actions += valid_stacks + valid_moves

        return valid_actions

    def expand(self, node):
        if node.is_fully_expanded():
            return None

        action = node.unexpanded_actions.pop()
        self.env.set_state(node.get_state())
        action_type, start_obj, target_obj, coordinates = self.env.decode_action(action)

        if node.action is not None:
            _, last_obj, _, _ = self.env.decode_action(node.action)
            if last_obj == start_obj:
                return self.expand(node)

        step_cost, child_state = self.env._step(action_type, start_obj, target_obj, coordinates)

        child_node = self.node_class(
            state=child_state,
            valid_actions=self.get_valid_actions(self.env.get_state()),
            parent=node,
            action=action,
            step_cost=step_cost,
            cost_to_come=step_cost+node.cum_cost,
            depth=node.depth+1
        )

        return child_node

    def find_best_path(self):
        if not self.best_node:
            if self.to_visit:
                current_node = heapq.heappop(self.to_visit)
                self.env.set_state(current_node.get_state())
                feasible_path, _, _ = Labbe_S(self.env).solve(time_limit=0.3)
                if feasible_path:
                    return reconstruct_path(current_node) + feasible_path
            return None
        
        return reconstruct_path(self.best_node)

    def heuristic(self, node):

        costs = self.estimator(node.state['current'], self.env.target_objects_state)
        
        # costs = np.inf
        # self.env.set_state(node.get_state())
        # sim_time_limit = (self.time_limit - time.time() + self.start_time) / 4
        # feasible_path, _, _ = Labbe_S(self.env).solve(time_limit=sim_time_limit, static_stack=self.static_stack)
        # self.env.set_state(node.get_state())
        # if feasible_path:
        #     costs = 0
        #     for action in feasible_path:
        #         cost, _ = self.env.step(action)
        #         costs += cost
        
        return costs

    def loop(self):

        # Selection
        node = None
        if self.to_visit:
            node = heapq.heappop(self.to_visit)
        else:
            return -1

        # print(f"-> selected: {node.id}, depth: {node.depth}, cost: {node.cost}")

        # Expansion
        expanded = 0
        while not node.is_fully_expanded():
            child_node = self.expand(node)

            if child_node:
                if self.env.is_terminal_state(child_node.state):
                    if child_node.cum_cost < self.best_cost:
                        self.best_node = child_node
                        self.best_cost = child_node.cum_cost
                else:
                    child_node.cost = child_node.cum_cost + self.heuristic(child_node)
                    heapq.heappush(self.to_visit, child_node)
                    expanded += 1
                # print(f"expanded: {child_node.id}, depth: {child_node.depth}, cost: {child_node.cost}")
        
        return expanded

    def solve(
        self, num_buffers: int = 4, score_sorting: bool = False, static_stack: bool = False,
        verbose: int = 0, time_limit: int = 1000,
        estimator = None
    ):
        self.estimator = estimator
        self.start_time = time.time()

        self.static_stack = static_stack
        self.score_sorting = score_sorting
        self.num_buffers = num_buffers
        self.tgt_parent = build_parent_of(self.env.target_objects_state)

        AN_Node.node_counter = 0
        self.time_limit = time_limit
        self.best_node = None
        self.best_cost = np.inf

        self.to_visit = []
        self.root_node = self.node_class(
            state=self.env.get_state(),
            valid_actions=self.get_valid_actions(self.env.get_state()),
        )
        heapq.heappush(self.to_visit, self.root_node)

        expanded = 0

        while time.time()-self.start_time <= time_limit:

            step = self.loop()

            if step == -1:
                return self.find_best_path(), expanded, time.time()-self.start_time
            
            expanded += step

        return self.find_best_path(), expanded, time.time()-self.start_time