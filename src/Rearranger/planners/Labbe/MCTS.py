import time
import torch
from tqdm import tqdm
from typing import Dict, List, Optional

from .Node import LabbeNode
from ..planning_utils import BaseSearch, reconstruct_path

class ProgressBar:
    def __init__(self, verbose:bool=False):
        self.enable = verbose
        if self.enable:
            self.pbar = tqdm(total=None, unit='iterations')

    def end(self):
        if self.enable:
            self.pbar.close()

    def progress(self):
        if self.enable:
            self.pbar.update(1)


class MCTS(BaseSearch):
    def __init__(self, env):
        super().__init__(env, LabbeNode)
        self.terminal_node = None
        LabbeNode.node_counter = 0

    def __str__(self):
        return "MCTS"

    def _solve(self, c: float | int = 0.1, verbose:bool=False, time_limit:int= 1000):
        if self.env.is_terminal_state():
            raise ValueError('The initial scene is already in the target state.')
        root_state = self.env.get_state()
        self.root_node = self.node_class(
            state=root_state,
            remaining_objs=self.get_remaining_objs(root_state),
            c=c
        )

        start_time = time.time()
        steps = self._find_terminal_node(start_time, time_limit, verbose)

        if self.terminal_node is None:
            return None, steps, time.time() - start_time
        return reconstruct_path(self.terminal_node), steps, time.time() - start_time

    def _find_terminal_node(self, start_time, time_limit, verbose):
        pbar = ProgressBar(verbose)
        steps = 0

        while self.terminal_node is None:
            # Check if the elapsed time has exceeded the limit
            if time.time() - start_time > time_limit:
                break

            steps += 1
            self.loop()
            pbar.progress()

            # No more actions to expand for root node
            if len(self.root_node.children) == 0:
                break

        pbar.end()
        return steps

    def loop(self):
        node:LabbeNode = self.root_node

        # Selection
        while node.is_fully_expanded():
            node = self.select(node)

        # Expansion
        self.env.set_state(node.get_state())
        child_node = self.expand(node)
        if child_node is not None:
            node = child_node
            if self.env.is_terminal_state(node.state):
                self.terminal_node = node
                return
            value = self.evaluate_state(node.state)
        else:
            # It means it fully expanded
            while len(node.children) == 0 and node.parent:
                node.parent.children.pop(node.action)
                node = node.parent
            value = 0

        # Backpropagation
        self.backup_search(node, value)

    @staticmethod
    def select(node):
        return max(node.children.values(), key=lambda child: child.ucb())

    def expand(self, node) -> Optional[LabbeNode]:
        if node.is_fully_expanded():
            return None
        if node.depth > 2 * self.env.N + 2:
            return None

        action = self.get_motion(node.remaining_objs.pop())
        if action is None:
            return self.expand(node)
        action_type, start_obj, target_obj, coord = self.env.decode_action(action)

        # TODO: check it
        # TODO: change _step to public
        child_cost, child_state = self.env._step(action_type, start_obj, target_obj, coord)
        if torch.equal(child_state['current'], node.state['current']):
            raise ValueError('State has not changed')

        child_node = self.node_class(
            state=child_state, remaining_objs=self.get_remaining_objs(child_state),
            obj=start_obj, parent=node, action=action, c=node.c,
            depth=node.depth + 1, cost=child_cost
        )

        node.children[action] = child_node
        return child_node

    @staticmethod
    def backup_search(node, value: float|int):
        while node is not None:
            node.n += 1
            node.w += value
            node = node.parent

    def print_tree(self, node, depth: int = 0):
        # Print the current node with indentation to show its depth in the tree
        indent = "    " * depth  # Four spaces per level of depth
        if node.id == 0:
            print(f"Root | Visits: {node.n} | Value: {node.w:.2f}")
        else:
            print(f"{indent}ID: {node.id} | Action: {node.action} | "
                  f"Visits: {node.n} | Value: {node.w:.2f}")

        # Sort children by value estimate
        children = sorted(
            node.children.values(),
            key=lambda tree_child: tree_child.w / tree_child.n if tree_child.n > 0 else float('inf')
        )

        # Recurse on children
        for child in children:
            self.print_tree(child, depth + 1)

    def get_remaining_objs(self, state: Dict[str, torch.Tensor]) -> List[int]:
        raise NotImplementedError

    def get_motion(self, k: int) -> Optional[int]:
        raise NotImplementedError

    def evaluate_state(self, state: Dict[str, torch.Tensor]) -> float:
        raise NotImplementedError

    def get_action_move_obj_away(self, k: int) -> Optional[int]:
        raise NotImplementedError