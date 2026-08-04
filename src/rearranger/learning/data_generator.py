import time
import math
import torch
import random
import numpy as np
from tqdm import tqdm
from pathlib import Path

from rearranger.planners.Labbe import Labbe_S
from rearranger.planners.Strap import StrapGA_S
from rearranger.environment.scene_manager import EnvironmentManager
from rearranger.planners.plan_optimizer import plan_refinement

PRINTER = None

class File_Printer():
    def __init__(self, file_path):
        self.path = Path(file_path)
        self.context = ""
    
    def print(self, text):
        self.context += text + "\n"
        print(text)

    def finish(self):
        with self.path.open("w", encoding="utf-8") as f:
            f.write(self.context)


def Labbe_data(
        scenes_num, time_limit=5, try_num=5, except_list=[], info_file_path="",
        phi_size="mix", num_objects=5, simulation_mode='stationary', grid_size=(100, 100),
        explore_rate = 0.4
):

    env = EnvironmentManager(
        mode=simulation_mode, num_objects=num_objects,
        grid_size=grid_size, phi=phi_size,
        terminal_cost=True, verbose=0
    )
    approach = Labbe_S(env)

    dataset = []
    loss_count = 0
    pbar = tqdm(total=scenes_num, desc="Generating data", unit=" samples")
    
    # TO DO: fix it
    PRINTER.print(f"{str(approach)} generates data for {scenes_num} scenes with phi {phi_size} ...")

    for scene_id in range(scenes_num):
        env.reset(use_stack=False, use_sides=False)
        initial_x, target_x = env.initial_objects_state.clone(), env.target_objects_state.clone()

        best_cost = np.inf
        best_plan = None

        for _ in range(try_num):
            env.reset(initial_objects_state=initial_x, target_objects_info=target_x, use_stack=False, use_sides=False)
            temp_plan, _, _ = approach.solve(c=explore_rate, time_limit=time_limit)
            temp_plan, temp_cost, _ = plan_refinement(env, temp_plan, initial_x, target_x, refine_mode="stack", verbose=0)

            if temp_plan is not None and temp_cost < best_cost:
                best_plan = temp_plan
                best_cost = temp_cost

        if best_plan is not None:
            mask = torch.ones(initial_x.shape[1], dtype=torch.bool, device=initial_x.device)
            mask[except_list] = False

            best_path = []
            current_cost = 0
            current_x = initial_x[:, mask]
            env.reset(initial_objects_state=initial_x, target_objects_info=target_x, use_stack=False, use_sides=False)

            best_path.append((current_cost, current_x))
            for action in best_plan:
                step_cost, step_state = env.step(action)
                current_cost += step_cost
                current_x = step_state['current'][:,mask]

                best_path.append((current_cost, current_x))

            for i, initial_step in enumerate(best_path):
                for target_step in best_path[i + 1:]:
                    current_state = initial_step[1]
                    target_state = target_step[1]
                    cost = target_step[0] - initial_step[0]

                    row = (current_state, target_state, cost, phi_size)
                    dataset.append(row)
        else:
            loss_count += 1

        pbar.update(1)
        pbar.set_postfix(scene=scene_id + 1)

    pbar.close()
    PRINTER.print(f"total generated rows: {len(dataset)}")
    PRINTER.print(f"total lost scenes: {loss_count}")

    return dataset


def Strap_data(
    scenes_num=10,
    phi_size=0.2,
    solving_time=5 ,
    except_list=[],
):

    dataset = []
    env = EnvironmentManager(
        mode='stationary', num_objects=5,
        grid_size=(100, 100), phi=phi_size,
        terminal_cost=True, verbose=0
    )

    approach = StrapGA_S(env)

    PRINTER.print(f"{str(approach)} generates data for {scenes_num} scenes with phi {phi_size} ...")

    pbar = tqdm(total=scenes_num, desc="Generating data", unit=" scenes")
    loss_count = 0

    for scene_id in range(scenes_num):
        env.reset(use_stack=False, use_sides=False)
        initial_x, target_x = env.initial_objects_state.clone(), env.target_objects_state.clone()

        env.reset(initial_objects_state=initial_x, target_objects_info=target_x, use_stack=False, use_sides=False)
        best_plan, _, _ = approach.solve(time_limit=solving_time)
        best_plan, _, _ = plan_refinement(env, best_plan, initial_x, target_x, refine_mode="stack", verbose=0)

        if best_plan is not None:
            mask = torch.ones(initial_x.shape[1], dtype=torch.bool, device=initial_x.device)
            mask[except_list] = False

            best_path = []
            current_cost = 0
            current_x = initial_x[:, mask]
            env.reset(initial_objects_state=initial_x, target_objects_info=target_x, use_stack=False, use_sides=False)

            best_path.append((current_cost, current_x))
            for action in best_plan:
                step_cost, step_state = env.step(action)
                current_cost += step_cost
                current_x = step_state['current'][:,mask]

                best_path.append((current_cost, current_x))

            for i, initial_step in enumerate(best_path):
                for target_step in best_path[i + 1:]:
                    current_state = initial_step[1]
                    target_state = target_step[1]
                    cost = target_step[0] - initial_step[0]

                    row = (current_state, target_state, cost, phi_size)
                    dataset.append(row)
        else:
            loss_count += 1

        pbar.update(1)
        pbar.set_postfix(scene=scene_id + 1)

    pbar.close()
    PRINTER.print(f"total generated rows: {len(dataset)}")
    PRINTER.print(f"total lost scenes: {loss_count}")

    return dataset


def export_scene_cost_data(data_generator, scene_num=3000, phi_up=0.5, step=0.1, phi_down=None, filter=[], **kwargs):
    start_time = time.time()

    if phi_down == None:
        phi_down = step

    data_path = f"./{data_generator.__name__}_phi_{phi_down}_{phi_up}_{scene_num}.pt"
    
    global PRINTER
    PRINTER = File_Printer(f"./{data_generator.__name__}_phi_{phi_down}_{phi_up}_{scene_num}.txt")

    dataset = []

    PRINTER.print(f"-- phi: [{phi_down}, {phi_up}], with step: {step} --")
    PRINTER.print(f"-- set counts: {math.floor(phi_up/step)}, excluded columns: {filter} --\n")

    for phi in torch.arange(phi_down, phi_up+step, step):
        phi = round(float(phi), 2)

        data_part = data_generator(phi_size=phi, scenes_num=scene_num, except_list=filter, **kwargs)

        dataset += data_part

        torch.save(dataset, data_path)
        PRINTER.print(f"dataset saved, up to phi {phi}\n")
        PRINTER.finish()

    random.shuffle(dataset)

    PRINTER.print(f"total generated rows: {len(dataset)}")

    PRINTER.print("\nResult:")
    for _ in range(2):
        id = random.randint(0, len(dataset)-1)
        for item in dataset[id]:
            PRINTER.print(str(item))
        PRINTER.print("\n")

    torch.save(dataset, data_path)
    PRINTER.print(f"dataset completely saved to {data_path}")
    PRINTER.print(f"\nDuration: {round((time.time()-start_time)/60,1)} min")

    PRINTER.finish()

def generate_cnn_batch(self, batch_size):
    """
    Generates a batch of training data for the CNN.
    Returns:
        current_grids: [Batch, H, W] LongTensor
        target_grids:  [Batch, H, W] LongTensor
        costs:         [Batch, 1] FloatTensor
    """
    current_grids = []
    target_grids = []
    costs = []
    
    for _ in range(batch_size):
        # 1. Generate a scene and solve it (or load pre-computed)
        # Assuming you have a way to prompt a random problem:
        # env, cost = self.generate_random_problem_and_solve() 
        # ... logic to get grids ...
        
        # Example placeholder logic based on your likely structure:
        idx = np.random.randint(0, len(self.dataset))
        sample = self.dataset[idx]
        
        # Important: Don't flatten!
        # current_grid = env.current_state_grid (integers)
        # target_grid = env.target_state_grid (integers)
        
        current_grids.append(torch.tensor(sample['current_grid'], dtype=torch.long))
        target_grids.append(torch.tensor(sample['target_grid'], dtype=torch.long))
        costs.append(torch.tensor([sample['cost']], dtype=torch.float32))
        
    return torch.stack(current_grids), torch.stack(target_grids), torch.stack(costs)


# export_scene_cost_data(data_generator=Strap_data, scene_num=int(2*1e3), solving_time=5) 