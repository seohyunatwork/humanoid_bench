from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_error_magnitude
from humanoid_isaac.tasks.base.mdp import tolerance
from isaaclab.assets import Articulation

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    
PACKAGE_LIST = [
    'package_a',
    'package_b',
    'package_c',
    'package_d',
    'package_e',
]

NP = len(PACKAGE_LIST)

def get_table_pos_w(env: ManagerBasedRLEnv):
    return env.scene['table'].get_local_poses()[0] + env.scene.env_origins

def upon_table(env: ManagerBasedRLEnv, package: str):
    table_poses_w = get_table_pos_w(env)
    table_package_vec = table_poses_w - env.scene[package].data.root_pos_w[:, :3]
    return (
        (table_package_vec[:, 0] < 0.35)
        & (table_package_vec[:, 1] < 0.35)
        & (table_package_vec[:, 0] > -0.35)
        & (table_package_vec[:, 1] > -0.35)
        & (table_package_vec[:, 2] > 0)
    )

def picked_up_truck(env: ManagerBasedRLEnv, 
                      asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    # Reward if packages have been picked up from truck
    asset: Articulation = env.scene[asset_cfg.name]
    reward = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    # Calculate and cache the distance between the robot and the package that are inside the truck
    # This distance is used in 'dist_robot_package_truck' reward
    env._dist_robot_package_truck = torch.full((env.num_envs, len(PACKAGE_LIST)), float('inf'),  
                                                    dtype=torch.float, device=env.device)
    
    for i, package in enumerate(PACKAGE_LIST):
        if env.packages_on_truck[:, i].any():
            on_truck_mask = env.packages_on_truck[:, i].clone()
            picked_up_mask = env.scene[package].data.root_pos_w[:, 2] > (env.initial_zs[package][:, 2] + 0.1)
            if picked_up_mask[0]:
                print(f"{package} Picked Up")
            env.packages_picked_up[on_truck_mask, i] = picked_up_mask[on_truck_mask]
            env.packages_on_truck[on_truck_mask, i] = ~picked_up_mask[on_truck_mask]
            reward[on_truck_mask] = picked_up_mask[on_truck_mask].float()

            # update distances
            env._dist_robot_package_truck[on_truck_mask, i] = torch.norm(
                env.scene[package].data.root_pos_w[on_truck_mask, :3] \
                    - asset.data.root_pos_w[on_truck_mask, :3], dim=1
            )
    
    return reward

def placed_on_table(env: ManagerBasedRLEnv,
                    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    # Reward if packages have been placed on table
    asset: Articulation = env.scene[asset_cfg.name]
    reward = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    
    # Calculate and cache the distance between the robot and the package that are picked up
    # This distance is used in 'dist_robot_package_picked_up' reward
    
    env._dist_robot_package_picked_up = torch.full((env.num_envs, len(PACKAGE_LIST)), float('inf'),  
                                                   dtype=torch.float, device=env.device)
    
    # Calculate and cache the distance between the table and the package that are picked up
    # This distance is used in 'dist_package_table' reward
    env._dist_package_table = torch.full((env.num_envs, len(PACKAGE_LIST)), float('inf'),
                                         dtype=torch.float, device=env.device)
    
    for i, package in enumerate(PACKAGE_LIST):
        if env.packages_picked_up[:, i].any():
            picked_up_mask = env.packages_picked_up[:, i].clone()
            # static bodies only return env 0's position when physics are replicated.

            # on_table_mask = upon_table(table_package_vec)
            on_table_mask = upon_table(env, package)
            if on_table_mask[0]:
                print(f"{package} On table")
            env.packages_on_table[picked_up_mask, i] = on_table_mask[picked_up_mask]
            env.packages_picked_up[picked_up_mask, i] = ~on_table_mask[picked_up_mask]
            reward[picked_up_mask] = on_table_mask[picked_up_mask].float()

            # update distances
            env._dist_robot_package_picked_up[picked_up_mask, i] = torch.norm(
                env.scene[package].data.root_pos_w[picked_up_mask, :3] \
                    - asset.data.root_pos_w[picked_up_mask, :3], dim=1
            )
            

            env._dist_package_table[picked_up_mask, i] = torch.norm(
                env.scene[package].data.root_pos_w[picked_up_mask, :3] \
                    - get_table_pos_w(env)[picked_up_mask, :3], dim=1
            )

    return reward

def outside_table(env: ManagerBasedRLEnv):
    reward = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    for i, package in enumerate(PACKAGE_LIST):
        if env.packages_on_table[:, i].any():
            on_table_mask = env.packages_on_table[:, i].clone()
            not_on_table_mask = ~upon_table(env, package)
            env.packages_picked_up[on_table_mask, i] = not_on_table_mask[on_table_mask]
            env.packages_on_table[on_table_mask, i] = ~not_on_table_mask[on_table_mask]
            reward[on_table_mask] = not_on_table_mask[on_table_mask].float()

    return reward

def dist_robot_package_truck(env: ManagerBasedRLEnv,
                             bounds: tuple[float, float] = (0, 0.2),
                             sigmoid: str = "linear",
                             margin: float = 4,
                             value_at_margin: float = 0.):
    # minimize distance between robot and packages on truck
    any_on_truck = env.packages_on_truck.any(dim=1)
            
    reward_robot_package_truck = tolerance(
        torch.min(env._dist_robot_package_truck, dim=1)[0],
        bounds=bounds,
        margin=margin,
        value_at_margin=value_at_margin,
        sigmoid=sigmoid,
    ) * any_on_truck.float()
    
    return env._upright * reward_robot_package_truck

def dist_robot_package_picked_up(env: ManagerBasedRLEnv,
                             bounds: tuple[float, float] = (0, 0.2),
                             sigmoid: str = "linear",
                             margin: float = 4,
                             value_at_margin: float = 0.):
    # minimize distance between robot and packages picked up
    any_picked_up = env.packages_picked_up.any(dim=1)
    
    reward_robot_package_truck = tolerance(
        torch.min(env._dist_robot_package_picked_up, dim=1)[0],
        bounds=bounds,
        margin=margin,
        value_at_margin=value_at_margin,
        sigmoid=sigmoid,
    ) * any_picked_up.float()
    
    return env._upright * reward_robot_package_truck

def dist_package_table(env: ManagerBasedRLEnv,
                       bounds: tuple[float, float] = (0, 0.2),
                       sigmoid: str = "linear",
                       margin: float = 4,
                       value_at_margin: float = 0.):
    # minimize distance between robot and packages picked up
    any_picked_up = env.packages_picked_up.any(dim=1)
    
    reward_robot_package_truck = tolerance(
        torch.min(env._dist_package_table, dim=1)[0],
        bounds=bounds,
        margin=margin,
        value_at_margin=value_at_margin,
        sigmoid=sigmoid,
    ) * any_picked_up.float()
    
    return env._upright * reward_robot_package_truck

def all_package_on_table(env: ManagerBasedRLEnv):
    # success; all packages are on the table
    return env.packages_on_table.sum(dim=1) == NP