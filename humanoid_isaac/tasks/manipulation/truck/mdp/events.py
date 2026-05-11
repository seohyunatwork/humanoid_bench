from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Literal

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.envs.mdp.events import _randomize_prop_by_op
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

PACKAGE_LIST = [
    'package_a',
    'package_b',
    'package_c',
    'package_d',
    'package_e',
]

NP = len(PACKAGE_LIST)

def reset_truck_entities(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None
):
    """
    initialize variables that are used in truck environment
    """
    if not hasattr(env, 'packages_on_truck'):
        env.packages_on_truck = torch.ones(env.num_envs, NP, dtype=torch.bool, device=env.device)
    else:
        env.packages_on_truck[env_ids] = 1
    
    if not hasattr(env, 'packages_picked_up'):
        env.packages_picked_up = torch.zeros(env.num_envs, NP, dtype=torch.bool, device=env.device)
    else:
        env.packages_picked_up[env_ids] = 0
    
    if not hasattr(env, 'packages_on_table'):
        env.packages_on_table = torch.zeros(env.num_envs, NP, dtype=torch.bool, device=env.device)
    else:
        env.packages_on_table[env_ids] = 0
        
    if not hasattr(env, 'initial_zs'):
        env.initial_zs = {}
        for package in PACKAGE_LIST:
            env.initial_zs[package] = env.scene[package].data.root_pos_w[:,:3].clone()
    else:
        # maybe not needed if package positions are fixed
        for package in PACKAGE_LIST:
            env.initial_zs[package][env_ids] = env.scene[package].data.root_pos_w[env_ids,:3].clone()

# def update_package_status(
#     env: ManagerBasedEnv,
#     env_ids: torch.Tensor | None
# ):
#     assert env_ids is None, "only for interval"
    
#     dist_robot_package_truck = torch.full((env.num_envs, len(PACKAGE_LIST)), float('inf'),  
#                                                 dtype=torch.float, device=env.device)
    
#     dist_robot_package_picked_up = torch.full((env.num_envs, len(PACKAGE_LIST)), float('inf'),  
#                                                 dtype=torch.float, device=env.device)
    
#     dist_package_table = torch.full((env.num_envs, len(PACKAGE_LIST)), float('inf'),
#                                                 dtype=torch.float, device=env.device)
    
#     for i, package in enumerate(PACKAGE_LIST):
#         table_package_vec = env.scene['table'].data.root_pos_w[:, :3] - env.scene[package].data.root_pos_w[:, :3]
#         on_table_mask = upon_table(table_package_vec)
        
#         if env.packages_on_truck[:, i].any():
#             on_truck_mask = env.packages_on_truck[:, i]
#             picked_up_mask = env.scene[package].data.root_pos_w[:, 2] > (env.initial_zs[package][:, 2] + 0.1)
#             env.packages_picked_up[on_truck_mask, i] = picked_up_mask[on_truck_mask]
#             env.packages_on_truck[on_truck_mask, i] = ~picked_up_mask[on_truck_mask]
            
#             # minimize distance between robot and packages on truck
#             dist_robot_package_truck[on_truck_mask, i] = torch.norm(
#                 env.scene[package].data.root_pos_w[on_truck_mask, :3] - env._robot.data.root_pos_w[on_truck_mask, :3], dim=1
#             )

#         if env.packages_picked_up[:, i].any():
#             picked_up_mask = env.packages_picked_up[:, i]
#             env.packages_on_table[picked_up_mask, i] = on_table_mask[picked_up_mask]
#             env.packages_picked_up[picked_up_mask, i] = ~on_table_mask[picked_up_mask]

#             dist_robot_package_picked_up[picked_up_mask, i] = torch.norm(
#                 env.scene[package].data.root_pos_w[picked_up_mask, :3] - env._robot.data.root_pos_w[picked_up_mask, :3], dim=1
#             )
            
#             # minimize distance between picked up packages and table
#             dist_package_table[picked_up_mask, i] = torch.norm(
#                 env.scene[package].data.root_pos_w[picked_up_mask, :3] - env.scene['table'].data.root_pos_w[picked_up_mask, :3], dim=1
#             )

#         # Check if packages are no longer on table
#         if env.packages_on_table[:, i].any():
#             was_on_table_mask = env.packages_on_table[:, i]
#             not_on_table_mask = ~on_table_mask
#             env.packages_picked_up[was_on_table_mask, i] = not_on_table_mask[was_on_table_mask]
#             env.packages_on_table[was_on_table_mask, i] = ~not_on_table_mask[was_on_table_mask]
            
#     env.dist_robot_package_truck = dist_robot_package_truck
#     env.dist_robot_package_picked_up = dist_robot_package_picked_up
#     env.dist_package_table = dist_package_table