from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.assets import AssetBase, Articulation
from isaaclab.utils.math import quat_error_magnitude

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

import humanoid_isaac.tasks.base.mdp as mdp

from .commands import UniformWorldVelocityCommand, UniformLocalVelocityCommand

def self_collision_penalty(env: ManagerBasedRLEnv, max_penalty_force: float = 20.0) -> torch.Tensor:
    if not hasattr(env, "_self_collision_keys"):
        env._self_collision_keys = [k for k in env.scene._sensors.keys() if "self_collision_sensor_" in k]

    if len(env._self_collision_keys) == 0:
        return torch.zeros(env.num_envs, device=env.device)

    forces_list = [env.scene[k].data.force_matrix_w[:, 0, :] for k in env._self_collision_keys]
    forces = torch.cat(forces_list, dim=1)  # (num_envs, sum_M, 3)
    norms = torch.norm(forces, dim=-1)       # (num_envs, sum_M)
    norms = torch.clamp(norms, max=max_penalty_force)
    return norms.sum(dim=-1)


def horizontal_vel_penalty(env: ManagerBasedRLEnv,
                           asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                           target_body_name: str = "pelvis"):
    asset: Articulation = env.scene[asset_cfg.name]
    target_body_id = asset.find_bodies(target_body_name)[0][0]
    horizontal_velocity = asset.data.body_lin_vel_w[:,target_body_id, :2]
    return mdp.tolerance(horizontal_velocity, margin=2).mean(dim=-1)

def track_x_vel(env: ManagerBasedRLEnv, 
                command_name: str,
                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                target_body_name: str = "pelvis",
                ):
    asset: Articulation = env.scene[asset_cfg.name]
    command: UniformWorldVelocityCommand = env.command_manager.get_term(command_name)
    
    x_vel = asset.data.root_lin_vel_w[:,0]
    move_rew = mdp.tolerance(
                    x_vel,
                    bounds=(command.vel_command_w[0,0], float("inf")),
                    margin=command.vel_command_w[0,0],
                    value_at_margin=0,
                    sigmoid="linear",
                )
    return (5 * move_rew + 1) / 6

def stand_still(env: ManagerBasedRLEnv, 
                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                head_cfg: dict = {"parent": "torso_link", "offset": [0., 0., 0.5]},
                target_body_name: str = "pelvis",
                stand_height: float = 1.28,
                ) -> torch.Tensor:
    
    standing = mdp.tolerance(
        mdp.extended_pos(
            env, asset_cfg=asset_cfg, **head_cfg
        )[:,2],
        bounds=(stand_height, float("inf")),
        margin=stand_height / 4
    )
    
    upright = mdp.upright(env, asset_cfg)
    
    dont_move = horizontal_vel_penalty(env, asset_cfg, target_body_name)
    
    small_control = mdp.actuator_torque_penalty(env, asset_cfg)
    return standing*upright*small_control*dont_move

def stand_move(env,
               command_name: str,
               asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
               head_cfg: dict = {"parent": "torso_link", "offset": [0., 0., 0.5]},
               target_body_name: str = "pelvis",
               stand_height: float = 1.28) -> torch.Tensor:
    standing = mdp.tolerance(
        mdp.extended_pos(
            env, asset_cfg=asset_cfg, **head_cfg
        )[:,2],
        bounds=(stand_height, float("inf")),
        margin=stand_height / 4
    )
    
    upright = mdp.upright(env, asset_cfg)
    
    move = track_x_vel(env, command_name, asset_cfg, target_body_name = target_body_name)
    
    small_control = mdp.actuator_torque_penalty(env, asset_cfg)
    return standing*upright*small_control*move

def stand_move_all(env,
               command_name: str,
               asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
               head_cfg: dict = {"parent": "torso_link", "offset": [0., 0., 0.5]},
               target_body_name: str = "pelvis",
               stand_height: float = 1.28) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_term(command_name)

    standing = mdp.tolerance(
        mdp.extended_pos(env, asset_cfg=asset_cfg, **head_cfg)[:, 2],
        bounds=(stand_height, float("inf")),
        margin=stand_height / 4,
    )

    upright = mdp.upright(env, asset_cfg)
    small_control = mdp.actuator_torque_penalty(env, asset_cfg)

    # Track commanded planar velocity (vx, vy) and yaw rate (wz)
    # Use body-frame velocities for local commands, world-frame for world commands
    v_cmd = command.vel_command_b  # (num_envs, 3): [vx_local, vy_local, wz]
    v_root = asset.data.root_lin_vel_b[:, :2]    # (num_envs, 2)
    w_root = asset.data.root_ang_vel_b[:, 2]     # (num_envs,)

    v_err = v_root - v_cmd[:, :2]
    w_err = w_root - v_cmd[:, 2]

    v_margin = torch.clamp(torch.linalg.norm(v_cmd[:, :2], dim=-1), min=0.2)
    w_margin = torch.clamp(torch.abs(v_cmd[:, 2]), min=0.2)

    vel_rew = mdp.tolerance(
        torch.linalg.norm(v_err, dim=-1) / v_margin,
        bounds=(0.0, 0.0),
        margin=1.0,
        value_at_margin=0.0,
        sigmoid="linear",
    )

    yaw_rew = mdp.tolerance(
        torch.abs(w_err) / w_margin,
        bounds=(0.0, 0.0),
        margin=1.0,
        value_at_margin=0.0,
        sigmoid="linear",
    )

    move = 0.7 * vel_rew + 0.3 * yaw_rew
    return standing * upright * small_control * move

def stand_climb(env,
                command_name: str,
                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                head_cfg: dict = {"parent": "torso_link", "offset": [0., 0., 0.5]},
                target_body_name: str = "pelvis",
                feet_names: tuple[str, str] = ["left_ankle_roll_link","right_ankle_roll_link"],
                stand_height: float = 1.2,
                stand_margin: float = 0.45) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    feet_ids = asset.find_bodies(feet_names, preserve_order=True)[0]
    left_standing = mdp.tolerance(
        mdp.extended_pos(
            env, asset_cfg=asset_cfg, **head_cfg
        )[:,2] - asset.data.body_pos_w[:,feet_ids[0],2],
        bounds=(stand_height, float("inf")),
        margin=stand_margin
    )
    
    right_standing = mdp.tolerance(
        mdp.extended_pos(
            env, asset_cfg=asset_cfg, **head_cfg
        )[:,2] - asset.data.body_pos_w[:,feet_ids[1],2],
        bounds=(stand_height, float("inf")),
        margin=stand_margin
    )
    
    upright = mdp.upright(env, asset_cfg)
    
    move = track_x_vel(env, command_name, asset_cfg)
    
    small_control = mdp.actuator_torque_penalty(env, asset_cfg)
    return left_standing*right_standing*upright*small_control*move

def crawl(env,
          command_name: str,
          asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
          head_cfg: dict = {"parent": "torso_link", "offset": [0., 0., 0.5]},
          target_body_name: str = "pelvis",
          center_cfg: dict = {"parent": "torso_link", "offset": [-0.04233868314, 0.00166, 0.152067]},
          pelvis_name: str = "pelvis",
          crawl_height: float = 0.6, # TODO 0.8 for h1
          crawl_margin: float = 1.0) -> torch.Tensor:
    
    asset: Articulation = env.scene[asset_cfg.name]
    
    center_pos = mdp.extended_pos(
        env, asset_cfg=asset_cfg, **center_cfg
    )
    
    small_control = mdp.actuator_torque_penalty(env, asset_cfg)
    move = track_x_vel(env, command_name, asset_cfg)
    
    crawling_head = mdp.tolerance(
        mdp.extended_pos(
            env, asset_cfg=asset_cfg, **head_cfg
        )[:,2],
        bounds=(crawl_height - 0.2, crawl_height + 0.2),
        margin=crawl_margin,
    )

    crawling = mdp.tolerance(
        center_pos[:, 2],
        bounds=(crawl_height - 0.2, crawl_height + 0.2),
        margin=crawl_margin,
    )
    
    pelvis_id = asset.find_bodies(pelvis_name, preserve_order=True)[0][0]

    reward_xquat = mdp.tolerance(
        torch.linalg.norm(
            asset.data.body_quat_w[:, pelvis_id] - torch.tensor([0.75, 0, 0.65, 0], device=env.device),
            dim=-1
        ),
        margin=1,
    )
    
    in_tunnel = mdp.tolerance(
        center_pos[:,1],
        bounds=(-1, 1),
        margin=0,
    )

    # TODO with logging
    return  (
        0.1 * small_control
        + 0.25 * torch.minimum(crawling, crawling_head)
        + 0.4 * move
        + 0.25 * reward_xquat
    ) * in_tunnel

def head_height(env,
         asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
         head_cfg: dict = {"parent": "torso_link", "offset": [0., 0., 0.5]},
         default_height: float = 1.302# g1 specific
         ):
    head_height = mdp.extended_pos(
            env, asset_cfg=asset_cfg, **head_cfg
        )[:,2]
    return head_height - default_height

def break_height_record(env,
         asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
         head_cfg: dict = {"parent": "torso_link", "offset": [0., 0., 0.5]},
         default_height: float = 1.302# g1 specific
         ):
    head_height = mdp.extended_pos(
            env, asset_cfg=asset_cfg, **head_cfg
        )[:,2]
    if not hasattr(env, 'head_height'):
        env.head_height = head_height - default_height
        env.max_head_height = env.head_height.clone()
    reward = torch.clamp(head_height - default_height - env.max_head_height, min=0.)
    env.max_head_height = torch.maximum(head_height - default_height, env.max_head_height)
    return reward

def hurdle(env,
           command_name: str,
           asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
           sensor_cfg: SceneEntityCfg = SceneEntityCfg("barrier_contact_sensor"),
           wall_names: list[str] = ["left_barrier", "right_barrier", "behind_barrier"],
           head_cfg: dict = {"parent": "torso_link", "offset": [0., 0., 0.5]},
           target_body_name: str = "pelvis",
           stand_height: float = 1.28, # TODO 1.65 for h1 (margin is /)
           stand_margin: float = 0.32) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    wall_ids = contact_sensor.find_bodies(wall_names, preserve_order=True)[0]
    wall_contact = torch.any(torch.norm(contact_sensor.data.net_forces_w[:, wall_ids], dim=-1)>1, dim=-1)
    collision_discount = torch.where(wall_contact, 0.1, 1.)
    
    standing = mdp.tolerance(
        mdp.extended_pos(
            env, asset_cfg=asset_cfg, **head_cfg
        )[:,2],
        bounds=(stand_height, float("inf")),
        margin=stand_margin
    )
    
    upright = mdp.upright(env, asset_cfg)
    
    small_control = mdp.actuator_torque_penalty(env, asset_cfg)
    
    move = track_x_vel(env, command_name, asset_cfg, target_body_name=target_body_name)
    
    return small_control * standing * upright * move * collision_discount