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

def stand(env: ManagerBasedRLEnv,
          asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
          head_cfg: dict = {"parent": "torso_link", "offset": [0., 0., 0.5]},
          stand_height: float = 1.28) -> torch.Tensor:
    standing = mdp.tolerance(
        mdp.extended_pos(
            env, asset_cfg=asset_cfg, **head_cfg
        )[:,2],
        bounds=(stand_height, float("inf")),
        margin=stand_height / 4
    )
    
    upright = mdp.upright(env, asset_cfg, margin=0.9)
    
    small_control = mdp.actuator_torque_penalty(env, asset_cfg)

    return standing * upright * small_control


def door_open(env,
              asset_cfg: SceneEntityCfg = SceneEntityCfg("door"),
              joint_name: str = "door_hinge_joint",) -> torch.Tensor:

    door: Articulation = env.scene[asset_cfg.name]
    
    door_joint_id = door.find_joints(joint_name)[0][0]
    
    door_joint_pos = door.data.joint_pos[:,door_joint_id]
    return torch.clamp(door_joint_pos * abs(door_joint_pos), max=1.)

def door_hatch_open(env: ManagerBasedRLEnv,
                    asset_cfg: SceneEntityCfg = SceneEntityCfg("door"),
                    joint_name: str = "door_hatch_hinge_joint",) -> torch.Tensor:

    door: Articulation = env.scene[asset_cfg.name]
    door_hatch_joint_id = door.find_joints(joint_name)[0][0]
    door_hatch_joint_pos = door.data.joint_pos[:,door_hatch_joint_id]
    
    return mdp.tolerance(
        door_hatch_joint_pos,
        bounds=(0.75, 2),
        margin=0.75,    
        sigmoid="linear"
    )

def hand_close(env: ManagerBasedRLEnv,
               robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
               door_cfg: SceneEntityCfg = SceneEntityCfg("door"),
               hand_names: list[str] = ["left_hand_thumb_0_link", "right_hand_thumb_0_link"],
               door_hatch_name: str = "door_hatch") -> torch.Tensor:
    robot: Articulation = env.scene[robot_cfg.name]
    door: Articulation = env.scene[door_cfg.name]
    
    hand_ids = robot.find_bodies(hand_names)[0]
    door_hatch_id = door.find_bodies(door_hatch_name)[0][0]
    
    hand_pos = robot.data.body_pos_w[:, hand_ids]
    door_hatch_pos = door.data.body_pos_w[:, door_hatch_id]
    
    left_closeness = torch.norm(hand_pos[:, 0] - door_hatch_pos, dim=-1)
    right_closeness = torch.norm(hand_pos[:, 1] - door_hatch_pos, dim=-1)
    return mdp.tolerance(
        torch.min(left_closeness, right_closeness),
        bounds=(0, 0.25),
        margin=1,
        sigmoid="linear"
    )

def passage(env: ManagerBasedRLEnv,
            asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
            center_cfg: dict = {"parent": "torso_link", 
                                "offset": [-0.04233868314, 0.00166, 0.152067]}
            ) -> torch.Tensor:
            
    center_pos = mdp.extended_pos(
        env, asset_cfg=asset_cfg, **center_cfg
    )
            
    return mdp.tolerance(
        center_pos[:, 0],
        bounds=(1.2, float("inf")),
        margin=1,
        value_at_margin=0,
        sigmoid="linear"
    )
