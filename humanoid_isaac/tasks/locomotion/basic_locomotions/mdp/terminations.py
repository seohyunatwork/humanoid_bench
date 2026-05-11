from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.assets import AssetBase, Articulation
from isaaclab.utils.math import quat_apply

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

import humanoid_isaac.tasks.base.mdp as mdp

def base_leaned(env: ManagerBasedRLEnv, 
            asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
            angle_threshold: float = 0.1
            ) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    if not hasattr(env, "_z_world"):
        env._z_world = torch.tensor([0.,0.,1.], device=env.device).expand(env.num_envs, -1)
    robot_zz = quat_apply(asset.data.body_quat_w[:,env._base_id], env._z_world)[..., 2]
    return robot_zz < angle_threshold