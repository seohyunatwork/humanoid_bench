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

def package_height(env: ManagerBasedRLEnv,
                   asset_cfg: SceneEntityCfg = SceneEntityCfg("package"),
                   ) -> torch.Tensor:
    """Reward based on the height of the package object.

    Args:
        env (ManagerBasedRLEnv): The RL environment.
        asset_cfg (SceneEntityCfg, optional): Configuration for the package object. Defaults to SceneEntityCfg("package").

    Returns:
        torch.Tensor: The height of the package object.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.minimum(asset.data.root_pos_w[:, 2],
                         torch.ones(env.num_envs, device=env.device))