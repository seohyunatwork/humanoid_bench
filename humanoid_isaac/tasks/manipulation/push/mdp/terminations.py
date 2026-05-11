from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.assets import AssetBase, Articulation

import math

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def object_out_of_bounds(env: ManagerBasedRLEnv,
                         object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
                         x_bound: float = 2.,
                         y_bound: float = 2.,
                         ) -> torch.Tensor:
    object: Articulation = env.scene[object_cfg.name]
    object_pos = object.data.root_pos_w - env.scene.env_origins
    out_of_bounds = (torch.abs(object_pos[:,0]) > x_bound) | (torch.abs(object_pos[:,1]) > y_bound)
    return out_of_bounds