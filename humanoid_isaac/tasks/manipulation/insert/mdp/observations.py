from __future__ import annotations
import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse
from humanoid_isaac.isaac_utils.maths import my_quat_rotate, quat_to_tan_norm, convert_quat, quat_mul, quat_apply

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

import humanoid_isaac.tasks.base.mdp as mdp

def feet_contact_forces(env: ManagerBasedRLEnv,                
                        sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"), 
                        feet_names: str | list[str] = ".*_ankle_link",
                        ) -> torch.Tensor:
            
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    
    if not hasattr(env, '_contact_sensor_feet_id'):
        env._contact_sensor_feet_id, _ = contact_sensor.find_bodies(feet_names, preserve_order=True)
    
    feet_contact_forces = contact_sensor.data.net_forces_w[:, env._contact_sensor_feet_id, :]
    return feet_contact_forces.reshape(feet_contact_forces.shape[0], -1)