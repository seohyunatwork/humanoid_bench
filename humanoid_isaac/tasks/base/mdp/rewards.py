from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.assets import AssetBase, Articulation
from isaaclab.utils.math import quat_error_magnitude, quat_apply
from .commands import ObjectPoseCommand
from .observations import extended_pos
import math

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_DEFAULT_VALUE_AT_MARGIN = 0.1

def _sigmoids(x, value_at_1, sigmoid):
    """Returns 1 when `x` == 0, between 0 and 1 otherwise.

    Args:
    x: A scalar or numpy array.
    value_at_1: A float between 0 and 1 specifying the output when `x` == 1.
    sigmoid: String, choice of sigmoid type.

    Returns:
    A numpy array with values between 0.0 and 1.0.

    Raises:
    ValueError: If not 0 < `value_at_1` < 1, except for `linear`, `cosine` and
        `quadratic` sigmoids which allow `value_at_1` == 0.
    ValueError: If `sigmoid` is of an unknown type.
    """
    if sigmoid in ('cosine', 'linear', 'quadratic'):
        if not 0 <= value_at_1 < 1:
            raise ValueError('`value_at_1` must be nonnegative and smaller than 1, '
                       'got {}.'.format(value_at_1))
    else:
        if not 0 < value_at_1 < 1:
            raise ValueError('`value_at_1` must be strictly between 0 and 1, '
                       'got {}.'.format(value_at_1))

    if sigmoid == 'gaussian':
        scale = math.sqrt(-2*math.log(value_at_1))
        return torch.exp(-0.5 * (x*scale)**2)

#   elif sigmoid == 'hyperbolic':
#     scale = np.arccosh(1/value_at_1)
#     return 1 / np.cosh(x*scale)
    elif sigmoid == 'hyperbolic':
        scale = torch.arccosh(1/value_at_1)
        return 1 / torch.cosh(x*scale)

#   elif sigmoid == 'long_tail':
#     scale = np.sqrt(1/value_at_1 - 1)
#     return 1 / ((x*scale)**2 + 1)

    elif sigmoid == 'long_tail':
        scale = torch.sqrt(1/value_at_1 - 1)
        return 1 / ((x*scale)**2 + 1)
#   elif sigmoid == 'reciprocal':
#     scale = 1/value_at_1 - 1
#     return 1 / (abs(x)*scale + 1)
    elif sigmoid == 'reciprocal':
        scale = 1/value_at_1 - 1
        return 1 / (torch.abs(x)*scale + 1)
#   elif sigmoid == 'cosine':
#     scale = np.arccos(2*value_at_1 - 1) / np.pi
#     scaled_x = x*scale
#     with warnings.catch_warnings():
#       warnings.filterwarnings(
#           action='ignore', message='invalid value encountered in cos')
#       cos_pi_scaled_x = np.cos(np.pi*scaled_x)
#     return np.where(abs(scaled_x) < 1, (1 + cos_pi_scaled_x)/2, 0.0)

    elif sigmoid == 'cosine':
        scale = torch.arccos(2*value_at_1 - 1) / torch.pi
        scaled_x = x*scale
        cos_pi_scaled_x = torch.cos(torch.pi*scaled_x)
        return torch.where(torch.abs(scaled_x) < 1, (1 + cos_pi_scaled_x)/2, 0.0)
#   elif sigmoid == 'linear':
#     scale = 1-value_at_1
#     scaled_x = x*scale
#     return np.where(abs(scaled_x) < 1, 1 - scaled_x, 0.0)

    elif sigmoid == 'linear':
        scale = 1-value_at_1
        scaled_x = x*scale
        return torch.where(torch.abs(scaled_x) < 1, 1 - scaled_x, 0.0)

#   elif sigmoid == 'quadratic':
#     scale = np.sqrt(1-value_at_1)
#     scaled_x = x*scale
#     return np.where(abs(scaled_x) < 1, 1 - scaled_x**2, 0.0)
    elif sigmoid == 'quadratic':
        scale = math.sqrt(1-value_at_1)
        scaled_x = x*scale
        return torch.where(torch.abs(scaled_x) < 1, 1 - scaled_x**2, 0.0)
#   elif sigmoid == 'tanh_squared':
#     scale = np.arctanh(np.sqrt(1-value_at_1))
#     return 1 - np.tanh(x*scale)**2
    elif sigmoid == 'tanh_squared':
        scale = torch.arctanh(torch.sqrt(1-value_at_1))
        return 1 - torch.tanh(x*scale)**2
    else:
        raise ValueError('Unknown sigmoid type {!r}.'.format(sigmoid))

def tolerance(x,
              bounds=(0.0, 0.0), 
              margin=0.0, 
              sigmoid='gaussian',
              value_at_margin=_DEFAULT_VALUE_AT_MARGIN):
    """Returns 1 when `x` falls inside the bounds, between 0 and 1 otherwise.

    Args:
        x: A scalar or numpy array.
        bounds: A tuple of floats specifying inclusive `(lower, upper)` bounds for
        the target interval. These can be infinite if the interval is unbounded
        at one or both ends, or they can be equal to one another if the target
        value is exact.
        margin: Float. Parameter that controls how steeply the output decreases as
        `x` moves out-of-bounds.
        * If `margin == 0` then the output will be 0 for all values of `x`
            outside of `bounds`.
        * If `margin > 0` then the output will decrease sigmoidally with
            increasing distance from the nearest bound.
        sigmoid: String, choice of sigmoid type. Valid values are: 'gaussian',
        'linear', 'hyperbolic', 'long_tail', 'cosine', 'tanh_squared'.
        value_at_margin: A float between 0 and 1 specifying the output value when
        the distance from `x` to the nearest bound is equal to `margin`. Ignored
        if `margin == 0`.

    Returns:
        A float or numpy array with values between 0.0 and 1.0.

    Raises:
        ValueError: If `bounds[0] > bounds[1]`.
        ValueError: If `margin` is negative.
    """
    # TODO make this support vector bounds
    lower, upper = bounds
    if lower > upper:
        raise ValueError('Lower bound must be <= upper bound.')
    if margin < 0:
        raise ValueError('`margin` must be non-negative.')
    
    in_bounds = (lower <= x) & (x <= upper)
    if margin == 0:
        return torch.where(in_bounds, 1.0, 0.0)
    else:
        d = torch.where(x < lower, lower - x, x - upper) / margin
        return torch.where(in_bounds, 1.0, _sigmoids(d, value_at_margin, sigmoid))

def joint_acc_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize joint accelerations on the articulation using L1 kernel.

    NOTE: Only the joints configured in :attr:`asset_cfg.joint_ids` will have their joint accelerations contribute to the term.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.abs(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=1)

def upright(env: ManagerBasedRLEnv, 
            asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
            bounds: tuple[float, float] = (0.9, float("inf")),
            sigmoid: str = "linear",
            margin: float = 1.9,
            value_at_margin: float = 0.
            ) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    if not hasattr(env, "_z_world"):
        env._z_world = torch.tensor([0.,0.,1.], device=env.device).expand(env.num_envs, -1)
    robot_zz = quat_apply(asset.data.body_quat_w[:,env._base_id], env._z_world)[..., 2]
    reward = tolerance(robot_zz,
                       bounds=bounds,
                       sigmoid=sigmoid,
                       margin=margin,
                       value_at_margin=value_at_margin)
    env._upright = reward
    return reward

def actuator_torque_penalty(env: ManagerBasedRLEnv, 
            asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
            ) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    
    return (4+tolerance(
        asset.data.applied_torque,
        margin=10,
        value_at_margin=0,
        sigmoid="quadratic",
    ).mean(dim=-1)) / 5

def standing(env,
             asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
             head_cfg: dict = {"parent": "torso_link", "offset": [0., 0., 0.5]},
             upright_bounds: tuple[float, float] = (0.9, float("inf")),
             stand_height: float = 1.28) -> torch.Tensor:
    standing = tolerance(
        extended_pos(
            env, asset_cfg=asset_cfg, **head_cfg
        )[:,2],
        bounds=(stand_height, float("inf")),
        margin=stand_height / 4
    )
    is_upright = upright(env, asset_cfg, upright_bounds)

    small_control = actuator_torque_penalty(env, asset_cfg)
    return standing*is_upright*small_control

def hand_dist(env: ManagerBasedRLEnv,
              robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
              object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
              hand_group_name: str = "left_hand",
              ) -> torch.Tensor:
    assert hasattr(env, '_link_id_'+hand_group_name)
    robot: Articulation = env.scene[robot_cfg.name]
    object: Articulation = env.scene[object_cfg.name]

    left_hand_id = getattr(env, '_link_id_'+hand_group_name)[0]
    left_hand_pos = robot.data.body_pos_w[:, left_hand_id, :]
    object_pos = object.data.root_pos_w
    return torch.norm(left_hand_pos - object_pos, dim=-1)

def target_dist(env: ManagerBasedRLEnv,
                object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
                command_name: str = "target",
                ) -> torch.Tensor:
    object: Articulation = env.scene[object_cfg.name]
    command: ObjectPoseCommand = env.command_manager.get_term(command_name)
    
    object_pos = object.data.root_pos_w
    target_pos = command.goal_pos_w
    return torch.norm(object_pos - target_pos, dim=-1)

def target_success(env: ManagerBasedRLEnv,
                   object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
                   command_name: str = "target",
                   threshold: float = 0.05,
                   speed_threshold: float | None = 0.01,
                   return_type: str = "float",
                   ) -> torch.Tensor:
    object: Articulation = env.scene[object_cfg.name]
    command: ObjectPoseCommand = env.command_manager.get_term(command_name)

    object_pos = object.data.root_pos_w
    target_pos = command.goal_pos_w
    dist = torch.norm(object_pos - target_pos, dim=-1)

    # object linear speed (magnitude)
    object_lin_vel = object.data.root_lin_vel_w
    speed = torch.norm(object_lin_vel, dim=-1)

    success = (dist < threshold)
    if speed_threshold is not None:
        success &= (speed < speed_threshold)
    if return_type == "float":
        success = success.float()
    return success