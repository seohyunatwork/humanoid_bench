from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg

from humanoid_isaac.tasks.motion_tracking.mdp.motion_commands_continuous import MotionCommandContinuous as MotionCommandContinuous
from humanoid_isaac.tasks.motion_tracking.mdp.object_motion_commands_continuous import ObjectMotionCommandContinuous as ObjectMotionCommandContinuous

def motion_time_out(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: MotionCommandContinuous = env.command_manager.get_term(command_name)
    return command._curr_idx >= command._end_idx

def _get_body_indexes(command: MotionCommandContinuous,  body_names: list[str] | None) -> list[int]:
    return [i for i, name in enumerate(command.cfg.body_names) if (body_names is None) or (name in body_names)]


def bad_anchor_pos_xy(env: ManagerBasedRLEnv, command_name: str, scale: float) -> torch.Tensor:
    command: MotionCommandContinuous = env.command_manager.get_term(command_name)
    threshold = command.curr_tracking_error_threshold * scale
    error = torch.norm(command.motion_anchor_pos_w[:,:2] - command.robot_anchor_pos_w[:,:2], dim=-1)
    env._max_tracking_error = torch.maximum(error/scale, env._max_tracking_error)
    return torch.any((error - threshold[:,None]) > 0, dim=-1)

def bad_motion_body_pos(
    env: ManagerBasedRLEnv,
    command_name: str,
    fixed_threshold: float = 0.0,
    all: bool = False,
) -> torch.Tensor:
    command = env.command_manager.get_term(command_name)

    # eval mode
    if getattr(command.cfg, "eval_mode", False):
        return torch.full((command.num_envs,), False, device=env.device, dtype=torch.bool)

    is_obj_motion = isinstance(command, ObjectMotionCommandContinuous)

    if is_obj_motion:
        tracked_base = command._tracked_body_ids
        tracked_all = command._tracked_body_ids_all

        obj_env_ids = command.obj_env_ids
        obj_mask = torch.zeros((command.num_envs,), device=env.device, dtype=torch.bool)
        if obj_env_ids is not None and obj_env_ids.numel() > 0:
            obj_mask[obj_env_ids] = True
        non_obj_mask = ~obj_mask

        error_all = torch.norm(
            command.motion_body_pos_relative_w_all[:, tracked_all]
            - command.robot_body_pos_w_all[:, tracked_all],
            dim=-1,
        )  # (N, len(tracked_all))

        error_base = torch.norm(
            command.motion_body_pos_relative_w_all[:, tracked_base]
            - command.robot_body_pos_w_all[:, tracked_base],
            dim=-1,
        )  # (N, len(tracked_base))

    else:
        tracked = command._tracked_body_ids_all if all else command._tracked_body_ids
        error = torch.norm(
            command.motion_body_pos_relative_w_all[:, tracked]
            - command.robot_body_pos_w_all[:, tracked],
            dim=-1,
        )  # (N, len(tracked))

    # threshold (push 관련 로직 제거)
    if fixed_threshold > 0:
        threshold = torch.full((command.num_envs, 1), fixed_threshold, device=env.device)
    else:
        threshold = command.curr_tracking_error_threshold[:, None]  # (N,1)

    # max error 업데이트 (push mask 없이: fixed_threshold <= 0일 때만 갱신 유지)
    if fixed_threshold <= 0:
        if is_obj_motion:
            if obj_mask.any():
                max_err = torch.max(error_all[obj_mask], dim=-1)[0]
                env._max_tracking_error[obj_mask] = torch.maximum(
                    max_err, env._max_tracking_error[obj_mask]
                )
            if non_obj_mask.any():
                max_err = torch.max(error_base[non_obj_mask], dim=-1)[0]
                env._max_tracking_error[non_obj_mask] = torch.maximum(
                    max_err, env._max_tracking_error[non_obj_mask]
                )
        else:
            max_err = torch.max(error, dim=-1)[0]
            env._max_tracking_error[:] = torch.maximum(max_err, env._max_tracking_error)

    # bad 판정
    if is_obj_motion:
        bad = torch.zeros((command.num_envs,), device=env.device, dtype=torch.bool)
        if obj_mask.any():
            bad[obj_mask] = torch.any((error_all[obj_mask] - threshold[obj_mask]) > 0, dim=-1)
        if non_obj_mask.any():
            bad[non_obj_mask] = torch.any((error_base[non_obj_mask] - threshold[non_obj_mask]) > 0, dim=-1)
        return bad

    return torch.any((error - threshold) > 0, dim=-1)

def bad_joint_pos_extra(
    env: ManagerBasedRLEnv, command_name: str,#, min_step: int,
    threshold: float=0.2
) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    error = command.motion_joint_pos_extra - command.robot_joint_pos_extra
    return torch.any((error - threshold) > 0, dim=-1)


    # # TODO make this clean!!!!!!!
    
    # if hasattr(command, '_task_idx'):
    #     return torch.any((error - threshold) > 0, dim=-1) & (command._task_idx==0)
    # else:
    #     return torch.any((error - threshold) > 0, dim=-1)

def bad_object_pos(
    env: ManagerBasedRLEnv, 
    command_name: str, #, min_step: int,
    fixed_threshold: float=0.0
) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    if command.cfg.eval_mode:
        return torch.full((command.num_envs,), False, device=env.device)

    error = torch.norm(command.motion_obj_surface_points_pos - command.robot_obj_surface_points_pos, dim=-1)
    
    if fixed_threshold>0:
        threshold = fixed_threshold
    else:
        threshold = command.curr_tracking_error_threshold[:,None]
        push_mask = command._push_counter.cnt > 0
        
        if (~push_mask).any():
            max_error_per_env = torch.max(error, dim=-1)[0]
            idx = ~push_mask
            env._max_tracking_error[idx] = torch.maximum(max_error_per_env[idx], env._max_tracking_error[idx])
            # env._max_tracking_error = torch.maximum(torch.max(error, dim=-1)[0], env._max_tracking_error)
        if push_mask.any():
            inside = torch.all(error <= threshold, dim=-1)
            to_reset = push_mask & inside
            if to_reset.any():
                env_ids = torch.nonzero(to_reset, as_tuple=True)[0]
                command._push_counter.reset(env_ids)
        
        
    
    return torch.any((error - threshold) > 0, dim=-1)

def bad_object_pos_xyz(
    env: ManagerBasedRLEnv, 
    command_name: str, #, min_step: int,
    fixed_threshold: list[float] | float | None = None,
    norm_threshold: float = 0.
) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    if norm_threshold>0:
        error = torch.norm(command.motion_obj_surface_points_pos - command.robot_obj_surface_points_pos, dim=-1)
        threshold = norm_threshold
        return torch.any((error - threshold) > 0, dim=-1)

    if fixed_threshold is not None:
        # only for list
        error = torch.abs(command.motion_obj_surface_points_pos - command.robot_obj_surface_points_pos)
        threshold = torch.tensor(fixed_threshold, device=env.device)[None, None, :].expand_as(error)
        return torch.any((error - threshold) > 0, dim=(1,2))
    else:
        error = torch.norm(command.motion_obj_surface_points_pos - command.robot_obj_surface_points_pos, dim=-1)
        threshold = command.curr_tracking_error_threshold[:,None]
        
        max_error_per_env = torch.max(error, dim=-1)[0]
        env._max_tracking_error = torch.maximum(max_error_per_env, env._max_tracking_error)
        return torch.any((error - threshold) > 0, dim=-1)

def contact_lost(
    env: ManagerBasedRLEnv, 
    command_name: str, #, min_step: int,
    threshold: int # step
) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    if command.cfg.eval_mode:
        return torch.full((command.num_envs,), False, device=env.device)
    # if torch.any(command.contact_lost_counter>0):
        # print(command.contact_lost_counter)
    return torch.any(command.contact_lost_counter >= threshold, dim=-1)

def bad_anchor_pos_z_only(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: MotionCommandContinuous = env.command_manager.get_term(command_name)
    threshold = command.curr_tracking_error_threshold
    error = torch.abs(command.motion_anchor_pos_w[:, -1] - command.robot_anchor_pos_w[:, -1])
    env._max_tracking_error = torch.maximum(error, env._max_tracking_error)
    return torch.any((error - threshold[:,None]) > 0, dim=-1)

def bad_motion_body_pos_z_only(
    env: ManagerBasedRLEnv, command_name: str, body_names: list[str]
) -> torch.Tensor:
    command: MotionCommandContinuous = env.command_manager.get_term(command_name)

    # share threshold
    threshold = command.curr_tracking_error_threshold
    
    if not hasattr(command, '_ee_ids'):
        command._ee_ids = [command._body_names_extend.index(i) for i in body_names]

    error = torch.abs(command.motion_body_pos_relative_w_extend[:, command._ee_ids, -1] 
                      - command.robot_body_pos_w_extend[:, command._ee_ids, -1])
    
    env._max_tracking_error = torch.maximum(torch.max(error, dim=-1)[0], env._max_tracking_error)
    return torch.any(error > threshold[:,None], dim=-1)
