from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_error_magnitude

from humanoid_isaac.tasks.motion_tracking.mdp.motion_commands_continuous import MotionCommandContinuous
from humanoid_isaac.tasks.motion_tracking.mdp.object_motion_commands_continuous import ObjectMotionCommandContinuous
from humanoid_isaac.isaac_utils.maths import quat_mul, quat_conjugate, quat_to_angle_axis
from isaaclab.assets import Articulation

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def motion_global_anchor_position_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    error = torch.sum(torch.square(command.motion_anchor_pos_w - command.robot_anchor_pos_w), dim=-1)
    return torch.exp(-error / std**2)

def motion_global_anchor_height_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    error = torch.square(command.motion_anchor_pos_w[:,2] - command.robot_anchor_pos_w[:,2])
    return torch.exp(-error / std**2)

def motion_global_anchor_lin_vel_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    error = torch.sum(torch.square(command.motion_anchor_lin_vel_w - command.robot_anchor_lin_vel_w), dim=-1)
    # print("!!lin_vel_error", error, "motion vel", command.motion_anchor_lin_vel_w, "robot vel", command.robot_anchor_lin_vel_w)
    return torch.exp(-error / std**2)

def motion_global_anchor_ang_vel_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    error = torch.sum(torch.square(command.motion_anchor_ang_vel_w - command.robot_anchor_ang_vel_w), dim=-1)
    return torch.exp(-error / std**2)

def motion_global_anchor_orientation_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    error = quat_error_magnitude(command.motion_anchor_quat_w, command.robot_anchor_quat_w) ** 2
    return torch.exp(-error / std**2)

def motion_relative_body_position_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, extra: bool = False
) -> torch.Tensor:
    command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    # body_indexes = _get_body_indexes(command, body_names)
    if not extra:
        error = torch.sum(
            torch.square(command.motion_body_pos_relative_w_extend[:, command._tracked_body_ids] 
                        - command.robot_body_pos_w_extend[:, command._tracked_body_ids]), dim=-1
        )
    else:
        error = torch.sum(
            torch.square(command.motion_body_pos_relative_w_extend_extra[:, command._tracked_body_ids_extra] 
                        - command.robot_body_pos_w_extra[:, command._tracked_body_ids_extra]), dim=-1
        )
    return torch.exp(-error.mean(-1) / std**2)

def motion_relative_body_position_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, extra: bool = False
) -> torch.Tensor:
    command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    # body_indexes = _get_body_indexes(command, body_names)
    if not extra:
        error = torch.sum(
            torch.square(command.motion_body_pos_relative_w_extend[:, command._tracked_body_ids] 
                        - command.robot_body_pos_w_extend[:, command._tracked_body_ids]), dim=-1
        )
    else:
        error = torch.sum(
            torch.square(command.motion_body_pos_relative_w_extend_extra[:, command._tracked_body_ids_extra] 
                        - command.robot_body_pos_w_extra[:, command._tracked_body_ids_extra]), dim=-1
        )
    return torch.exp(-error.mean(-1) / std**2)

def motion_relative_body_orientation_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, extra: bool = False
) -> torch.Tensor:
    command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    if not extra:
        error = (
            quat_error_magnitude(command.motion_body_quat_relative_w_extend[:, command._tracked_body_ids], 
                                command.robot_body_quat_w_extend[:, command._tracked_body_ids])
            ** 2
        )
    else:
        error = (
            quat_error_magnitude(command.motion_body_quat_relative_w_extend_extra[:, command._tracked_body_ids_extra], 
                                command.robot_body_quat_w_extra[:, command._tracked_body_ids_extra])
            ** 2
        )
    
    return torch.exp(-error.mean(-1) / std**2)

def motion_global_body_linear_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, extra: bool = False
) -> torch.Tensor:
    command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    if not extra:
        error = torch.sum(
            torch.square(command.motion_body_lin_vel_w_extend[:, command._tracked_body_ids] 
                        - command.robot_body_lin_vel_w_extend[:, command._tracked_body_ids]), dim=-1
        )
    else:
        error = torch.sum(
            torch.square(command.motion_body_lin_vel_w_extend_extra[:, command._tracked_body_ids_extra] 
                        - command.robot_body_lin_vel_w_extra[:, command._tracked_body_ids_extra]), dim=-1
        )
    return torch.exp(-error.mean(-1) / std**2)

def motion_global_body_angular_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, extra: bool = False
) -> torch.Tensor:
    command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    if not extra:
        error = torch.sum(
            torch.square(command.motion_body_ang_vel_w_extend[:, command._tracked_body_ids] 
                        - command.robot_body_ang_vel_w_extend[:, command._tracked_body_ids]), dim=-1
        )
    else:
        error = torch.sum(
            torch.square(command.motion_body_ang_vel_w_extend_extra[:, command._tracked_body_ids_extra] 
                        - command.robot_body_ang_vel_w_extra[:, command._tracked_body_ids_extra]), dim=-1
        ) # TODO naming
    return torch.exp(-error.mean(-1) / std**2)
    
    
# def penalize_slippage(self, body_state: BodyState, **kwargs):
def feet_slip(env:ManagerBasedRLEnv, 
              asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), 
              sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"), 
              feet_name: str | list[str] = ".*_ankle_link"):
    """
    Computes the penalty for slippage.

    This function is adapted from _reward_slippage in legged_gym.

    Returns:
        torch.Tensor: A float tensor of shape (num_envs) representing the computed penalty for each environment.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    
    if not hasattr(env, '_feet_ids'):
        env._feet_ids, _ = asset.find_bodies(feet_name, preserve_order=True)
        env._contact_sensor_feet_ids, _ = contact_sensor.find_bodies(feet_name, preserve_order=True)
    
    feet_vel = asset.data.body_lin_vel_w[:, env._feet_ids]
    feet_contact_forces = contact_sensor.data.net_forces_w[:, env._contact_sensor_feet_ids, :]
    return torch.sum(torch.norm(feet_vel, dim=-1) * (torch.norm(feet_contact_forces, dim=-1) > 1.0), dim=1)

# def motion_global_body_linear_velocity_error_exp(
#     env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
# ) -> torch.Tensor:
#     command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
#     body_indexes = _get_body_indexes(command, body_names)
#     error = torch.sum(
#         torch.square(command.body_lin_vel_w[:, body_indexes] - command.robot_body_lin_vel_w[:, body_indexes]), dim=-1
#     )
#     return torch.exp(-error.mean(-1) / std**2)

def motion_joint_pos_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, extra: bool = False
) -> torch.Tensor:
    command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    if not extra:
        error = torch.square(command.motion_joint_pos - command.robot_joint_pos)
    else:
        error = torch.square(command.motion_joint_pos_extra - command.robot_joint_pos_extra)
    return torch.exp(-error.mean(-1) / std**2)

def motion_joint_vel_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, extra: bool = False
) -> torch.Tensor:
    command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    if not extra:
        error = torch.square(command.motion_joint_vel - command.robot_joint_vel)
    else:
        error = torch.square(command.motion_joint_vel_extra - command.robot_joint_vel_extra)
    return torch.exp(-error.mean(-1) / std**2)



# def motion_global_body_angular_velocity_error_exp(
#     env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
# ) -> torch.Tensor:
#     command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
#     body_indexes = _get_body_indexes(command, body_names)
#     error = torch.sum(
#         torch.square(command.body_ang_vel_w[:, body_indexes] - command.robot_body_ang_vel_w[:, body_indexes]), dim=-1
#     )
#     return torch.exp(-error.mean(-1) / std**2)


def feet_contact_time(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_air = contact_sensor.compute_first_air(env.step_dt, env.physics_dt)[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_contact_time < threshold) * first_air, dim=-1)
    return reward

# object

def object_surface_position_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    # surface points position error
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    command._ensure_extend_computed()
    error = torch.sum(torch.norm(
        command.motion_obj_surface_points_pos - command.robot_obj_surface_points_pos, dim=-1
    ), dim=-1)
    # error = torch.sum(torch.square(command.motion_anchor_pos_w - command.robot_anchor_pos_w), dim=-1)
    return torch.exp(-error / std**2)

def object_surface_position_error_exp_when_aligned(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    # surface points position error
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    command._ensure_extend_computed()
    error = torch.sum(torch.norm(
        command.motion_obj_surface_points_pos - command.robot_obj_surface_points_pos, dim=-1
    ), dim=-1)
    
    # contact_aligned = (command.motion_smplx_contact == command.robot_smplx_contact).all(dim=-1)
    contact_aligned = (command.motion_smplx_contact & command.robot_smplx_contact).any(dim=-1)
    
    return torch.exp(-error / std**2) * contact_aligned.float()

def object_surface_position_error_exp_when_contact(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    # surface points position error
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    error = torch.sum(torch.norm(
        command.motion_obj_surface_points_pos - command.robot_obj_surface_points_pos, dim=-1
    ), dim=-1)
    
    on_contact = command.robot_smplx_contact.any(dim=-1)
    
    return torch.exp(-error / std**2) * on_contact.float()

def object_contact(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float = 0.1,
) -> torch.Tensor:
    """Contact promotion reward (InterMimic 스타일)

    return: [num_envs] 형태의 reward 값
    """
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    return torch.sum(command.motion_smplx_contact * command.robot_smplx_contact, dim=-1)

def lost_contact(
    env: ManagerBasedRLEnv,
    command_name: str,
    max_penalty_step: int=10,
    ) -> torch.Tensor:
    """
    Penalize when contact is lost
    """
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    return torch.sum(torch.clamp(command.contact_lost_counter, max=max_penalty_step)/max_penalty_step, dim=-1)

def bad_contact(
    env: ManagerBasedRLEnv,
    command_name: str,
    ) -> torch.Tensor:
    """
    Penalize when contact is lost
    """
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    return torch.sum(command._bad_hand_contact,dim=-1)
    # return torch.sum(torch.clamp(command.contact_lost_counter, max=max_penalty_step)/max_penalty_step, dim=-1)


def contact_dist(
    env: ManagerBasedRLEnv, command_name: str, std: float,
):
    command = env.command_manager.get_term(command_name)
    robot_mesh_dist = command.robot_smplx_to_obj_mesh_b

    # 1) 거리 스칼라: [B, N_smplx]
    dr = torch.norm(robot_mesh_dist, dim=-1)

    # 2) object mesh까지 최소 거리: [B]
    error = dr.min(dim=-1).values
    return torch.exp(-error / (std * std))

def motion_relative_contact_dist_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float,
):
    command = env.command_manager.get_term(command_name)
    command._ensure_extend_computed()
    motion_mesh_dist, robot_mesh_dist = command.motion_smplx_to_obj_mesh_b, command.robot_smplx_to_obj_mesh_b
    gt_contact = command.motion_smplx_contact
    will_contact = (command.about_to_contact.unsqueeze(1) & command._smplx_to_body_mat.unsqueeze(0)).any(-1)

    # 거리
    dm, dr = torch.norm(motion_mesh_dist, dim=-1), torch.norm(robot_mesh_dist, dim=-1)

    # 1) gt contact → distance to object
    err = (dr * dr) * gt_contact.float()

    # 2) will contact but not gt contact → distance difference with motion
    mask = (~gt_contact) & will_contact
    sq   = ((robot_mesh_dist - motion_mesh_dist) ** 2).sum(-1)
    err += torch.where(dr <= dm, torch.zeros_like(sq), sq) * mask.float()

    # 3) zero reward for others
    active = (gt_contact | mask).float()
    n_act = active.sum(-1)
    mean_err = (err * active).sum(-1) / n_act.clamp(min=1.0)

    base = torch.exp(-mean_err / (std * std))
    return torch.where(n_act > 0, base, torch.zeros_like(base))

def object_contact_forces(env: ManagerBasedRLEnv, command_name: str, max_penalty_force: float = 20.0):
    # 1) 키 캐싱
    if not hasattr(env, "_self_collision_keys"):
        env._self_collision_keys = [k for k in env.scene._sensors.keys() if "self_collision_sensor_" in k]
    if not hasattr(env, "_external_collision_keys"):
        env._external_collision_keys = [k for k in env.scene._sensors.keys() if "external_collision_sensor_" in k]

    # 2) force_matrix를 모아 norm -> clamp -> sum
    def _sum_contact(keys):
        if len(keys) == 0:
            return torch.zeros((env.num_envs,), device=env.device)

        # 각 센서: force_matrix_w[:, 0, :] 형태(상대 엔티티별)라고 가정하고 그대로 flatten
        forces_list = [env.scene[k].data.force_matrix_w[:, 0, :] for k in keys]  # list of (num_envs, M, 3)
        forces = torch.cat(forces_list, dim=1)  # (num_envs, sum_M, 3)

        norms = torch.norm(forces, dim=-1)  # (num_envs, sum_M)
        norms = torch.clamp(norms, max=max_penalty_force)
        return norms.sum(dim=-1), norms

    self_clamped, self_raw = _sum_contact(env._self_collision_keys)
    external_clamped, external_raw = _sum_contact(env._external_collision_keys)
    # total = _sum_contact(env._self_collision_keys) + _sum_contact(env._external_collision_keys)
    if not hasattr(env, "_contact_dim"):
        env._contact_dim = self_raw.shape[1] + external_raw.shape[1]
        env._contact_log_matrix = torch.zeros((env.num_envs, env._contact_dim), device=env.device)
        env._contact_log_count = torch.zeros((env.num_envs, env._contact_dim), device=env.device)
    
    env._contact_log_matrix[:, :self_raw.shape[1]] += self_raw
    env._contact_log_matrix[:, self_raw.shape[1]:] += external_raw
    env._contact_log_count[:,:self_raw.shape[1]] += self_raw > 0
    env._contact_log_count[:,self_raw.shape[1]:] += external_raw > 0
    
    
    total = self_clamped + external_clamped
    
    command = env.command_manager.get_term(command_name)
    command.metrics["max_contact_force"] = torch.maximum(total, command.metrics["max_contact_force"])
    
    return total

def object_total(env: ManagerBasedRLEnv, command_name: str, std_list: list[float]):
    rew_contact_dist_error = motion_relative_contact_dist_error_exp(env, command_name, std_list[0])
    rew_obj_dist_error = object_surface_position_error_exp(env, command_name, std_list[1])
    # rew_contact_diff = object_contact(env, command_name, std_list[2])
    return rew_contact_dist_error * rew_obj_dist_error #* rew_contact_diff 


def processed_action_rate_l2(env: ManagerBasedRLEnv, action_name: str | None = None, old=False) -> torch.Tensor:
    return torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1)

def contact(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    return torch.any(command.robot_smplx_contact[:,-16:], dim=-1).float()

def pregrasp_far(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)

    B = env.num_envs
    eps = 1e-6
    cap = 0.1
    obj_pos = command.motion_obj_pos  # (B, 3)

    def closer(robot_pos, robot_prev_pos, motion_pos):
        close = torch.linalg.norm(motion_pos - obj_pos[:, None, :], dim=-1) < threshold  # (B, N)

        prev_dist = torch.linalg.norm(robot_prev_pos - motion_pos, dim=-1)  # (B, N)
        curr_dist = torch.linalg.norm(robot_pos      - motion_pos, dim=-1)  # (B, N)

        prev_dist = prev_dist * close.float()
        curr_dist = curr_dist * close.float()

        denom = close.sum(dim=-1).float()  # (B,)

        # 원본과 동일: 포인트별 clamp 후 평균
        closer_r = torch.clamp(prev_dist - curr_dist, min=0.0, max=cap).sum(dim=-1) / (denom + eps)  # (B,)

        # 스위칭 기준도 원본과 동일: curr_dist(마스크 후) 평균
        mean_curr = curr_dist.sum(dim=-1) / (denom + eps)  # (B,)
        has = denom > 0
        return mean_curr, closer_r, has.float()

    mc_r, cr_r, has_r = closer(command.robot_pregrasp_pos_r, command.robot_prev_pregrasp_pos_r, command.motion_pregrasp_pos_r)
    mc_l, cr_l, has_l = closer(command.robot_pregrasp_pos_l, command.robot_prev_pregrasp_pos_l, command.motion_pregrasp_pos_l)

    denom_h = has_r + has_l
    mean_curr = (mc_r * has_r + mc_l * has_l) / (denom_h + eps)
    closer_r  = (cr_r * has_r + cr_l * has_l) / (denom_h + eps)

    # 원본 distance_filter와 동일한 의미: curr_dist 평균이 threshold보다 크면 far
    far = mean_curr > threshold

    rew = torch.zeros((B,), device=env.device)
    rew[far] = closer_r[far]

    rew = torch.where(command.grab_time_exceed, torch.zeros_like(rew), rew)
    return rew

def pregrasp_near(env: ManagerBasedRLEnv, command_name: str, threshold: float, k_pos: float, k_rot: float) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)

    B = env.num_envs
    eps = 1e-6
    obj_pos = command.motion_obj_pos  # (B, 3)

    # 원본과 동일 가중치
    w_pos, w_rot = 0.9, 0.1

    def stats(robot_pos, robot_quat, motion_pos, motion_quat):
        close = torch.linalg.norm(motion_pos - obj_pos[:, None, :], dim=-1) < threshold  # (B, N)
        denom = close.sum(dim=-1).float()  # (B,)

        # 스위칭 기준: curr_dist 평균 (원본과 동일)
        curr_dist = torch.linalg.norm(robot_pos - motion_pos, dim=-1) * close.float()  # (B, N)
        mean_curr = curr_dist.sum(dim=-1) / (denom + eps)                              # (B,)

        # pos exp: mean MSE (원본과 동일)
        diff = (motion_pos - robot_pos)
        mse = (diff * diff).mean(dim=-1) * close.float()                               # (B, N)
        mean_mse = mse.sum(dim=-1) / (denom + eps)                                     # (B,)
        r_pos = torch.exp(-k_pos * mean_mse)

        # rot exp: mean angle^2 (원본과 동일)
        q_err = quat_mul(motion_quat, quat_conjugate(robot_quat))  # (B, N, 4)
        ang = quat_to_angle_axis(q_err)[0]                                      # (B, N)
        ang2 = (ang * ang) * close.float()
        mean_ang2 = ang2.sum(dim=-1) / (denom + eps)
        r_rot = torch.exp(-k_rot * mean_ang2)

        has = denom > 0
        return mean_curr, r_pos, r_rot, has.float()

    mc_r, rpos_r, rrot_r, has_r = stats(
        command.robot_pregrasp_pos_r, command.robot_pregrasp_ori_r,
        command.motion_pregrasp_pos_r, command.motion_pregrasp_ori_r,
    )
    mc_l, rpos_l, rrot_l, has_l = stats(
        command.robot_pregrasp_pos_l, command.robot_pregrasp_ori_l,
        command.motion_pregrasp_pos_l, command.motion_pregrasp_ori_l,
    )

    denom_h = has_r + has_l
    mean_curr = (mc_r * has_r + mc_l * has_l) / (denom_h + eps)
    r_pos     = (rpos_r * has_r + rpos_l * has_l) / (denom_h + eps)
    r_rot     = (rrot_r * has_r + rrot_l * has_l) / (denom_h + eps)

    near = mean_curr <= threshold

    rew = torch.zeros((B,), device=env.device)
    rew[near] = (w_pos * r_pos + w_rot * r_rot)[near]

    rew = torch.where(command.grab_time_exceed, torch.zeros_like(rew), rew)

    return rew

def dof_power(env: ManagerBasedRLEnv, asset_cfg=SceneEntityCfg("robot"), command_name="motion", weight=0.0005):
    asset: Articulation = env.scene[asset_cfg.name]
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)

    dof_force = asset.root_physx_view.get_dof_projected_joint_forces()[:, asset_cfg.joint_ids]
    dof_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    power = torch.abs(torch.multiply(dof_force, dof_vel)).sum(dim=-1)
    power_reward = torch.clamp(-weight*power, -1, 1)
    
    progress = command._curr_idx - command._start_idx
    power_reward[progress <= 3] = 0
    return power_reward

def obj_pos(env: ManagerBasedRLEnv, command_name: str, k_pos: float) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)

    diff = command.motion_obj_pos - command.robot_obj_pos  # (..., 3)
    error = (diff * diff).mean(dim=-1)                     # (...,)
    # 만약 포인트/조인트 축이 추가로 있으면 평균으로 (B,)로 맞춤


    return torch.exp(-error * k_pos) * contact(env, command_name) * command.grab_time_exceed


def obj_ori(env: ManagerBasedRLEnv, command_name: str, k_rot: float) -> torch.Tensor:
    command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    error = quat_error_magnitude(command.motion_obj_rot, command.robot_obj_rot)
    error = error * error
    return torch.exp(-error * k_rot) * contact(env, command_name) * command.grab_time_exceed


def obj_lin_vel(env: ManagerBasedRLEnv, command_name: str, k_lin_vel: float) -> torch.Tensor:
    command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)

    diff = command.motion_obj_lin_vel - command.robot_obj_lin_vel  # (..., 3)
    error = (diff * diff).mean(dim=-1)                             # (...,)
    return torch.exp(-error * k_lin_vel) * contact(env, command_name) * command.grab_time_exceed


def obj_ang_vel(env: ManagerBasedRLEnv, command_name: str, k_ang_vel: float) -> torch.Tensor:
    command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)

    diff = command.motion_obj_ang_vel - command.robot_obj_ang_vel  # (..., 3)
    error = (diff * diff).mean(dim=-1)                             # (...,)
    return torch.exp(-error * k_ang_vel) * contact(env, command_name) * command.grab_time_exceed


def contact_rew(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    return torch.any(command.robot_smplx_contact, dim=-1).float() * command.grab_time_exceed

def contact_rew(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    return torch.any(command.robot_smplx_contact, dim=-1).float() * command.grab_time_exceed