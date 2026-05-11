from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms, quat_inv, quat_apply, yaw_quat, quat_mul, quat_from_matrix

# from humanoid_isaac.tasks.motion_tracking.mdp.motion_commands import MotionCommand
from humanoid_isaac.tasks.motion_tracking.mdp.motion_commands_continuous import MotionCommandContinuous
from humanoid_isaac.tasks.motion_tracking.mdp.object_motion_commands_continuous import ObjectMotionCommandContinuous
# from humanoid_isaac.tasks.motion_tracking.mdp.motion_commands_with_recovery import MotionCommandWithRecovery
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.assets import Articulation, RigidObject
from humanoid_isaac.isaac_utils.maths import subtract_frame_transforms_batch
from humanoid_isaac.isaac_utils.rotations import quat_mul_norm

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def robot_anchor_ori_w(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: MotionCommandContinuous = env.command_manager.get_term(command_name)
    mat = matrix_from_quat(command.robot_anchor_quat_w)
    return mat[..., :2].reshape(mat.shape[0], -1)


def robot_anchor_lin_vel_w(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: MotionCommandContinuous = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, :3].view(env.num_envs, -1)


def robot_anchor_ang_vel_w(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: MotionCommandContinuous = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, 3:6].view(env.num_envs, -1)


# def robot_body_pos_b(env: ManagerBasedRLEnv, command_name: str, extra: bool=False) -> torch.Tensor:
#     command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
#     num_bodies = len(command.cfg.body_names) if not extra else len(command._body_names_extra)
#     pos_b, _ = subtract_frame_transforms(
#         command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
#         command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
#         command.robot_body_pos_w if not extra else command.robot_body_pos_w_extra,
#         command.robot_body_quat_w if not extra else command.robot_body_quat_w_extra,
#     )

#     return pos_b.reshape(env.num_envs, -1)

def robot_body_pos_b(env, command_name: str, extra: bool=False, old=False) -> torch.Tensor:
    command = env.command_manager.get_term(command_name)

    if old:
        num_bodies = len(command.cfg.body_names) if not extra else len(command._body_names_extra)

        pos_b, _ = subtract_frame_transforms(
            command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
            command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
            command.robot_body_pos_w if not extra else command.robot_body_pos_w_extra,
            command.robot_body_quat_w if not extra else command.robot_body_quat_w_extra,
        )
        
        return pos_b.reshape(env.num_envs, -1)

    else:
        num_bodies = len(command._tracked_body_ids) if not extra else len(command._tracked_body_ids_extra)

        pos_b, _ = subtract_frame_transforms(
            command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
            command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
            command.robot_body_pos_w_extend[:, command._tracked_body_ids] if not extra else command.robot_body_pos_w_extra[:, command._tracked_body_ids_extra],
            command.robot_body_quat_w_extend[:, command._tracked_body_ids] if not extra else command.robot_body_quat_w_extra[:, command._tracked_body_ids_extra],
        )
        return pos_b.reshape(env.num_envs, -1)

def robot_body_ori_b(env: ManagerBasedRLEnv, command_name: str, extra: bool=False, old=False) -> torch.Tensor:
    if old:
        command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)

        num_bodies = len(command.cfg.body_names) if not extra else len(command._body_names_extra)
        _, ori_b = subtract_frame_transforms(
            command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
            command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
            command.robot_body_pos_w if not extra else command.robot_body_pos_w_extra,
            command.robot_body_quat_w if not extra else command.robot_body_quat_w_extra,
        )
        mat = matrix_from_quat(ori_b)
        return mat[..., :2].reshape(mat.shape[0], -1)
    else:
        command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)

        num_bodies = len(command._tracked_body_ids) if not extra else len(command._tracked_body_ids_extra)
        _, ori_b = subtract_frame_transforms(
            command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
            command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
            command.robot_body_pos_w_extend[:, command._tracked_body_ids] if not extra else command.robot_body_pos_w_extra[:, command._tracked_body_ids_extra],
            command.robot_body_quat_w_extend[:, command._tracked_body_ids] if not extra else command.robot_body_quat_w_extra[:, command._tracked_body_ids_extra],
        )
        mat = matrix_from_quat(ori_b)
        return mat[..., :2].reshape(mat.shape[0], -1)


def robot_body_lin_vel_b(env: ManagerBasedRLEnv, command_name: str, extra: bool=False, old=False) -> torch.Tensor:
    if old:
        command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)

        num_bodies = len(command.cfg.body_names) if not extra else len(command._body_names_extra)

        # anchor (repeat to per-body)
        p1 = command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1)      # (N, B, 3)
        q1 = command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1)     # (N, B, 4)
        v1 = command.robot_anchor_lin_vel_w[:, None, :].repeat(1, num_bodies, 1)   # (N, B, 3)
        w1 = command.robot_anchor_ang_vel_w[:, None, :].repeat(1, num_bodies, 1)   # (N, B, 3)

        # bodies (already per-body)
        p2 = command.robot_body_pos_w if not extra else command.robot_body_pos_w_extra      # (N, B, 3)
        v2 = command.robot_body_lin_vel_w if not extra else command.robot_body_lin_vel_w_extra  # (N, B, 3)

        r12_w = p2 - p1                                                          # (N, B, 3)

        # v_rel in world: v2 - v1 - w1 x r12
        v_rel_w = v2 - v1 - torch.cross(w1, r12_w, dim=-1)

        # rotate to anchor frame
        q10 = quat_inv(q1)
        v_b = quat_apply(q10, v_rel_w)                                           # (N, B, 3)

        return v_b.reshape(v_b.shape[0], -1)
    else:
        command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)

        num_bodies = len(command._tracked_body_ids) if not extra else len(command._tracked_body_ids_extra)

        # anchor (repeat to per-body)
        p1 = command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1)      # (N, B, 3)
        q1 = command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1)     # (N, B, 4)
        v1 = command.robot_anchor_lin_vel_w[:, None, :].repeat(1, num_bodies, 1)   # (N, B, 3)
        w1 = command.robot_anchor_ang_vel_w[:, None, :].repeat(1, num_bodies, 1)   # (N, B, 3)

        # bodies (already per-body)
        p2 = command.robot_body_pos_w_extend[:, command._tracked_body_ids] if not extra else command.robot_body_pos_w_extra[:, command._tracked_body_ids_extra]      # (N, B, 3)
        v2 = command.robot_body_lin_vel_w_extend[:, command._tracked_body_ids] if not extra else command.robot_body_lin_vel_w_extra[:, command._tracked_body_ids_extra]  # (N, B, 3)

        r12_w = p2 - p1                                                          # (N, B, 3)

        # v_rel in world: v2 - v1 - w1 x r12
        v_rel_w = v2 - v1 - torch.cross(w1, r12_w, dim=-1)

        # rotate to anchor frame
        q10 = quat_inv(q1)
        v_b = quat_apply(q10, v_rel_w)                                           # (N, B, 3)

        return v_b.reshape(v_b.shape[0], -1)

def robot_body_ang_vel_b(env: ManagerBasedRLEnv, command_name: str, extra: bool=False, old=False) -> torch.Tensor:
    if old:
        command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)

        num_bodies = len(command.cfg.body_names) if not extra else len(command._body_names_extra)

        # anchor (repeat to per-body)
        q1 = command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1)     # (N, B, 4)
        w1 = command.robot_anchor_ang_vel_w[:, None, :].repeat(1, num_bodies, 1)   # (N, B, 3)

        # bodies
        w2 = command.robot_body_ang_vel_w if not extra else command.robot_body_ang_vel_w_extra   # (N, B, 3)

        # ω_rel in world: ω2 - ω1
        w_rel_w = w2 - w1

        # rotate to anchor frame
        q10 = quat_inv(q1)
        w_b = quat_apply(q10, w_rel_w)                                           # (N, B, 3)

        return w_b.reshape(w_b.shape[0], -1)
    else:
        command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)

        num_bodies = len(command._tracked_body_ids) if not extra else len(command._tracked_body_ids_extra)

        # anchor (repeat to per-body)
        q1 = command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1)     # (N, B, 4)
        w1 = command.robot_anchor_ang_vel_w[:, None, :].repeat(1, num_bodies, 1)   # (N, B, 3)

        # bodies
        w2 = command.robot_body_ang_vel_w_extend[:, command._tracked_body_ids] if not extra else command.robot_body_ang_vel_w_extra[:, command._tracked_body_ids_extra]   # (N, B, 3)

        # ω_rel in world: ω2 - ω1
        w_rel_w = w2 - w1

        # rotate to anchor frame
        q10 = quat_inv(q1)
        w_b = quat_apply(q10, w_rel_w)                                           # (N, B, 3)

        return w_b.reshape(w_b.shape[0], -1)

# TODO remove
def motion_joint_state_single(env: ManagerBasedRLEnv, command_name: str, extra: bool=False) -> torch.Tensor:
    if not extra:
        command: MotionCommandContinuous = env.command_manager.get_term(command_name)
        if hasattr(command, 'H'):
            return command.command[:,0].reshape(env.num_envs,-1)


def motion_joint_state(env: ManagerBasedRLEnv, command_name: str, extra: bool=False) -> torch.Tensor:
    if not extra:
        command: MotionCommandContinuous = env.command_manager.get_term(command_name)
        if hasattr(command, 'H'):
            return command.command.reshape(env.num_envs,-1)
        else:
            return command.command
    
    else:
        command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
        return torch.cat([command.motion_joint_pos_seq_extra, 
                          command.motion_joint_vel_seq_extra], dim=-1).reshape(env.num_envs, -1)

def motion_anchor_pos_b(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: MotionCommandContinuous = env.command_manager.get_term(command_name)

    pos, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.motion_anchor_pos_w,
        command.motion_anchor_quat_w,
    )

    return pos.view(env.num_envs, -1)


def motion_anchor_ori_b(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: MotionCommandContinuous = env.command_manager.get_term(command_name)

    _, ori = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.motion_anchor_pos_w,
        command.motion_anchor_quat_w,
    )
    mat = matrix_from_quat(ori)
    return mat[..., :2].reshape(mat.shape[0], -1)

def motion_anchor_lin_vel_b(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Motion anchor's linear velocity expressed in robot anchor frame (body frame)."""
    command: MotionCommandContinuous = env.command_manager.get_term(command_name)

    # world velocities
    v_w = command.motion_anchor_lin_vel_w  # [N, 3]
    # rotation from world to robot anchor frame
    R_bw = matrix_from_quat(quat_inv(command.robot_anchor_quat_w))  # [N, 3, 3]
    # transform: v_b = R_bw @ v_w
    v_b = torch.bmm(R_bw, v_w.unsqueeze(-1)).squeeze(-1)
    return v_b


def motion_anchor_ang_vel_b(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Motion anchor's angular velocity expressed in robot anchor frame (body frame)."""
    command: MotionCommandContinuous = env.command_manager.get_term(command_name)

    # world angular velocity
    w_w = command.motion_anchor_ang_vel_w  # [N, 3]
    # rotation from world to robot anchor frame
    R_bw = matrix_from_quat(quat_inv(command.robot_anchor_quat_w))  # [N, 3, 3]
    # transform: ω_b = R_bw @ ω_w
    w_b = torch.bmm(R_bw, w_w.unsqueeze(-1)).squeeze(-1)
    return w_b

def motion_body_pos_b(env: ManagerBasedRLEnv, command_name: str, extra: bool=False) -> torch.Tensor:
    command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    if not extra:
        motion_body_pos_rel = command.motion_body_pos_relative_w_extend
    else:
        motion_body_pos_rel = command.motion_body_pos_relative_w_extend_extra
    return motion_body_pos_rel.reshape(motion_body_pos_rel.shape[0],-1)

def motion_body_ori_b(env: ManagerBasedRLEnv, command_name: str, extra: bool=False) -> torch.Tensor:
    command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    if not extra:
        motion_body_quat_rel = command.motion_body_quat_relative_w_extend
    else:
        motion_body_quat_rel = command.motion_body_quat_relative_w_extend_extra
    return motion_body_quat_rel.reshape(motion_body_quat_rel.shape[0], -1)


### seq ref
def motion_anchor_pos_b_seq(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: MotionCommandContinuous = env.command_manager.get_term(command_name)
    robot_p = command.robot_anchor_pos_w            # [N,3]
    robot_q = command.robot_anchor_quat_w           # [N,4]
    motion_p = command.motion_anchor_pos_w_seq
    motion_q = command.motion_anchor_quat_w_seq
    H = command.H

    pos, _ = subtract_frame_transforms_batch(robot_p, robot_q, motion_p, motion_q)  # (...,3)
    return pos.reshape(command.num_envs, -1)


def motion_anchor_ori_b_seq(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: MotionCommandContinuous = env.command_manager.get_term(command_name)
    robot_p = command.robot_anchor_pos_w
    robot_q = command.robot_anchor_quat_w
    motion_p = getattr(command, "motion_anchor_pos_w_seq", command.motion_anchor_pos_w)
    motion_q = getattr(command, "motion_anchor_quat_w_seq", command.motion_anchor_quat_w)
    H = command.H
    _, ori = subtract_frame_transforms_batch(robot_p, robot_q, motion_p, motion_q)  # (...,4)
    mat = matrix_from_quat(ori)
    return mat[..., :2].reshape(command.num_envs, -1)


def motion_anchor_lin_vel_b_seq(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: MotionCommandContinuous = env.command_manager.get_term(command_name)
    v_w = getattr(command, "motion_anchor_lin_vel_w_seq", command.motion_anchor_lin_vel_w)  # [N,H,3] or [N,3]
    R_bw = matrix_from_quat(quat_inv(command.robot_anchor_quat_w))  # [N,3,3]

    # if v_w.dim() == 2:  # [N,3] -> [N,1,3]
    #     v_b = torch.bmm(R_bw, v_w.unsqueeze(-1)).squeeze(-1).unsqueeze(1)
    # else:               # [N,H,3] -> [N,H,3]
    #     N, H, _ = v_w.shape
    #     v_w_flat  = v_w.reshape(N*H, 3)
    #     R_bw_flat = R_bw.unsqueeze(1).expand(N, H, 3, 3).reshape(N*H, 3, 3)
    #     v_b = torch.bmm(R_bw_flat, v_w_flat.unsqueeze(-1)).squeeze(-1).reshape(N, H, 3)
    # return v_b  # [N,H,3]
    
    if v_w.dim() == 2:  # [N,3] -> [N,1,3]
        v_b = torch.bmm(R_bw, v_w.unsqueeze(-1)).squeeze(-1)
    else:               # [N,H,3] -> [N,H,3]
        N, H, _ = v_w.shape
        v_w_flat  = v_w.reshape(N*H, 3)
        R_bw_flat = R_bw.unsqueeze(1).expand(N, H, 3, 3).reshape(N*H, 3, 3)
        v_b = torch.bmm(R_bw_flat, v_w_flat.unsqueeze(-1)).squeeze(-1).reshape(N, -1)
    return v_b

def motion_anchor_ang_vel_b_seq(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: MotionCommandContinuous = env.command_manager.get_term(command_name)
    w_w = getattr(command, "motion_anchor_ang_vel_w_seq", command.motion_anchor_ang_vel_w)  # [N,H,3] or [N,3]
    R_bw = matrix_from_quat(quat_inv(command.robot_anchor_quat_w))  # [N,3,3]

    if w_w.dim() == 2:  # [N,3] -> [N,1,3]
        w_b = torch.bmm(R_bw, w_w.unsqueeze(-1)).squeeze(-1)
    else:               # [N,H,3] -> [N,H,3]
        N, H, _ = w_w.shape
        w_w_flat  = w_w.reshape(N*H, 3)
        R_bw_flat = R_bw.unsqueeze(1).expand(N, H, 3, 3).reshape(N*H, 3, 3)
        w_b = torch.bmm(R_bw_flat, w_w_flat.unsqueeze(-1)).squeeze(-1).reshape(N, -1)
    return w_b

def motion_body_pos_b_seq(env: ManagerBasedRLEnv, command_name: str, extra=False, old=False) -> torch.Tensor:
    command: MotionCommandContinuous | ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    if old:
        if not hasattr(command, '_tracked_body_ids_base'):
            body_ids = command._tracked_body_ids  
        else: 
            body_ids = command._tracked_body_ids_base
            
        x = command.motion_body_pos_relative_w_extend_seq[:,:,body_ids]  # [N,H,Nb,3]
        N, H, Nb, _ = x.shape
        return x.reshape(N, -1) 
    
    if not extra:
        body_ids = command._tracked_body_ids
        motion_pos_b = command.motion_body_pos_relative_w_extend_seq[:,:,body_ids]  # [N,H,Nb,3]
        robot_pos_b = command.robot_body_pos_w_extend[:, body_ids][:,None,:,:]
    else:
        body_ids = command._tracked_body_ids_extra
        motion_pos_b = command.motion_body_pos_relative_w_extend_seq_extra[:,:,body_ids]  # [N,H,Nb,3]
        robot_pos_b = command.robot_body_pos_w_extra[:, body_ids][:,None,:,:]

    return (motion_pos_b - robot_pos_b).reshape(env.num_envs, -1)

# def motion_body_pos_b_seq(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
#     command: MotionCommandContinuous = env.command_manager.get_term(command_name)
#     if not hasattr(command, '_tracked_body_ids_base'):
#         body_ids = command._tracked_body_ids  
#     else: 
#         body_ids = command._tracked_body_ids_base
        
#     x = command.motion_body_pos_relative_w_extend_seq[:,:,body_ids]  # [N,H,Nb,3]
#     N, H, Nb, _ = x.shape
#     # return x.reshape(N, H, Nb*3)  # [N,H,Nb*3]
    
#     return (x - command.robot_body_pos_w_e)
    
    # return x.reshape(N, -1) 


def motion_body_ori_b_seq(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    raise NotImplementedError()
    command: MotionCommandContinuous = env.command_manager.get_term(command_name)
    if not hasattr(command, '_tracked_body_ids_base'):
        body_ids = command._tracked_body_ids  
    else: 
        body_ids = command._tracked_body_ids_base
    q = command.motion_body_quat_relative_w_extend_seq[:,:,body_ids]  # [N,H,Nb,4]
    N, H, Nb, _ = q.shape
    # return q.reshape(N, H, Nb*4)  # [N,H,Nb*4]
    return q.reshape(N, -1)

def feet_contact_forces(env: ManagerBasedRLEnv,                
                  sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"), 
                  feet_names: str | list[str] = ".*_ankle_link",
                  command_name="motion",
                  threshold: float = 10.0,
                  new=True,
                  old=False
                  ) -> torch.Tensor:
    if new:
        contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
        
        if not hasattr(env, '_contact_sensor_feet_ids'):
            env._contact_sensor_feet_ids, _ = contact_sensor.find_bodies(feet_names, preserve_order=True)
        
        feet_contact_forces = contact_sensor.data.net_forces_w[:, env._contact_sensor_feet_ids, :]
        feet_contact = torch.norm(feet_contact_forces, dim=-1) > threshold
        return feet_contact

    if old:
        contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
        
        if not hasattr(env, '_contact_sensor_feet_ids'):
            env._contact_sensor_feet_ids, _ = contact_sensor.find_bodies(feet_names, preserve_order=True)
        
        feet_contact_forces = contact_sensor.data.net_forces_w[:, env._contact_sensor_feet_ids, :]
        return feet_contact_forces.reshape(feet_contact_forces.shape[0], -1)

    else:
        command = env.command_manager.get_term(command_name)
        q_hw = quat_inv(yaw_quat(command.robot_anchor_quat_w))  # world -> anchorHeading

        contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

        if not hasattr(env, "_contact_sensor_feet_ids"):
            env._contact_sensor_feet_ids, _ = contact_sensor.find_bodies(feet_names, preserve_order=True)

        f_w = contact_sensor.data.net_forces_w[:, env._contact_sensor_feet_ids, :]  # (N, F, 3)

        # apply quaternion rotation batched over feet
        N, F, _ = f_w.shape
        q_hw_expand = q_hw[:, None, :].expand(N, F, 4)

        f_h = quat_apply(q_hw_expand.reshape(-1, 4), f_w.reshape(-1, 3)).view(N, F, 3)
        return f_h.reshape(N, -1)

def motion_obj_pos_rel_all(env: "ManagerBasedRLEnv", command_name: str, add_anchor_offset: bool = False) -> torch.Tensor:
    command: "ObjectMotionCommandContinuous" = env.command_manager.get_term(command_name)

    short_pos_w = command.motion_obj_pos_seq
    long_pos_w  = command._motion_obj_long_command_pos

    base_pos_w = short_pos_w[:, 0, :]  # (B,3)

    use_off = bool(add_anchor_offset) and bool(command.cfg.randomize_anchor_offset)

    # --- anchor quat selection with skip_robot_pose (only when use_off) ---
    if use_off:
        # skip이면 prev anchor quat 사용
        q_anchor_base_w = torch.where(
            command.skip_robot_pose.unsqueeze(-1),
            command._prev_robot_anchor_quat_w,
            command.robot_anchor_quat_w,
        )
        q_anchor_w = quat_mul_norm(q_anchor_base_w, command.anchor_offset_rot, w_last=False)
    else:
        q_anchor_w = command.robot_anchor_quat_w

    q_w2h = quat_inv(yaw_quat(q_anchor_w))  # (B,4)

    B, Ts, _ = short_pos_w.shape
    dpos_h_s = quat_apply(
        q_w2h.repeat_interleave(Ts - 1, 0),
        (short_pos_w[:, 1:, :] - base_pos_w[:, None, :]).reshape(-1, 3),
    ).view(B, Ts - 1, 3)

    B, Tl, _ = long_pos_w.shape
    dpos_h_l = quat_apply(
        q_w2h.repeat_interleave(Tl, 0),
        (long_pos_w - base_pos_w[:, None, :]).reshape(-1, 3),
    ).view(B, Tl, 3)

    return torch.cat([dpos_h_s, dpos_h_l], dim=1).reshape(command.num_envs, -1)

# def motion_obj_pos_rel_all(env: "ManagerBasedRLEnv", command_name: str, add_anchor_offset: bool = False) -> torch.Tensor:
#     command: "ObjectMotionCommandContinuous" = env.command_manager.get_term(command_name)

#     short_pos_w = command.motion_obj_pos_seq
#     long_pos_w  = command._motion_obj_long_command_pos

#     base_pos_w = short_pos_w[:, 0, :]  # (B,3)

#     use_off = bool(add_anchor_offset) and bool(command.cfg.randomize_anchor_offset)
#     q_anchor_w = quat_mul_norm(command.robot_anchor_quat_w, command.anchor_offset_rot, w_last=False) if use_off else command.robot_anchor_quat_w
#     q_w2h = quat_inv(yaw_quat(q_anchor_w))  # (B,4)

#     B, Ts, _ = short_pos_w.shape
#     dpos_h_s = quat_apply(q_w2h.repeat_interleave(Ts - 1, 0), (short_pos_w[:, 1:, :] - base_pos_w[:, None, :]).reshape(-1, 3)).view(B, Ts - 1, 3)

#     B, Tl, _ = long_pos_w.shape
#     dpos_h_l = quat_apply(q_w2h.repeat_interleave(Tl, 0), (long_pos_w - base_pos_w[:, None, :]).reshape(-1, 3)).view(B, Tl, 3)

#     return torch.cat([dpos_h_s, dpos_h_l], dim=1).reshape(command.num_envs, -1)

def motion_obj_ori_rel_all(env: "ManagerBasedRLEnv", command_name: str, add_anchor_offset: bool = False) -> torch.Tensor:
    command: "ObjectMotionCommandContinuous" = env.command_manager.get_term(command_name)

    short_rot_w = command.motion_obj_rot_seq
    long_rot_w  = command._motion_obj_long_command_rot
    if command.cfg.bug_fix:
        mask = (~command.generated_traj_env_mask).reshape(-1, *([1] * (long_rot_w.ndim - 1)))
        long_rot_w = torch.where(mask, long_rot_w[..., [3,0,1,2]], long_rot_w)

    use_off = bool(add_anchor_offset) and bool(command.cfg.randomize_anchor_offset)

    # --- anchor quat selection with skip_robot_pose (only when use_off) ---
    if use_off:
        q_anchor_base_w = torch.where(
            command.skip_robot_pose.unsqueeze(-1),
            command._prev_robot_anchor_quat_w,
            command.robot_anchor_quat_w,
        )
        q_anchor_w = quat_mul_norm(q_anchor_base_w, command.anchor_offset_rot, w_last=False)
    else:
        q_anchor_w = command.robot_anchor_quat_w

    q_w2h = quat_inv(yaw_quat(q_anchor_w))  # (B,4)

    # base quat in heading frame
    q0_h = quat_mul_norm(q_w2h, short_rot_w[:, 0, :], w_last=False)  # (B,4)
    q0_h_inv = quat_inv(q0_h)

    B, Ts, _ = short_rot_w.shape
    qt_h_s = quat_mul_norm(
        q_w2h[:, None, :].expand(B, Ts - 1, 4).reshape(-1, 4),
        short_rot_w[:, 1:, :].reshape(-1, 4),
        w_last=False,
    ).view(B, Ts - 1, 4)
    dq_h_s = quat_mul_norm(
        q0_h_inv[:, None, :].expand(B, Ts - 1, 4).reshape(-1, 4),
        qt_h_s.reshape(-1, 4),
        w_last=False,
    ).view(B, Ts - 1, 4)

    B, Tl, _ = long_rot_w.shape
    qt_h_l = quat_mul_norm(
        q_w2h[:, None, :].expand(B, Tl, 4).reshape(-1, 4),
        long_rot_w.reshape(-1, 4),
        w_last=False,
    ).view(B, Tl, 4)
    dq_h_l = quat_mul_norm(
        q0_h_inv[:, None, :].expand(B, Tl, 4).reshape(-1, 4),
        qt_h_l.reshape(-1, 4),
        w_last=False,
    ).view(B, Tl, 4)

    dq = torch.cat([dq_h_s, dq_h_l], dim=1)  # (B, Ts-1+Tl, 4)
    mat = matrix_from_quat(dq)
    return mat[..., :2].reshape(command.num_envs, -1)

def robot_obj_pos_b_old(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    pos, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w, 
        command.robot_anchor_quat_w,
        command.robot_obj_pos,
        command.robot_obj_rot
    )
    return pos.reshape(env.num_envs, -1)

def robot_obj_ori_b_old(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    _, ori = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.robot_obj_pos,
        command.robot_obj_rot,
    )
    mat = matrix_from_quat(ori)
    return mat[..., :2].reshape(command.num_envs, -1)

def robot_obj_lin_vel_b_old(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    v_w = command.robot_obj_lin_vel  # [N,H,3] or [N,3]
    R_bw = matrix_from_quat(quat_inv(command.robot_anchor_quat_w))  # [N,3,3]
    
    if v_w.dim() == 2:  # [N,3] -> [N,1,3]
        v_b = torch.bmm(R_bw, v_w.unsqueeze(-1)).squeeze(-1)
    else:               # [N,H,3] -> [N,H,3]
        N, H, _ = v_w.shape
        v_w_flat  = v_w.reshape(N*H, 3)
        R_bw_flat = R_bw.unsqueeze(1).expand(N, H, 3, 3).reshape(N*H, 3, 3)
        v_b = torch.bmm(R_bw_flat, v_w_flat.unsqueeze(-1)).squeeze(-1).reshape(N, -1)
    return v_b

def robot_obj_ang_vel_b_old(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    w_w = command.robot_obj_ang_vel
    R_bw = matrix_from_quat(quat_inv(command.robot_anchor_quat_w))  # [N,3,3]

    if w_w.dim() == 2:  # [N,3] -> [N,1,3]
        w_b = torch.bmm(R_bw, w_w.unsqueeze(-1)).squeeze(-1)
    else:               # [N,H,3] -> [N,H,3]
        N, H, _ = w_w.shape
        w_w_flat  = w_w.reshape(N*H, 3)
        R_bw_flat = R_bw.unsqueeze(1).expand(N, H, 3, 3).reshape(N*H, 3, 3)
        w_b = torch.bmm(R_bw_flat, w_w_flat.unsqueeze(-1)).squeeze(-1).reshape(N, -1)
    return w_b

def motion_obj_pos_b_seq_old(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    pos, _ = subtract_frame_transforms_batch(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.motion_obj_pos_seq,
        command.motion_obj_rot_seq,
    )

    return pos.reshape(env.num_envs, -1)

def motion_obj_ori_b_seq_old(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)

    _, ori = subtract_frame_transforms_batch(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.motion_obj_pos_seq,
        command.motion_obj_rot_seq,
    )
    mat = matrix_from_quat(ori)  # [N,H,3,3] or [N,3,3]
    return mat[..., :2].reshape(command.num_envs, -1)

def motion_obj_lin_vel_b_seq_old(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    v_w = command.motion_obj_lin_vel_seq  # [N,H,3] or [N,3]
    R_bw = matrix_from_quat(quat_inv(command.robot_anchor_quat_w))  # [N,3,3]
    
    if v_w.dim() == 2:  # [N,3] -> [N,1,3]
        v_b = torch.bmm(R_bw, v_w.unsqueeze(-1)).squeeze(-1)
    else:               # [N,H,3] -> [N,H,3]
        N, H, _ = v_w.shape
        v_w_flat  = v_w.reshape(N*H, 3)
        R_bw_flat = R_bw.unsqueeze(1).expand(N, H, 3, 3).reshape(N*H, 3, 3)
        v_b = torch.bmm(R_bw_flat, v_w_flat.unsqueeze(-1)).squeeze(-1).reshape(N, -1)
    return v_b

def motion_obj_ang_vel_b_seq_old(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    w_w = command.motion_obj_ang_vel_seq
    R_bw = matrix_from_quat(quat_inv(command.robot_anchor_quat_w))  # [N,3,3]

    if w_w.dim() == 2:  # [N,3] -> [N,1,3]
        w_b = torch.bmm(R_bw, w_w.unsqueeze(-1)).squeeze(-1)
    else:               # [N,H,3] -> [N,H,3]
        N, H, _ = w_w.shape
        w_w_flat  = w_w.reshape(N*H, 3)
        R_bw_flat = R_bw.unsqueeze(1).expand(N, H, 3, 3).reshape(N*H, 3, 3)
        w_b = torch.bmm(R_bw_flat, w_w_flat.unsqueeze(-1)).squeeze(-1).reshape(N, -1)
    return w_b

def robot_obj_pos_b(env: ManagerBasedRLEnv, command_name: str, stoppable: bool = False, old=False, mirror=False) -> torch.Tensor:
    if not old:
        command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)

        q_rw_yaw = yaw_quat(command.robot_anchor_quat_w)
        pos, _ = subtract_frame_transforms(
            command.robot_anchor_pos_w, q_rw_yaw,
            command.robot_obj_pos, command.robot_obj_rot,
        )

        if stoppable:
            if not hasattr(env, "_prev_robot_obj_pos_b"):
                env._prev_robot_obj_pos_b = pos.clone()
            else:
                ts = command._curr_idx - command._start_idx
                freeze = (
                    command.obj_update_stop_mask &
                    (command.obj_update_stop_after_steps >= 0) &
                    (ts >= command.obj_update_stop_after_steps)
                )
                print(freeze[0])
                env._prev_robot_obj_pos_b[~freeze] = pos[~freeze]
                pos = torch.where(freeze.unsqueeze(-1), env._prev_robot_obj_pos_b, pos)
                print(pos[0])
        
        if mirror:
            pos_m = pos.clone()
            pos_m[...,1] = -pos_m[...,1]
            return pos_m.reshape(env.num_envs, -1)

        return pos.reshape(env.num_envs, -1)
    else:
        asset: RigidObject = env.scene["object"]
        return asset.data.root_pos_w - env.scene.env_origins

def robot_obj_ori_b(
    env: ManagerBasedRLEnv,
    command_name: str,
    stoppable: bool = False,
    old: bool = False,
    mirror: bool = False,
) -> torch.Tensor:
    if old:
        asset: RigidObject = env.scene["object"]
        # old 경로도 mat로 통일하고 싶으면 여기서도 mat로 변환해서 반환해야 함.
        # 현재는 quat 반환이므로, old=True는 디버그 전용이 아니면 비추.
        return asset.data.root_quat_w

    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)

    q_rw_yaw = yaw_quat(command.robot_anchor_quat_w)
    _, ori_h = subtract_frame_transforms(
        command.robot_anchor_pos_w, q_rw_yaw,
        command.robot_obj_pos, command.robot_obj_rot,
    )  # ori in HEADING frame (quat)

    R = matrix_from_quat(ori_h)  # (N,3,3)

    if mirror:
        S = R.new_zeros((3, 3))
        S[0, 0] = 1.0
        S[1, 1] = -1.0
        S[2, 2] = 1.0
        R = S @ R @ S   # SRS in heading frame (stays in SO(3))

    mat = R[..., :2]  # (N,3,2)  <-- 항상 동일 포맷

    if stoppable:
        if not hasattr(env, "_prev_robot_obj_ori_b"):
            env._prev_robot_obj_ori_b = mat.clone()
        else:
            ts = command._curr_idx - command._start_idx
            freeze = (
                command.obj_update_stop_mask
                & (command.obj_update_stop_after_steps >= 0)
                & (ts >= command.obj_update_stop_after_steps)
            )
            env._prev_robot_obj_ori_b[~freeze] = mat[~freeze]
            mat = torch.where(freeze.view(-1, 1, 1), env._prev_robot_obj_ori_b, mat)

    return mat.reshape(env.num_envs, -1)

def robot_obj_lin_vel_b(
    env: ManagerBasedRLEnv,
    command_name: str,
    old: bool = False,
    mirror: bool = False,
) -> torch.Tensor:
    if old:
        asset: RigidObject = env.scene["object"]
        return asset.data.root_lin_vel_w.reshape(env.num_envs, -1)

    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    v_w = command.robot_obj_lin_vel  # (N,H,3) or (N,3)
    q_wr = quat_inv(yaw_quat(command.robot_anchor_quat_w))  # world -> robotHeading

    if v_w.dim() == 2:  # (N,3)
        v_h = quat_apply(q_wr, v_w)  # heading frame
        if mirror:
            v_h = v_h.clone()
            v_h[..., 1] = -v_h[..., 1]  # VECTOR mirror
        return v_h.reshape(env.num_envs, -1)

    # (N,H,3)
    N, H, _ = v_w.shape
    q_wr_expand = q_wr.view(N, 1, 4).expand(N, H, 4)
    v_h = quat_apply(q_wr_expand.reshape(-1, 4), v_w.reshape(-1, 3)).view(N, H, 3)
    if mirror:
        v_h = v_h.clone()
        v_h[..., 1] = -v_h[..., 1]  # VECTOR mirror
    return v_h.reshape(N, -1)

def robot_obj_ang_vel_b(
    env: ManagerBasedRLEnv,
    command_name: str,
    old: bool = False,
    mirror: bool = False,
) -> torch.Tensor:
    if old:
        asset: RigidObject = env.scene["object"]
        return asset.data.root_ang_vel_w.reshape(env.num_envs, -1)

    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    w_w = command.robot_obj_ang_vel  # (N,H,3) or (N,3)
    q_wr = quat_inv(yaw_quat(command.robot_anchor_quat_w))  # world -> robotHeading

    if w_w.dim() == 2:  # (N,3)
        w_h = quat_apply(q_wr, w_w)  # heading frame
        if mirror:
            w_h = w_h.clone()
            w_h[..., 0] = -w_h[..., 0]  # PSEUDOVECTOR mirror
            w_h[..., 2] = -w_h[..., 2]
        return w_h.reshape(env.num_envs, -1)

    # (N,H,3)
    N, H, _ = w_w.shape
    q_wr_expand = q_wr.view(N, 1, 4).expand(N, H, 4)
    w_h = quat_apply(q_wr_expand.reshape(-1, 4), w_w.reshape(-1, 3)).view(N, H, 3)
    if mirror:
        w_h = w_h.clone()
        w_h[..., 0] = -w_h[..., 0]  # PSEUDOVECTOR mirror
        w_h[..., 2] = -w_h[..., 2]
    return w_h.reshape(N, -1)


def motion_obj_pos_b_seq(env: ManagerBasedRLEnv, command_name: str, long=False) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    q_rw_yaw = yaw_quat(command.robot_anchor_quat_w)
    pos, _ = subtract_frame_transforms_batch(
        command.robot_anchor_pos_w,
        q_rw_yaw,
        command.motion_obj_pos_seq if not long else command._motion_obj_long_command_pos,
        command.motion_obj_rot_seq if not long else command._motion_obj_long_command_rot,
    )
    return pos.reshape(env.num_envs, -1)

def motion_obj_ori_b_seq(env: ManagerBasedRLEnv, command_name: str, long=False) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    q_rw_yaw = yaw_quat(command.robot_anchor_quat_w)
    _, ori = subtract_frame_transforms_batch(
        command.robot_anchor_pos_w,
        q_rw_yaw,
        command.motion_obj_pos_seq if not long else command._motion_obj_long_command_pos,
        command.motion_obj_rot_seq if not long else command._motion_obj_long_command_rot,
    )
    mat = matrix_from_quat(ori)
    return mat[..., :2].reshape(command.num_envs, -1)

def motion_obj_lin_vel_b_seq(env: ManagerBasedRLEnv, command_name: str, long=False) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    v_w = command.motion_obj_lin_vel_seq if not long else command._motion_obj_long_command_lin_vel
    # [N,H,3] or [N,3]
    q_wr = quat_inv(yaw_quat(command.robot_anchor_quat_w))  # world -> robotHeading

    if v_w.dim() == 2:  # [N,3]
        return quat_apply(q_wr, v_w)
    else:               # [N,H,3]
        N, H, _ = v_w.shape
        q_wr_expand = q_wr.view(N, 1, 4).expand(N, H, 4)
        v_b = quat_apply(q_wr_expand.reshape(-1, 4), v_w.reshape(-1, 3)).view(N, H, 3)
        return v_b.reshape(N, -1)

def motion_obj_ang_vel_b_seq(env: ManagerBasedRLEnv, command_name: str, long=False) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    w_w = command.motion_obj_ang_vel_seq if not long else command._motion_obj_long_command_ang_vel
    q_wr = quat_inv(yaw_quat(command.robot_anchor_quat_w))  # world -> robotHeading

    if w_w.dim() == 2:  # [N,3]
        return quat_apply(q_wr, w_w)
    else:               # [N,H,3]
        N, H, _ = w_w.shape
        q_wr_expand = q_wr.view(N, 1, 4).expand(N, H, 4)
        w_b = quat_apply(q_wr_expand.reshape(-1, 4), w_w.reshape(-1, 3)).view(N, H, 3)
        return w_b.reshape(N, -1)

def robot_smplx_contact(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    return command.robot_smplx_contact

def motion_smplx_contact_seq(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    return command.motion_smplx_contact_seq.reshape(env.num_envs, -1)

def robot_body_sdf(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    return command.robot_body_sdf

def motion_body_sdf_seq(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    return (command.motion_body_sdf_seq - command.robot_body_sdf.unsqueeze(1).expand(-1, command.H, -1)).reshape(env.num_envs, -1)

def robot_mesh_points_b(env, command_name: str, add_anchor_offset: bool = False, stoppable: bool = False) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)

    command._ensure_extend_computed()
    use_off = bool(add_anchor_offset) and bool(command.cfg.randomize_anchor_offset)
    q_anchor_w = quat_mul_norm(command.robot_anchor_quat_w, command.anchor_offset_rot, w_last=False) if use_off else command.robot_anchor_quat_w
    anchor_pos_w = command.robot_anchor_pos_w + quat_apply(command.robot_anchor_quat_w, command.anchor_offset_pos) if use_off else command.robot_anchor_pos_w

    q_world_to_heading = quat_inv(yaw_quat(q_anchor_w))                   # [B,4]
    mesh_pts_w = command._robot_mesh_points_w                             # [B,N,3]
    rel_pts_w = mesh_pts_w - anchor_pos_w[:, None, :]                     # [B,N,3]
    B, N, _ = rel_pts_w.shape

    robot_mesh_points_b = quat_apply(q_world_to_heading.repeat_interleave(N, 0), rel_pts_w.reshape(-1, 3)).view(B, N, 3)
    if stoppable:
        if not hasattr(env, "_prev_robot_mesh_points_b"):
            env._prev_robot_mesh_points_b = robot_mesh_points_b.clone()
        else:
            ts = command._curr_idx - command._start_idx
            freeze = (
                command.obj_update_stop_mask
                & (command.obj_update_stop_after_steps >= 0)
                & (ts >= command.obj_update_stop_after_steps)
            )  # [B] bool

            if freeze.any():
                idx = torch.nonzero(freeze).flatten()[:20].tolist()
                print(f"FREEZE env idx (<=20): {idx}")

            env._prev_robot_mesh_points_b[~freeze] = robot_mesh_points_b[~freeze]
            robot_mesh_points_b = torch.where(
                freeze[:, None, None],
                env._prev_robot_mesh_points_b,
                robot_mesh_points_b,
            )
    return robot_mesh_points_b


# def robot_mesh_points_b(env, command_name: str) -> torch.Tensor:
#     # command
#     command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)

#     # world → heading frame quaternion
#     q_yaw_w = yaw_quat(command.robot_anchor_quat_w)      # [B, 4]
#     q_world_to_heading = quat_inv(q_yaw_w)           # [B, 4]

#     # mesh points in world frame
#     mesh_pts_w = command._robot_mesh_points_w            # [B, N, 3]

#     # translate to robot anchor frame
#     anchor_pos_w = command.robot_anchor_pos_w             # [B, 3]
#     rel_pts_w = mesh_pts_w - anchor_pos_w[:, None, :] # [B, N, 3]

#     # prepare quaternions for quat_apply
#     B, N, _ = rel_pts_w.shape
#     q_flat = q_world_to_heading.repeat_interleave(N, dim=0)  # [B*N, 4]
#     pts_flat = rel_pts_w.reshape(-1, 3)                       # [B*N, 3]

#     # rotate
#     mesh_pts_h = quat_apply(q_flat, pts_flat).view(B, N, 3)  # [B, N, 3]

#     return mesh_pts_h

def motion_mesh_points_b(env, command_name: str, add_anchor_offset: bool=False) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)

    use_off = bool(add_anchor_offset) and bool(command.cfg.randomize_anchor_offset)
    q_anchor_w = quat_mul_norm(command.robot_anchor_quat_w, command.anchor_offset_rot, w_last=False) if use_off else command.robot_anchor_quat_w
    anchor_pos_w = command.robot_anchor_pos_w + quat_apply(command.robot_anchor_quat_w, command.anchor_offset_pos) if use_off else command.robot_anchor_pos_w

    q_world_to_heading = quat_inv(yaw_quat(q_anchor_w))                      # [B,4]
    mesh_pts_w = command._motion_mesh_points_w                               # [B,N,3]
    rel_pts_w = mesh_pts_w - anchor_pos_w[:, None, :]                        # [B,N,3]
    B, N, _ = rel_pts_w.shape
    mesh_pts_h = quat_apply(q_world_to_heading.repeat_interleave(N, 0), rel_pts_w.reshape(-1, 3)).view(B, N, 3)
    return mesh_pts_h


# def motion_mesh_points_b(env, command_name: str, add_anchor_offset: bool=False) -> torch.Tensor:
#     # command
#     command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)

#     # world → heading frame quaternion
#     q_yaw_w = yaw_quat(command.robot_anchor_quat_w)      # [B, 4]
#     q_world_to_heading = quat_inv(q_yaw_w)           # [B, 4]

#     # mesh points in world frame
#     # mesh_pts_w = command._robot_mesh_points_w            # [B, N, 3]
#     mesh_pts_w = command._motion_mesh_points_w

#     # translate to robot anchor frame
#     anchor_pos_w = command.robot_anchor_pos_w             # [B, 3]
#     rel_pts_w = mesh_pts_w - anchor_pos_w[:, None, :] # [B, N, 3]

#     # prepare quaternions for quat_apply
#     B, N, _ = rel_pts_w.shape
#     q_flat = q_world_to_heading.repeat_interleave(N, dim=0)  # [B*N, 4]
#     pts_flat = rel_pts_w.reshape(-1, 3)                       # [B*N, 3]

#     # rotate
#     mesh_pts_h = quat_apply(q_flat, pts_flat).view(B, N, 3)  # [B, N, 3]

#     return mesh_pts_h

def robot_obj_pos_diff_b(env, command_name: str, add_anchor_offset: bool=False, stoppable: bool = False) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    command._ensure_extend_computed()

    if not command.cfg.randomize_anchor_offset or not add_anchor_offset:
        out = command._robot_obj_pos_diff_b.reshape(env.num_envs, -1)
    else:
        out = command._robot_obj_pos_diff_b_shifted.reshape(env.num_envs, -1)

    if not stoppable:
        return out

    ts = command._curr_idx - command._start_idx
    freeze = (
        command.obj_update_stop_mask
        & (command.obj_update_stop_after_steps >= 0)
        & (ts >= command.obj_update_stop_after_steps)
    )

    zeros = torch.zeros_like(out)

    if not torch.is_tensor(freeze) or freeze.ndim == 0:
        return zeros if bool(freeze) else out

    assert freeze.shape[0] == env.num_envs, f"freeze shape {freeze.shape} vs num_envs {env.num_envs}"
    return torch.where(freeze[:, None], zeros, out)

def robot_obj_rot_diff_b(env, command_name: str) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    mat = matrix_from_quat(command._robot_obj_rot_diff_b.reshape(env.num_envs, -1))
    return mat[..., :2].reshape(env.num_envs, -1)

def robot_obj_surface_points_pos(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    return command.robot_obj_surface_points_pos.reshape(env.num_envs, -1)

def motion_obj_surface_points_pos_seq(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    return (command.motion_obj_surface_points_pos_seq - command.robot_obj_surface_points_pos.unsqueeze(1).expand(-1, command.H, -1, -1)).reshape(env.num_envs, -1)

def hand_contact_forces(env: ManagerBasedRLEnv,                
                        sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"), 
                        hand_names: str | list[str] = ".*_hand_*_link",
                        ) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    
    if not hasattr(env, '_contact_sensor_hand_ids'):
        env._contact_sensor_hand_ids, _ = contact_sensor.find_bodies(hand_names, preserve_order=True)
    
    hand_contact_forces = contact_sensor.data.net_forces_w[:, env._contact_sensor_hand_ids, :]
    return hand_contact_forces.reshape(hand_contact_forces.shape[0], -1)

def wrist_ft_wrenches(env: ManagerBasedRLEnv, 
                      wrist_names: str | list[str] = ".*_wrist_yaw_link",
                      asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                      ) -> torch.Tensor:
    """Incoming spatial wrench on bodies of an articulation in the simulation world frame.

    This is the 6-D wrench (force and torque) applied to the body link by the incoming joint force.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    if not hasattr(env, '_wrist_ids'):
        env._wrist_ids, _ = asset.find_bodies(wrist_names, preserve_order=True)

    # obtain the link incoming forces in world frame
    body_incoming_joint_wrench_b = asset.data.body_incoming_joint_wrench_b[:, env._wrist_ids]
    return body_incoming_joint_wrench_b.view(env.num_envs, -1)

def bps_code(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    return command._bps.reshape(command.num_envs, -1)

def obj_material_props(env: ManagerBasedRLEnv,
                       asset_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    if not hasattr(env, '_object_material_props'):
        asset : RigidObject = env.scene[asset_cfg.name]
        env._object_material_props = asset.root_physx_view.get_material_properties()[:,0,:].to(device=env.device)
        env._object_masses = asset.root_physx_view.get_masses().to(env.device)
    # print(env._object_material_props)
    return torch.cat([env._object_masses, env._object_material_props.reshape(env.num_envs, -1)], dim=-1)

def robot_contact_mask(env: ManagerBasedRLEnv, 
                       command_name: str,) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    return command.robot_contact

def motion_contact_diff(env: ManagerBasedRLEnv, 
                        command_name: str,) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    gt_contact = command.gt_contact_masks  # bool or 0/1
    gt_contact = gt_contact.float()
    on_contact = command.robot_contact.float()

    return (gt_contact - on_contact)*gt_contact

def motion_contact_vec_diff_b(env: ManagerBasedRLEnv, command_name: str,) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    robot_body_to_obj_mesh_b = command.robot_body_to_obj_mesh_b.unsqueeze(1).expand(-1, command.H, -1, -1)
    return (command.motion_body_to_obj_mesh_seq_b - robot_body_to_obj_mesh_b).reshape(env.num_envs, -1)

def motion_contact_vec_diff_b_old(env: ManagerBasedRLEnv, command_name: str,) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    robot_body_to_obj_mesh_b = command.robot_body_to_obj_mesh_b_old.unsqueeze(1).expand(-1, command.H, -1, -1)
    return (command.motion_body_to_obj_mesh_seq_b - robot_body_to_obj_mesh_b).reshape(env.num_envs, -1)

def robot_contact_vec_b(env: ManagerBasedRLEnv, command_name: str,) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    return command.robot_body_to_obj_mesh_b.reshape(env.num_envs, -1)

def about_to_contact(env: ManagerBasedRLEnv, command_name: str,) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    # print(command.about_to_contact[:10])
    return command.about_to_contact.float()

def virtual_force_ratio(env: ManagerBasedRLEnv, command_name: str,) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    return command._vf_ratio.reshape(env.num_envs, -1)
    # return torch.full((env.num_envs, 1), 0.2, device=env.device)

def robot_contact_forces_old(env: ManagerBasedRLEnv, command_name: str,) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    return command.robot_contact_forces.reshape(env.num_envs, -1)

def robot_contact_forces(env: ManagerBasedRLEnv,                
                         sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
                         command_name: str = 'motion',
                         max_force: float = 20.,
                         old : bool = False
                        #  max_force: float = 100000000.
                        #  max_
                         ) -> torch.Tensor:
    # TODO rename this with _b
    if not old:
        contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
        command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
        robot_contact_forces = contact_sensor.data.net_forces_w

        # rotate force vectors into anchor frame

        contact_forces_b = torch.clamp(quat_apply(
            quat_inv(command.robot_anchor_quat_w)[:, None, :].expand(-1, robot_contact_forces.shape[1], -1),
            robot_contact_forces
        ).reshape(env.num_envs, -1), max=max_force, min=-max_force)
        
        return contact_forces_b

    else:
        command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
        return command.robot_contact_forces.reshape(env.num_envs, -1)

def contact_lost_counter(env: ManagerBasedRLEnv, command_name: str,) -> torch.Tensor:
    command: ObjectMotionCommandContinuous = env.command_manager.get_term(command_name)
    return command.contact_lost_counter.float()

# only heading
def motion_body_rel_pos_w(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    c: MotionCommandContinuous = env.command_manager.get_term(command_name)
    idx = c._tracked_body_ids  # 모션 extend 인덱스 → 로봇 body 순서와 일치
    # (motion − robot) in world
    dpos_w = c.motion_body_pos_w_extend[:, idx, :] - c.robot_body_pos_w  # (N,B,3)
    # heading-정규화: rotate by inv(heading(robot_anchor))
    h = yaw_quat(c.robot_anchor_quat_w)                  # (N,4)
    dpos_h = quat_apply(quat_inv(h)[:, None, :], dpos_w) # (N,B,3)
    return dpos_h.reshape(env.num_envs, -1)

def motion_body_rel_ori_w(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    c: MotionCommandContinuous = env.command_manager.get_term(command_name)
    idx = c._tracked_body_ids
    # 상대회전 (world): q_err = q_m ⊗ q_r^{-1}
    q_err = quat_mul(c.motion_body_quat_w_extend[:, idx, :], quat_inv(c.robot_body_quat_w))  # (N,B,4)
    # basis change to heading frame: q_h = h^{-1} ⊗ q_err ⊗ h
    h = yaw_quat(c.robot_anchor_quat_w)                        # (N,4)
    q_h = quat_mul(quat_mul(quat_inv(h)[:, None, :], q_err), h[:, None, :])  # (N,B,4)
    # (원래 함수가 4D quat를 반환하던 형태를 유지)
    return q_h.reshape(env.num_envs, -1)

def motion_body_rel_lin_vel_w(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    c: MotionCommandContinuous = env.command_manager.get_term(command_name)
    idx = c._tracked_body_ids
    # (motion − robot) lin vel in world
    dv_w = c.motion_body_lin_vel_w_extend[:, idx, :] - c.robot_body_lin_vel_w  # (N,B,3)
    # heading-정규화
    h = yaw_quat(c.robot_anchor_quat_w)                      # (N,4)
    dv_h = quat_apply(quat_inv(h)[:, None, :], dv_w)         # (N,B,3)
    return dv_h.reshape(env.num_envs, -1)

def motion_body_rel_ang_vel_w(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    c: MotionCommandContinuous = env.command_manager.get_term(command_name)
    idx = c._tracked_body_ids
    # (motion − robot) ang vel in world
    dw_w = c.motion_body_ang_vel_w_extend[:, idx, :] - c.robot_body_ang_vel_w  # (N,B,3)
    # heading-정규화
    h = yaw_quat(c.robot_anchor_quat_w)                      # (N,4)
    dw_h = quat_apply(quat_inv(h)[:, None, :], dw_w)         # (N,B,3)
    return dw_h.reshape(env.num_envs, -1)


def joint_pos_rel_selected(
        env: ManagerBasedRLEnv,
        joint_ids : list[int],
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
    ) -> torch.Tensor:
    """The joint positions of the asset w.r.t. the default joint positions.

    Note: Only the joints configured in :attr:`asset_cfg.joint_ids` will have their positions returned.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.joint_pos[:, joint_ids] - asset.data.default_joint_pos[:, joint_ids]

def joint_pos_rel_selected_mirror(
    env: ManagerBasedRLEnv,
    joint_ids: list[int],
    mirror_ids: list[int] | None,
    permutation: list[int] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    assert permutation is not None
    assert mirror_ids is not None
    asset: Articulation = env.scene[asset_cfg.name]

    # relative positions for selected joints: [B, N]
    rel = asset.data.joint_pos[:, joint_ids] - asset.data.default_joint_pos[:, joint_ids]
    if mirror_ids is not None:
        rel[:, mirror_ids] = -rel[:, mirror_ids]
    
    if permutation is not None:
        rel = rel[:,permutation]

    return rel

def joint_vel_rel_selected(
        env: ManagerBasedRLEnv,
        joint_ids : list[int],
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
    ) -> torch.Tensor:
    """The joint velocities of the asset w.r.t. the default joint velocities.

    Note: Only the joints configured in :attr:`asset_cfg.joint_ids` will have their velocities returned.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.joint_vel[:, joint_ids] - asset.data.default_joint_vel[:, joint_ids]

def joint_vel_rel_selected_mirror(
    env: ManagerBasedRLEnv,
    joint_ids: list[int],
    mirror_ids: list[int] | None,
    permutation: list[int] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    assert permutation is not None
    assert mirror_ids is not None
    asset: Articulation = env.scene[asset_cfg.name]

    # relative positions for selected joints: [B, N]
    rel = asset.data.joint_vel[:, joint_ids] - asset.data.default_joint_vel[:, joint_ids]
    if mirror_ids is not None:
        rel[:, mirror_ids] = -rel[:, mirror_ids]
    
    if permutation is not None:
        rel = rel[:,permutation]

    return rel

def is_obj_env(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: MotionCommandContinuous = env.command_manager.get_term(command_name)
    return command.obj_env_mask.reshape(env.num_envs, -1).float() + command._is_large_env.reshape(env.num_envs, -1).float()


def is_update_stopped(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: MotionCommandContinuous = env.command_manager.get_term(command_name)
    return command.obj_update_stop_mask.reshape(env.num_envs, -1).float()