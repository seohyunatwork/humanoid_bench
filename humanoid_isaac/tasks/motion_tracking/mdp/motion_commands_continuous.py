from __future__ import annotations

import math
import numpy as np
import os
import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import DEFORMABLE_TARGET_MARKER_CFG
from isaaclab.utils import configclass
from humanoid_isaac.tasks.motion_tracking.reference_motion import MotionClipLoaderContinuous
import isaaclab.sim as sim_utils

from isaaclab.utils.math import (
    quat_apply,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    yaw_quat,
)
from humanoid_isaac.isaac_utils.rotations import (
    quat_mul_norm,
    quat_conjugate,
    quat_rotate,
    axis_angle_to_quaternion,
)

import json
from datetime import datetime
from collections import deque
if TYPE_CHECKING:
    from .motion_commands_cfg import MotionCommandContinuousCfg

class MotionCommandContinuous(CommandTerm):
    cfg: MotionCommandContinuousCfg

    class Counter:
        def __init__(self, num_envs, max_step, device):
            self.cnt = torch.zeros(num_envs, device=device, dtype=torch.int32)
            self.max_step = max_step
        
        def set(self, env_ids):
            self.cnt[env_ids] = self.max_step

        def reset(self, env_ids=None):
            if env_ids is None:
                self.cnt.zero_()
            else:
                self.cnt[env_ids] = 0
      
        def step(self):
            self.cnt.sub_(1)
            self.cnt.clamp_(min=0)

    def __init__(self, cfg: MotionCommandContinuousCfg, env: ManagerBasedRLEnv):
        self.H = max(1, int(cfg.motion_command_length))
        
        super().__init__(cfg, env)


        if self.cfg.eval_mode:
            # use motion not clip
            self.cfg.max_clip_seconds = 0
            
            # no adaptive sampling
            self.cfg.use_adaptive_sampling = False
            
            # print sampled motion keys
            self.cfg.verbose=True
            
            # no randomization
            self.cfg.pose_range = {}
            self.cfg.velocity_range = {}
            self.cfg.joint_position_range = (0.,0.)
            
            # ease threshold 
            self.cfg.threshold_low = 0.6
            self.cfg.use_curriculum_threshold = False

            self.eval_complete_keys = []
            self._eval_iter_cursor = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)

        self.robot: Articulation = env.scene[cfg.asset_name]

        self._body_ids, self._body_names = self.robot.find_bodies(
            cfg.body_names,
            preserve_order=True,
        )
        
        self._joint_ids, self._joint_names = self.robot.find_joints(
            cfg.joint_names,
            preserve_order=True,
        )
        
        self._joint_robot_id_to_motion = {jid: i for i, jid in enumerate(self._joint_ids)}
        
        self._retarget_joint_ids, self._retarget_joint_names = self.robot.find_joints(
            cfg.retargeted_joint_names,
            preserve_order=True,
        )
        self._retarget_ids_from_selected = [self.cfg.joint_names.index(ret) for ret in self.cfg.retargeted_joint_names]
        
        extend_body_names = [e_cfg['body_name'] for e_cfg in cfg.extend_config]
        extend_body_parent_names = [e_cfg['parent_name'] for e_cfg in cfg.extend_config]
        extend_body_pos = [e_cfg['pos'] for e_cfg in cfg.extend_config]
        extend_body_rot = [e_cfg['rot'] for e_cfg in cfg.extend_config]

        self._body_names_extend = self._body_names + extend_body_names
        
        self._additional_ids = list(range(len(self._body_names), len(self._body_names_extend)))
        # self._additional_ids = list(range(len(self.robot.body_names), len(self.robot.body_names) + len(extend_body_names)))
        self._motion_body_ids_extend = list(range(len(self._body_ids))) + self._additional_ids
        
        self._tracked_body_ids = [
            self._body_names_extend.index(i) 
            if i in self._body_names_extend else -1 # for lazy init
            for i in cfg.tracked_body_names
        ]

        self._tracked_body_ids_all = self._tracked_body_ids

        self.extend_body_parent_ids = torch.tensor(
            [self._body_names_extend.index(n) for n in extend_body_parent_names],
            dtype=torch.int32, device=self.device
        )
        
        self.extend_body_pos = torch.tensor(extend_body_pos, dtype=torch.float32, device=self.device)\
            .unsqueeze(0).repeat(self.num_envs, 1, 1)
        self.extend_body_rot = torch.tensor(extend_body_rot, dtype=torch.float32, device=self.device)\
            .unsqueeze(0).repeat(self.num_envs, 1, 1)
        # I have to see asap's code.. 

        self.robot_anchor_body_index = self.robot.body_names.index(cfg.anchor_body_name)
        self.motion_anchor_body_index = self.cfg.body_names.index(cfg.anchor_body_name)
        
        self._cliplib = MotionClipLoaderContinuous(
            motion_lib_cfg=self.cfg.motionlib_cfg, 
            device=self.device, 
            min_clip_s = self.cfg.min_clip_seconds,
            max_clip_s = self.cfg.max_clip_seconds,
        )

        self._sample_high = int(self._cliplib.sample_high)
        self._t_l = self.cfg.threshold_low
        self._t_h = self.cfg.threshold_high
        
        if len(self.cfg.completion_checkpoint_path) > 0:
            self._c_i = torch.tensor(np.load(self.cfg.completion_checkpoint_path), device=self.device, dtype=torch.float32)
            # E_i = torch.tensor(
            #     np.load(self.cfg.completion_checkpoint_path),
            #     device=self.device,
            #     dtype=torch.float32
            # )

            # # 안전장치 (0 이하 방지)
            # eps = 1e-8
            # E_i = torch.clamp(E_i, min=self._t_l + eps)

            # c_i = 1.0 + 9.0 * (
            #     torch.log(E_i / self._t_l) /
            #     math.log(self._t_h / self._t_l)
            # )

            # # clamp(min=1.0) 대응
            # self._c_i = torch.clamp(c_i, min=1.0)
            print("Loaded completion level checkpoitn from", self.cfg.completion_checkpoint_path)
        else:
            self._c_i = torch.full((self._sample_high,), 10.0, device=self.device)
            
        self._s_i = self._c_i.clone()

        
        self._sel_idx   = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)  # 선택된 전역 시작 bin
        self._curr_idx  = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)  # 현재 전역 프레임 index
        self._curr_idx -= 1
        self._start_idx   = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)  # 현재 시퀀스 시작 index
        self._end_idx   = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)  # 현재 시퀀스 종료 index
        
        self._motion_start = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._motion_end   = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)


        
        # self._update_E_s_all()  # initialize

        # ### NEW: per-env clip selection state
        self._base_idx    = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)  # into pooled arrays
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)

        self.relative_set = False
        
        
        self._joint_ids = torch.as_tensor(self._joint_ids, device=self.device, dtype=torch.long)
        self._retarget_joint_ids = torch.as_tensor(self._retarget_joint_ids, device=self.device, dtype=torch.long)
        self._tracked_body_ids = torch.as_tensor(self._tracked_body_ids, device=self.device, dtype=torch.long)
        self._body_ids = torch.as_tensor(self._body_ids, device=self.device, dtype=torch.long)

        self.J = len(self._joint_ids)
        self.Jr = len(self._retarget_joint_ids)
        
        
        self.last_update_timestamp = -10**9
        
        if not hasattr(self._env, "tracking_error_threshold"):
            # This is not used.
            self._env.tracking_error_threshold = torch.zeros(self.num_envs, device=self.device)
        if not hasattr(self._env, "_max_tracking_error"):
            self._env._max_tracking_error = torch.zeros(self.num_envs, device=self.device)

        self._dt = self._env.step_dt      
        self._n_occured_reclips = 0  

        self._init_metrics_buffer()
        
        Nx = len(extend_body_names)
        self.robot_body_pos_w_extend_only      = torch.zeros([self.num_envs, Nx, 3], device=self.device)
        self.robot_body_quat_w_extend_only     = torch.zeros([self.num_envs, Nx, 4], device=self.device)
        self.robot_body_lin_vel_w_extend_only  = torch.zeros([self.num_envs, Nx, 3], device=self.device)
        self.robot_body_ang_vel_w_extend_only  = torch.zeros([self.num_envs, Nx, 3], device=self.device)
        
        # initialize motion buffers
        self.motion_root_pos_seq      = torch.zeros([self.num_envs, self.H, 3], device=self.device)
        self.motion_root_rot_seq      = torch.zeros([self.num_envs, self.H, 4], device=self.device)
        self.motion_root_lin_vel_seq  = torch.zeros([self.num_envs, self.H, 3], device=self.device)
        self.motion_root_ang_vel_seq  = torch.zeros([self.num_envs, self.H, 3], device=self.device)
        # Anchor
        N_bx = len(self._body_names_extend)
        self.motion_anchor_pos_w_seq     = torch.zeros([self.num_envs, self.H, 3], device=self.device)
        self.motion_anchor_quat_w_seq    = torch.zeros([self.num_envs, self.H, 4], device=self.device)
        self.motion_anchor_lin_vel_w_seq = torch.zeros([self.num_envs, self.H, 3], device=self.device)
        self.motion_anchor_ang_vel_w_seq = torch.zeros([self.num_envs, self.H, 3], device=self.device)

        # Extended links
        self.motion_body_pos_w_extend_seq     = torch.zeros([self.num_envs, self.H, N_bx, 3], device=self.device)
        self.motion_body_quat_w_extend_seq    = torch.zeros([self.num_envs, self.H, N_bx, 4], device=self.device)
        self.motion_body_lin_vel_w_extend_seq = torch.zeros([self.num_envs, self.H, N_bx, 3], device=self.device)
        self.motion_body_ang_vel_w_extend_seq = torch.zeros([self.num_envs, self.H, N_bx, 3], device=self.device)
        
        self.motion_body_pos_relative_w_extend_seq = torch.zeros([self.num_envs, self.H, N_bx, 3], device=self.device)
        self.motion_body_quat_relative_w_extend_seq = torch.zeros([self.num_envs, self.H, N_bx, 4], device=self.device)
        self.motion_body_quat_relative_w_extend_seq[:, :, :, 0] = 1.0  # 유효 초기화
        
        # joints
        self.motion_joint_pos_seq = torch.zeros([self.num_envs, self.H, self.Jr], device=self.device)
        self.motion_joint_vel_seq = torch.zeros([self.num_envs, self.H, self.Jr], device=self.device)
        
        self._init_idx = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._need_update = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self._no_update_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._last_update_ci = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._updated_after_resample = False
        self._resampled = False
        
        self._motion_complete_buf = deque(maxlen=1000)
        # self._push_counter = MotionCommandContinuous.Counter(self.num_envs, self.cfg.recovery_steps, device=self.device)
        
        
    def _init_metrics_buffer(self):
        self.metrics["error_anchor_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_entropy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_prob"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["num_clips"] = self._sample_high * torch.ones(self.num_envs, device=self.device)
        self.metrics["completion_level"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["termination_threshold"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["joint_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["joint_acc"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["n_occured_reclips"] = torch.zeros(self.num_envs, device=self.device)

        if self.cfg.eval_mode:
            self._eval_idx = 0
            self._eval_metrics = {
                "n_frames": torch.tensor(0, dtype=torch.int64, device=self.device),
                "mpkpe_sum": torch.tensor(0.0, dtype=torch.float64, device=self.device),  # 누적: m 단위의 L2 pos err 합 (프레임×K 합)
                "mpkpe_cnt": torch.tensor(0, dtype=torch.int64, device=self.device),      # 누적: 프레임×K
                "mpjpe_sum": torch.tensor(0.0, dtype=torch.float64, device=self.device),  # 누적: rad 단위 joint abs err 합 (프레임×Jr 합)
                "mpjpe_cnt": torch.tensor(0, dtype=torch.int64, device=self.device),      # 누적: 프레임×Jr
                "vel_sum":   torch.tensor(0.0, dtype=torch.float64, device=self.device),  # 누적: m/s 합 (프레임 합)
                "vel_cnt":   torch.tensor(0, dtype=torch.int64, device=self.device),      # 누적: 프레임
                "yaw_sum":   torch.tensor(0.0, dtype=torch.float64, device=self.device),  # 누적: rad/s 합 (프레임 합)
                "yaw_cnt":   torch.tensor(0, dtype=torch.int64, device=self.device),
            }

            self._eval_motion_seen = torch.zeros(self._sample_high, dtype=torch.bool, device=self.device)
            self._eval_done_masks = torch.full((self.num_envs,), False, device=self.device)
            self._n_completed_motions = torch.tensor(0, dtype=torch.int64, device=self.device)


    @property
    def _E_i(self):
        if self.cfg.use_curriculum_threshold:
            return self._t_l * torch.exp((torch.clamp(self._c_i, min=1.0) - 1.0) / 9.0 * math.log(self._t_h / self._t_l))
        else:
            return torch.full((self._sample_high,), self._t_l, device=self.device)

    # def load_checkpoint(self, completion_level)
    #     self._c_i = torch.tensor(np.load(self.cfg.completion_checkpoint_path), device=self.device, dtype=torch.float32)

    @property
    def tracking_error_threshold(self):
        return self._E_i

    @property
    def _curr_rand_init_prob(self):
        return (self.cfg.randomized_init_prob[1]-self.cfg.randomized_init_prob[0]) \
                / (self.cfg.randomized_init_steps[1] - self.cfg.randomized_init_steps[0])\
                * self._env.common_step_counter + self.cfg.randomized_init_steps[0]

    @property
    def _mean_completion_rate(self):
        if len(self._motion_complete_buf) == 0:
            return 0.0
        return sum(self._motion_complete_buf) / len(self._motion_complete_buf)

    @property
    def _body_names_all(self):
        return self._body_names_extend
    
    # def _update_E_s_all(self, env_ids):
    #     if not self.cfg.use_adaptive_sampling:
    #         return
    #     sel_bins = self._sel_idx[env_ids].long() 
    #     s_easy = self._c_i[sel_bins]
    #     gt1 = (self._c_i[sel_bins] > 1.0)

    #     s_hard = torch.clamp(self._env._max_tracking_error[env_ids] / 0.15, 0.0, 1.0).pow(5.0)
    #     self._s_i[sel_bins] = torch.where(gt1, s_easy, s_hard)

    def get_curr_motion_keys(self):
        return self._cliplib.get_clip_keys(self._sel_idx)

    def _sample_clip(self, env_ids=None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.int32, device=self.device)

        if self.cfg.eval_mode:
            sel = self._eval_idx + torch.arange(0, len(env_ids), device=self.device)
            self._eval_idx += len(env_ids)
            if torch.any(sel>=self._sample_high):
                self._eval_done_masks[env_ids[sel>=self._sample_high]] = True
                sel %= self._sample_high
            
            prob = torch.full((self._sample_high,), 1 / self._sample_high, device=self.device)
        
        else:
            if self.cfg.use_adaptive_sampling:
                prob = self._c_i / self._c_i.sum()
            else:
                prob = torch.full((self._sample_high,),1/self._sample_high, device=self.device)
            sel = torch.multinomial(prob, num_samples=env_ids.numel(), replacement=True).to(torch.long)
            
            p = float(self.cfg.priortize_init_prob)
            if p > 0.0:
                # initialize with initial states of the motions.
                bern = torch.rand(env_ids.numel(), device=self.device) < p
                if bern.any():
                    choose_idx = torch.nonzero(bern, as_tuple=True)[0]   # (n,)
                    num_choose = choose_idx.numel()

                    # 현재 c_i 기준 내림차순 정렬 → clip 인덱스 순서
                    noise = torch.rand_like(self._c_i) * 1e-6   # 값 변화 거의 없음
                    perturbed = self._c_i + noise

                    sorted_bins = torch.argsort(perturbed, descending=True)
                    # sorted_bins = torch.argsort(self._c_i, descending=True)  # (num_clips,)
                    num_clips = sorted_bins.numel()

                    index_mod = torch.arange(num_choose, device=self.device) % num_clips
                    chosen_bins = sorted_bins[index_mod].to(self.device, dtype=sel.dtype)  # (n,)

                    # 각 env에 c_i 높은 순으로 반복 할당
                    sel[choose_idx] = chosen_bins
            
        # print("Selected", sel)
        if self.cfg.verbose:
            self._cliplib.print_sampled_motion_keys(sel)
        
        s_idx, e_idx, m_start, m_end = self._cliplib.map_discrete_index_to_range(sel)
        self._sel_idx[env_ids]      = sel
        self._curr_idx[env_ids]     = s_idx
        self._start_idx[env_ids] = s_idx
        self._end_idx[env_ids]      = e_idx
        self._motion_start[env_ids] = m_start
        self._motion_end[env_ids]   = m_end

        # threshold 메트릭/로그(원하면 유지) python -m torch.distributed.run --nnodes=1 --nproc_per_node=4 scripts/rsl_rl/train.py --task Tracking-Flat-G1-NewCmd-v0 --num_envs 16384  --headless env.commands.motion.motionlib_cfg.motion_file=/root/Humanoid-IsaacLab/humanoid/gmr/g1_dof29_processed_17k/KIT_3_crawl11_stageii.pkl --distributed
        H = -(prob * (prob + 1e-12).log()).sum()
        H_norm = H / math.log(float(self._sample_high))
        self.metrics["sampling_entropy"][:] = H_norm
        self.metrics["sampling_top1_prob"][:] = prob.max()
        self.metrics["completion_level"][:] = torch.mean(self._c_i)
        self.metrics["termination_threshold"][:] = torch.mean(self._E_i)
        self.metrics["num_clips"][:] = self._sample_high
        
        assert torch.all(self._motion_start <= self._sel_idx)
        assert torch.all(self._sel_idx <= self._motion_end)
        
        return sel

    def _compute_extend(self):
        """
        Compute pos, rot, lin_vel, ang_vel of extended bodies from parents (world frame).
        Uses xyzw quaternion convention.
        """
        # parents
        pid = self.extend_body_parent_ids  # (M,)
        p_pos  = self.robot_body_pos_w[:, pid]
        p_quat = self.robot_body_quat_w[:, pid]
        p_lin  = self.robot_body_lin_vel_w[:, pid]
        p_ang  = self.robot_body_ang_vel_w[:, pid]

        # local offsets (child-in-parent)
        r_local = self.extend_body_pos                      # (B, M, 3)
        q_local = self.extend_body_rot                      # (B, M, 4)  (xyzw)

        B, M, _ = r_local.shape

        # Rotate local offset to world: r_world = R_parent @ r_local
        r_world = quat_apply(p_quat.reshape(-1, 4), r_local.reshape(-1, 3)).view(B, M, 3)

        # Compose child world pose
        pos_ext  = p_pos + r_world
        quat_ext = quat_mul(p_quat.reshape(-1, 4), q_local.reshape(-1, 4)).view(B, M, 4)

        # Velocity propagation
        lin_ext = p_lin + torch.cross(p_ang, r_world, dim=-1)   # v_child = v_p + ω_p × (R_p r)
        ang_ext = p_ang                                         # ω_child = ω_parent

        self.robot_body_pos_w_extend_only      = pos_ext
        self.robot_body_quat_w_extend_only     = quat_ext
        self.robot_body_lin_vel_w_extend_only  = lin_ext
        self.robot_body_ang_vel_w_extend_only  = ang_ext
        if self._resampled and (not self._updated_after_resample):
            self._resampled = False
            self._updated_after_resample = True

        self.last_update_timestamp = self._env.common_step_counter

    @property
    def curr_tracking_error_threshold(self):
        return self.tracking_error_threshold[self._sel_idx]

    @property
    def robot_root_pos(self):
        return self.robot.data.body_pos_w[:, 0]

    @property
    def robot_root_rot(self):
        return self.robot.data.body_quat_w[:, 0]

    @property
    def robot_root_lin_vel(self):
        return self.robot.data.body_lin_vel_w[:, 0]

    @property
    def robot_root_ang_vel(self):
        return self.robot.data.body_ang_vel_w[:, 0]

    @property
    def robot_body_pos_w(self):
        return self.robot.data.body_pos_w[:, self._body_ids]

    @property
    def robot_body_quat_w(self):
        return self.robot.data.body_quat_w[:, self._body_ids]

    @property
    def robot_body_lin_vel_w(self):
        return self.robot.data.body_lin_vel_w[:, self._body_ids]

    @property
    def robot_body_ang_vel_w(self):
        return self.robot.data.body_ang_vel_w[:, self._body_ids]

    ######## extend #######
    # TODO: remove the original one and use extend instead
    @property
    def robot_body_pos_w_extend(self):
        if (self.last_update_timestamp != self._env.common_step_counter) or \
            (self._resampled and (not self._updated_after_resample)):
            self._compute_extend()
        return torch.cat([self.robot_body_pos_w, self.robot_body_pos_w_extend_only], dim=1)

    @property
    def robot_body_quat_w_extend(self):
        if (self.last_update_timestamp != self._env.common_step_counter) or \
            (self._resampled and (not self._updated_after_resample)):
            self._compute_extend()
        return torch.cat([self.robot_body_quat_w, self.robot_body_quat_w_extend_only], dim=1)

    @property
    def robot_body_lin_vel_w_extend(self):
        if (self.last_update_timestamp != self._env.common_step_counter) or \
            (self._resampled and (not self._updated_after_resample)):
            self._compute_extend()
        return torch.cat([self.robot_body_lin_vel_w, self.robot_body_lin_vel_w_extend_only], dim=1)

    @property
    def robot_body_ang_vel_w_extend(self):
        if (self.last_update_timestamp != self._env.common_step_counter) or \
            (self._resampled and (not self._updated_after_resample)):
            self._compute_extend()
        return torch.cat([self.robot_body_ang_vel_w, self.robot_body_ang_vel_w_extend_only], dim=1)
    ########################
    
    @property
    def robot_joint_pos(self):
        return torch.index_select(self.robot.data.joint_pos, 1, self._retarget_joint_ids)

    @property
    def robot_joint_vel(self):
        return torch.index_select(self.robot.data.joint_vel, 1, self._retarget_joint_ids)

    @property
    def robot_joint_pos_all(self):
        return self.robot_joint_pos

    @property
    def robot_joint_vel_all(self):
        return self.robot_joint_vel

    @property
    def robot_anchor_lin_vel_w(self):
        return self.robot.data.body_lin_vel_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_ang_vel_w(self):
        return self.robot.data.body_ang_vel_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_pos_w(self):
        return self.robot.data.body_pos_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self):
        return self.robot.data.body_quat_w[:, self.robot_anchor_body_index]


    @property
    def motion_anchor_pos_w(self):
        return self.motion_anchor_pos_w_seq[:, 0]

    @property
    def motion_anchor_quat_w(self):
        return self.motion_anchor_quat_w_seq[:, 0]

    @property
    def motion_anchor_lin_vel_w(self):
        return self.motion_anchor_lin_vel_w_seq[:, 0]

    @property
    def motion_anchor_ang_vel_w(self):
        return self.motion_anchor_ang_vel_w_seq[:, 0]

    @property
    def motion_root_pos(self):
        return self.motion_root_pos_seq[:, 0]

    @property
    def motion_root_rot(self):
        return self.motion_root_rot_seq[:, 0]

    @property
    def motion_root_lin_vel(self):
        return self.motion_root_lin_vel_seq[:, 0]

    @property
    def motion_root_ang_vel(self):
        return self.motion_root_ang_vel_seq[:, 0]

    @property
    def motion_joint_pos(self):
        return self.motion_joint_pos_seq[:, 0]

    @property
    def motion_joint_vel(self):
        return self.motion_joint_vel_seq[:, 0]

    @property
    def motion_joint_pos_all(self):
        return self.motion_joint_pos

    @property
    def motion_joint_vel_all(self):
        return self.motion_joint_vel
 
    @property
    def motion_body_pos_relative_w_extend(self):
        return self.motion_body_pos_relative_w_extend_seq[:, 0]
    
    @property
    def motion_body_quat_relative_w_extend(self):
        return self.motion_body_quat_relative_w_extend_seq[:, 0]
    
    @property
    def motion_body_lin_vel_w_extend(self):
        return self.motion_body_lin_vel_w_extend_seq[:,0]
    
    @property
    def motion_body_ang_vel_w_extend(self):
        return self.motion_body_ang_vel_w_extend_seq[:,0]
    
    @property
    def motion_body_pos_relative_w_all(self):
        return self.motion_body_pos_relative_w_extend
    
    @property
    def motion_body_quat_relative_w_all(self):
        return self.motion_body_quat_relative_w_extend
    
    @property
    def motion_body_lin_vel_w_all(self):
        return self.motion_body_lin_vel_w_extend
    
    @property
    def motion_body_ang_vel_w_all(self):
        return self.motion_body_ang_vel_w_extend
    
    @property
    def robot_body_pos_w_all(self):
        return self.robot_body_pos_w_extend
    
    @property
    def robot_body_quat_w_all(self):
        return self.robot_body_quat_w_extend

    @property
    def robot_body_lin_vel_w_all(self):
        return self.robot_body_lin_vel_w_extend

    @property
    def robot_body_ang_vel_w_all(self):
        return self.robot_body_ang_vel_w_extend
    
    @property
    def motion_body_pos_relative_w_all_seq(self):
        return self.motion_body_pos_relative_w_extend_seq
    
    @property
    def motion_body_quat_relative_w_all_seq(self):
        return self.motion_body_quat_relative_w_extend_seq
    
    @property
    def motion_body_lin_vel_w_all_seq(self):
        return self.motion_body_lin_vel_w_extend_seq
    
    @property
    def motion_body_ang_vel_w_all_seq(self):
        return self.motion_body_ang_vel_w_extend_seq
    
    def _get_termination(self, term: str):
        # get_term has bug in IsaacLab 2.2.1, so use call func directly.
        if not hasattr(self._env, 'termination_manager') or term not in self._env.termination_manager.active_terms:
            return torch.full((self.num_envs,), False, device=self.device)
        term_cfg = self._env.termination_manager.get_term_cfg(term)
        return term_cfg.func(self._env, **term_cfg.params)

    def _apply_local_press(self, env_ids: torch.Tensor):
        """
        One-sided proportional press with floor (cap) and overlap-safe update.

        Steps
        - Invert E->c_hat from observed max_tracking_error (per env, at the peak).
        - alpha_need = 1 - c_hat / c_curr
        - alpha_eff  = max(alpha_base, alpha_need)
        - For x >= t (right tail):
            mul(x) = f_old(x) * (1 - alpha_eff * gamma^{Δt})
            cap(x) = f_peak_pre * (1 - alpha_eff) * gamma^{Δt}
            f_new(x) = max(mul(x), cap(x))   if f_old(x) > cap(x)
                    = f_old(x)              otherwise
        (Δt = (x - t) * dt)
        - This preserves multiplicative (state-proportional) decay but prevents
        over-pressing below the per-press floor, and is idempotent with overlaps.
        """
        if env_ids.numel() == 0:
            return

        # base hyper-params
        alpha_base = float(self.cfg.press_coeff)
        dt = getattr(self._cliplib, "_sim_dt", self._dt)

        # gamma (per-second) -> use safely clamped value
        gamma = float(getattr(self.cfg, "gamma", 0.67))
        gamma = float(min(max(gamma, 1e-6), 1.0 - 1e-6))

        half_window = int(math.ceil(self.cfg.update_window_sec / dt))
        if half_window <= 0:
            return

        # skip envs already guarded this step
        env_ids = env_ids[~self._no_update_mask[env_ids]]
        if env_ids.numel() == 0:
            return

        # center/time-window indices
        center = self._sel_idx[env_ids].long()     # (B,)
        L = self._motion_start[env_ids].long()
        R = self._motion_end[env_ids].long()

        # Right-only offsets [0..W]
        offsets = torch.arange(0, half_window + 1, device=self.device)           # (W+1,)
        idx_right = center[:, None] + offsets[None, :]                            # (B, W+1)
        mask = (idx_right >= L[:, None]) & (idx_right <= R[:, None])              # (B, W+1)
        if not mask.any():
            return

        # ---- Invert threshold: max_tracking_error -> c_hat per env ----
        mte = self._env._max_tracking_error[env_ids]  # (B,)
        t_l, t_h = self._t_l, self._t_h
        c_min = self.cfg.min_completion_level

        c_hat = torch.zeros_like(mte)

        # 1) GMT 스타일: max_error < t_l 구간
        mask_easy = mte < t_l
        if mask_easy.any():
            # GMT: (min(E_max / 0.15, 1))^5
            ratio = (mte[mask_easy] / self.cfg.threshold_min).clamp(max=1.0)
            ease = ratio.pow(5)                          # 에러 작을수록 << 1
            # 에러 작을수록 c_min에 더 가까워지도록
            c_hat[mask_easy] = ease
            # mte → 0.15 이하면    ratio ≈1, ease≈1,  c_hat≈1
            # mte → 0 에 가까우면  ratio≈0, ease≈0,  c_hat≈c_min

        # 2) 그 외 (기존 로그 맵핑 유지)
        mask_hard = ~mask_easy
        if mask_hard.any():
            E_clamped = torch.clamp(mte[mask_hard], min=t_l, max=t_h)
            denom = math.log(t_h / t_l)
            c_hat[mask_hard] = 1.0 + 9.0 * torch.log(E_clamped / t_l) / denom
            
        # Current c at the selected bin (peak location) - PRE-PRESS snapshot
        c_peak_pre = self._c_i[center]

        # Alpha needed to hit c_hat exactly at the peak; take stronger than base
        alpha_need = 1.0 - (c_hat / c_peak_pre)
        alpha_need = torch.clamp(alpha_need, min=0.0, max=1.0)                    # (B,)
        alpha_eff = torch.maximum(alpha_need, torch.tensor(alpha_base, device=self.device))  # (B,)

        # ---- Build multiplicative factor and floor(cap) along the right tail ----
        k_sec = offsets.float() * dt                                              # (W+1,)
        decay = torch.pow(gamma, k_sec)[None, :]                                  # (1, W+1)

        # floor(cap): c_peak_pre * (1 - alpha_eff) * gamma^{Δt}
        cap_mat = (c_peak_pre * (1.0 - alpha_eff))[:, None] * decay               # (B, W+1)

        # proportional multiplicative factor: 1 - alpha_eff * gamma^{Δt}
        factor_mat = 1.0 - alpha_eff[:, None] * decay                             # (B, W+1)

        # Flatten valid window
        idx_valid = idx_right[mask]                                               # (N_valid,)
        cap_valid = cap_mat[mask]                                                 # (N_valid,)
        fac_valid = factor_mat[mask]                                              # (N_valid,)

        if idx_valid.numel() == 0:
            return

        # Current values on valid cells
        cur = self._c_i[idx_valid]                                                # (N_valid,)

        # Only update where current is above the floor
        # (이미 더 낮은 값은 그대로 둔다 = overlap 안정)
        upd = cur > cap_valid
        if upd.any():
            # multiplicative proposal
            mul = cur * fac_valid

            # apply floor: do not go below cap (and cfg.min_completion_level)
            new_vals = torch.maximum(mul, cap_valid)

            # commit only where updating
            cur_out = cur.clone()
            cur_out[upd] = new_vals[upd]
            self._c_i[idx_valid] = torch.clamp(cur_out, min=c_min)

        # guard for this step & record post-press center value
        self._no_update_mask[env_ids] = True
        self._last_update_ci[env_ids] = self._c_i[self._sel_idx[env_ids]]

    def _update_completion_level(self, env_ids):
        episode_completed  = self._get_termination('motion_complete')[env_ids]
        episode_terminated = self._get_termination('body_pos')[env_ids] | self._get_termination('bad_object_pos')[env_ids] | \
                            self._get_termination('bad_joint_vel')[env_ids] | self._get_termination('bad_object_lin_vel')[env_ids] | \
                            self._get_termination('bad_object_ang_vel')[env_ids] | self._get_termination('contact_lost')[env_ids]
        episode_dones      = episode_completed | episode_terminated
        updated_bins = None
        
        self._motion_complete_buf.extend(episode_completed[episode_dones].cpu().numpy().astype(int).tolist())

        if episode_dones.any() and self.cfg.eval_mode:
            termination_reasons = {
                'motion_complete': episode_completed,
                'body_pos': self._get_termination('body_pos')[env_ids],
                'bad_object_pos': self._get_termination('bad_object_pos')[env_ids],
                'bad_joint_vel': self._get_termination('bad_joint_vel')[env_ids],
                'bad_object_lin_vel': self._get_termination('bad_object_lin_vel')[env_ids],
                'bad_object_ang_vel': self._get_termination('bad_object_ang_vel')[env_ids],
                'contact_lost': self._get_termination('contact_lost')[env_ids],
            }

            done_env_ids = env_ids[episode_dones]

            for local_idx, env_id in enumerate(done_env_ids):
                reasons = [
                    name for name, mask in termination_reasons.items()
                    if mask[episode_dones][local_idx]
                ]

                assert len(reasons) > 0, "episode_dones인데 termination reason이 비어 있음"

                print(
                    f"[EVAL] env_id={int(env_id)} terminated | reasons={reasons}"
                )

            # for env in env_ids[episode_dones]:
            #     print(f"Eval Env {env.item()}: Clip {self._sel_idx[env].item()} completed: {episode_completed[env].item()} terminated: {episode_terminated[env].item()}")

            done_envs = env_ids[episode_dones]
            clip_ids = self._sel_idx[done_envs]   # (N,)

            # unique motion 기준
            uniq_clip_ids = torch.unique(clip_ids)

            # 아직 안 본 motion만
            new_mask = ~self._eval_motion_seen[uniq_clip_ids]
            if new_mask.any():
                new_clip_ids = uniq_clip_ids[new_mask]
                self._eval_motion_seen[new_clip_ids] = True
                self._n_completed_motions += torch.tensor(
                    new_clip_ids.numel(), dtype=torch.int64, device=self.device
                )
                # episode completed in new mask
                completed_done = episode_completed[episode_dones]      # (N,)
                clip_ids_done  = clip_ids                               # (N,)

                # "이번에 done된 clip" 중에서 "new_clip_ids"에 속하고, "completed"인 것만
                assert clip_ids_done.ndim == 1 and completed_done.ndim == 1
                assert clip_ids_done.shape[0] == completed_done.shape[0]

                new_done_mask = torch.isin(clip_ids_done, new_clip_ids)  # (N,)
                new_completed_clip_ids = torch.unique(clip_ids_done[new_done_mask & completed_done])

                if new_completed_clip_ids.numel() > 0:
                    self.eval_complete_keys.extend(
                        self._cliplib.get_clip_keys(new_completed_clip_ids).tolist()
                    )


        if episode_completed.any():
            
            comp_envs = env_ids[episode_completed]

            # (1) 스냅샷(press 전)
            bins_all_before = self._sel_idx[comp_envs]
            ci_all_before   = self._c_i[bins_all_before]

            same_ci = torch.isclose(ci_all_before, self._last_update_ci[comp_envs], atol=1e-6)
            elig_mask = (~self._no_update_mask[comp_envs]) & same_ci
            if elig_mask.any():
                elig_envs = comp_envs[elig_mask]
                elig_bins = bins_all_before[elig_mask]

                # (2) bin별 대표 env 고르기 (PyTorch 2.0+)
                uniq_bins, inverse = torch.unique(elig_bins, return_inverse=True)
                updated_bins = uniq_bins
                ids = torch.arange(elig_bins.shape[0], device=elig_bins.device)
                first_ids = torch.full((uniq_bins.numel(),), fill_value=elig_bins.shape[0], device=elig_bins.device)
                first_ids.index_reduce_(0, inverse, ids, reduce='amin')
                rep_envs = elig_envs[first_ids]

                # (3) press 대상 bin과 같은 bin·같은 c_i(press 전 값) 가진 모든 env 미리 표시
                is_target_bin = (bins_all_before[:, None] == uniq_bins[None, :]).any(dim=1)
                target_mask   = is_target_bin & same_ci           # 둘 다 'press 전 스냅샷' 기준
                target_envs   = comp_envs[target_mask]

                # (4) 이제 딱 한 번씩만 press
                if rep_envs.numel() > 0:
                    if self.cfg.ema_press:
                        self._apply_local_press_ema(rep_envs)
                    else:
                        self._apply_local_press(rep_envs)

                # (5) guard + last_update_ci 는 press 이후 새 c_i로 세팅
                if target_envs.numel() > 0:
                    self._no_update_mask[target_envs] = True
                    self._last_update_ci[target_envs] = self._c_i[self._sel_idx[target_envs]]
               
        if episode_dones.any():
            dones_id = env_ids[episode_dones]
            self._env._max_tracking_error[dones_id] = 0.0
            self.time_steps[dones_id] = 0
            self._env.episode_length_buf[dones_id] = 0 # remove timeout dependency
        return updated_bins
        
    def _get_motion_clip_state_at(self, env_ids: torch.Tensor, frame_idx: torch.Tensor):
        """
        frame_idx: [len(env_ids)] (전역 인덱스, self._curr_idx와 같은 스케일)
        """
        offset = self._env.scene.env_origins[env_ids]
        motion_res = self._cliplib.get_motion_state(frame_idx, offset=offset.to(self.device))
        for k, v in motion_res.items():
            motion_res[k] = v.to(self.device)

        # height scanner 보정 (기존과 동일)
        if hasattr(self._env.scene.sensors, "height_scanner"):
            terrain_heights = self._env.scene.sensors["height_scanner"].data.ray_hits_w.clone()[env_ids, 2]
            delta_height = terrain_heights.clone()
            if offset is not None:
                delta_height -= offset[:, 2].unsqueeze(1)
            motion_res["root_pos"][:, 2] += delta_height.flatten()
            if "rg_pos" in motion_res:
                motion_res["rg_pos"][:, :, 2] += delta_height
            if "rg_pos_t" in motion_res:
                motion_res["rg_pos_t"][:, :, 2] += delta_height

        # xyzw -> wxyz
        for key, value in motion_res.items():
            if value.shape[-1] == 4:
                motion_res[key] = value[..., [3, 0, 1, 2]]
        return motion_res

    def _prefetch_command_horizon(self, env_ids: torch.Tensor):
        if env_ids.numel() == 0:
            return

        device = self.device
        H = self.H
        E = env_ids.numel()
        Nb = len(self._body_names_extend)

        offs = torch.arange(H, device=device)                          # [H]
        # ── 클램프 전 인덱스(원본)과, 클램프된 인덱스를 모두 계산 ──
        idxs_raw = self._curr_idx[env_ids].unsqueeze(1) + offs         # [E,H]
        end      = self._end_idx[env_ids].unsqueeze(1)                 # [E,1]
        idxs     = torch.minimum(idxs_raw, end)                        # [E,H]
        # “미래가 현재 모션을 넘어간” 위치
        past_mask = (idxs_raw > end)                                   # [E,H]

        idxs_flat = idxs.reshape(-1)                                   # [E*H]
        past_mask_flat = past_mask.reshape(-1)                          # [E*H]

        offset = self._env.scene.env_origins[env_ids]                  # [E,3]
        offset_flat = offset.repeat_interleave(H, dim=0)               # [E*H,3]
        motion_res = self._cliplib.get_motion_state(idxs_flat, offset=offset_flat.to(device))
        for k, v in motion_res.items():
            motion_res[k] = v.to(device)

        # === height scanner 보정 (배치 크기 = E*H 기준) ===
        if hasattr(self._env.scene.sensors, "height_scanner"):
            # [E] -> [E,1] -> [E*H,1]
            terrain_h = self._env.scene.sensors["height_scanner"].data.ray_hits_w.clone()[env_ids, 2].unsqueeze(1)  # [E,1]
            terrain_h_flat = terrain_h.repeat(1, H).reshape(-1, 1)                                                 # [E*H,1]

            delta_height = terrain_h_flat.clone()  # [E*H,1]
            if offset_flat is not None:
                delta_height -= offset_flat[:, 2:3]  # 빼기 (좌표 offset의 z)

            motion_res["root_pos"][:, 2] += delta_height.flatten()
            if "rg_pos" in motion_res:
                # [E*H, Nb, 3]
                motion_res["rg_pos"][:, :, 2] += delta_height
            if "rg_pos_t" in motion_res:
                motion_res["rg_pos_t"][:, :, 2] += delta_height

        # === xyzw -> wxyz (벡터화) ===
        for key, value in motion_res.items():
            if value.shape[-1] == 4:
                motion_res[key] = value[..., [3, 0, 1, 2]]

        # === [E*H, ...] -> [E, H, ...]로 reshape ===
        root_pos      = motion_res["root_pos"].view(E, H, 3)
        root_rot      = motion_res["root_rot"].view(E, H, 4)
        root_vel      = motion_res["root_vel"].view(E, H, 3)
        root_ang      = motion_res["root_ang_vel"].view(E, H, 3)

        rg_pos_t      = motion_res["rg_pos_t"].view(E, H, Nb, 3)
        rg_rot_t      = motion_res["rg_rot_t"].view(E, H, Nb, 4)
        body_vel_t    = motion_res["body_vel_t"].view(E, H, Nb, 3)
        body_ang_vel_t= motion_res["body_ang_vel_t"].view(E, H, Nb, 3)

        dof_pos       = motion_res["dof_pos"].view(E, H, self.Jr)
        dof_vel       = motion_res["dof_vel"].view(E, H, self.Jr)

        # ── ★ 넘친 구간(past_mask)에서는 속도 계열을 0으로 덮어쓰기 ──
        if past_mask.any():
            # root
            root_vel[past_mask] = 0.0
            root_ang[past_mask] = 0.0
            # joints
            dof_vel[past_mask] = 0.0
            # bodies
            if body_vel_t is not None:
                body_vel_t[past_mask] = 0.0              # shape: [num_true, Nb, 3]
            if body_ang_vel_t is not None:
                body_ang_vel_t[past_mask] = 0.0          # shape: [num_true, Nb, 3]

        # === 시퀀스 버퍼에 쓰기 ===
        self.motion_root_pos_seq[env_ids]      = root_pos
        self.motion_root_rot_seq[env_ids]      = root_rot
        self.motion_root_lin_vel_seq[env_ids]  = root_vel
        self.motion_root_ang_vel_seq[env_ids]  = root_ang

        # Anchor: 확장 인덱스에서 anchor만 집계
        self.motion_anchor_pos_w_seq[env_ids]     = rg_pos_t[:, :, self.motion_anchor_body_index, :]
        self.motion_anchor_quat_w_seq[env_ids]    = rg_rot_t[:, :, self.motion_anchor_body_index, :]
        self.motion_anchor_lin_vel_w_seq[env_ids] = body_vel_t[:, :, self.motion_anchor_body_index, :]
        self.motion_anchor_ang_vel_w_seq[env_ids] = body_ang_vel_t[:, :, self.motion_anchor_body_index, :]

        # Extended links (월드)
        self.motion_body_pos_w_extend_seq[env_ids]     = rg_pos_t
        self.motion_body_quat_w_extend_seq[env_ids]    = rg_rot_t
        self.motion_body_lin_vel_w_extend_seq[env_ids] = body_vel_t
        self.motion_body_ang_vel_w_extend_seq[env_ids] = body_ang_vel_t

        # Retarget joints — h=0..H-1 모두 시퀀스로 저장
        self.motion_joint_pos_seq[env_ids] = dof_pos
        self.motion_joint_vel_seq[env_ids] = dof_vel
        return motion_res

    def _update_relative_seq(self, env_ids=None):
        """
        현재 로봇 anchor (단일 시점, [N,3]/[N,4]) 기준으로
        미래 H프레임의 모션 anchor/바디를 모두 로봇 anchor 프레임으로 변환.
        추가로 anchor 기준 delta_pos_w, delta_ori_w를 리턴.
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.int32, device=self.device)
        if env_ids.numel() == 0:
            return None, None

        N = env_ids.numel()
        H = self.H
        Nb = len(self._body_names_extend)

        # [N,1,3/4] -> [N,H,3/4]
        robot_anchor_pos_w = self.robot_anchor_pos_w[env_ids].unsqueeze(1).expand(N, H, 3)
        robot_anchor_quat_w = self.robot_anchor_quat_w[env_ids].unsqueeze(1).expand(N, H, 4)

        anchor_pos_w = self.motion_anchor_pos_w_seq[env_ids]   # [N,H,3]
        anchor_quat_w = self.motion_anchor_quat_w_seq[env_ids] # [N,H,4]

        # yaw-only delta: [N,H,4]
        delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w, quat_inv(anchor_quat_w)))

        # translation(delta_pos_w): x,y는 로봇 anchor, z는 모션 anchor z 유지  -> [N,H,3]
        delta_pos_w = robot_anchor_pos_w.clone()
        delta_pos_w[..., 2] = anchor_pos_w[..., 2]

        # body 쪽도 [N,H,Nb,3/4]
        body_pos_w = self.motion_body_pos_w_extend_seq[env_ids]
        body_quat_w = self.motion_body_quat_w_extend_seq[env_ids]

        # anchor_pos_w / delta_* 를 body 차원에 맞게 확장
        anchor_pos_w_b = anchor_pos_w.unsqueeze(2).expand(N, H, Nb, 3)
        delta_ori_w_b  = delta_ori_w.unsqueeze(2).expand(N, H, Nb, 4)
        delta_pos_w_b  = delta_pos_w.unsqueeze(2).expand(N, H, Nb, 3)

        # 상대 회전/평행이동 적용
        rel_quat = quat_mul(
            delta_ori_w_b.reshape(-1, 4),
            body_quat_w.reshape(-1, 4),
        ).view(N, H, Nb, 4)

        rel_pos  = delta_pos_w_b + quat_apply(
            delta_ori_w_b.reshape(-1, 4),
            (body_pos_w - anchor_pos_w_b).reshape(-1, 3),
        ).view(N, H, Nb, 3)

        self.motion_body_quat_relative_w_extend_seq[env_ids] = rel_quat
        self.motion_body_pos_relative_w_extend_seq[env_ids]  = rel_pos

        # delta를 리턴해서 자식 클래스에서 재사용 가능하게 함
        return delta_pos_w, delta_ori_w

    def _update_command(self):
        env_ids = torch.arange(self.num_envs, dtype=torch.int32, device=self.device)
        update_env_ids = env_ids

        if update_env_ids.numel() == 0:
            # self._push_counter.step()
            self._update_relative_seq()  # 이건 모든 env에 대해 상대좌표만 갱신
            self.relative_set = True
            return

        if update_env_ids.numel() > 0:
            self.time_steps[update_env_ids] += 1
            self._curr_idx[update_env_ids] += 1

        for buf in [
            self.motion_root_pos_seq, self.motion_root_rot_seq, self.motion_root_lin_vel_seq, self.motion_root_ang_vel_seq,
            self.motion_anchor_pos_w_seq, self.motion_anchor_quat_w_seq, self.motion_anchor_lin_vel_w_seq, self.motion_anchor_ang_vel_w_seq,
            self.motion_body_pos_w_extend_seq, self.motion_body_quat_w_extend_seq,
            self.motion_body_lin_vel_w_extend_seq, self.motion_body_ang_vel_w_extend_seq,
            self.motion_joint_pos_seq, self.motion_joint_vel_seq
        ]:
            buf[update_env_ids, :-1] = buf[update_env_ids, 1:].clone()

        raw_last = self._curr_idx[update_env_ids] + (self.H - 1)                 # [N]
        end_idx = self._end_idx[update_env_ids]
        last_idx = torch.minimum(raw_last, end_idx)        # [N]
        motion_res = self._get_motion_clip_state_at(update_env_ids, last_idx)

        self.motion_root_pos_seq[update_env_ids, -1]     = motion_res["root_pos"]
        self.motion_root_rot_seq[update_env_ids, -1]     = motion_res["root_rot"]
        self.motion_root_lin_vel_seq[update_env_ids, -1] = motion_res["root_vel"]
        self.motion_root_ang_vel_seq[update_env_ids, -1] = motion_res["root_ang_vel"]

        self.motion_anchor_pos_w_seq[update_env_ids, -1]     = motion_res["rg_pos_t"][:, self.motion_anchor_body_index, :]
        self.motion_anchor_quat_w_seq[update_env_ids, -1]    = motion_res["rg_rot_t"][:, self.motion_anchor_body_index, :]
        self.motion_anchor_lin_vel_w_seq[update_env_ids, -1] = motion_res["body_vel_t"][:, self.motion_anchor_body_index, :]
        self.motion_anchor_ang_vel_w_seq[update_env_ids, -1] = motion_res["body_ang_vel_t"][:, self.motion_anchor_body_index, :]

        self.motion_body_pos_w_extend_seq[update_env_ids, -1]     = motion_res["rg_pos_t"]
        self.motion_body_quat_w_extend_seq[update_env_ids, -1]    = motion_res["rg_rot_t"]
        self.motion_body_lin_vel_w_extend_seq[update_env_ids, -1] = motion_res["body_vel_t"]
        self.motion_body_ang_vel_w_extend_seq[update_env_ids, -1] = motion_res["body_ang_vel_t"]
        
        self.motion_joint_pos_seq[update_env_ids, -1] = motion_res["dof_pos"]
        self.motion_joint_vel_seq[update_env_ids, -1] = motion_res["dof_vel"]

        past_env_mask = (raw_last > end_idx)               # [N] bool
        if past_env_mask.any():
            pe = update_env_ids[past_env_mask]
            # root
            self.motion_root_lin_vel_seq[pe, -1].zero_()
            self.motion_root_ang_vel_seq[pe, -1].zero_()
            # anchor
            self.motion_anchor_lin_vel_w_seq[pe, -1].zero_()
            self.motion_anchor_ang_vel_w_seq[pe, -1].zero_()
            # bodies
            self.motion_body_lin_vel_w_extend_seq[pe, -1].zero_()
            self.motion_body_ang_vel_w_extend_seq[pe, -1].zero_()
            # joints
            self.motion_joint_vel_seq[pe, -1].zero_()

        # 상대 좌표 재계산 (현재 로봇 anchor 기준으로 H 전체를 업데이트)
        # self._push_counter.step()
        self._update_relative_seq()
        self.relative_set = True


    def _get_motion_clip_state(self, env_ids):
        offset = self._env.scene.env_origins[env_ids]
        return offset, self._cliplib.get_motion_state(self._curr_idx[env_ids], offset=offset.to(self.device))

    def _randomize_init_state(
        self,
        env_ids,
        root_pos=None,
        root_ori=None,
        root_lin_vel=None,
        root_ang_vel=None,
        joint_pos=None,
        joint_vel=None,
        state=None,
        randomize_root=True,
        randomize_joint=True,
        joint_mask=None,
        pose_range=None,
        velocity_range=None,
        joint_position_range=None,
    ):
        if state is not None:
            root_pos = state[:, :3]
            root_ori = state[:, 3:7]
            root_lin_vel = state[:, 7:10]
            root_ang_vel = state[:, 10:13]
            joint_pos = state[13:13 + self.J]
            joint_vel = state[13 + self.J:]

        # pose randomization
        if pose_range is None:
            pose_range = self.cfg.pose_range
        
        if velocity_range is None:
            velocity_range = self.cfg.velocity_range
        
        if joint_position_range is None:
            joint_position_range = self.cfg.joint_position_range
        
        range_list = [pose_range.get(k, (0.0, 0.0)) for k in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)

        root_pos[env_ids] += rand_samples[:, 0:3]
        orientations_delta = quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
        root_ori[env_ids] = quat_mul(orientations_delta, root_ori[env_ids])

        # velocity randomization
        range_list = [velocity_range.get(k, (0.0, 0.0)) for k in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_lin_vel[env_ids] += rand_samples[:, :3]
        root_ang_vel[env_ids] += rand_samples[:, 3:]

        # joints
        full_pos = self.robot.data.default_joint_pos[:, self._joint_ids].clone()
        full_vel = self.robot.data.default_joint_vel[:, self._joint_ids].clone()

        # full_pos[:, self._retarget_ids_from_selected] = joint_pos
        # full_vel[:, self._retarget_ids_from_selected] = joint_vel
        
        if joint_mask is not None:
            full_pos[:, joint_mask] = joint_pos
            full_vel[:, joint_mask] = joint_vel
        else:
            full_pos[:, :] = joint_pos
            full_vel[:, :] = joint_vel
        full_pos += sample_uniform(*joint_position_range, full_pos.shape, full_pos.device)

        # full_pos = self._clip_joint_pos_to_soft_limits(full_pos, env_ids)
        # soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits[env_ids][:, self._joint_ids]
        # full_pos[env_ids] = torch.clip(
        #     full_pos[env_ids],
        #     soft_joint_pos_limits[:, :, 0],
        #     soft_joint_pos_limits[:, :, 1],
        # )

        root_state = torch.cat(
            [root_pos[env_ids], root_ori[env_ids], root_lin_vel[env_ids], root_ang_vel[env_ids]],
            dim=-1,
        )

        return root_state, full_pos[env_ids], full_vel[env_ids]

    def _apply_soft_limit(self, joint_pos, env_ids):
        """
        joint_pos: (N, J) full joint position tensor
        env_ids: environment indices to apply clipping
        """
        soft_limits = self.robot.data.soft_joint_pos_limits[env_ids][:, self._joint_ids]
        joint_pos = torch.clip(
            joint_pos,
            soft_limits[:, :, 0],
            soft_limits[:, :, 1],
        )
        return joint_pos

    def _resample_command(self, env_ids: torch.Tensor):
        if len(env_ids) == 0:
            return

        self._update_completion_level(env_ids)
        sel = self._sample_clip(env_ids)
        
        # if self.cfg.use_randomized_init:
        #     if self.cfg.randomize_in_motion:
        #         init_sel = 
        #     else:
        #         init_sel = 

        # 환경별 임계치 전달
        self._env.tracking_error_threshold[env_ids] = self._E_i[sel]

        # 초기 상태를 현재 프레임(h=0) 기준으로 랜덤리셋
        # 먼저 h=0을 뽑기 위해 prefetch 전에 curr_idx 그대로에서 한 프레임 가져온 값을 임시 취득
        self._prefetch_command_horizon(env_ids)  # 이 안에서 h=0..H-1 다 채우고, joints도 h=0에서 세팅됨

        # # === 상대 좌표 갱신 ===
        # self._update_relative_seq(env_ids)

        root_state, full_pos, full_vel = self._randomize_init_state(
            env_ids,
            self.motion_root_pos_seq[:, 0].clone(),
            self.motion_root_rot_seq[:, 0].clone(),
            self.motion_root_lin_vel_seq[:, 0].clone(),
            self.motion_root_ang_vel_seq[:, 0].clone(),
            self.motion_joint_pos_seq[:, 0].clone(),
            self.motion_joint_vel_seq[:, 0].clone(),
            joint_mask=self._retarget_ids_from_selected
        )

        full_pos = self._apply_soft_limit(full_pos, env_ids)

        self.robot.write_joint_state_to_sim(full_pos, full_vel, env_ids=env_ids, joint_ids=self._joint_ids)
        self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)

        self._no_update_mask[env_ids] = False
        self._last_update_ci[env_ids] = self._c_i[self._sel_idx[env_ids]]

        # if self.cfg.recovery_steps>0:
        #     self._push_counter.reset(env_ids)
        # if not self.relative_set:
        #     # TODO remove
        self._resampled=True
        self._updated_after_resample=False
        if self._env.common_step_counter<=1:
            self._update_relative_seq()
        #     self.relative_set = True
        # else:
        #     self.relative_set = False

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "goal_anchor_visualizers"):
                H = self.H

                # ───────── current (로봇) 앵커: 1개 ─────────
                cur_cfg = self.cfg.anchor_visualizer_cfg.replace(
                    prim_path="/Visuals/Command/current/anchor",
                )
                self.current_anchor_visualizer = VisualizationMarkers(cur_cfg)

                # ───────── goal 앵커: H개 ─────────
                self.goal_anchor_visualizers = []
                radius = self.cfg.anchor_visualizer_cfg.markers["target"].radius
                for h in range(H):
                    goal_cfg = self.cfg.anchor_visualizer_cfg.replace(
                        prim_path=f"/Visuals/Command/goal/anchor_{h}",
                    )
                    goal_cfg.markers["target"].radius = radius
                    self.goal_anchor_visualizers.append(VisualizationMarkers(goal_cfg))
                    radius *= 0.9

                # ───────── current 바디: tracked_body_names 개수만큼 1개씩 ─────────
                self.current_body_visualizers = []
                radius = self.cfg.body_visualizer_cfg.markers["target"].radius
                for body_name in self.cfg.tracked_body_names:
                    if "hand" in body_name:
                        target_r = 0.5 * radius
                    else:
                        target_r = radius
                    body_cur_cfg = self.cfg.body_visualizer_cfg.replace(
                        prim_path=f"/Visuals/Command/current/{body_name}",
                    )
                    body_cur_cfg.markers["target"].radius = target_r
                    self.current_body_visualizers.append(
                        VisualizationMarkers(body_cur_cfg)
                    )

                # ───────── goal 바디: (body, h) 2D 리스트 ─────────
                self.goal_body_visualizers = []
                for body_name in self.cfg.tracked_body_names:
                    body_goal_list = []
                    radius = self.cfg.goal_visualizer_cfg.markers["target"].radius
                    for h in range(H):
                        if "hand" in body_name:
                            target_r = 0.5 * radius
                        else:
                            target_r = radius
                        body_goal_cfg = self.cfg.goal_visualizer_cfg.replace(
                            prim_path=f"/Visuals/Command/goal/{body_name}_{h}",
                        )
                        body_goal_cfg.markers["target"].radius = target_r
                        body_goal_list.append(VisualizationMarkers(body_goal_cfg))
                        radius *= 0.9
                    self.goal_body_visualizers.append(body_goal_list)

            # visibility 켜기
            self.current_anchor_visualizer.set_visibility(True)
            for vis in self.goal_anchor_visualizers:
                vis.set_visibility(True)

            for vis in self.current_body_visualizers:
                vis.set_visibility(True)
            for body_goal_list in self.goal_body_visualizers:
                for vis in body_goal_list:
                    vis.set_visibility(True)

        else:
            # 전부 정리
            if hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer.clear()
                for vis in self.goal_anchor_visualizers:
                    vis.clear()
                for vis in self.current_body_visualizers:
                    vis.clear()
                for body_goal_list in self.goal_body_visualizers:
                    for vis in body_goal_list:
                        vis.clear()

                del self.current_anchor_visualizer
                del self.goal_anchor_visualizers
                del self.current_body_visualizers
                del self.goal_body_visualizers

    def _debug_vis_callback(self, event):
        if not hasattr(self, '_body_name_to_all_idx'):
            self._body_name_to_all_idx = {n: i for i, n in enumerate(self._body_names_all)}
        if not self.robot.is_initialized:
            return

        H = self.H

        # ─── current anchor: 현재 로봇 앵커 한 번만 ───
        self.current_anchor_visualizer.visualize(
            self.robot_anchor_pos_w,
            self.robot_anchor_quat_w,
        )

        # ─── goal anchor: 시퀀스 H개 ───
        for h in range(H):
            self.goal_anchor_visualizers[h].visualize(
                self.motion_anchor_pos_w_seq[:, h],
                self.motion_anchor_quat_w_seq[:, h],
            )

        # ─── body들 ───
        for body_idx, body_name in enumerate(self.cfg.tracked_body_names):
            idx = self._body_name_to_all_idx[body_name]

            # 로봇 현재 바디 위치 (world)
            self.current_body_visualizers[body_idx].visualize(
                self.robot_body_pos_w_all[:, idx],
                self.robot_body_quat_w_all[:, idx],
            )

            # goal 시퀀스 (relative를 world처럼 쓰고 있으면 그대로)
            for h in range(H):
                self.goal_body_visualizers[body_idx][h].visualize(
                    self.motion_body_pos_relative_w_all_seq[:, h, idx],
                    self.motion_body_quat_relative_w_all_seq[:, h, idx],
                )
                
                
    @property
    def command(self) -> torch.Tensor:  # TODO Consider again if this is the best observation
        return torch.cat([self.motion_joint_pos_seq, self.motion_joint_vel_seq], dim=-1)

    def _update_metrics(self):
        self.metrics["error_anchor_height"] = torch.norm(self.motion_anchor_pos_w[:,2:3] - self.robot_anchor_pos_w[:,2:3], dim=-1)
        self.metrics["error_anchor_rot"] = quat_error_magnitude(self.motion_anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_anchor_lin_vel"] = torch.norm(self.motion_anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1)
        self.metrics["error_anchor_ang_vel"] = torch.norm(self.motion_anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1)
        self.metrics["error_anchor_ori"] = torch.norm(self.motion_anchor_quat_w - self.robot_anchor_quat_w, dim=-1)
        self.metrics["error_body_pos"] = torch.norm(self.motion_body_pos_relative_w_all - self.robot_body_pos_w_all, dim=-1)[:, self._tracked_body_ids].mean(
            dim=-1
        )
        self.metrics["error_body_rot"] = quat_error_magnitude(self.motion_body_quat_relative_w_all, self.robot_body_quat_w_all)[:, self._tracked_body_ids].mean(
            dim=-1
        )

        self.metrics["error_body_lin_vel"] = torch.norm(self.motion_body_lin_vel_w_all - self.robot_body_lin_vel_w_all, dim=-1)[:, self._tracked_body_ids].mean(
            dim=-1
        )
        self.metrics["error_body_ang_vel"] = torch.norm(self.motion_body_ang_vel_w_all - self.robot_body_ang_vel_w_all, dim=-1)[:, self._tracked_body_ids].mean(
            dim=-1
        )
        self.metrics["error_joint_pos"] = torch.norm(self.motion_joint_pos - self.robot_joint_pos, dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.motion_joint_vel - self.robot_joint_vel, dim=-1)
        self.metrics["joint_vel"] =  torch.norm(self.robot.data.joint_vel, dim=-1, p=1)
        self.metrics["joint_acc"] = torch.norm(self.robot.data.joint_acc, dim=-1, p=1)
        self.metrics["n_occured_reclips"][:] = self._n_occured_reclips

        if self.cfg.eval_mode:
            if torch.all(self._eval_done_masks):
                K = len(self._tracked_body_ids)
                Jr = self.Jr
                nf = max(self._eval_metrics["n_frames"], 1)  # guard

                eval_mpkpe = (self._eval_metrics["mpkpe_sum"] / self._eval_metrics["mpkpe_cnt"]).item()  # mm
                eval_mpjpe = (self._eval_metrics["mpjpe_sum"] / self._eval_metrics["mpjpe_cnt"]).item()  # rad
                eval_vel   = (self._eval_metrics["vel_sum"]   / self._eval_metrics["vel_cnt"]).item()         # m/s
                eval_yaw   = (self._eval_metrics["yaw_sum"] / self._eval_metrics["yaw_cnt"]).item()       # rad/s

                print("==== EVAL RESULT ====")
                print(f"MPKPE (mm): {eval_mpkpe:.5f}")
                print(f"MPJPE (rad): {eval_mpjpe:.5f}")
                print(f"Lin Vel Err (m/s): {eval_vel:.4f}")
                print(f"Yaw Vel Err (rad/s): {eval_yaw:.5f}")
                
                if not hasattr(self, "first_done"):
                    self.first_done = True  # save only once

                    motionid = datetime.now().strftime("%Y%m%d_%H%M%S")

                    out_dir = "./tmp"
                    os.makedirs(out_dir, exist_ok=True)

                    out_file = os.path.join(out_dir, f"eval_result_{motionid}.json")

                    payload = {
                        "mpkpe_mm": float(eval_mpkpe) * 1000.0,
                        "mpjpe_rad": float(eval_mpjpe),
                        "lin_vel_err_m_s": float(eval_vel),
                        "yaw_vel_err_rad_s": float(eval_yaw),
                        "n_completed_motions": int(self._n_completed_motions.item()),
                        "n_frames": int(nf.item()),
                        "success_keys": list(self.eval_complete_keys),
                    }

                    with open(out_file, "w", encoding="utf-8") as f:
                        json.dump(payload, f, indent=4)

                    print(f"{os.path.abspath(out_file)} saved.")
            
            # 업데이트 대상 env (이번 스텝에 실제 동기화/업데이트가 된 env만 집계)
            update_mask = ~self._eval_done_masks
            if update_mask.any():
                upd_ids = torch.arange(0, self.num_envs, device=self.device)[update_mask]
                B = int(update_mask.sum().item())
                K = len(self._tracked_body_ids)
                Jr = self.Jr

                # --- MPKPE (m) : (B,K,3)->L2->(B,K) ---
                pos_err = torch.norm(
                    self.motion_body_pos_relative_w_all - self.robot_body_pos_w_all, dim=-1
                )[upd_ids][:, self._tracked_body_ids]                                  # (B,K)
                pos_err = torch.nan_to_num(pos_err, nan=0.0, posinf=1e6, neginf=1e6)
                self._eval_metrics["mpkpe_sum"] += pos_err.sum(dtype=torch.float64)             # 합은 m
                self._eval_metrics["mpkpe_cnt"] += torch.tensor(B * K, dtype=torch.int64)

                # --- MPJPE (rad) : (B,Jr) 절대값 ---
                joint_err = torch.abs(
                    self.motion_joint_pos[upd_ids] - self.robot_joint_pos[upd_ids]
                )                                                                      # (B,Jr)
                joint_err = torch.nan_to_num(joint_err, nan=0.0, posinf=1e6, neginf=1e6)
                self._eval_metrics["mpjpe_sum"] += joint_err.sum(dtype=torch.float64)
                self._eval_metrics["mpjpe_cnt"] += torch.tensor(B * Jr, dtype=torch.int64)

                # --- Linear vel err (m/s) ---
                lin_vel_err = torch.norm(
                    self.motion_anchor_lin_vel_w[upd_ids] - self.robot_anchor_lin_vel_w[upd_ids], dim=-1
                )
                lin_vel_err = torch.nan_to_num(lin_vel_err, nan=0.0, posinf=1e6, neginf=1e6)
                self._eval_metrics["vel_sum"] += lin_vel_err.sum(dtype=torch.float64)
                self._eval_metrics["vel_cnt"] += torch.tensor(B, dtype=torch.int64)

                # --- Yaw vel err (rad/s) ---
                yaw_vel_err = torch.abs(
                    self.motion_anchor_ang_vel_w[upd_ids, 2] - self.robot_anchor_ang_vel_w[upd_ids, 2]
                )
                yaw_vel_err = torch.nan_to_num(yaw_vel_err, nan=0.0, posinf=1e6, neginf=1e6)
                self._eval_metrics["yaw_sum"] += yaw_vel_err.sum(dtype=torch.float64)
                self._eval_metrics["yaw_cnt"] += torch.tensor(B, dtype=torch.int64)

                # 프레임 카운트
                self._eval_metrics["n_frames"] += torch.tensor(B, dtype=torch.int64)

            # 3) "현재까지의 정확 평균"을 언제든 계산해서 찍을 수 있음
            def _safe_mean(sum_t, cnt_t):
                c = int(cnt_t.item())
                return float(sum_t.item() / c) if c > 0 else float("nan")

            cur_mpkpe_mm = _safe_mean(self._eval_metrics["mpkpe_sum"], self._eval_metrics["mpkpe_cnt"]) * 1000.0  # m->mm
            cur_mpjpe    = _safe_mean(self._eval_metrics["mpjpe_sum"], self._eval_metrics["mpjpe_cnt"])
            cur_vel      = _safe_mean(self._eval_metrics["vel_sum"],   self._eval_metrics["vel_cnt"])
            cur_yaw      = _safe_mean(self._eval_metrics["yaw_sum"],   self._eval_metrics["yaw_cnt"])

            print("==== Current statistics ====")
            print(f"# evaluated motions: {self._n_completed_motions.item()}")
            print(f"MPKPE (mm): {cur_mpkpe_mm:.3f}")
            print(f"MPJPE (rad): {cur_mpjpe:.5f}")
            print(f"Lin Vel Err (m/s): {cur_vel:.4f}")
            print(f"Yaw Vel Err (rad/s): {cur_yaw:.5f}")
            print(f"Env step {self._env.common_step_counter}")

        self._maybe_wandb_log_c_i()

    def _maybe_wandb_log_c_i(self) -> None:
        """
        Every curriculum_log_freq steps, plot c_i/E_i with matplotlib Agg backend,
        save to temp.png, and upload to W&B if a run is active.
        """
        step = getattr(self._env, "common_step_counter", None)
        if step is None:
            return

        if step % self.cfg.curriculum_log_freq != 0 or step == 0:
            return

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import wandb

            if getattr(wandb, "run", None) is None:
                return

            # ----- c_i plot -----
            ci_vals = self._c_i.detach().float().cpu().numpy()
            fig = plt.figure(figsize=(8, 3))
            ax = fig.add_subplot(111)
            ax.plot(ci_vals)
            ax.set_title("Completion Level $c_i$ (global bins)")
            ax.set_xlabel("Global index")
            ax.set_ylabel("$c_i$")
            ax.grid(True, linewidth=0.3, alpha=0.5)
            ax.set_ylim(0.0, 10.5)
            out_path = os.path.join(os.getcwd(), "temp.png")
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            wandb.log({"c_i_plot": wandb.Image(out_path)}, commit=False)

            # ----- E_i plot -----
            e_vals = self._E_i.detach().float().cpu().numpy()
            fig = plt.figure(figsize=(8, 3))
            ax = fig.add_subplot(111)
            ax.plot(e_vals)
            ax.set_title("Termination threshold $E_i$ (global bins)")
            ax.set_xlabel("Global index")
            ax.set_ylabel("$E_i$")
            ax.set_ylim(self.cfg.threshold_min-0.05, self.cfg.threshold_high+0.05)
            ax.grid(True, linewidth=0.3, alpha=0.5)
            out_path = os.path.join(os.getcwd(), "temp.png")
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            wandb.log({"e_i_plot": wandb.Image(out_path)}, commit=False)

            # ----- save raw ci as artifact-like file -----            
            run_dir = wandb.run.dir  # e.g. wandb/run-YYYYMMDD_HHMMSS-xxxx
            ci_file = os.path.join(run_dir, f"ci_step{step}.npy")
            np.save(ci_file, ci_vals)

            import gc
            gc.collect()

        except Exception as e:
            if getattr(self.cfg, "verbose", False):
                print(f"[wandb c_i plot] skipped: {e}")
                
    def _apply_local_press_ema(self, env_ids: torch.Tensor):
        """
        One-sided proportional press with floor (cap) and overlap-safe update.

        Steps
        - Invert E->c_hat from observed max_tracking_error (per env, at the peak).
        - alpha_need = 1 - c_hat / c_curr
        - alpha_eff  = max(alpha_base, alpha_need)
        - For x >= t (right tail):
            mul(x) = f_old(x) * (1 - alpha_eff * gamma^{Δt})
            cap(x) = f_peak_pre * (1 - alpha_eff) * gamma^{Δt}
            f_new(x) = max(mul(x), cap(x))   if f_old(x) > cap(x)
                    = f_old(x)              otherwise
        (Δt = (x - t) * dt)
        - This preserves multiplicative (state-proportional) decay but prevents
        over-pressing below the per-press floor, and is idempotent with overlaps.
        """
        if env_ids.numel() == 0:
            return

        # base hyper-params
        alpha_base = float(self.cfg.press_coeff)
        dt = getattr(self._cliplib, "_sim_dt", self._dt)

        # gamma (per-second) -> use safely clamped value
        gamma = float(getattr(self.cfg, "gamma", 0.67))
        gamma = float(min(max(gamma, 1e-6), 1.0 - 1e-6))

        half_window = int(math.ceil(self.cfg.update_window_sec / dt))
        if half_window <= 0:
            return

        # skip envs already guarded this step
        env_ids = env_ids[~self._no_update_mask[env_ids]]
        if env_ids.numel() == 0:
            return

        # center/time-window indices
        center = self._sel_idx[env_ids].long()     # (B,)
        L = self._motion_start[env_ids].long()
        R = self._motion_end[env_ids].long()

        # Right-only offsets [0..W]
        offsets = torch.arange(0, half_window + 1, device=self.device)           # (W+1,)
        idx_right = center[:, None] + offsets[None, :]                            # (B, W+1)
        mask = (idx_right >= L[:, None]) & (idx_right <= R[:, None])              # (B, W+1)
        if not mask.any():
            return

        # ---- Invert threshold: max_tracking_error -> c_hat per env ----
        mte = self._env._max_tracking_error[env_ids]  # (B,)
        t_l, t_h = self._t_l, self._t_h
        c_min = self.cfg.min_completion_level

        c_hat = torch.zeros_like(mte)

        # 1) GMT 스타일: max_error < t_l 구간
        mask_easy = mte < t_l
        if mask_easy.any():
            # GMT: (min(E_max / 0.15, 1))^5
            ratio = (mte[mask_easy] / self.cfg.threshold_min).clamp(max=1.0)
            ease = ratio.pow(5)                          # 에러 작을수록 << 1
            # 에러 작을수록 c_min에 더 가까워지도록
            c_hat[mask_easy] = ease
            # mte → 0.15 이하면    ratio ≈1, ease≈1,  c_hat≈1
            # mte → 0 에 가까우면  ratio≈0, ease≈0,  c_hat≈c_min

        # 2) 그 외 (기존 로그 맵핑 유지)
        mask_hard = ~mask_easy
        if mask_hard.any():
            E_clamped = torch.clamp(mte[mask_hard], min=t_l, max=t_h)
            denom = math.log(t_h / t_l)
            c_hat[mask_hard] = 1.0 + 9.0 * torch.log(E_clamped / t_l) / denom

        # ---- Absolute tail target + EMA update ----

        ema = float(self.cfg.press_ema)
        c_max = 10 # float(self.cfg.max_completion_level)

        k_sec = offsets.float() * dt                              # (W+1,)
        decay = torch.pow(gamma, k_sec)[None, :]                  # (1, W+1)

        # center target is c_hat
        # tail target: c_hat + (c_max - c_hat) * gamma^{Δt}
        # target_mat = c_hat[:, None] + (c_max - c_hat)[:, None] * decay                     # (B, W+1)
        target_mat = c_max - (c_max - c_hat)[:, None] * decay

        # flatten valid
        idx_valid    = idx_right[mask]
        target_valid = target_mat[mask]

        if idx_valid.numel() == 0:
            return

        cur = self._c_i[idx_valid]

        # upper clamp: never exceed target
        clamped = torch.minimum(cur, target_valid)

        # EMA approach (only if target is lower)
        upd = clamped < cur

        if upd.any():
            new_vals = cur.clone()
            new_vals[upd] = (1.0 - ema) * cur[upd] + ema * clamped[upd]

            self._c_i[idx_valid] = torch.clamp(
                new_vals,
                min=c_min,
                max=c_max
            )


        # guard for this step & record post-press center value
        self._no_update_mask[env_ids] = True
        self._last_update_ci[env_ids] = self._c_i[self._sel_idx[env_ids]]
