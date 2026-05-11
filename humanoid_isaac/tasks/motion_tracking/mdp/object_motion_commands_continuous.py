from __future__ import annotations

import math
import numpy as np
import os
import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING, Mapping
from datetime import datetime
import json

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import DEFORMABLE_TARGET_MARKER_CFG
from isaaclab.utils import configclass
from humanoid_isaac.assets import ASSET_DIR
from isaaclab.sensors import ContactSensor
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
    quaternion_to_matrix,
    quat_from_z_to_vec
)
from humanoid_isaac.isaac_utils.maths import compute_sdf, specs_to_pid
import isaaclab.sim as sim_utils
from humanoid_isaac.tasks.motion_tracking.reference_motion import MotionClipLoaderContinuous, TrajGenerator3D, JOINT_NAMES
from easydict import EasyDict
from .motion_commands_continuous import MotionCommandContinuous
from isaaclab.assets import RigidObject
import os
import joblib
from collections import defaultdict

if TYPE_CHECKING:
    from .motion_commands_cfg import ObjectMotionCommandContinuousCfg

from collections import deque
import re

LARGE_LIST = ["clothesstand",  "floorlamp",  "largebox",  "largetable",  "monitor",  "mop",  "mop_bottom",  "mop_top",  "plasticbox",  "smallbox",  "smalltable",  "suitcase",  "trashcan",  "tripod",  "vacuum",  "vacuum_bottom",  "vacuum_top",  "whitechair",  "woodchair",]
torch.set_printoptions(sci_mode=False, precision=4)

class ObjectMotionCommandContinuous(MotionCommandContinuous):
    cfg: ObjectMotionCommandContinuousCfg

    def __init__(self, cfg: ObjectMotionCommandContinuousCfg, env: ManagerBasedRLEnv):
        # if cfg.max_clip_seconds != 0.:
        #     print("[WARN] In HOI RL, clips are not used. Ignoring non-zero 'max_clip_seconds'.")
        #     cfg.max_clip_seconds = 0
            
        super().__init__(cfg, env)
        
        if self.cfg.save_generated_trajs:
            # saving assumes every object env uses generated trajectories
            assert float(self.cfg.fixed_gen_trajs_ratio) == 1.0
            assert self.cfg.use_gen_trajs

            self._gen_traj_target_per_obj = int(self.cfg.save_generated_trajs_per_obj) if hasattr(self.cfg, "save_generated_trajs_per_obj") else 1
            self._gen_traj_save_dir = str(self.cfg.save_generated_trajs_dir) if hasattr(self.cfg, "save_generated_trajs_dir") else "generated_trajs"
            self._gen_traj_dumped = False
            os.makedirs(self._gen_traj_save_dir, exist_ok=True)

            # obj_name -> list[(key, motion_dict)]
            self._gen_traj_save_buf: dict[str, list[tuple[str, dict]]] = {}
            self._gen_traj_save_counts: dict[str, int] = {}
            self._gen_traj_expected_obj_names: list[str] | None = None  # set lazily after cliplib is ready

        self.object : RigidObject = env.scene[cfg.obj_name]
        self.table: RigidObject = env.scene[cfg.table_name]
        
        
        self._set_object_meta()        
        
        # self._set_motion_ids()
        
        if len(self.obj_env_ids) != self.num_envs:
            assert self.cfg.body_motionlib_cfg is not None
            self._cliplib_body = MotionClipLoaderContinuous(
                motion_lib_cfg=self.cfg.body_motionlib_cfg, 
                device=self.device, 
                min_clip_s = self.cfg.min_clip_seconds,
                max_clip_s = self.cfg.max_clip_seconds,
            )
            
            self._sample_high_body = int(self._cliplib_body.sample_high)
        
        # for eval
        if self.cfg.eval_mode:
            print("sample_high:", int(self._sample_high))
            self._eval_metrics["obj_pos_sum"] = torch.tensor(0.0, dtype=torch.float64, device=self.device)
            self._eval_metrics["obj_pos_cnt"] = torch.tensor(0, dtype=torch.int64, device=self.device)
            self._eval_metrics["obj_ori_sum"] = torch.tensor(0.0, dtype=torch.float64, device=self.device)
            self._eval_metrics["obj_ori_cnt"] = torch.tensor(0, dtype=torch.int64, device=self.device)

            # success 판별(=motion_complete) 누적
            self._eval_metrics["succ_sum"] = torch.tensor(0, dtype=torch.int64, device=self.device)
            self._eval_metrics["succ_cnt"] = torch.tensor(0, dtype=torch.int64, device=self.device)

            self._eval_done_masks = torch.full((self.num_envs,), False, device=self.device)
            self._eval_cursor = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

            # 15cm error ratio tracking (per episode, recorded only on successful termination)
            self._eval_15cm_step_count = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)
            self._eval_15cm_within_count = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)
            self._eval_metrics["15cm_ratio_sum"] = torch.tensor(0.0, dtype=torch.float64, device=self.device)
            self._eval_metrics["15cm_ratio_cnt"] = torch.tensor(0, dtype=torch.int64, device=self.device)

            # ===== 추가: min_contact_dist tracking =====
            self._eval_metrics["hand_min_contact_dist_sum"] = torch.tensor(0.0, dtype=torch.float64, device=self.device)
            self._eval_metrics["hand_min_contact_dist_cnt"] = torch.tensor(0, dtype=torch.int64, device=self.device)

            self._grasp_timer = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
            self._grasp_succ_mask = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
            self._grasp_removable_mask = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)

            self._eval_ever_exceeded_30cm = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )

            self.move_start = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device )
            self.prev_motion_obj_pos = torch.zeros((self.num_envs,3), dtype=torch.float32, device=self.device )
            self.init_table_height = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device )

            # no randomization
            self.cfg.object_pose_range = {}
            self.cfg.object_velocity_range = {}
            
            # default mass
            env_ids = torch.arange(self.num_envs, device="cpu")
            
            if self.cfg.custom_obj_density:
                assert self.num_envs == 7
                density_scales = self.object.data.default_mass.new_tensor([0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0])  # (7,)

                indices = torch.arange(self.num_envs, device=density_scales.device)

                masses = self.object.data.default_mass.clone()
                masses *= density_scales.view(self.num_envs, *([1] * (masses.dim() - 1)))
                self.object.root_physx_view.set_masses(masses, indices)

                inertias = self.object.data.default_inertia.clone()
                inertias *= density_scales.view(self.num_envs, *([1] * (inertias.dim() - 1)))
                self.object.root_physx_view.set_inertias(inertias, indices)
            else:
                masses = self.object.data.default_mass.clone()
                self.object.root_physx_view.set_masses(masses, env_ids)

                inertias = self.object.data.default_inertia.clone()
                self.object.root_physx_view.set_inertias(inertias, env_ids)
            # masses = self.object.data.default_mass.clone()
            # self.object.root_physx_view.set_masses(masses, env_ids)

            # # inertia도 함께 복원 (중요)
            # inertias = self.object.data.default_inertia.clone()
            # self.object.root_physx_view.set_inertias(inertias, env_ids)

        
        self._base_joint_ids = [
            self.cfg.retargeted_joint_names_obj.index(joint) \
            for joint in self.cfg.retargeted_joint_names
        ]
        
        self._extra_joint_names = [
            joint for joint in self.cfg.retargeted_joint_names_obj \
            if joint not in self.cfg.retargeted_joint_names
        ]
        
        self._extra_joint_ids = [
            self.cfg.retargeted_joint_names_obj.index(joint) \
            for joint in self._extra_joint_names
        ]
        
        self.Jre = len(self._extra_joint_names)
        
        # joint extra
        self.motion_joint_pos_seq_extra = torch.zeros([self.num_envs, self.H, self.Jre], device=self.device)
        self.motion_joint_vel_seq_extra = torch.zeros([self.num_envs, self.H, self.Jre], device=self.device)
        
        self.motion_joint_pos_seq_all = torch.zeros([self.num_envs, self.H, self.J], device=self.device)
        self.motion_joint_vel_seq_all = torch.zeros([self.num_envs, self.H, self.J], device=self.device)
        
        self._base_joint_ids_r, self._base_joint_names_r = self.robot.find_joints(
            cfg.retargeted_joint_names, preserve_order=True
        )
        
        self._extra_joint_ids_r, self._extra_joint_names_r = self.robot.find_joints(
            self._extra_joint_names, preserve_order=True
        )
        self._extra_joint_ids_r = torch.as_tensor(self._extra_joint_ids_r, device=self.device, dtype=torch.long)
        # body extra
        extend_body_names_extra = [e_cfg["body_name"] for e_cfg in cfg.extend_config_obj if e_cfg not in cfg.extend_config]
        extend_body_parent_names_extra = [e_cfg["parent_name"] for e_cfg in cfg.extend_config_obj if e_cfg not in cfg.extend_config]
        extend_body_pos_extra = [e_cfg["pos"] for e_cfg in cfg.extend_config_obj if e_cfg not in cfg.extend_config]
        extend_body_rot_extra = [e_cfg["rot"] for e_cfg in cfg.extend_config_obj if e_cfg not in cfg.extend_config]
        
        self._body_names_extra = extend_body_names_extra
        
        self._body_names_extend_extra = self._body_names_extend + extend_body_names_extra
        
        self._additional_ids_extra = list(
            range(len(self._body_names_extend), len(self._body_names_extend_extra))
        )

        self._motion_body_ids_extend_extra = self._motion_body_ids_extend + self._additional_ids_extra
        self._tracked_body_ids = [
            self._body_names_extend_extra.index(i) for i in cfg.tracked_body_names_base
        ] # override
        
        # self._tracked_body_ids_base = [
        #     self._body_names_extend_extra.index(i) for i in cfg.tracked_body_names_base
        # ] # override
        
        tracked_body_names_extra = [
            name for name in cfg.tracked_body_names
            if name in self._body_names_extra
        ]

        # 2) extra 전용 리스트(self._body_names_extra) 기준 인덱스
        self._tracked_body_ids_extra = [
            self._body_names_extra.index(name)
            for name in tracked_body_names_extra
        ]
        
        self._tracked_body_ids_all = (
            self._tracked_body_ids + [id+len(self._body_names_extend) for id in self._tracked_body_ids_extra]
        )
        
        self.extend_body_parent_ids_extra = torch.tensor(
            [self._body_names_extend_extra.index(n) 
             for n in extend_body_parent_names_extra],
            dtype=torch.int32,
            device=self.device,
        )
 
        self.extend_body_pos_extra = torch.tensor(
            extend_body_pos_extra, dtype=torch.float32, device=self.device
        ).unsqueeze(0).repeat(self.num_envs, 1, 1)

        self.extend_body_rot_extra = torch.tensor(
            extend_body_rot_extra, dtype=torch.float32, device=self.device
        ).unsqueeze(0).repeat(self.num_envs, 1, 1)
 
        N_bxe = len(self._body_names_extend_extra) - len(self._body_names_extend)
        
        self.motion_body_pos_w_extend_seq_extra = torch.zeros([self.num_envs, self.H, N_bxe, 3], device=self.device)
        self.motion_body_quat_w_extend_seq_extra = torch.zeros([self.num_envs, self.H, N_bxe, 4], device=self.device)
        self.motion_body_lin_vel_w_extend_seq_extra = torch.zeros([self.num_envs, self.H, N_bxe, 3], device=self.device)
        self.motion_body_ang_vel_w_extend_seq_extra = torch.zeros([self.num_envs, self.H, N_bxe, 3], device=self.device)
        
        self.motion_body_pos_relative_w_extend_seq_extra = torch.zeros([self.num_envs, self.H, N_bxe, 3], device=self.device)
        self.motion_body_quat_relative_w_extend_seq_extra = torch.zeros([self.num_envs, self.H, N_bxe, 4], device=self.device)

        self.robot_body_pos_w_extra = torch.zeros([self.num_envs, N_bxe, 3], device=self.device)
        self.robot_body_quat_w_extra = torch.zeros([self.num_envs, N_bxe, 4], device=self.device)
        self.robot_body_quat_w_extra[:,:,0] = 1.
        self.robot_body_lin_vel_w_extra = torch.zeros([self.num_envs, N_bxe, 3], device=self.device)
        self.robot_body_ang_vel_w_extra = torch.zeros([self.num_envs, N_bxe, 3], device=self.device)
        
        # object / table
        self.motion_obj_pos_seq = torch.zeros([self.num_envs, self.H, 3], device=self.device)
        self.motion_obj_rot_seq = torch.zeros([self.num_envs, self.H, 4], device=self.device)
        self.motion_obj_lin_vel_seq = torch.zeros([self.num_envs, self.H, 3], device=self.device)
        self.motion_obj_ang_vel_seq = torch.zeros([self.num_envs, self.H, 3], device=self.device)
        self.motion_table_pos_seq = torch.zeros([self.num_envs, self.H, 3], device=self.device)
        self.motion_table_rot_seq = torch.zeros([self.num_envs, self.H, 4], device=self.device)

        N_bx = len(self._body_names_extend_extra)
        # self.motion_body_to_obj_mesh_seq = torch.zeros([self.num_envs, self.H, N_bx, 3], device=self.device)
        self.motion_body_to_obj_mesh_seq = torch.zeros([self.num_envs, self.H, N_bx, 3], device=self.device)
        self.motion_body_to_obj_mesh_seq_b = torch.zeros([self.num_envs, self.H, N_bx, 3], device=self.device)
        # self.robot_body_to_obj_mesh  = torch.zeros([self.num_envs, N_bx, 3], device=self.device)
        self.robot_body_to_obj_mesh_b_buf  = torch.zeros([self.num_envs, N_bx, 3], device=self.device)
        
        print("REMOVE THIS!!")
        self.robot_body_to_obj_mesh_b_buf_old  = torch.zeros([self.num_envs, N_bx, 3], device=self.device)

        # 필요하면 signed distance도 같이 들고 있어도 됨 (옵션)
        self.motion_body_sdf_seq = torch.zeros([self.num_envs, self.H, N_bx], device=self.device)
        self.robot_body_sdf_buf  = torch.zeros([self.num_envs, N_bx], device=self.device)

        self._contact_bodies = self._cliplib.m_cfg.contact_bodies
        self.Nc = len(self._contact_bodies)

        # ---- SMPL-X contact 버퍼 (55 joints) ----
        self.N_smplx = len(JOINT_NAMES)
        self.motion_smplx_contact_seq = torch.zeros(
            [self.num_envs, self.H, self.N_smplx],
            device=self.device,
            dtype=torch.bool,
        )

        # 기존 gt_contact는 "로봇 기준 contact"로 계속 유지 (motion_robot_contact로 사용)
        self.gt_contact_masks_seq = torch.zeros(
            [self.num_envs, self.H, self.Nc],
            device=self.device,
            dtype=torch.bool,
        )

        # 로봇 contact → SMPL-X joint 로 바꾼 값 (한 프레임 기준)
        self.robot_smplx_contact_buf = torch.zeros(
            [self.num_envs, self.N_smplx],
            device=self.device,
            dtype=torch.bool,
        )

        self.about_to_contact = torch.zeros(
            [self.num_envs, N_bx], device=self.device, dtype=torch.bool
        )

        self._smplx_to_robot_mat = torch.zeros(
            (self.N_smplx, self.Nc),
            dtype=torch.bool,
            device=self.device,
        )

        name_to_contact_idx = {name: i for i, name in enumerate(self._contact_bodies)}

        for j, j_name in enumerate(JOINT_NAMES):
            robot_names = self.cfg.smplx_to_robot.get(j_name, [])
            if isinstance(robot_names, str):
                robot_names = [robot_names]
            for rb_name in robot_names:
                idx = name_to_contact_idx.get(rb_name, None)
                if idx is None:
                    continue
                self._smplx_to_robot_mat[j, idx] = True
        
        self._contact_to_body_mat = torch.zeros(
            (self.Nc, N_bx), dtype=torch.bool, device=self.device
        )
        
        self._contact_lost_counter_buf = torch.zeros(
            (self.num_envs, self.Nc),
            dtype=torch.int32,
            device=self.device,
        )

        self._robot_contact_buf = torch.zeros(
            (self.num_envs, self.Nc),
            dtype=bool,
            device=self.device,
        )
        
        self.robot_contact_forces = torch.zeros((self.num_envs, self.Nc, 3), dtype=torch.float32, device=self.device,)

        for ci, c_name in enumerate(self._contact_bodies):
            if c_name in self._body_names_extend_extra:
                targets = [c_name]
            
            elif c_name not in self.cfg.contact_body_to_body:
                raise ValueError(f"{c_name} not defined in cfg.contact_body_to_body : {self.cfg.contact_body_to_body}")
            
            else:
                targets = self.cfg.contact_body_to_body[c_name]
                if isinstance(targets, str):
                    targets = [targets]

            for b_name in targets:
                bj = self._body_names_extend_extra.index(b_name)
                self._contact_to_body_mat[ci, bj] = True
        
        self._smplx_to_body_mat = (self._smplx_to_robot_mat.unsqueeze(-1) 
                            & self._contact_to_body_mat.unsqueeze(0)).any(dim=1)  
        


        all_ids = torch.tensor(self._base_joint_ids + self._extra_joint_ids, device=self.device, dtype=torch.int32)
        self._joint_order = torch.sort(all_ids)[1]
        self.gen_trajs_eplen_buffer = deque(maxlen=100)
        
        self.obj_env_complete_buffer = deque(maxlen=100)
        self.non_obj_env_complete_buffer = deque(maxlen=100)

        self.object_lifted = deque(maxlen=100)
        self._prev_robot_obj_pos_w = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._prev_robot_obj_rot_w = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
        self._prev_robot_anchor_pos_w = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._prev_robot_anchor_quat_w = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
        self._robot_obj_pos_diff_b = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._robot_obj_rot_diff_b = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)

        if len(self.cfg.longer_obj_command_ids)>0:
            self._motion_obj_long_command_pos = torch.zeros((self.num_envs, len(self.cfg.longer_obj_command_ids), 3), dtype=torch.float32, device=self.device)
            self._motion_obj_long_command_rot = torch.zeros((self.num_envs, len(self.cfg.longer_obj_command_ids), 4), dtype=torch.float32, device=self.device)
            self._motion_obj_long_command_lin_vel = torch.zeros((self.num_envs, len(self.cfg.longer_obj_command_ids), 3), dtype=torch.float32, device=self.device)
            self._motion_obj_long_command_ang_vel = torch.zeros((self.num_envs, len(self.cfg.longer_obj_command_ids), 3), dtype=torch.float32, device=self.device)
            self.longer_obj_command_ids = torch.tensor(self.cfg.longer_obj_command_ids, dtype=torch.int32, device=self.device)

        # synthetic trajectory
        self.generated_traj_env_mask = torch.full((self.num_envs,), False, device=self.device)

        if self.cfg.fixed_gen_trajs_ratio>=0.:
            if not self.cfg.use_gen_trajs:
                print("[WARN] setting 'use_gen_trajs=True' since 'fixed_gen_trajs_ratio' is set to non-negative value.")
                self.cfg.use_gen_trajs=True
            self._set_trajectory_generator(self.cfg.fixed_gen_trajs_ratio)
        
        if self.cfg.init_gen_trajs_ratio >0.:
            self._set_trajectory_generator(self.cfg.init_gen_trajs_ratio)
        
        if self.cfg.randomize_anchor_offset:
            self.anchor_offset_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
            self.anchor_offset_rot = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
            self._robot_obj_pos_diff_b_shifted = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
            self._robot_obj_rot_diff_b_shifted = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)

        # self._set_trajectory_generator(1.0)
        if self.cfg.filter_penetration:
            self._cliplib._build_valid_discrete_indices()
            assert self._cliplib.valid_discrete_mask is not None
            self._valid_masks = self._cliplib.valid_discrete_mask
            
        if self.cfg.filter_outside_contact:
            contact_sensor = env.scene.sensors[self.cfg.contact_sensor_name]
            prims = contact_sensor.cfg.filter_prim_paths_expr
            contact_link_names = [p.split("/Robot/")[-1] for p in prims]  # len=49

            # robot body 이름 목록 (53개)
            body_names = list(self.robot.body_names)

            # hand link 이름들 (dict key)
            hand_names = list(self.cfg.finger_joint_normals.keys())
            contact_ids = []
            body_ids = []
            normals_local = []

            for name in hand_names:
                contact_ids.append(contact_link_names.index(name))
                body_ids.append(body_names.index(name))
                normals_local.append(self.cfg.finger_joint_normals[name])

            # torch tensor로 캐싱 (GPU에 올려두면 더 빠름)
            device = self.device  # 사용 중인 device에 맞게
            self._hand_contact_ids = torch.tensor(contact_ids, dtype=torch.long, device=device)  # [Nh]
            self._hand_body_ids    = torch.tensor(body_ids,    dtype=torch.long, device=device)  # [Nh]
            self._hand_normals_l   = torch.tensor(normals_local, dtype=torch.float, device=device)  # [Nh,3]
            self._hand_link_names = hand_names
            self._bad_hand_contact = torch.zeros((self.num_envs, len(hand_names)), dtype=bool, device=device)

        # -------------------------
        # Object update-stop controls
        # -------------------------
        self.obj_update_stop_mask = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        # freeze 시작 "글로벌 step" (env 공통 step counter 기준)
        self.obj_update_stop_after_steps = torch.full(
            (self.num_envs,), -1, device=self.device, dtype=torch.long
        )
        # 이번 episode가 stop episode였는지 (episode length 분리 기록용)
        self.obj_episode_stop_flag = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)

        # stop episode length 기록 버퍼
        self.obj_stop_eplen_buffer = deque(maxlen=100)
        self.obj_nostop_eplen_buffer = deque(maxlen=100)

        self.skip_obj_pose = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self.skip_robot_pose = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self._ref_init_root_z = None     # (K,)
        self._ref_init_root_rot = None   # (K,4)
        self._ref_init_dof_pos = None    # (K,29)
        self._ref_init_K = 0
        self._end_idx_real   = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def _body_vec_to_smplx_vec(self, vec_body: torch.Tensor) -> torch.Tensor:
        """
        vec_body: [B, N_bx, 3]
        return:  [B, N_smplx, 3]
            각 SMPL-X joint마다 연결된 body들 중
            |vec|가 최소인 body의 vec를 선택
        """
        B, N_bx, _ = vec_body.shape
        Ns, N_bx2 = self._smplx_to_body_mat.shape
        assert N_bx == N_bx2
        device = vec_body.device

        # [B, 1, N_bx, 3] -> [B, Ns, N_bx, 3]
        vec_exp = vec_body.unsqueeze(1).expand(B, Ns, N_bx, 3)
        dist = torch.norm(vec_exp, dim=-1)  # [B, Ns, N_bx]

        # joint별 사용 body mask: [Ns, N_bx] -> [B, Ns, N_bx]
        mask = self._smplx_to_body_mat.unsqueeze(0).expand(B, -1, -1)

        # mask가 False인 곳은 큰 값으로 채워서 argmin에서 제외
        big = torch.full_like(dist, 1e6)
        dist_masked = torch.where(mask, dist, big)

        # joint별 최소 거리 body index
        min_idx = dist_masked.argmin(dim=-1)  # [B, Ns]

        # 인덱싱용 meshgrid
        B_idx, J_idx = torch.meshgrid(
            torch.arange(B, device=device),
            torch.arange(Ns, device=device),
            indexing="ij",
        )

        smplx_vec = vec_exp[B_idx, J_idx, min_idx]  # [B, Ns, 3]

        # 만약 어떤 joint는 매핑된 body가 하나도 없을 수 있음(모든 mask False)
        # 그 joint는 vec을 0으로 두는 게 안전
        has_any = mask.any(dim=-1)                  # [B, Ns]
        smplx_vec = torch.where(
            has_any.unsqueeze(-1),
            smplx_vec,
            torch.zeros_like(smplx_vec),
        )

        return smplx_vec

    @property
    def motion_smplx_to_obj_mesh_b(self):
        """
        [B, N_smplx, 3]
        motion_body_to_obj_mesh_b (body 기준) → SMPL-X joint 기준으로 변환
        """
        # 이미 heading frame 기준으로 변환된 벡터
        vec_body = self.motion_body_to_obj_mesh_b   # [B, N_bx, 3]
        return self._body_vec_to_smplx_vec(vec_body)

    @property
    def robot_smplx_to_obj_mesh_b(self):
        """
        [B, N_smplx, 3]
        robot_body_to_obj_mesh_b (body 기준) → SMPL-X joint 기준으로 변환
        """
        vec_body = self.robot_body_to_obj_mesh_b    # [B, N_bx, 3]
        return self._body_vec_to_smplx_vec(vec_body)

    def _update_completion_level(self, env_ids: torch.Tensor):
        if not self.cfg.use_adaptive_sampling and not self.cfg.eval_mode:
            return
        
        bad_obj_term_params = self._env.termination_manager._term_cfgs[3].params
        if not self.cfg.eval_mode:
            assert bad_obj_term_params['fixed_threshold']==None and bad_obj_term_params['norm_threshold']<=0.
        return super()._update_completion_level(env_ids)
        
    def _set_object_meta(self):
        if self.cfg.dummy_ratio == 0.0:
            self.obj_env_ids = torch.arange(self.num_envs, device=self.device)
            self.mix_data = False
        else:
            self.obj_env_ids = torch.arange(int(self.num_envs*(1-self.cfg.dummy_ratio)), device=self.device)
            self.mix_data = True
            assert self.cfg.body_motionlib_cfg is not None
        
        self.obj_env_mask = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.obj_env_mask[self.obj_env_ids] = True
        
        # self._env_obj_names = []
        self._env_obj_names = [None] * self.num_envs
        # try:
        assets_cfg = self._env.scene["object"].cfg.spawn.assets_cfg
        num_objs = len(assets_cfg)

        for k, env_id in enumerate(self.obj_env_ids.tolist()):
            asset_cfg = assets_cfg[k % num_objs]  # object env들에 대해서만 순환
            usd_path = asset_cfg.usd_path
            self._env_obj_names[env_id] = usd_path.split("/")[-2]

        # 1) 유니크한 오브젝트 이름만 추출
        unique_obj_names = sorted({n for n in self._env_obj_names if n is not None})
        
        self._unique_obj_names = unique_obj_names
        self._obj_group_index = {name: i for i, name in enumerate(unique_obj_names)}
        
        self._env_group_ids = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        for env_id, name in enumerate(self._env_obj_names):
            if name is not None:
                self._env_group_ids[env_id] = self._obj_group_index[name]

        bps_dict = {}
        surf_dict = {}
        mesh_dict = {}
        mesh_normal_dict = {}
        if self.cfg.load_mirrored_bps:
            mirrored_bps_dict = {}
        print("TRAIN OBJ", unique_obj_names)
        for obj_name in unique_obj_names:
            bps_path = os.path.join(self.cfg.bps_root_dir, obj_name, f"{obj_name}_bps.pkl")
            bps_code = joblib.load(bps_path)['bps_code'][0]

            if self.cfg.load_mirrored_bps:
                mirrored_bps_path = os.path.join(self.cfg.bps_root_dir, obj_name, f"{obj_name}_bps_mirror.pkl")
                mirrored_bps_code = joblib.load(mirrored_bps_path)['bps_code'][0]
                mirrored_bps_dict[obj_name] = mirrored_bps_code

            surface_points_path = os.path.join(self.cfg.bps_root_dir, obj_name, f"{obj_name}_sample_points.pkl")
            surface_points_offset = joblib.load(surface_points_path)
            
            mesh_points_path = os.path.join(self.cfg.bps_root_dir, obj_name, f"{obj_name}_sample_points_1024.pkl")
            mesh_points_data = joblib.load(mesh_points_path)
            mesh_points_offset = mesh_points_data['points']
            mesh_points_normals = mesh_points_data['normals']
                        
            bps_dict[obj_name] = bps_code
            surf_dict[obj_name] = surface_points_offset
            mesh_dict[obj_name] = mesh_points_offset
            mesh_normal_dict[obj_name] = mesh_points_normals

        self._is_large = [name in LARGE_LIST for name in self._env_obj_names]

        if not self.cfg.use_large:
            assert not any(self._is_large)
            
        self._is_large_env = torch.zeros( (self.num_envs,), dtype=torch.bool, device=self.device, )
        self._is_large_env[self.obj_env_ids] = torch.tensor( [self._is_large[eid] for eid in self.obj_env_ids.tolist()], device=self.device, dtype=torch.bool, )


        self._mesh_path = [os.path.join(self.cfg.bps_root_dir, "_ply_cache", obj_name, f"{obj_name}.ply") \
                            if is_large else None \
                            for obj_name, is_large in zip(self._env_obj_names, self._is_large)
                          ]

        # 2) 텐서 초기화 (env 기준)
        any_obj = self._env_obj_names[self.obj_env_ids[0].item()] 
        bps_sample = bps_dict[any_obj]
        surf_sample = surf_dict[any_obj]
        mesh_sample = mesh_dict[any_obj]
        mesh_normal_sample = mesh_normal_dict[any_obj]

        if self.cfg.load_mirrored_bps:
            self._bps_mirror = torch.zeros(
                (self.num_envs, *bps_sample.shape),
                dtype=torch.float32,
                device=self.device,
            )
        else:
            self._bps_mirror = None

        self._bps = torch.zeros(
            (self.num_envs, *bps_sample.shape),
            dtype=torch.float32, device=self.device
        )
        self._surface_points_offset = torch.zeros(
            (self.num_envs, *surf_sample.shape),
            dtype=torch.float32, device=self.device
        )
        
        self._mesh_points_offset = torch.zeros(
            (self.num_envs, *mesh_sample.shape),
            dtype=torch.float32, device=self.device
        )
        
        self._robot_mesh_points_w = torch.zeros(
            (self.num_envs, *mesh_sample.shape),
            dtype=torch.float32, device=self.device
        )
        
        self._motion_mesh_points_w = torch.zeros(
            (self.num_envs, *mesh_sample.shape),
            dtype=torch.float32, device=self.device
        )

        self._prev_robot_mesh_points_w = torch.zeros(
            (self.num_envs, *mesh_sample.shape),
            dtype=torch.float32, device=self.device
        )
        
        self._prev_motion_mesh_points_w = torch.zeros(
            (self.num_envs, *mesh_sample.shape),
            dtype=torch.float32, device=self.device
        )

        self._mesh_points_normal = torch.zeros(
            (self.num_envs, *mesh_normal_sample.shape),
            dtype=torch.float32, device=self.device
        )

        # # 3) env마다 할당
        for env_id in self.obj_env_ids.tolist():
            obj_name = self._env_obj_names[env_id]
            # obj_name은 "none"이면 안 됨
            self._bps[env_id] = torch.as_tensor(bps_dict[obj_name], device=self.device)
            self._surface_points_offset[env_id] = torch.as_tensor(surf_dict[obj_name], device=self.device)
            self._mesh_points_offset[env_id] = torch.as_tensor(mesh_dict[obj_name], device=self.device)
            self._mesh_points_normal[env_id] = torch.as_tensor(mesh_normal_dict[obj_name], device=self.device)

            if self.cfg.load_mirrored_bps:
                self._bps_mirror[env_id] = torch.as_tensor(mirrored_bps_dict[obj_name], device=self.device)

        N_surf = self._surface_points_offset.shape[1]
        self.motion_obj_surface_points_pos_seq = torch.zeros(
            (self.num_envs, self.H, N_surf, 3),
            dtype=torch.float32,
            device=self.device,
        )
        self.robot_obj_surface_points_pos = torch.zeros(
            (self.num_envs, N_surf, 3),
            dtype=torch.float32,
            device=self.device,
        )
        
        self._motion_obj_names = self._cliplib._obj_names
        
        self._motions_per_env_dict = {env_id: [] for env_id in range(self.num_envs)}
        for env_id in self.obj_env_ids.tolist():
            env_obj_name = self._env_obj_names[env_id]
            self._motions_per_env_dict[env_id] = [
                motion_id
                for motion_id, motion_obj_name in enumerate(self._motion_obj_names)
                if motion_obj_name == env_obj_name
            ]
        
        flat_bins = []
        offsets = []
        offset = 0

        for env_id in range(self.num_envs):
            motion_list = self._motions_per_env_dict.get(env_id, [])
            if len(motion_list) == 0:
                offsets.append((offset, offset))  # 후보 없음
                continue
            
            motion_ids = torch.tensor(motion_list, dtype=torch.long, device=self.device)
            base_idx = self._cliplib.get_first_discrete_index_for_motion(motion_ids)
            _, _, L, R = self._cliplib.map_discrete_index_to_range(base_idx)
            count = (R - L + 1).clamp_min(1)

            # ⚠ env_bins 는 “global discrete index” 리스트
            env_bins = []
            for b, c in zip(base_idx.tolist(), count.tolist()):
                env_bins.extend(range(b, b + c))

            # flat array 안쪽의 offset을 기록해야 함
            length = len(env_bins)
            offsets.append((offset, offset + length))
            offset += length

            flat_bins.append(torch.tensor(env_bins, dtype=torch.long))

        # flatten
        self._flat_candidates = torch.cat(flat_bins, dim=0).to(self.device)
        self._offsets = torch.tensor(offsets, dtype=torch.long, device=self.device)

        assert self._offsets[-1, 1] == self._flat_candidates.numel()
        
        if self.cfg.eval_mode and self.cfg.eval_method=="distribute":
            self._eval_group_cursor = torch.zeros(
                len(self._unique_obj_names),
                dtype=torch.long,
                device=self.device,
            )
        
            # grasp success용
            self._eval_metrics["grasp_succ_sum"] = torch.tensor(0, dtype=torch.int64, device=self.device)
            self._eval_metrics["grasp_succ_cnt"] = torch.tensor(0, dtype=torch.int64, device=self.device)

            # table removable 이후 경과시간 누적 (초 단위)
            self._grasp_timer = torch.zeros(self.num_envs, device=self.device)

            # grasp 성공 여부 latch (env별 1회만 카운트)
            self._grasp_succ_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        if not hasattr(self._env, "_object_masses"):
            masses_full = torch.zeros((self.num_envs,1), device=self.device, dtype=torch.float32)
            inertias_full = torch.zeros((self.num_envs,9), device=self.device, dtype=torch.float32)

            # obj_env_ids 순서가 root_physx_view 엔트리 순서와 동일하다는 전제
            masses_full[self.obj_env_ids] = self.object.root_physx_view.get_masses().to(self.device)
            inertias_full[self.obj_env_ids] = self.object.root_physx_view.get_inertias().to(self.device)

            self._env._object_masses = masses_full
            self._env._object_inertias = inertias_full
        
        large_env_ids = [eid for eid in self.obj_env_ids.tolist() if self._is_large[eid]]

        # 2) 각 large env의 후보 discrete index 구간을 flat_candidates에서 슬라이스로 모으기
        large_candidate_chunks = []
        for eid in large_env_ids:
            s, e = self._offsets[eid].tolist()
            if s == e:
                continue  # 후보 없음
            large_candidate_chunks.append(self._flat_candidates[s:e])

        if len(large_candidate_chunks) > 0:
            large_bins = torch.cat(large_candidate_chunks, dim=0).to(self.device)
        else:
            large_bins = torch.empty((0,), dtype=torch.long, device=self.device)

        # (권장) 범위 체크
        if large_bins.numel() > 0:
            assert large_bins.min() >= 0
            assert large_bins.max() < self._sample_high, \
                f"large bin out of range: max={large_bins.max().item()} sample_high={self._sample_high}"

        # sample_high 길이 mask 생성
        self.large_clip_mask = torch.zeros((self._sample_high,), dtype=torch.bool, device=self.device)
        self.large_clip_mask[large_bins] = True   # 중복이 있어도 True로 합쳐짐

        import gc
        gc.collect()

    def _compute_obj_mesh_world(
        self,
        obj_pos: torch.Tensor,
        obj_rot: torch.Tensor,
        env_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        return:
            mesh_world   : [E, N_mesh, 3]
            normal_world : [E, N_mesh, 3]
        """
        device = obj_pos.device

        if env_ids is None:
            mesh_offset = self._mesh_points_offset          # [E, N_mesh, 3] 이어야 함
            mesh_normal_local = self._mesh_points_normal    # [E, N_mesh, 3]
        else:
            env_ids = env_ids.to(device=device, dtype=torch.long)
            mesh_offset = self._mesh_points_offset[env_ids]       # [E, N_mesh, 3]
            mesh_normal_local = self._mesh_points_normal[env_ids] # [E, N_mesh, 3]

        E, N_mesh, _ = mesh_offset.shape
        assert obj_pos.shape[0] == E and obj_rot.shape[0] == E, \
            f"Batch mismatch: mesh E={E}, obj_pos={obj_pos.shape}, obj_rot={obj_rot.shape}"

        # --- points ---
        mesh_offset_flat = mesh_offset.reshape(-1, 3)               # [E*N_mesh, 3]
        obj_rot_flat = obj_rot.repeat_interleave(N_mesh, dim=0)     # [E*N_mesh, 4]

        mesh_rel_flat = quat_apply(obj_rot_flat, mesh_offset_flat)  # [E*N_mesh, 3]
        mesh_rel = mesh_rel_flat.view(E, N_mesh, 3)                 # [E, N_mesh, 3]

        mesh_world = obj_pos.unsqueeze(1) + mesh_rel                # [E, N_mesh, 3]
        # --- normals ---
        mesh_normal_flat = mesh_normal_local.reshape(-1, 3)         # [E*N_mesh, 3]
        normal_world_flat = quat_apply(obj_rot_flat, mesh_normal_flat)
        normal_world = normal_world_flat.view(E, N_mesh, 3)         # [E, N_mesh, 3]
        normal_world = torch.nn.functional.normalize(normal_world, dim=-1)

        return mesh_world, normal_world

    def _sample_clip(self, env_ids: torch.Tensor | None = None):
        device = self.device

        # ---------------------------------------------------------
        # env id 처리
        # ---------------------------------------------------------
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.int32, device=device)
        if env_ids.numel() == 0:
            return torch.empty(0, dtype=torch.long, device=device)

        env_ids_long = env_ids.to(torch.long)
        B = env_ids_long.numel()

        # ---------------------------------------------------------
        # 0) object env / body env 분리
        # ---------------------------------------------------------
        # obj_env_mask: [num_envs] bool (앞서 만들어둔 것)
        is_obj = self.obj_env_mask[env_ids_long]                # [B] bool
        obj_env_ids = env_ids_long[is_obj]                      # [B_obj]
        body_env_ids = env_ids_long[~is_obj]                    # [B_body]

        # 최종 선택 bin (global discrete index) 자리
        sel_all = torch.empty(B, dtype=torch.long, device=device)

        # =========================================================
        # A) OBJECT ENVS: 기존 cliplib + 후보/psi 로직
        # =========================================================
        if obj_env_ids.numel() > 0:
            env_ids_obj = obj_env_ids
            B_obj = env_ids_obj.numel()

            offs = self._offsets[env_ids_obj]     # [B_obj, 2]
            starts = offs[:, 0]
            ends   = offs[:, 1]
            lengths = ends - starts               # [B_obj]

            # object env는 후보가 있어야 정상 (없으면 upstream에서 구성 오류)
            assert torch.all(lengths > 0), "Some object-env has no motion candidates!"

            L_max = int(lengths.max().item())
            idx_rel = torch.arange(L_max, device=device).unsqueeze(0).expand(B_obj, -1)
            idx_flat = starts.unsqueeze(1) + idx_rel
            valid_mask = idx_rel < lengths.unsqueeze(1)

            flat_max = self._flat_candidates.numel() - 1
            idx_flat_safe = torch.clamp(idx_flat, max=flat_max)
            candidates = self._flat_candidates[idx_flat_safe]    # [B_obj, L_max]

            # ---------------------------
            # eval / train 분기 (기존 유지)
            # ---------------------------
            if self.cfg.eval_mode:
                if self.cfg.eval_method == "distribute":
                    # group_ids는 object env에 대해서만
                    group_ids = self._env_group_ids[env_ids_obj]  # [B_obj]

                    local_idx = torch.empty(B_obj, dtype=torch.long, device=device)
                    overflow  = torch.zeros(B_obj, dtype=torch.bool, device=device)

                    from collections import defaultdict
                    group_to_env_list = defaultdict(list)
                    group_ids_list = group_ids.tolist()
                    lengths_list = lengths.tolist()

                    for i, g in enumerate(group_ids_list):
                        group_to_env_list[g].append(i)

                    for g, idx_list in group_to_env_list.items():
                        base = int(self._eval_group_cursor[g].item())
                        for j, i_env in enumerate(idx_list):
                            li = base + j
                            L_env = lengths_list[i_env]
                            if li >= L_env:
                                local_idx[i_env] = L_env - 1
                                overflow[i_env] = True
                            else:
                                local_idx[i_env] = li
                        self._eval_group_cursor[g] = base + len(idx_list)

                    sel_obj = candidates[torch.arange(B_obj, device=device), local_idx]
                    # sel_obj[:] = 0
                else:
                    cursor = self._eval_cursor[env_ids_obj]
                    local_idx = torch.minimum(cursor, lengths - 1)
                    sel_obj = candidates[torch.arange(B_obj, device=device), local_idx]
                    self._eval_cursor[env_ids_obj] = cursor + 1
                    overflow = cursor >= lengths

                if overflow.any():
                    # env_ids_obj는 long이라 그대로 인덱싱 OK
                    self._eval_done_masks[env_ids_obj[overflow]] = True
                    
                prob = torch.full(
                    (self._sample_high,),
                    1.0 / float(self._sample_high),
                    device=device,
                )
            else:
                use_adaptive = bool(self.cfg.use_adaptive_sampling)
                if use_adaptive:
                    c_i_local = self._c_i[candidates] * valid_mask
                        
                    c_i_local_clamped = torch.clamp(c_i_local, min=1e-8)
                    sum_local = c_i_local_clamped.sum(dim=-1, keepdim=True) + 1e-12
                    prob_local = c_i_local_clamped / sum_local
                else:
                    prob_local = valid_mask.float()
                    sum_local = prob_local.sum(dim=-1, keepdim=True) + 1e-12
                    prob_local = prob_local / sum_local

                global_prob_accum = torch.zeros_like(self._c_i, dtype=torch.float32)
                prob_flat = (prob_local * valid_mask).reshape(-1)
                cand_flat = candidates.reshape(-1)
                global_prob_accum.index_add_(0, cand_flat, prob_flat)
                prob = global_prob_accum / (global_prob_accum.sum() + 1e-12)

                logits = torch.log(prob_local + 1e-12).masked_fill(~valid_mask, float("-inf"))
                gumbel = -torch.log(-torch.log(torch.rand_like(logits)))
                sample_idx = torch.argmax(logits + gumbel, dim=-1)
                sel_obj = candidates[torch.arange(B_obj, device=device), sample_idx]

                # priortize_init_prob / random_init_prob (기존 유지)
                if use_adaptive:
                    p1 = float(self.cfg.priortize_init_prob)
                    p2 = float(self.cfg.random_init_prob)
                    if p1 > 0.0:
                        bern = torch.rand(B_obj, device=device) < p1
                        if bern.any():
                            base_ci = self._c_i[candidates] * valid_mask
                            noise = torch.rand_like(base_ci) * 1e-6
                            best_idx = torch.argmax(base_ci + noise, dim=-1)
                            sel_obj[bern] = candidates[torch.arange(B_obj, device=device)[bern], best_idx[bern]]

                    if p2 > 0.0:
                        bern2 = torch.rand(B_obj, device=device) < p2
                        if bern2.any():
                            _, _, m_start_all, m_end_all = self._cliplib.map_discrete_index_to_range(sel_obj)
                            m_start = m_start_all[bern2]
                            m_end   = m_end_all[bern2]
                            center  = sel_obj[bern2]
                            w = int(self.cfg.random_init_window)
                            if w > 0:
                                low  = torch.maximum(center - w, m_start)
                                high = torch.minimum(center + w, m_end)
                                width = (high - low + 1)
                                rnd = torch.floor(torch.rand_like(width, dtype=torch.float32) * width).to(torch.long)
                                sel_obj[bern2] = low + rnd

                    p3 = float(self.cfg.priortize_within_init_prob)
                    if p3 > 0.0:
                        bern3 = torch.rand(B_obj, device=device) < p3
                        if bern3.any():
                            # 현재 sel_obj가 속한 motion 범위
                            _, _, m_start_all, m_end_all = self._cliplib.map_discrete_index_to_range(sel_obj)

                            m_start = m_start_all[bern3]  # [K]
                            m_end   = m_end_all[bern3]    # [K]
                            K = m_start.numel()

                            # 각 env의 motion 길이 (inclusive)
                            motion_len = (m_end - m_start + 1)  # [K]
                            Lm_max = int(motion_len.max().item())

                            # [K, Lm_max] 범위 index 생성
                            rel = torch.arange(Lm_max, device=device).unsqueeze(0).expand(K, -1)  # [K, Lm_max]
                            idx = m_start.unsqueeze(1) + rel                                      # [K, Lm_max]
                            valid = rel < motion_len.unsqueeze(1)                                 # [K, Lm_max]

                            # safety clamp (혹시 모를 out of bound)
                            flat_max = self._c_i.numel() - 1
                            idx_safe = torch.clamp(idx, max=flat_max)

                            # completion score
                            score = self._c_i[idx_safe]

                            # valid 아닌 곳은 매우 작은 값으로 마스킹
                            # (argmax용)
                            score_masked = score.masked_fill(~valid, float("-inf"))

                            # tie-break noise (완전 동일 값일 때 한쪽으로 쏠림 방지)
                            noise = torch.rand_like(score_masked) * 1e-6
                            best_rel = torch.argmax(score_masked + noise, dim=-1)     # [K]
                            best_idx = idx_safe[torch.arange(K, device=device), best_rel]  # [K]

                            sel_obj[bern3] = best_idx
            
            sel_all[is_obj] = sel_obj
            
            # object env에 대해서는 object cliplib로 range 업데이트
            s_idx, e_idx, m_start, m_end = self._cliplib.map_discrete_index_to_range(sel_obj)

            # self._sel_idx[env_ids_obj]      = 15813
            # self._curr_idx[env_ids_obj]     = 16199
            # self._start_idx[env_ids_obj]    = 16199
            # self._end_idx[env_ids_obj]      = 16323
            # self._motion_start[env_ids_obj] = 15624
            # self._motion_end[env_ids_obj]   = 16132
            
            self._sel_idx[env_ids_obj]      = sel_obj
            self._curr_idx[env_ids_obj]     = s_idx
            self._start_idx[env_ids_obj]    = s_idx
            self._end_idx[env_ids_obj]      = e_idx
            self._end_idx_real[env_ids_obj]      = e_idx
            self._motion_start[env_ids_obj] = m_start
            self._motion_end[env_ids_obj]   = m_end
    
            H = -(prob * (prob + 1e-12).log()).sum()
            H_norm = H / math.log(float(self._sample_high))
            self.metrics["sampling_entropy"][:]      = H_norm
            self.metrics["sampling_top1_prob"][:]    = prob.max()
            self.metrics["completion_level"][:]      = torch.mean(self._c_i)
            self.metrics["termination_threshold"][:] = torch.mean(self._E_i)
            self.metrics["num_clips"][:]             = self._sample_high
    
        # =========================================================
        # B) NON-OBJECT ENVS: body cliplib에서 "항상 균등 샘플"
        # =========================================================
        if body_env_ids.numel() > 0:
            env_ids_body = body_env_ids
            B_body = env_ids_body.numel()

            # 균등 샘플: [0, sample_high_body)
            # (원하면 gumbel 필요 없이 randint 사용)
            sel_body = torch.randint(
                low=0,
                high=int(self._sample_high_body),
                size=(B_body,),
                device=device,
                dtype=torch.long,
            )

            # sel_all에 삽입
            sel_all[~is_obj] = sel_body

            # body cliplib로 range 업데이트 (object와 동일한 필드 공유)
            s_idx, e_idx, m_start, m_end = self._cliplib_body.map_discrete_index_to_range(sel_body)
            self._sel_idx[env_ids_body]      = sel_body
            self._curr_idx[env_ids_body]     = s_idx
            self._start_idx[env_ids_body]    = s_idx
            self._end_idx[env_ids_body]      = e_idx
            self._end_idx_real[env_ids_body]      = e_idx
            self._motion_start[env_ids_body] = m_start
            self._motion_end[env_ids_body]   = m_end

        # ---------------------------------------------------------
        # 공통 검증: 각 env의 sel이 motion range 안에 있는지
        # (object/body 각각 업데이트했으니 전체로 검사 가능)
        # ---------------------------------------------------------
        assert torch.all(self._motion_start[env_ids_long] <= self._sel_idx[env_ids_long])
        assert torch.all(self._sel_idx[env_ids_long] <= self._motion_end[env_ids_long])

        return sel_all

    # -------------------------------------------------------------------------
    # Metrics
    # -------------------------------------------------------------------------
    def _init_metrics_buffer(self):
        super()._init_metrics_buffer()
        self.metrics["error_obj_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_obj_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["contact_aligned"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_contact_dist"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_surface_dist"] = torch.zeros(self.num_envs, device=self.device)
        
        self.metrics["gen_traj_eplen"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["obj_env_completion_rate"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["non_obj_env_completion_rate"] = torch.zeros(self.num_envs, device=self.device)

        self.metrics["obj_lifted"] = torch.zeros(self.num_envs, device=self.device)

        self.metrics["bad_contact"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["max_contact_force"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["mean_valid_contact_force"] = torch.zeros(self.num_envs, device=self.device)
        
        if self.cfg.obj_state_stop_prob > 0:
            self.metrics["obj_state_stopped_traj_eplen"] = torch.zeros(self.num_envs, device=self.device)
            self.metrics["obj_state_notstopped_traj_eplen"] = torch.zeros(self.num_envs, device=self.device)
            
        if self.cfg.eval_mode:
            self._eval_metrics.update({
                "grasp_succ_cnt": torch.tensor(0, dtype=torch.int64, device=self.device),
                "grasp_removable_cnt": torch.tensor(0, dtype=torch.int64, device=self.device),
            })
        
    # @property
    # def _E_i(self):
    #     return torch.full((self._sample_high,), self._t_l, device=self.device)

    @property
    def motion_smplx_contact(self):
        # 현재 프레임 기준 SMPL-X GT
        return self.motion_smplx_contact_seq[:, 0]   # [N_env, N_smplx]

    @property
    def motion_robot_contact(self):
        # 현재 프레임 기준 로봇 GT (기존 gt_contact 역할)
        return self.gt_contact_masks_seq[:, 0]       # [N_env, Nc]

    @property
    def robot_smplx_contact(self):
        # _compute_extend() 호출과 동기화해서 버퍼를 써도 되고
        if (self.last_update_timestamp != self._env.common_step_counter) or \
            (self._resampled and (not self._updated_after_resample)):
            self._compute_extend()
        return self.robot_smplx_contact_buf          # [N_env, N_smplx]

    @property
    def tracking_error_threshold(self):
        return self._E_i

    @property
    def motion_obj_pos(self):
        return self.motion_obj_pos_seq[:, 0]

    @property
    def motion_obj_rot(self):
        return self.motion_obj_rot_seq[:, 0]

    @property
    def motion_obj_lin_vel(self):
        return self.motion_obj_lin_vel_seq[:, 0]

    @property
    def motion_obj_ang_vel(self):
        return self.motion_obj_ang_vel_seq[:, 0]

    @property
    def _obj_mask_f(self):
        # float mask: [N, 1] or [N, 1, 1] 용
        return self.obj_env_mask.to(self.device).unsqueeze(-1)

    @property
    def robot_obj_pos(self):
        return self.object.data.root_pos_w

    @property
    def robot_obj_lin_vel(self):
        return self.object.data.root_lin_vel_w
    
    @property
    def robot_obj_rot(self):
        return self.object.data.root_quat_w
    
    @property
    def robot_obj_ang_vel(self):
        return self.object.data.root_ang_vel_w
    
    @property
    def robot_body_pos_w_all(self):
        return torch.cat([self.robot_body_pos_w_extend, 
                          self.robot_body_pos_w_extra], dim=1)
    
    @property
    def robot_body_quat_w_all(self):
        return torch.cat([self.robot_body_quat_w_extend, 
                          self.robot_body_quat_w_extra], dim=1)

    @property
    def robot_body_lin_vel_w_all(self):
        return torch.cat([self.robot_body_lin_vel_w_extend, 
                          self.robot_body_lin_vel_w_extra], dim=1)
    
    @property
    def robot_body_ang_vel_w_all(self):
        return torch.cat([self.robot_body_ang_vel_w_extend, 
                          self.robot_body_ang_vel_w_extra], dim=1)
    
    @property
    def motion_body_pos_relative_w_extend_extra(self):
        return self.motion_body_pos_relative_w_extend_seq_extra[:, 0]
    
    @property
    def motion_body_quat_relative_w_extend_extra(self):
        return self.motion_body_quat_relative_w_extend_seq_extra[:, 0]

    @property
    def motion_body_lin_vel_w_extend_extra(self):
        return self.motion_body_lin_vel_w_extend_seq_extra[:, 0]

    @property
    def motion_body_ang_vel_w_extend_extra(self):
        return self.motion_body_ang_vel_w_extend_seq_extra[:, 0]

    @property
    def motion_body_pos_relative_w_all_seq(self):
        return torch.cat([self.motion_body_pos_relative_w_extend_seq, 
                          self.motion_body_pos_relative_w_extend_seq_extra], dim=2)
    
    @property
    def motion_body_quat_relative_w_all_seq(self):
        return torch.cat([self.motion_body_quat_relative_w_extend_seq, 
                          self.motion_body_quat_relative_w_extend_seq_extra], dim=2)
    
    @property
    def motion_body_lin_vel_w_all_seq(self):
        return torch.cat([self.motion_body_lin_vel_w_extend_seq, 
                          self.motion_body_lin_vel_w_extend_seq_extra], dim=2)
    
    @property
    def motion_body_ang_vel_w_all_seq(self):
        return torch.cat([self.motion_body_ang_vel_w_extend_seq, 
                          self.motion_body_ang_vel_w_extend_seq_extra], dim=2)

    @property
    def motion_body_pos_relative_w_all(self):
        return self.motion_body_pos_relative_w_all_seq[:,0]

    @property
    def motion_body_quat_relative_w_all(self):
        return self.motion_body_quat_relative_w_all_seq[:,0]

    @property
    def motion_body_lin_vel_w_all(self):
        return self.motion_body_lin_vel_w_all_seq[:,0]

    @property
    def motion_body_ang_vel_w_all(self):
        return self.motion_body_ang_vel_w_all_seq[:,0]

    @property
    def motion_obj_surface_points_pos(self):
        return self.motion_obj_surface_points_pos_seq[:, 0]

    @property
    def motion_body_sdf(self):
        return self.motion_body_sdf_seq[:, 0]

    @property
    def motion_body_to_obj_mesh_b(self):
        return self.motion_body_to_obj_mesh_seq_b[:, 0]

    @property
    def motion_joint_pos_all(self):
        return self.motion_joint_pos_seq_all[:,0]

    @property
    def motion_joint_vel_all(self):
        return self.motion_joint_vel_seq_all[:,0]

    @property
    def motion_joint_pos_extra(self):
        return self.motion_joint_pos_seq_extra[:,0]

    @property
    def motion_joint_vel_extra(self):
        return self.motion_joint_vel_seq_extra[:,0]

    @property
    def robot_joint_pos_extra(self):
        return torch.index_select(
            self.robot.data.joint_pos, 1, self._extra_joint_ids_r
        )

    @property
    def robot_joint_vel_extra(self):
        return torch.index_select(
            self.robot.data.joint_vel, 1, self._extra_joint_ids_r
        )
        
    @property
    def robot_joint_pos_all(self):
        return torch.cat([self.robot_joint_pos, self.robot_joint_pos_extra], dim=-1)[:,self._joint_order]

    @property
    def robot_joint_vel_all(self):
        return torch.cat([self.robot_joint_vel, self.robot_joint_vel_extra], dim=-1)[:,self._joint_order]

    @property
    def gt_contact_masks(self):
        return self.gt_contact_masks_seq[:, 0]

    @property
    def robot_body_sdf(self):
        if (self.last_update_timestamp != self._env.common_step_counter) or \
            (self._resampled and (not self._updated_after_resample)):
            self._compute_extend()
        return self.robot_body_sdf_buf

    @property
    def robot_body_to_obj_mesh_b(self):
        if (self.last_update_timestamp != self._env.common_step_counter) or \
            (self._resampled and (not self._updated_after_resample)):
            self._compute_extend()
        return self.robot_body_to_obj_mesh_b_buf

    @property
    def robot_body_to_obj_mesh_b_old(self):
        if (self.last_update_timestamp != self._env.common_step_counter) or \
            (self._resampled and (not self._updated_after_resample)):
            self._compute_extend()
        return self.robot_body_to_obj_mesh_b_buf_old

    @property
    def robot_contact(self):
        if (self.last_update_timestamp != self._env.common_step_counter) or \
            (self._resampled and (not self._updated_after_resample)):
            self._compute_extend()
        return self._robot_contact_buf

    @property
    def contact_lost_counter(self):
        if (self.last_update_timestamp != self._env.common_step_counter) or \
            (self._resampled and (not self._updated_after_resample)):
            self._compute_extend()
        return self._contact_lost_counter_buf

    def _ensure_extend_computed(self):
        if (self.last_update_timestamp != self._env.common_step_counter) or \
            (self._resampled and (not self._updated_after_resample)):
            self._compute_extend()

    @property
    def _body_names_all(self):
        return self._body_names_extend_extra

    def _maybe_build_ref_init_cache(self):
        if self._ref_init_root_z is not None:
            return

        path = getattr(self.cfg, "random_ref_init_file_path", "")
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(path)
            self._ref_init_root_z = torch.empty((0,), device=self.device)
            self._ref_init_root_rot = torch.empty((0,4), device=self.device)
            self._ref_init_dof_pos = torch.empty((0,29), device=self.device)
            self._ref_init_K = 0
            return

        db = joblib.load(path)
        keys = list(db.keys())
        K = len(keys)
        if K == 0:
            self._ref_init_root_z = torch.empty((0,), device=self.device)
            self._ref_init_root_rot = torch.empty((0,4), device=self.device)
            self._ref_init_dof_pos = torch.empty((0,29), device=self.device)
            self._ref_init_K = 0
            return

        # CPU에서 한 번만 모아서
        root_z_list = []
        root_rot_list = []
        dof_pos_list = []

        for k in keys:
            item = db[k]

            # ---------- root_trans ----------
            rt = np.asarray(item["root_trans"], dtype=np.float32)
            if rt.ndim == 0:
                # z만 저장된 경우로 간주
                z0 = float(rt)
            elif rt.ndim == 1:
                # (3,) = [x,y,z]
                assert rt.shape[0] == 3, f"[ref_init] root_trans shape wrong: {rt.shape}"
                z0 = float(rt[2])
            else:
                # (T,3)
                assert rt.shape[-1] == 3, f"[ref_init] root_trans shape wrong: {rt.shape}"
                z0 = float(rt[0, 2])

            # ---------- root_rot ----------
            rr = np.asarray(item["root_rot"], dtype=np.float32)
            if rr.ndim == 1:
                assert rr.shape[0] == 4, f"[ref_init] root_rot shape wrong: {rr.shape}"
                rr0 = rr
            else:
                assert rr.shape[-1] == 4, f"[ref_init] root_rot shape wrong: {rr.shape}"
                rr0 = rr[0]

            # ---------- dof_pos ----------
            dp = np.asarray(item["dof_pos"], dtype=np.float32)
            if dp.ndim == 1:
                # (29,)
                dp0 = dp
            else:
                # (T,29)
                dp0 = dp[0]

            # (옵션) 손(extra joint)을 0으로 만들 계획이면 여기서가 아니라
            # 나중에 joint_pos에 write할 때 self.Jr: 를 0으로 하는 게 더 안전함.

            root_z_list.append(z0)
            root_rot_list.append(rr0)
            dof_pos_list.append(dp0)

        root_z = np.asarray(root_z_list, dtype=np.float32)                 # (K,)
        root_rot = np.asarray(root_rot_list, dtype=np.float32)             # (K,4)
        dof_pos = np.asarray(dof_pos_list, dtype=np.float32)               # (K,29)

        # GPU로 한 번에 올림
        self._ref_init_root_z = torch.as_tensor(root_z, device=self.device)
        self._ref_init_root_rot = torch.as_tensor(root_rot, device=self.device)[...,[3,0,1,2]]
        self._ref_init_dof_pos = torch.as_tensor(dof_pos, device=self.device)
        self._ref_init_K = K
        
    def _sample_ref_init_first_frame(self, n: int):
        self._maybe_build_ref_init_cache()
        if self._ref_init_K == 0 or n <= 0:
            return None

        # GPU에서 인덱스 생성
        idx = torch.randint(0, self._ref_init_K, (n,), device=self.device)

        root_z = self._ref_init_root_z[idx]           # (n,)
        root_rot = self._ref_init_root_rot[idx]       # (n,4)
        dof_pos = self._ref_init_dof_pos[idx]         # (n,29)

        return root_z, root_rot, dof_pos

    def _prefetch_command_horizon(self, env_ids: torch.Tensor):
        if env_ids.numel() == 0:
            return

        device = self.device
        H = self.H
        offs = torch.arange(H, device=device).unsqueeze(0)  # [1, H]

        # obj/body 분리
        is_obj = self.obj_env_mask[env_ids]                 # env_ids는 long일 수도 있으니 dtype 확인 필요
        env_ids_obj  = env_ids[is_obj]
        env_ids_body = env_ids[~is_obj]

        # 내부 유틸: 한 subset을 처리해서 버퍼에 write
        def _run_subset(env_sub: torch.Tensor, cliplib, is_body: bool):
            if env_sub.numel() == 0:
                return None

            E = env_sub.numel()
            Nbe = len(self._body_names_extend_extra)
            Nb  = len(self._body_names_extend)
            base_idx = self._curr_idx[env_sub]   # [E]
            end      = self._end_idx[env_sub]    # [E]

            idxs_raw = base_idx.unsqueeze(1) + offs            # [E, H]
            end_2d   = end.unsqueeze(1)                        # [E, 1]
            idxs     = torch.minimum(idxs_raw, end_2d)         # [E, H]
            past_mask = (idxs_raw > end_2d)                    # [E, H]

            idxs_flat = idxs.reshape(-1)                       # [E*H]

            offset = self._env.scene.env_origins[env_sub]      # [E, 3]
            offset_flat = offset.repeat_interleave(H, dim=0)   # [E*H, 3]

            motion_res = cliplib.get_motion_state(idxs_flat, offset=offset_flat.to(device))
            for k, v in motion_res.items():
                motion_res[k] = v.to(device)

            # height_scanner 보정 (공통)
            if hasattr(self._env.scene.sensors, "height_scanner"):
                terrain_h = self._env.scene.sensors["height_scanner"].data.ray_hits_w.clone()[env_sub, 2].unsqueeze(1)  # [E,1]
                terrain_h_flat = terrain_h.repeat(1, H).reshape(-1, 1)                                                  # [E*H,1]
                delta_height = terrain_h_flat - offset_flat[:, 2:3]
                motion_res["root_pos"][:, 2] += delta_height.flatten()
                if "rg_pos" in motion_res:
                    motion_res["rg_pos"][:, :, 2] += delta_height
                if "rg_pos_t" in motion_res:
                    motion_res["rg_pos_t"][:, :, 2] += delta_height

            # xyzw -> wxyz
            for key, value in list(motion_res.items()):
                if hasattr(value, "shape") and value.shape[-1] == 4:
                    motion_res[key] = value[..., [3, 0, 1, 2]]

            # ---------------------------
            # dof 차원 처리 (중요)
            # body clip: Jr만 제공한다고 했으니 Jr+Jre로 pad
            # ---------------------------
            if is_body:
                # dof_pos / dof_vel이 [E*H, Jr]라 가정
                Jr, Jre = self.Jr, self.Jre
                # [E*H, Jr+Jre]로 패딩(추가 관절은 0)
                dof_pos_full = torch.zeros((E*H, Jr + Jre), device=device, dtype=torch.float32)
                dof_vel_full = torch.zeros((E*H, Jr + Jre), device=device, dtype=torch.float32)
                dof_pos_full[:, self._base_joint_ids] = motion_res["dof_pos"]
                dof_vel_full[:, self._base_joint_ids] = motion_res["dof_vel"]
                motion_res["dof_pos"] = dof_pos_full
                motion_res["dof_vel"] = dof_vel_full
                
                rg_pos_t_full = torch.zeros((E*H, Nbe, 3), device=device, dtype=torch.float32)
                rg_rot_t_full = torch.zeros((E*H, Nbe, 4), device=device, dtype=torch.float32)
                body_vel_t_full = torch.zeros((E*H, Nbe, 3), device=device, dtype=torch.float32)
                body_ang_vel_t_full = torch.zeros((E*H, Nbe, 3), device=device, dtype=torch.float32)
                
                rg_pos_t_full[:, :Nb] = motion_res["rg_pos_t"]
                rg_rot_t_full[:, :Nb] = motion_res["rg_rot_t"]
                rg_rot_t_full[:, Nb:, 0] = 1.0
                body_vel_t_full[:, :Nb] = motion_res["body_vel_t"]
                body_ang_vel_t_full[:, :Nb] = motion_res["body_ang_vel_t"]
                
                motion_res["rg_pos_t"]  = rg_pos_t_full
                motion_res["rg_rot_t"] = rg_rot_t_full
                motion_res["body_vel_t"] = body_vel_t_full
                motion_res["body_ang_vel_t"] = body_ang_vel_t_full

                motion_res["obj_pos"] = torch.zeros((E*H, 3), device=device)
                motion_res["obj_rot"] = torch.zeros((E*H, 4), device=device)
                motion_res["obj_vel"] = torch.zeros((E*H, 3), device=device)
                motion_res["obj_ang_vel"] = torch.zeros((E*H, 3), device=device)

                motion_res["table_pos"] = torch.zeros((E*H, 3), device=device)
                motion_res["table_rot"] = torch.zeros((E*H, 4), device=device)

                motion_res["obj_rot"][:, 0] = 1.0    # w=1
                motion_res["table_rot"][:, 0] = 1.0  # w=1

                # contact_mask shape: [E*H, N_smplx] 라고 가정
                motion_res["contact_mask"] = torch.zeros((E*H, self.N_smplx), device=device, dtype=bool)

            # ---------------------------
            # reshape
            # ---------------------------
            root_pos = motion_res["root_pos"].view(E, H, 3)
            root_rot = motion_res["root_rot"].view(E, H, 4)
            root_vel = motion_res["root_vel"].view(E, H, 3)
            root_ang = motion_res["root_ang_vel"].view(E, H, 3)

            rg_pos_t       = motion_res["rg_pos_t"].view(E, H, Nbe, 3)
            rg_rot_t       = motion_res["rg_rot_t"].view(E, H, Nbe, 4)
            body_vel_t     = motion_res["body_vel_t"].view(E, H, Nbe, 3)
            body_ang_vel_t = motion_res["body_ang_vel_t"].view(E, H, Nbe, 3)

            dof_vel = motion_res["dof_vel"].view(E, H, self.Jr + self.Jre)
            dof_pos = motion_res["dof_pos"].view(E, H, self.Jr + self.Jre)

            obj_pos     = motion_res["obj_pos"].view(E, H, 3)
            obj_rot     = motion_res["obj_rot"].view(E, H, 4)
            obj_lin_vel = motion_res["obj_vel"].view(E, H, 3)
            obj_ang_vel = motion_res["obj_ang_vel"].view(E, H, 3)

            table_pos   = motion_res["table_pos"].view(E, H, 3)
            table_rot   = motion_res["table_rot"].view(E, H, 4)

            contact_mask = motion_res["contact_mask"].view(E, H, self.N_smplx)

            if (not is_body) and torch.any(self.generated_traj_env_mask[env_sub]):
                traj_gen_masks = self.generated_traj_env_mask[env_sub]  # [E] (subset 기준)
                traj_env_ids = env_sub[traj_gen_masks]                  # global env ids
                Nt = traj_env_ids.numel()

                # object pose randomization (t=0만)
                range_list = [self.cfg.trajgen_pose_range.get(k, (0.0, 0.0))
                            for k in ["x", "y", "z", "roll", "pitch", "yaw"]]
                ranges = torch.tensor(range_list, device=device)

                rand_samples = sample_uniform(
                    ranges[:, 0], ranges[:, 1],
                    (Nt, 6), device=device
                )
                print("Randomized gen traj initial pose!")
                if self.cfg.randomize_table:
                    offset = self._table_h_abs_buf[traj_env_ids] - table_pos[traj_gen_masks,0,2]
                    print("Absolute table randomization!")
                elif self.cfg.randomize_table_relative:
                    offset = self._table_h_abs_buf[traj_env_ids]
                    print("Relative table randomization!")
                else:
                    offset = torch.zeros_like(table_pos[traj_gen_masks,0,2])
                    print("NO table randomization!")
                    
                self._table_dz_buf[traj_env_ids] = offset
                table_pos[traj_gen_masks,:,2] += offset[:, None]
                obj_pos[traj_gen_masks,:,2] += offset[:, None]

                # NOTE: obj_pos/obj_rot는 [E,H,...] 이므로 subset mask를 먼저 적용
                obj_pos[traj_gen_masks, 0] += rand_samples[:, 0:3]
                orientations_delta = quat_from_euler_xyz(
                    rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5]
                )
                obj_rot[traj_gen_masks, 0] = quat_mul(orientations_delta, obj_rot[traj_gen_masks, 0])

                # traj generator reset (global env ids + randomized t=0 pose)
                self.traj_generator.reset(
                    traj_env_ids,
                    obj_pos[traj_gen_masks, 0],
                    obj_rot[traj_gen_masks, 0]
                )

                # horizon times & ids
                times = (offs.view(1, H).repeat(Nt, 1) * float(self._dt)).reshape(-1)  # [Nt*H]
                traj_ids = traj_env_ids.repeat_interleave(H)                           # [Nt*H]

                gen_traj_states = self.traj_generator.get_motion_state(traj_ids, times)

                # overwrite horizon object states for those envs
                obj_pos[traj_gen_masks]     = gen_traj_states["o_rb_pos"].view(Nt, H, 3)
                obj_rot[traj_gen_masks]     = gen_traj_states["o_rb_rot"].view(Nt, H, 4)
                obj_lin_vel[traj_gen_masks] = gen_traj_states["o_lin_vel"].view(Nt, H, 3)
                obj_ang_vel[traj_gen_masks] = gen_traj_states["o_ang_vel"].view(Nt, H, 3)

                # contact_mask: 사용 안하면 False로 클리어
                contact_mask[traj_gen_masks] = False  # (두번째 코드의 0. 대체)

                # end_idx 업데이트 (global indexing)
                self._end_idx[traj_env_ids] = self._start_idx[traj_env_ids] + self.traj_generator._max_episode_length
                

            # past 부분 속도 0
            if past_mask.any():
                root_vel[past_mask] = 0.0
                root_ang[past_mask] = 0.0
                dof_vel[past_mask]  = 0.0
                body_vel_t[past_mask] = 0.0
                body_ang_vel_t[past_mask] = 0.0
                obj_lin_vel[past_mask] = 0.0
                obj_ang_vel[past_mask] = 0.0

            # ---------------------------
            # write-back: env_sub 인덱스로 기록
            # ---------------------------
            self.motion_root_pos_seq[env_sub]     = root_pos
            self.motion_root_rot_seq[env_sub]     = root_rot
            self.motion_root_lin_vel_seq[env_sub] = root_vel
            self.motion_root_ang_vel_seq[env_sub] = root_ang

            self.motion_anchor_pos_w_seq[env_sub]     = rg_pos_t[:, :, self.motion_anchor_body_index, :]
            self.motion_anchor_quat_w_seq[env_sub]    = rg_rot_t[:, :, self.motion_anchor_body_index, :]
            self.motion_anchor_lin_vel_w_seq[env_sub] = body_vel_t[:, :, self.motion_anchor_body_index, :]
            self.motion_anchor_ang_vel_w_seq[env_sub] = body_ang_vel_t[:, :, self.motion_anchor_body_index, :]

            self.motion_body_pos_w_extend_seq[env_sub]     = rg_pos_t[:, :, self._motion_body_ids_extend]
            self.motion_body_quat_w_extend_seq[env_sub]    = rg_rot_t[:, :, self._motion_body_ids_extend]
            self.motion_body_lin_vel_w_extend_seq[env_sub] = body_vel_t[:, :, self._motion_body_ids_extend]
            self.motion_body_ang_vel_w_extend_seq[env_sub] = body_ang_vel_t[:, :, self._motion_body_ids_extend]

            self.motion_body_pos_w_extend_seq_extra[env_sub]     = rg_pos_t[:, :, self._additional_ids_extra]
            self.motion_body_quat_w_extend_seq_extra[env_sub]    = rg_rot_t[:, :, self._additional_ids_extra]
            self.motion_body_lin_vel_w_extend_seq_extra[env_sub] = body_vel_t[:, :, self._additional_ids_extra]
            self.motion_body_ang_vel_w_extend_seq_extra[env_sub] = body_ang_vel_t[:, :, self._additional_ids_extra]

            # dof는 base/extra 슬라이싱이 Jr+Jre 기준으로 이미 정의되어 있다는 전제
            self.motion_joint_pos_seq[env_sub]       = dof_pos[:, :, self._base_joint_ids]
            self.motion_joint_vel_seq[env_sub]       = dof_vel[:, :, self._base_joint_ids]
            self.motion_joint_pos_seq_extra[env_sub] = dof_pos[:, :, self._extra_joint_ids]
            self.motion_joint_vel_seq_extra[env_sub] = dof_vel[:, :, self._extra_joint_ids]

            self.motion_joint_pos_seq_all[env_sub] = dof_pos
            self.motion_joint_vel_seq_all[env_sub] = dof_vel

            # obj/table/contact 항상 업데이트(몸 모션은 0으로 이미 만들어짐)
            self.motion_obj_pos_seq[env_sub]     = obj_pos
            self.motion_obj_rot_seq[env_sub]     = obj_rot
            self.motion_obj_lin_vel_seq[env_sub] = obj_lin_vel
            self.motion_obj_ang_vel_seq[env_sub] = obj_ang_vel
            self.motion_table_pos_seq[env_sub]   = table_pos
            self.motion_table_rot_seq[env_sub]   = table_rot

            self.motion_smplx_contact_seq[env_sub] = contact_mask
            contact_robot = self._smplx_contact_to_robot(contact_mask)
            self.gt_contact_masks_seq[env_sub] = contact_robot

            return motion_res

        # 실제 실행: object env는 object cliplib, body env는 body cliplib
        motion_res_obj = _run_subset(env_ids_obj, self._cliplib, is_body=False)
        if self.mix_data:
            motion_res_body = _run_subset(env_ids_body, self._cliplib_body, is_body=True)

        # mesh/sdf prefetch는 object env에만 (안전)
        if env_ids_obj.numel() > 0:
            self._prefetch_mesh_dist(env_ids_obj)

        return motion_res_obj if motion_res_obj is not None else motion_res_body

    def _compute_extend(self):
        super()._compute_extend()
        """
        Compute pos, rot, lin_vel, ang_vel of extended bodies from parents (world frame).
        Uses xyzw quaternion convention.
        """
        pid_e = self.extend_body_parent_ids_extra  # (M,)
        p_pos_e = self.robot_body_pos_w[:, pid_e]
        p_quat_e = self.robot_body_quat_w[:, pid_e]
        p_lin_e = self.robot_body_lin_vel_w[:, pid_e]
        p_ang_e = self.robot_body_ang_vel_w[:, pid_e]

        # local offsets (child-in-parent)
        r_local_e = self.extend_body_pos_extra      # (B, M, 3)
        q_local_e = self.extend_body_rot_extra      # (B, M, 4) (xyzw)

        B, M, _ = r_local_e.shape

        # Rotate local offset to world: r_world = R_parent @ r_local
        r_world_e = quat_apply(
            p_quat_e.reshape(-1, 4),
            r_local_e.reshape(-1, 3)
        ).view(B, M, 3)

        # Compose child world pose
        pos_ext_e = p_pos_e + r_world_e
        quat_ext_e = quat_mul(p_quat_e.reshape(-1, 4), q_local_e.reshape(-1, 4)).view(B, M, 4)

        # Velocity propagation
        lin_ext_e = p_lin_e + torch.cross(p_ang_e, r_world_e, dim=-1)  # v_child = v_p + ω_p × (R_p r)
        ang_ext_e = p_ang_e                                        # ω_child = ω_parent

        # Cache (robot—not motion target)
        self.robot_body_pos_w_extra = pos_ext_e
        self.robot_body_quat_w_extra = quat_ext_e
        self.robot_body_lin_vel_w_extra = lin_ext_e
        self.robot_body_ang_vel_w_extra = ang_ext_e
        self._update_robot_mesh_dist()
        self._update_obj_surface_points(update_motion=False)
        self._update_contact()
        if self.cfg.use_gen_trajs:
            self._update_obj_pose_diff()
    
    # -------------------------------------------------------------------------
    # Command update
    # -------------------------------------------------------------------------
    def _get_motion_clip_state_at(self, cliplib, env_ids: torch.Tensor, idx: torch.Tensor) -> dict:
        device = self.device
        env_ids = env_ids.to(torch.long)
        idx = idx.to(torch.long)

        offset = self._env.scene.env_origins[env_ids].to(device)  # [E, 3]
        res = cliplib.get_motion_state(idx, offset=offset)

        # device + quat xyzw->wxyz
        for k, v in res.items():
            v = v.to(device)
            if v.shape[-1] == 4:
                v = v[..., [3, 0, 1, 2]]
            res[k] = v
        return res

    def _update_command(self):
        env_ids = torch.arange(self.num_envs, dtype=torch.int32, device=self.device)

        if self.cfg.pose_update_skip_prob>0:
            can_skip = ~self.skip_obj_pose[env_ids]

            rand = torch.rand(self.num_envs, device=self.device)
            new_skip = (rand < self.cfg.pose_update_skip_prob) & can_skip

            self.skip_obj_pose[env_ids] = new_skip
            self.skip_robot_pose[env_ids] = new_skip

        self.time_steps[env_ids] += 1
        self._curr_idx[env_ids] += 1
        
        seq_bufs = [
            self.motion_root_pos_seq, self.motion_root_rot_seq,
            self.motion_root_lin_vel_seq, self.motion_root_ang_vel_seq,
            self.motion_anchor_pos_w_seq, self.motion_anchor_quat_w_seq,
            self.motion_anchor_lin_vel_w_seq, self.motion_anchor_ang_vel_w_seq,
            self.motion_body_pos_w_extend_seq, self.motion_body_quat_w_extend_seq,
            self.motion_body_lin_vel_w_extend_seq, self.motion_body_ang_vel_w_extend_seq,
            self.motion_joint_pos_seq, self.motion_joint_vel_seq,
            self.motion_body_pos_w_extend_seq_extra, self.motion_body_quat_w_extend_seq_extra,
            self.motion_body_lin_vel_w_extend_seq_extra, self.motion_body_ang_vel_w_extend_seq_extra,
            self.motion_joint_pos_seq_extra, self.motion_joint_vel_seq_extra,
            self.motion_joint_pos_seq_all, self.motion_joint_vel_seq_all,
            self.motion_obj_pos_seq, self.motion_obj_rot_seq,
            self.motion_obj_lin_vel_seq, self.motion_obj_ang_vel_seq,
            self.motion_table_pos_seq, self.motion_table_rot_seq,
            self.gt_contact_masks_seq,
            self.motion_body_to_obj_mesh_seq,
            self.motion_body_to_obj_mesh_seq_b,
            self.motion_body_sdf_seq,
            self.motion_smplx_contact_seq,
        ]
        for buf in seq_bufs:
            buf[env_ids, :-1] = buf[env_ids, 1:].clone()
        
        # split
        is_obj = self.obj_env_mask[env_ids]
        env_ids_obj = env_ids[is_obj]
        env_ids_body = env_ids[~is_obj]

        # common last_idx computation uses per-env end_idx (already set by sampler)
        raw_last = (self._curr_idx + (self.H - 1))[env_ids]
        last_idx = torch.minimum(raw_last, self._end_idx_real[env_ids])

        traj_update_ids = env_ids_obj[self.generated_traj_env_mask[env_ids_obj]]
        # -----------------------
        # A) object env 업데이트
        # -----------------------
        if env_ids_obj.numel() > 0:
            last_idx_obj = last_idx[is_obj]  # aligned
            motion_res = self._get_motion_clip_state_at(self._cliplib, env_ids_obj, last_idx_obj)

            # root
            self.motion_root_pos_seq[env_ids_obj, -1]     = motion_res["root_pos"]
            self.motion_root_rot_seq[env_ids_obj, -1]     = motion_res["root_rot"]
            self.motion_root_lin_vel_seq[env_ids_obj, -1] = motion_res["root_vel"]
            self.motion_root_ang_vel_seq[env_ids_obj, -1] = motion_res["root_ang_vel"]

            # anchor
            self.motion_anchor_pos_w_seq[env_ids_obj, -1]     = motion_res["rg_pos_t"][:, self.motion_anchor_body_index]
            self.motion_anchor_quat_w_seq[env_ids_obj, -1]    = motion_res["rg_rot_t"][:, self.motion_anchor_body_index]
            self.motion_anchor_lin_vel_w_seq[env_ids_obj, -1] = motion_res["body_vel_t"][:, self.motion_anchor_body_index]
            self.motion_anchor_ang_vel_w_seq[env_ids_obj, -1] = motion_res["body_ang_vel_t"][:, self.motion_anchor_body_index]

            # bodies (extend + extra)
            self.motion_body_pos_w_extend_seq[env_ids_obj, -1]     = motion_res["rg_pos_t"][:, self._motion_body_ids_extend]
            self.motion_body_quat_w_extend_seq[env_ids_obj, -1]    = motion_res["rg_rot_t"][:, self._motion_body_ids_extend]
            self.motion_body_lin_vel_w_extend_seq[env_ids_obj, -1] = motion_res["body_vel_t"][:, self._motion_body_ids_extend]
            self.motion_body_ang_vel_w_extend_seq[env_ids_obj, -1] = motion_res["body_ang_vel_t"][:, self._motion_body_ids_extend]
            
            self.motion_body_pos_w_extend_seq_extra[env_ids_obj, -1]     = motion_res["rg_pos_t"][:, self._additional_ids_extra]
            self.motion_body_quat_w_extend_seq_extra[env_ids_obj, -1]    = motion_res["rg_rot_t"][:, self._additional_ids_extra]
            self.motion_body_lin_vel_w_extend_seq_extra[env_ids_obj, -1] = motion_res["body_vel_t"][:, self._additional_ids_extra]
            self.motion_body_ang_vel_w_extend_seq_extra[env_ids_obj, -1] = motion_res["body_ang_vel_t"][:, self._additional_ids_extra]

            # joints (object clip: dof is Jr+Jre)
            self.motion_joint_pos_seq[env_ids_obj, -1]       = motion_res["dof_pos"][:, self._base_joint_ids]
            self.motion_joint_vel_seq[env_ids_obj, -1]       = motion_res["dof_vel"][:, self._base_joint_ids]
            self.motion_joint_pos_seq_extra[env_ids_obj, -1] = motion_res["dof_pos"][:, self._extra_joint_ids]
            self.motion_joint_vel_seq_extra[env_ids_obj, -1] = motion_res["dof_vel"][:, self._extra_joint_ids]
            self.motion_joint_pos_seq_all[env_ids_obj, -1]   = motion_res["dof_pos"]
            self.motion_joint_vel_seq_all[env_ids_obj, -1]   = motion_res["dof_vel"]

            # object / table
            self.motion_obj_pos_seq[env_ids_obj, -1]     = motion_res["obj_pos"]
            self.motion_obj_rot_seq[env_ids_obj, -1]     = motion_res["obj_rot"]
            self.motion_obj_lin_vel_seq[env_ids_obj, -1] = motion_res["obj_vel"]
            self.motion_obj_ang_vel_seq[env_ids_obj, -1] = motion_res["obj_ang_vel"]

            self.motion_table_pos_seq[env_ids_obj, -1]   = motion_res["table_pos"]
            self.motion_table_rot_seq[env_ids_obj, -1]   = motion_res["table_rot"]
            
            # contact
            contact_smplx = motion_res["contact_mask"]
            self.motion_smplx_contact_seq[env_ids_obj, -1] = contact_smplx
            self.gt_contact_masks_seq[env_ids_obj, -1] = self._smplx_contact_to_robot(contact_smplx)

            if traj_update_ids.numel() > 0:
                self.motion_table_pos_seq[traj_update_ids, -1, 2] += self._table_dz_buf[traj_update_ids]
                
                # # env_ids는 Sequence[int] 권장
                # if not hasattr(self, 'cnt'):
                #     self.cnt = 0
                # self.motion_table_pos_seq[env_ids, 2] = 0.1 + 0.05*self.cnt + self.cfg.table_z_offset

                ts = (self._curr_idx - self._start_idx)[traj_update_ids]           # [Nt]
                t_last = (ts + float(self.H - 1)) * float(self._dt)                # [Nt]

                st = self.traj_generator.get_motion_state(traj_update_ids, t_last) # per-env last-time state

                self.motion_obj_pos_seq[traj_update_ids, -1]     = st["o_rb_pos"]
                self.motion_obj_rot_seq[traj_update_ids, -1]     = st["o_rb_rot"]
                self.motion_obj_lin_vel_seq[traj_update_ids, -1] = st["o_lin_vel"]
                self.motion_obj_ang_vel_seq[traj_update_ids, -1] = st["o_ang_vel"]

                # traj object는 contact를 쓰지 않는다는 전제 그대로 반영
                self.motion_smplx_contact_seq[traj_update_ids, -1] = 0.0
                self.gt_contact_masks_seq[traj_update_ids, -1] = 0.0

            # past-end velocities zero (object env only; body handled below)
            past_obj = (self._curr_idx[env_ids_obj] + (self.H - 1)) > self._end_idx[env_ids_obj]
            if past_obj.any():
                pe = env_ids_obj[past_obj]
                self.motion_root_lin_vel_seq[pe, -1] = 0
                self.motion_root_ang_vel_seq[pe, -1] = 0
                self.motion_anchor_lin_vel_w_seq[pe, -1] = 0
                self.motion_anchor_ang_vel_w_seq[pe, -1] = 0
                self.motion_body_lin_vel_w_extend_seq[pe, -1] = 0
                self.motion_body_ang_vel_w_extend_seq[pe, -1] = 0
                self.motion_joint_vel_seq[pe, -1] = 0
                self.motion_obj_lin_vel_seq[pe, -1] = 0
                self.motion_obj_ang_vel_seq[pe, -1] = 0

        # -----------------------
        # B) body env 업데이트
        # -----------------------
        if env_ids_body.numel() > 0:
            last_idx_body = last_idx[~is_obj]
            motion_res = self._get_motion_clip_state_at(self._cliplib_body, env_ids_body, last_idx_body)

            # root
            self.motion_root_pos_seq[env_ids_body, -1]     = motion_res["root_pos"]
            self.motion_root_rot_seq[env_ids_body, -1]     = motion_res["root_rot"]
            self.motion_root_lin_vel_seq[env_ids_body, -1] = motion_res["root_vel"]
            self.motion_root_ang_vel_seq[env_ids_body, -1] = motion_res["root_ang_vel"]

            # anchor
            self.motion_anchor_pos_w_seq[env_ids_body, -1]     = motion_res["rg_pos_t"][:, self.motion_anchor_body_index]
            self.motion_anchor_quat_w_seq[env_ids_body, -1]    = motion_res["rg_rot_t"][:, self.motion_anchor_body_index]
            self.motion_anchor_lin_vel_w_seq[env_ids_body, -1] = motion_res["body_vel_t"][:, self.motion_anchor_body_index]
            self.motion_anchor_ang_vel_w_seq[env_ids_body, -1] = motion_res["body_ang_vel_t"][:, self.motion_anchor_body_index]

            # bodies (extend + extra)
            self.motion_body_pos_w_extend_seq[env_ids_body, -1]     = motion_res["rg_pos_t"]
            self.motion_body_quat_w_extend_seq[env_ids_body, -1]    = motion_res["rg_rot_t"]
            self.motion_body_lin_vel_w_extend_seq[env_ids_body, -1] = motion_res["body_vel_t"]
            self.motion_body_ang_vel_w_extend_seq[env_ids_body, -1] = motion_res["body_ang_vel_t"]

            self.motion_body_pos_w_extend_seq_extra[env_ids_body, -1].zero_()
            self.motion_body_quat_w_extend_seq_extra[env_ids_body, -1].zero_()
            self.motion_body_lin_vel_w_extend_seq_extra[env_ids_body, -1].zero_()
            self.motion_body_ang_vel_w_extend_seq_extra[env_ids_body, -1].zero_()
            
            self.motion_body_quat_w_extend_seq_extra[env_ids_body, -1, 0] = 1.
            # joints (body clip: dof is Jr only)
            self.motion_joint_pos_seq[env_ids_body, -1] = motion_res["dof_pos"]
            self.motion_joint_vel_seq[env_ids_body, -1] = motion_res["dof_vel"]
            # extra joints do not exist in body clip -> set to 0 (or keep shifted value)
            self.motion_joint_pos_seq_extra[env_ids_body, -1] = 0.0
            self.motion_joint_vel_seq_extra[env_ids_body, -1] = 0.0

            self.motion_joint_pos_seq_all[env_ids_body, -1].zero_()
            self.motion_joint_vel_seq_all[env_ids_body, -1].zero_()
            self.motion_joint_pos_seq_all[env_ids_body, -1][:,self._base_joint_ids] = motion_res["dof_pos"]
            self.motion_joint_vel_seq_all[env_ids_body, -1][:,self._base_joint_ids] = motion_res["dof_vel"]

            # object/table/contact는 "규칙대로 업데이트하지 않음"
            # (shift로 내려온 값이 남아있다면, non-object env는 애초에 0 유지일 것이고,
            #  혹시 오염 가능성이 있다면 아래처럼 마지막 슬롯만 0으로 강제해도 됨)
            self.motion_obj_pos_seq[env_ids_body, -1] = 0.0
            self.motion_obj_rot_seq[env_ids_body, -1] = 0.0
            self.motion_obj_lin_vel_seq[env_ids_body, -1] = 0.0
            self.motion_obj_ang_vel_seq[env_ids_body, -1] = 0.0
            self.motion_table_pos_seq[env_ids_body, -1] = 0.0
            self.motion_table_rot_seq[env_ids_body, -1] = 0.0
            self.motion_smplx_contact_seq[env_ids_body, -1] = 0.0
            self.gt_contact_masks_seq[env_ids_body, -1] = 0.0

            self.motion_obj_rot_seq[env_ids_body, -1, 0] = 1.
            self.motion_table_rot_seq[env_ids_body, -1, 0] = 1.

            # past-end velocities zero (body env)
            past_body = (self._curr_idx[env_ids_body] + (self.H - 1)) > self._end_idx[env_ids_body]
            if past_body.any():
                pe = env_ids_body[past_body]
                self.motion_root_lin_vel_seq[pe, -1] = 0
                self.motion_root_ang_vel_seq[pe, -1] = 0
                self.motion_anchor_lin_vel_w_seq[pe, -1] = 0
                self.motion_anchor_ang_vel_w_seq[pe, -1] = 0
                self.motion_body_lin_vel_w_extend_seq[pe, -1] = 0
                self.motion_body_ang_vel_w_extend_seq[pe, -1] = 0
                self.motion_joint_vel_seq[pe, -1] = 0

        L = len(self.cfg.longer_obj_command_ids)
        if L > 0:
            longer_ids = torch.as_tensor(self.cfg.longer_obj_command_ids, device=self.device, dtype=torch.long)  # [L]
            assert torch.all(longer_ids >= 1), f"longer_obj_command_ids must be 1-indexed (>=1). Got: {self.cfg.longer_obj_command_ids}"

            if env_ids_obj.numel() > 0:
                Eo = env_ids_obj.numel()

                # 결과 버퍼(로컬) 미리 할당
                obj_pos     = torch.zeros((Eo, L, 3), device=self.device, dtype=torch.float32)
                obj_rot     = torch.zeros((Eo, L, 4), device=self.device, dtype=torch.float32)
                obj_rot[..., 3] = 1.0  # identity quat
                obj_lin_vel = torch.zeros((Eo, L, 3), device=self.device, dtype=torch.float32)
                obj_ang_vel = torch.zeros((Eo, L, 3), device=self.device, dtype=torch.float32)

                # traj mask (obj env 로컬 인덱스)
                traj_mask_local = self.generated_traj_env_mask[env_ids_obj]  # [Eo] bool
                use_traj = bool(self.cfg.use_gen_trajs) and bool(traj_mask_local.any().item())

                # ----------------------------
                # (B) cliplib 그룹: traj 아닌 env만
                # ----------------------------
                clip_mask_local = ~traj_mask_local if use_traj else torch.ones_like(traj_mask_local, dtype=torch.bool)
                if clip_mask_local.any():
                    env_ids_clip = env_ids_obj[clip_mask_local]  # [Ec] (full env ids)
                    local_rows_clip = torch.nonzero(clip_mask_local, as_tuple=False).squeeze(1)  # [Ec] (rows into obj_pos)

                    curr = self._curr_idx[env_ids_clip].to(torch.long)  # [Ec]
                    end  = self._end_idx[env_ids_clip].to(torch.long)   # [Ec]

                    idxs_raw = curr[:, None] + (longer_ids[None, :] - 1)              # [Ec, L]
                    idxs     = torch.minimum(idxs_raw, end[:, None])                  # [Ec, L]
                    idxs_flat = idxs.reshape(-1)                                      # [Ec*L]

                    # 중앙차분 안전 범위로 clamp (cliplib 버퍼 기준)
                    # gors/gots는 항상 동일 길이여야 하므로 gots 사용해도 됨
                    Ttot = int(self._cliplib.gots.shape[0])
                    idxs_flat = idxs_flat.clamp(min=1, max=Ttot - 2)

                    offset = self._env.scene.env_origins[env_ids_clip]                # [Ec,3]
                    offset_flat = offset.repeat_interleave(L, dim=0)                  # [Ec*L,3]

                    motion_res = self._cliplib.get_motion_state(
                        idxs_flat,
                        offset=offset_flat.to(self.device),
                        device=self.device,
                        only_obj=True,
                    )

                    pos_c = motion_res["obj_pos"].view(-1, L, 3)
                    rot_c = motion_res["obj_rot"].view(-1, L, 4) # TODO this should be wxyz
                    lin_c = motion_res["obj_vel"].view(-1, L, 3)
                    ang_c = motion_res["obj_ang_vel"].view(-1, L, 3)

                    obj_pos[local_rows_clip] = pos_c
                    obj_rot[local_rows_clip] = rot_c
                    obj_lin_vel[local_rows_clip] = lin_c
                    obj_ang_vel[local_rows_clip] = ang_c

                # ----------------------------
                # (A) traj 그룹: traj env만
                # ----------------------------
                if use_traj:
                    env_ids_traj = env_ids_obj[traj_mask_local]  # [Et] (full env ids)
                    local_rows_traj = torch.nonzero(traj_mask_local, as_tuple=False).squeeze(1)  # [Et]

                    ts = (self._curr_idx[env_ids_traj] - self._start_idx[env_ids_traj]).to(torch.float32)  # [Et]
                    t_last = (ts[:, None] + (longer_ids[None, :] - 1).to(torch.float32)) * float(self._dt)  # [Et, L]

                    t_last_flat = t_last.reshape(-1)                              # [Et*L]
                    traj_ids_flat = env_ids_traj.repeat_interleave(L)             # [Et*L]

                    st = self.traj_generator.get_motion_state(traj_ids_flat, t_last_flat)

                    traj_pos = st["o_rb_pos"].view(-1, L, 3)
                    traj_rot = st["o_rb_rot"].view(-1, L, 4)
                    traj_lin = st["o_lin_vel"].view(-1, L, 3)
                    traj_ang = st["o_ang_vel"].view(-1, L, 3)

                    obj_pos[local_rows_traj] = traj_pos
                    obj_rot[local_rows_traj] = traj_rot
                    obj_lin_vel[local_rows_traj] = traj_lin
                    obj_ang_vel[local_rows_traj] = traj_ang

                # 최종 저장 (full env space)
                self._motion_obj_long_command_pos[env_ids_obj] = obj_pos
                self._motion_obj_long_command_rot[env_ids_obj] = obj_rot
                self._motion_obj_long_command_lin_vel[env_ids_obj] = obj_lin_vel
                self._motion_obj_long_command_ang_vel[env_ids_obj] = obj_ang_vel

            # Non-object envs: define a clean default (zero pos, identity quat)
            if env_ids_body.numel() > 0:
                self._motion_obj_long_command_pos[env_ids_body].zero_()
                self._motion_obj_long_command_rot[env_ids_body].zero_()
                self._motion_obj_long_command_rot[env_ids_body, :, 0] = 1.0
                self._motion_obj_long_command_lin_vel[env_ids_body].zero_()
                self._motion_obj_long_command_ang_vel[env_ids_body].zero_() 

        # this is motion world pose update, so ok
        self._update_relative_seq()
        # this is one step delayed. but in observation it is ok (last timestamp counter)
        self._compute_extend()
        # this is definitely one step delayed. need to address with counter.
        # is this used in the base policy?
        self._update_obj_surface_points()
        self.relative_set = True

        self._set_table_pose()
        # this is also one step delayed : use anchor.
        # motion_body_to_obj_mesh_seq_b is wrong but motion_mesh_points_w is usable.
        self._update_motion_mesh_dist()
        # this is only dependent on motion. safe.
        self._update_about_to_contact()
        
        # this is definitely one step delayed.
        self._prev_robot_obj_pos_w[env_ids_obj] = self.robot_obj_pos[env_ids_obj]
        self._prev_robot_obj_rot_w[env_ids_obj] = self.robot_obj_rot[env_ids_obj]
        self._prev_robot_anchor_pos_w[env_ids] = self.robot_anchor_pos_w[env_ids]
        self._prev_robot_anchor_quat_w[env_ids] = self.robot_anchor_quat_w[env_ids]

        if self._sel_idx is not None:
            sel_idx_flat = self._sel_idx.reshape(-1)
            counts = torch.bincount(sel_idx_flat)
            topk = min(10, counts.numel())

            top_counts, top_indices = torch.topk(counts, k=topk)

            # print("[DEBUG] Top-10 most frequent self._sel_idx values:")
            # for i, c in zip(top_indices.tolist(), top_counts.tolist()):
            #     print(f"  idx={i}, count={c}")

    # -------------------------------------------------------------------------
    # Randomize init & resample
    # -------------------------------------------------------------------------
    # TODO add object randomization
    def _randomize_init_state(
        self,
        env_ids,
        root_pos=None,
        root_ori=None,
        root_lin_vel=None,
        root_ang_vel=None,
        joint_pos=None,
        joint_vel=None,
        obj_pos=None,
        obj_rot=None,
        obj_lin_vel=None,
        obj_ang_vel=None,
        state=None,
        randomize_root=True,
        randomize_joint=True,
        joint_mask=None,
        pose_range=None,
        velocity_range=None,
        joint_position_range=None,
        is_large: bool = False,
        randomize_object=True
    ):
        print("Randomized init state!")
        root_state, full_pos, full_vel = super()._randomize_init_state(
            env_ids, root_pos, root_ori, root_lin_vel, 
            root_ang_vel, joint_pos, joint_vel, state, 
            randomize_root, randomize_joint, None, pose_range, velocity_range, joint_position_range
        )

        # --- large-object root-position constraint ---
        # Enforce a safety margin from the object root when randomizing the robot root position.
        # - If the initial distance is within `min_dist`, do not sample a root position that reduces that distance.
        # - If the initial distance is larger than `min_dist`, do not sample a root position that enters within `min_dist`.
        if is_large:
            min_dist = 0.5

            # base states before randomization (use provided tensors)
            base_root_pos = root_pos[env_ids] if root_pos is not None else self.motion_root_pos[env_ids]
            base_obj_pos = obj_pos if obj_pos is not None else self.motion_obj_pos[env_ids].clone()

            vec0 = base_root_pos - base_obj_pos  # object -> robot
            dist0 = torch.norm(vec0, dim=-1)     # [E]

            new_root_pos = root_state[:, 0:3]
            delta = new_root_pos - base_root_pos  # [E,3]
            cand = new_root_pos.clone()

            # Case 1: already close -> forbid getting closer (monotone non-decreasing distance)
            close_mask = dist0 < min_dist
            if close_mask.any():
                close_idx = torch.nonzero(close_mask, as_tuple=False).squeeze(-1)

                u = vec0[close_idx] / dist0[close_idx].unsqueeze(-1).clamp_min(1e-6)
                proj = torch.sum(delta[close_idx] * u, dim=-1, keepdim=True)  # [C,1]

                cand_close = cand[close_idx]
                base_close = base_root_pos[close_idx]
                obj_close = base_obj_pos[close_idx]
                dist0_close = dist0[close_idx]

                # proj < 0 means moving toward the object; remove that component
                toward_mask = (proj.squeeze(-1) < 0.0)
                if toward_mask.any():
                    delta_c = cand_close - base_close
                    delta_c[toward_mask] = delta_c[toward_mask] - proj[toward_mask] * u[toward_mask]
                    cand_close = base_close + delta_c

                cand_dist = torch.norm(cand_close - obj_close, dim=-1)  # [C]
                shrink_mask = cand_dist < dist0_close
                if shrink_mask.any():
                    dir_vec = cand_close[shrink_mask] - obj_close[shrink_mask]
                    dir_unit = dir_vec / torch.norm(dir_vec, dim=-1, keepdim=True).clamp_min(1e-6)
                    cand_close[shrink_mask] = obj_close[shrink_mask] + dir_unit * dist0_close[shrink_mask].unsqueeze(-1)

                cand[close_idx] = cand_close

            # Case 2: not close -> forbid entering within min_dist
            far_mask = ~close_mask
            if far_mask.any():
                far_idx = torch.nonzero(far_mask, as_tuple=False).squeeze(-1)

                cand_far = cand[far_idx]
                obj_far = base_obj_pos[far_idx]
                cand_dist = torch.norm(cand_far - obj_far, dim=-1)  # [F]
                enter_mask = cand_dist < min_dist
                if enter_mask.any():
                    dir_vec = cand_far[enter_mask] - obj_far[enter_mask]
                    dir_norm = torch.norm(dir_vec, dim=-1, keepdim=True)

                    # If the candidate coincides with the object, fall back to the initial direction.
                    fallback_u = vec0[far_idx][enter_mask] / torch.norm(vec0[far_idx][enter_mask], dim=-1, keepdim=True).clamp_min(1e-6)
                    dir_unit = torch.where(dir_norm > 1e-6, dir_vec / dir_norm.clamp_min(1e-6), fallback_u)

                    cand_far[enter_mask] = obj_far[enter_mask] + dir_unit * min_dist
                    cand[far_idx] = cand_far

            root_state[:, 0:3] = cand

        if not randomize_object:
            return root_state, full_pos, full_vel
        
        if (obj_pos, obj_rot, obj_lin_vel, obj_ang_vel)==(None,None,None,None):
            obj_pos = self.motion_obj_pos[env_ids].clone()
            obj_rot = self.motion_obj_rot[env_ids].clone()
            obj_lin_vel = self.motion_obj_lin_vel[env_ids].clone()
            obj_ang_vel = self.motion_obj_ang_vel[env_ids].clone()
        
        pose_range_list = [
            self.cfg.object_pose_range.get(k, (0.0, 0.0))
            for k in ["x", "y", "z", "roll", "pitch", "yaw"]
        ]
        if is_large:
            # relative so no need to sample again
            pose_range_list[0] = (0.,0.)
            pose_range_list[1] = (0.,0.)

        pose_ranges = torch.tensor(pose_range_list, device=self.device)

        # (len(env_ids), 6) 샘플링: x, y, z, roll, pitch, yaw
        obj_pose_rand = sample_uniform(
            pose_ranges[:, 0],
            pose_ranges[:, 1],
            (len(env_ids), 6),
            device=self.device,
        )

        # 위치 랜덤화
        obj_pos += obj_pose_rand[:, 0:3]

        # 회전 랜덤화 (euler -> quat, 기존 quat과 곱)
        obj_orient_delta = quat_from_euler_xyz(
            obj_pose_rand[:, 3],
            obj_pose_rand[:, 4],
            obj_pose_rand[:, 5],
        )
        # 기준이 delta * current인지, current * delta인지 프로젝트 convention에 맞게 사용
        obj_rot = quat_mul(obj_orient_delta, obj_rot)

        # ---------- object velocity randomization ----------
        vel_range_list = [
            self.cfg.object_velocity_range.get(k, (0.0, 0.0))
            for k in ["x", "y", "z", "roll", "pitch", "yaw"]
        ]
        vel_ranges = torch.tensor(vel_range_list, device=self.device)

        # (len(env_ids), 6) 샘플링: lin x,y,z / ang roll,pitch,yaw
        obj_vel_rand = sample_uniform(
            vel_ranges[:, 0],
            vel_ranges[:, 1],
            (len(env_ids), 6),
            device=self.device,
        )

        obj_lin_vel += obj_vel_rand[:, :3]
        obj_ang_vel += obj_vel_rand[:, 3:]

        # ---------- 최종 obj_state 구성 ----------
        obj_state = torch.cat(
            [obj_pos, obj_rot, obj_lin_vel, obj_ang_vel],
            dim=-1,
        )

        return root_state, full_pos, full_vel, obj_state
    
    # def _randomize_init_state(
    #     self,
    #     env_ids,
    #     root_pos=None,
    #     root_ori=None,
    #     root_lin_vel=None,
    #     root_ang_vel=None,
    #     joint_pos=None,
    #     joint_vel=None,
    #     obj_pos=None,
    #     obj_rot=None,
    #     obj_lin_vel=None,
    #     obj_ang_vel=None,
    #     state=None,
    #     randomize_root=True,
    #     randomize_joint=True,
    #     joint_mask=None,
    #     pose_range=None,
    #     velocity_range=None,
    #     joint_position_range=None,
    #     randomize_object=True
    # ):
    #     print("Randomized init state!")
    #     root_state, full_pos, full_vel = super()._randomize_init_state(
    #         env_ids, root_pos, root_ori, root_lin_vel, 
    #         root_ang_vel, joint_pos, joint_vel, state, 
    #         randomize_root, randomize_joint, None, pose_range, velocity_range, joint_position_range
    #     )
        
    #     if not randomize_object:
    #         return root_state, full_pos, full_vel
        
    #     if (obj_pos, obj_rot, obj_lin_vel, obj_ang_vel)==(None,None,None,None):
    #         obj_pos = self.motion_obj_pos[env_ids].clone()
    #         obj_rot = self.motion_obj_rot[env_ids].clone()
    #         obj_lin_vel = self.motion_obj_lin_vel[env_ids].clone()
    #         obj_ang_vel = self.motion_obj_ang_vel[env_ids].clone()
        
    #     pose_range_list = [
    #         self.cfg.object_pose_range.get(k, (0.0, 0.0))
    #         for k in ["x", "y", "z", "roll", "pitch", "yaw"]
    #     ]
    #     pose_ranges = torch.tensor(pose_range_list, device=self.device)

    #     # (len(env_ids), 6) 샘플링: x, y, z, roll, pitch, yaw
    #     obj_pose_rand = sample_uniform(
    #         pose_ranges[:, 0],
    #         pose_ranges[:, 1],
    #         (len(env_ids), 6),
    #         device=self.device,
    #     )

    #     # 위치 랜덤화
    #     obj_pos += obj_pose_rand[:, 0:3]

    #     # 회전 랜덤화 (euler -> quat, 기존 quat과 곱)
    #     obj_orient_delta = quat_from_euler_xyz(
    #         obj_pose_rand[:, 3],
    #         obj_pose_rand[:, 4],
    #         obj_pose_rand[:, 5],
    #     )
    #     # 기준이 delta * current인지, current * delta인지 프로젝트 convention에 맞게 사용
    #     obj_rot = quat_mul(obj_orient_delta, obj_rot)

    #     # ---------- object velocity randomization ----------
    #     vel_range_list = [
    #         self.cfg.object_velocity_range.get(k, (0.0, 0.0))
    #         for k in ["x", "y", "z", "roll", "pitch", "yaw"]
    #     ]
    #     vel_ranges = torch.tensor(vel_range_list, device=self.device)

    #     # (len(env_ids), 6) 샘플링: lin x,y,z / ang roll,pitch,yaw
    #     obj_vel_rand = sample_uniform(
    #         vel_ranges[:, 0],
    #         vel_ranges[:, 1],
    #         (len(env_ids), 6),
    #         device=self.device,
    #     )

    #     obj_lin_vel += obj_vel_rand[:, :3]
    #     obj_ang_vel += obj_vel_rand[:, 3:]

    #     # ---------- 최종 obj_state 구성 ----------
    #     obj_state = torch.cat(
    #         [obj_pos, obj_rot, obj_lin_vel, obj_ang_vel],
    #         dim=-1,
    #     )

    #     return root_state, full_pos, full_vel, obj_state

    def _randomize_anchor_offset(self, env_ids):
        cfg = self.cfg.random_anchor_offset_range
        self.anchor_offset_pos[env_ids] = torch.stack([torch.empty(len(env_ids), device=self.device).uniform_(*cfg[k]) for k in ("x","y","z")], dim=1)
        r, p, y = (torch.empty(len(env_ids), device=self.device).uniform_(*cfg[k]) for k in ("roll","pitch","yaw"))
        self.anchor_offset_rot[env_ids] = quat_from_euler_xyz(r, p, y)

        print("anchor_offset_pos[:10] =", self.anchor_offset_pos[env_ids][:10])
        print("anchor_offset_rot[:10] =", self.anchor_offset_rot[env_ids][:10])
        

    def _resample_command(self, env_ids: torch.Tensor):
        if env_ids.numel() == 0:
            return

        env_ids = env_ids.to(torch.long)
        is_obj = self.obj_env_mask[env_ids]
        env_ids_obj  = env_ids[is_obj]
        env_ids_body = env_ids[~is_obj]
        
        #########################
        # update completion buffer
        motion_complete = self._get_termination('motion_complete')

        if self.cfg.eval_mode and env_ids_obj.numel() > 0 and self._env.common_step_counter > 1:
            # 이번에 resample되는 object env 중, 아직 eval에서 done 처리되지 않은 env만 집계
            eval_ids = env_ids_obj[~self._eval_done_masks[env_ids_obj]]
            if eval_ids.numel() > 0:
                # succ_flags = motion_complete[eval_ids]  # [E]
                succ_flags = motion_complete[eval_ids] & (~self._eval_ever_exceeded_30cm[eval_ids])
                self._eval_metrics["succ_sum"] += succ_flags.sum(dtype=torch.int64)
                self._eval_metrics["succ_cnt"] += torch.tensor(eval_ids.numel(), dtype=torch.int64, device=self.device)
                
                # ======== NEW: Record 15cm ratio for successful episodes only ========
                succ_env_ids = eval_ids[succ_flags]  # envs that just succeeded
                if succ_env_ids.numel() > 0:
                    # Compute ratio for each successful env
                    step_counts = self._eval_15cm_step_count[succ_env_ids].to(torch.float64)
                    within_counts = self._eval_15cm_within_count[succ_env_ids].to(torch.float64)
                    
                    # Avoid division by zero (though step_count should always be > 0)
                    valid = step_counts > 0
                    if valid.any():
                        ratios = torch.where(
                            valid,
                            within_counts / step_counts.clamp(min=1.0),
                            torch.zeros_like(step_counts)
                        )
                        
                        # Accumulate to global metrics
                        self._eval_metrics["15cm_ratio_sum"] += ratios.sum()
                        self._eval_metrics["15cm_ratio_cnt"] += torch.tensor(
                            int(valid.sum().item()), 
                            dtype=torch.int64, 
                            device=self.device
                        )
                    
                    # Reset counters for these envs (they will be resampled)
                    self._eval_15cm_step_count[succ_env_ids] = 0
                    self._eval_15cm_within_count[succ_env_ids] = 0
                    self._eval_ever_exceeded_30cm[succ_env_ids] = False


        env_ids_obj_ready = env_ids_obj
        
        # object env buffer 업데이트
        if self._env.common_step_counter >= 10:
            if env_ids_obj.numel() > 0:
                self.obj_env_complete_buffer.extend(
                    motion_complete[env_ids_obj_ready].detach().cpu().to(torch.bool).tolist()
                )                
                
                # lifted
                obj_z = self.robot_obj_pos[env_ids_obj_ready, 2].detach()
                table_z = self.table.data.root_pos_w[env_ids_obj_ready, 2].detach()
                lifted = obj_z > (table_z + 0.1)

                self.object_lifted.extend(lifted.cpu().to(torch.bool).tolist())

            # non-object env buffer 업데이트
            if env_ids_body.numel() > 0:
                self.non_obj_env_complete_buffer.extend(
                    motion_complete[env_ids_body].detach().cpu().to(torch.bool).tolist()
                )

        #########################
        
        ep_lengths = (self._curr_idx - self._start_idx)[env_ids].clone()

        if env_ids_obj.numel() > 0:
            stop_flags = self.obj_episode_stop_flag[env_ids_obj]  # 이전 episode의 flag
            if stop_flags.any():
                self.obj_stop_eplen_buffer.extend(
                    ep_lengths[is_obj][stop_flags].detach().cpu().tolist()
                )
            if (~stop_flags).any():
                self.obj_nostop_eplen_buffer.extend(
                    ep_lengths[is_obj][~stop_flags].detach().cpu().tolist()
                )


        # 1) curriculum 업데이트
        # self._update_completion_level(env_ids)
        if env_ids_obj_ready.numel() > 0:
            self._update_completion_level(env_ids_obj_ready)

        # 2) 새 모션 샘플링
        sel = self._sample_clip(env_ids)

        # -------------------------
        # decide stop episode & schedule freeze start step (new episodes)
        # -------------------------
        if env_ids_obj.numel() > 0:
            p = float(self.cfg.obj_state_stop_prob)

            if p > 0.0:
                new_stop = (torch.rand(
                    (env_ids_obj.numel(),),
                    device=self.device
                ) < p)
            else:
                new_stop = torch.zeros(
                    (env_ids_obj.numel(),),
                    device=self.device,
                    dtype=torch.bool
                )

            # episode-level flag (for eplen logging)
            self.obj_episode_stop_flag[env_ids_obj] = new_stop

            # reset first
            self.obj_update_stop_mask[env_ids_obj] = new_stop
            self.obj_update_stop_after_steps[env_ids_obj] = -1

            # sample "after how many steps to freeze"
            if new_stop.any():
                r0, r1 = self.cfg.obj_state_stop_after_range
                r0, r1 = int(r0), int(r1)
                if r1 < r0:
                    r0, r1 = r1, r0

                after_steps = torch.randint(
                    low=r0,
                    high=r1 + 1,
                    size=(int(new_stop.sum().item()),),
                    device=self.device,
                    dtype=torch.long
                )

                self.obj_update_stop_after_steps[
                    env_ids_obj[new_stop]
                ] = after_steps


        # 3) gen traj / motion traj 선택 마스크 갱신
        if getattr(self, "generated_traj_ratio", 0.0) > 0.0 and env_ids_obj.numel() > 0:
            self.gen_trajs_eplen_buffer.extend(
                ep_lengths[is_obj][self.generated_traj_env_mask[env_ids_obj]].detach().cpu().tolist()
            )

            use_gen_trajs = (torch.rand((env_ids_obj.numel(),), device=self.device) < self.generated_traj_ratio)
            traj_env_ids = env_ids_obj[use_gen_trajs]
            motion_env_ids = env_ids_obj[~use_gen_trajs]
            self.generated_traj_env_mask[traj_env_ids] = True
            self.generated_traj_env_mask[motion_env_ids] = False
            
            self._table_h_abs_buf[env_ids_obj] = 0.0
            if use_gen_trajs.any():
                if self.cfg.randomize_table or self.cfg.randomize_table_relative:
                    self._table_h_abs_buf[traj_env_ids] = sample_uniform(
                        self.cfg.table_height_range[0] if self.cfg.randomize_table else self.cfg.table_height_relative_range[0],
                        self.cfg.table_height_range[1] if self.cfg.randomize_table else self.cfg.table_height_relative_range[1],
                        (traj_env_ids.numel(),),
                        device=self.device,
                    )



        # 4) motion clip prefetch
        self._prefetch_command_horizon(env_ids)

        # ----- base states (글로벌) -----
        root_pos = self.motion_root_pos.clone()
        root_rot = self.motion_root_rot.clone()
        root_lin_vel = self.motion_root_lin_vel.clone()
        root_ang_vel = self.motion_root_ang_vel.clone()
        joint_pos = self.motion_joint_pos_seq_all[:, 0].clone()
        joint_vel = self.motion_joint_vel_seq_all[:, 0].clone()

        # # ----- object states (로컬: env_ids 기준) -----
        # obj_pos = self.motion_obj_pos_seq[env_ids, 0].clone()
        # obj_rot = self.motion_obj_rot_seq[env_ids, 0].clone()
        # obj_lin_vel = self.motion_obj_lin_vel_seq[env_ids, 0].clone()
        # obj_ang_vel = self.motion_obj_ang_vel_seq[env_ids, 0].clone()

        # ----- compose states -----
        root_state = torch.cat([root_pos, root_rot, root_lin_vel, root_ang_vel], dim=-1)  # (num_envs, 13)
        full_pos = joint_pos  # (num_envs, J)
        full_vel = joint_vel  # (num_envs, J)

        obj_state_obj = None
        if env_ids_obj.numel() > 0:
            obj_pos = self.motion_obj_pos_seq[env_ids_obj, 0].clone()
            obj_rot = self.motion_obj_rot_seq[env_ids_obj, 0].clone()
            obj_lin_vel = self.motion_obj_lin_vel_seq[env_ids_obj, 0].clone()
            obj_ang_vel = self.motion_obj_ang_vel_seq[env_ids_obj, 0].clone()
            obj_state_obj = torch.cat([obj_pos, obj_rot, obj_lin_vel, obj_ang_vel], dim=-1)

        # ----- gen_traj env만 randomize (옵션 A) -----
        if (self.cfg.randomize_when_gentraj and env_ids_obj.numel() > 0 and self.generated_traj_env_mask.any()):
            gen_mask_local = self.generated_traj_env_mask[env_ids_obj]  # [E_obj]
            if gen_mask_local.any():
                gen_traj_env_ids = env_ids_obj[gen_mask_local]          # [Nt]
                Nt = gen_traj_env_ids.numel()

                # gen_traj subset에서 object state도 subset으로 뽑아둠
                obj_pos0 = obj_state_obj[gen_mask_local, 0:3].clone()
                obj_rot0 = obj_state_obj[gen_mask_local, 3:7].clone()
                obj_lv0  = obj_state_obj[gen_mask_local, 7:10].clone()
                obj_av0  = obj_state_obj[gen_mask_local, 10:13].clone()

                # ----------------------------
                # (NEW) ref init 적용할 env 선택
                # ----------------------------
                prob = float(getattr(self.cfg, "random_ref_init_prob_gentraj", 0.0))
                use_ref_mask = torch.zeros((Nt,), device=self.device, dtype=torch.bool)
                if prob > 0.0:
                    use_ref_mask = (torch.rand((Nt,), device=self.device) < prob)

                # gen_traj env ids를 ref / non-ref로 split
                ref_env_ids  = gen_traj_env_ids[use_ref_mask]
                rand_env_ids = gen_traj_env_ids[~use_ref_mask]

                # gen_traj subset 인덱스 (obj_state_obj assignment용)
                idx_gen = torch.nonzero(gen_mask_local, as_tuple=False).squeeze(-1)  # [Nt]
                idx_ref = idx_gen[use_ref_mask]
                idx_rnd = idx_gen[~use_ref_mask]

                # -----------------------------------------
                # (A) ref init env: root/joint를 파일로 덮기
                # -----------------------------------------
                if ref_env_ids.numel() > 0:
                    sampled = self._sample_ref_init_first_frame(ref_env_ids.numel())

                    if sampled is not None:
                        ref_root_z, ref_root_rot, ref_dof_pos = sampled  # z, quat, dof_pos(29)

                        root_pos[ref_env_ids, 2] = ref_root_z

                        D = ref_dof_pos.shape[1]
                        joint_pos[ref_env_ids, :D] = ref_dof_pos



                        # 속도는 첫프레임 기반으로 깔끔하게 0 권장
                        root_lin_vel[ref_env_ids] = 0.0
                        root_ang_vel[ref_env_ids] = 0.0
                        joint_vel[ref_env_ids]    = 0.0

                        # randomize_root/joint는 끄고, object만 기존 방식대로 randomize 가능
                        r_root_state, r_full_pos, r_full_vel, r_obj_state = self._randomize_init_state(
                            ref_env_ids,
                            root_pos=root_pos, root_ori=root_rot,
                            root_lin_vel=root_lin_vel, root_ang_vel=root_ang_vel,
                            joint_pos=joint_pos, joint_vel=joint_vel,
                            obj_pos=obj_pos0[use_ref_mask],
                            obj_rot=obj_rot0[use_ref_mask],
                            obj_lin_vel=obj_lv0[use_ref_mask],
                            obj_ang_vel=obj_av0[use_ref_mask],
                            randomize_root=False,
                            randomize_joint=False,
                            # object randomization은 기존 cfg.object_pose_range/object_velocity_range를 그대로 사용
                        )

                        root_state[ref_env_ids] = r_root_state
                        full_pos[ref_env_ids]   = r_full_pos
                        full_vel[ref_env_ids]   = r_full_vel
                        obj_state_obj[idx_ref]  = r_obj_state
                    else:
                        # 파일 로딩 실패하면 ref를 그냥 rand로 처리
                        use_ref_mask = torch.zeros((Nt,), device=self.device, dtype=torch.bool)

                        ref_env_ids  = gen_traj_env_ids[use_ref_mask]      # empty
                        rand_env_ids = gen_traj_env_ids[~use_ref_mask]     # all

                        idx_ref = idx_gen[use_ref_mask]                    # empty
                        idx_rnd = idx_gen[~use_ref_mask]                   # all
                        # rand_env_ids = gen_traj_env_ids
                        # idx_rnd = idx_gen

                # -----------------------------------------
                # (B) non-ref env: 기존 gentraj randomize 그대로
                # -----------------------------------------
                if rand_env_ids.numel() > 0:
                    local_rand_mask = ~use_ref_mask
                    # split by large / non-large and resample twice (different ranges)
                    obj_pos_rand = obj_pos0[local_rand_mask]
                    obj_rot_rand = obj_rot0[local_rand_mask]
                    obj_lv_rand  = obj_lv0[local_rand_mask]
                    obj_av_rand  = obj_av0[local_rand_mask]

                    large_mask = self._is_large_env[rand_env_ids]
                    rand_env_ids_L = rand_env_ids[large_mask]
                    rand_env_ids_S = rand_env_ids[~large_mask]

                    # large objects
                    if rand_env_ids_L.numel() > 0:
                        r_root_state, r_full_pos, r_full_vel, r_obj_state = self._randomize_init_state(
                            rand_env_ids_L,
                            root_pos=root_pos, root_ori=root_rot,
                            root_lin_vel=root_lin_vel, root_ang_vel=root_ang_vel,
                            joint_pos=joint_pos, joint_vel=joint_vel,
                            obj_pos=obj_pos_rand[large_mask],
                            obj_rot=obj_rot_rand[large_mask],
                            obj_lin_vel=obj_lv_rand[large_mask],
                            obj_ang_vel=obj_av_rand[large_mask],
                            pose_range=self.cfg.pose_range_gentraj_L,
                            velocity_range=self.cfg.velocity_range_gentraj_L,
                            joint_position_range=self.cfg.joint_position_range_gentraj_L,
                            is_large=True,
                        )

                        root_state[rand_env_ids_L] = r_root_state
                        full_pos[rand_env_ids_L]   = r_full_pos
                        full_vel[rand_env_ids_L]   = r_full_vel
                        obj_state_obj[idx_rnd[large_mask]] = r_obj_state

                    # small / normal objects
                    if rand_env_ids_S.numel() > 0:
                        r_root_state, r_full_pos, r_full_vel, r_obj_state = self._randomize_init_state(
                            rand_env_ids_S,
                            root_pos=root_pos, root_ori=root_rot,
                            root_lin_vel=root_lin_vel, root_ang_vel=root_ang_vel,
                            joint_pos=joint_pos, joint_vel=joint_vel,
                            obj_pos=obj_pos_rand[~large_mask],
                            obj_rot=obj_rot_rand[~large_mask],
                            obj_lin_vel=obj_lv_rand[~large_mask],
                            obj_ang_vel=obj_av_rand[~large_mask],
                            pose_range=self.cfg.pose_range_gentraj,
                            velocity_range=self.cfg.velocity_range_gentraj,
                            joint_position_range=self.cfg.joint_position_range_gentraj,
                            is_large=False,
                        )

                        root_state[rand_env_ids_S] = r_root_state
                        full_pos[rand_env_ids_S]   = r_full_pos
                        full_vel[rand_env_ids_S]   = r_full_vel
                        obj_state_obj[idx_rnd[~large_mask]] = r_obj_state


                    # root_state[rand_env_ids] = r_root_state
                    # full_pos[rand_env_ids]   = r_full_pos
                    # full_vel[rand_env_ids]   = r_full_vel
                    # obj_state_obj[idx_rnd]   = r_obj_state

                    # # idx_rnd에 맞춰 obj state subset 추출
                    # # (주의) idx_rnd는 obj_state_obj 기준 인덱스이므로 gen_traj subset에서 다시 매핑 필요
                    # # easiest: gen_traj subset mask 기준으로 slice
                    # local_rand_mask = ~use_ref_mask
                    # r_root_state, r_full_pos, r_full_vel, r_obj_state = self._randomize_init_state(
                    #     rand_env_ids,
                    #     root_pos=root_pos, root_ori=root_rot,
                    #     root_lin_vel=root_lin_vel, root_ang_vel=root_ang_vel,
                    #     joint_pos=joint_pos, joint_vel=joint_vel,
                    #     obj_pos=obj_pos0[local_rand_mask],
                    #     obj_rot=obj_rot0[local_rand_mask],
                    #     obj_lin_vel=obj_lv0[local_rand_mask],
                    #     obj_ang_vel=obj_av0[local_rand_mask],
                    #     pose_range=self.cfg.pose_range_gentraj,
                    #     velocity_range=self.cfg.velocity_range_gentraj,
                    #     joint_position_range=self.cfg.joint_position_range_gentraj,
                    # )

                    # root_state[rand_env_ids] = r_root_state
                    # full_pos[rand_env_ids]   = r_full_pos
                    # full_vel[rand_env_ids]   = r_full_vel
                    # obj_state_obj[idx_rnd]   = r_obj_state

                
                
        if env_ids_body.numel() > 0:
            r_root_state, r_full_pos, r_full_vel = self._randomize_init_state(
                env_ids_body,
                root_pos=root_pos, root_ori=root_rot,
                root_lin_vel=root_lin_vel, root_ang_vel=root_ang_vel,
                joint_pos=joint_pos, joint_vel=joint_vel,
                pose_range=self.cfg.pose_range,
                velocity_range=self.cfg.velocity_range,
                joint_position_range=self.cfg.joint_position_range,
                randomize_object=False,
            )
            root_state[env_ids_body] = r_root_state
            full_pos[env_ids_body] = r_full_pos
            full_vel[env_ids_body] = r_full_vel
        # ----- write to buffers / sim (기존 흐름 유지) -----
        full_pos[env_ids] = self._apply_soft_limit(full_pos[env_ids], env_ids)
        self.robot.write_joint_state_to_sim(full_pos[env_ids], full_vel[env_ids], env_ids=env_ids, joint_ids=self._joint_ids)
        
        # root_state[env_ids][...,2] = root_state[env_ids][...,2]+0.05

        self.robot.write_root_state_to_sim(root_state[env_ids], env_ids=env_ids)
        
        
        if env_ids_obj.numel() > 0:
            obj_state_obj[:,2] = obj_state_obj[:,2] + self.cfg.obj_z_offset
            self.object.write_root_state_to_sim(obj_state_obj, env_ids=env_ids_obj)

        if self.cfg.save_generated_trajs and traj_env_ids.numel() > 0:
            self._buffer_generated_trajs(
                traj_env_ids=traj_env_ids,
                dof_pos0=full_pos[traj_env_ids],
                dof_vel0=full_vel[traj_env_ids],
                root_pos0=root_pos[traj_env_ids],
                root_rot0=root_rot[traj_env_ids],
                root_lin_vel0=root_lin_vel[traj_env_ids],
                root_ang_vel0=root_ang_vel[traj_env_ids],
            )

        self._prev_robot_obj_pos_w[env_ids_obj] = self.robot_obj_pos[env_ids_obj]
        self._prev_robot_obj_rot_w[env_ids_obj] = self.robot_obj_rot[env_ids_obj]
        self._prev_robot_anchor_pos_w[env_ids] = self.robot_anchor_pos_w[env_ids]
        self._prev_robot_anchor_quat_w[env_ids] = self.robot_anchor_quat_w[env_ids]



        self._no_update_mask[env_ids] = False
        self._contact_lost_counter_buf[env_ids] = 0
        if self.cfg.use_adaptive_sampling:
            self._last_update_ci[env_ids] = self._c_i[self._sel_idx[env_ids]]

        # randomizations
        if self.cfg.randomize_anchor_offset:
            self._randomize_anchor_offset(env_ids)

        if self.cfg.pose_update_skip_prob>0:
            self.skip_obj_pose[env_ids]=False
            self.skip_robot_pose[env_ids]=False

        if self.cfg.eval_mode:
            self.prev_motion_obj_pos[env_ids] = self.motion_obj_pos[env_ids]
            self.move_start[env_ids] = False
            self.init_table_height[env_ids] = self.table.data.root_pos_w[env_ids,2]

        if self._env.common_step_counter <= 1:
            # called from reset
            self._update_command() # TODO this is wrong.

    def _update_relative_seq(self, env_ids=None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.int32, device=self.device)
        if env_ids.numel() == 0:
            return

        # 1) 부모 로직 먼저 수행 + delta_pos_w / delta_ori_w 받아오기
        delta_pos_w, delta_ori_w = super()._update_relative_seq(env_ids=env_ids)

        # 혹시 부모가 아무 것도 안 했으면 안전하게 종료
        if delta_pos_w is None or delta_ori_w is None:
            return

        N = env_ids.numel()
        H = self.H

        # extra body 개수 (extend_extra가 extend + extra 라고 가정한 그대로 사용)
        N_bxe = len(self._body_names_extend_extra) - len(self._body_names_extend)

        # [N,H,3/4] -> [N,H,N_bxe,3/4]
        delta_pos_w_repeat = delta_pos_w.unsqueeze(2).expand(N, H, N_bxe, 3)
        delta_ori_w_repeat = delta_ori_w.unsqueeze(2).expand(N, H, N_bxe, 4)

        # world 좌표계에서의 extra body pose: [N,H,N_bxe,3/4]
        body_pos_w_ext  = self.motion_body_pos_w_extend_seq_extra[env_ids]
        body_quat_w_ext = self.motion_body_quat_w_extend_seq_extra[env_ids]

        # anchor world pos: [N,H,3] -> [N,H,N_bxe,3]
        anchor_pos_w    = self.motion_anchor_pos_w_seq[env_ids]
        anchor_pos_w_ext = anchor_pos_w.unsqueeze(2).expand(N, H, N_bxe, 3)

        # 상대 회전/평행이동 적용 (extra body용)
        rel_quat_ext = quat_mul(
            delta_ori_w_repeat.reshape(-1, 4),
            body_quat_w_ext.reshape(-1, 4),
        ).view(N, H, N_bxe, 4)

        rel_pos_ext = delta_pos_w_repeat + quat_apply(
            delta_ori_w_repeat.reshape(-1, 4),
            (body_pos_w_ext - anchor_pos_w_ext).reshape(-1, 3),
        ).view(N, H, N_bxe, 3)

        self.motion_body_quat_relative_w_extend_seq_extra[env_ids] = rel_quat_ext
        self.motion_body_pos_relative_w_extend_seq_extra[env_ids]  = rel_pos_ext

        # 필요하다면 부모와 동일하게 delta를 다시 리턴
        return delta_pos_w, delta_ori_w

    # ==================
    # Curriculum update
    # ==================
    def _apply_local_press(self, env_ids: torch.Tensor):
        """
        One-sided proportional press with floor (cap) and overlap-safe update.

        Overlap-safe policy (Option A):
        - If multiple env/offset pairs map to the same idx in self._c_i,
        we apply the strongest press only, i.e., per-index target = min(targets).
        - Then EMA update is applied once per unique idx.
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
        offsets = torch.arange(0, half_window + 1, device=self.device)            # (W+1,)
        idx_right = center[:, None] + offsets[None, :]                             # (B, W+1)
        mask = (idx_right >= L[:, None]) & (idx_right <= R[:, None])               # (B, W+1)
        if not mask.any():
            return

        # ---- Invert threshold: max_tracking_error -> c_hat per env ----
        mte = self._env._max_tracking_error[env_ids]  # (B,)
        t_l, t_h = self._t_l, self._t_h
        c_min = float(self.cfg.min_completion_level)

        c_hat = torch.zeros_like(mte)

        # 1) GMT 스타일: max_error < t_l 구간
        mask_easy = mte < t_l
        if mask_easy.any():
            ratio = (mte[mask_easy] / self.cfg.threshold_min).clamp(max=1.0)
            ease = ratio.pow(5)
            c_hat[mask_easy] = ease

        # 2) 그 외 (기존 로그 맵핑 유지)
        mask_hard = ~mask_easy
        if mask_hard.any():
            E_clamped = torch.clamp(mte[mask_hard], min=t_l, max=t_h)
            denom = math.log(t_h / t_l)
            c_hat[mask_hard] = 1.0 + 9.0 * torch.log(E_clamped / t_l) / denom

        # ---- Absolute tail target + EMA update ----
        ema = float(self.cfg.press_ema)
        c_max = 10.0  # float(self.cfg.max_completion_level)

        k_sec = offsets.float() * dt                               # (W+1,)
        decay = torch.pow(gamma, k_sec)[None, :]                   # (1, W+1)

        # target_mat: c_max - (c_max - c_hat) * gamma^{Δt}
        target_mat = c_max - (c_max - c_hat)[:, None] * decay      # (B, W+1)

        # flatten valid
        idx_valid = idx_right[mask]            # (N,)
        target_valid = target_mat[mask]        # (N,)

        if idx_valid.numel() == 0:
            return

        # ==========================================================
        # Overlap-safe reduction (Option A):
        #   For each unique index, take min(target) across duplicates.
        # ==========================================================
        idx_u, inv = torch.unique(idx_valid, return_inverse=True)   # idx_u: (M,), inv: (N,)

        # Initialize with +inf then amin-reduce
        target_u = torch.full(
            (idx_u.numel(),),
            float("inf"),
            device=target_valid.device,
            dtype=target_valid.dtype,
        )
        # include_self=True so initial +inf participates; amin will choose real targets.
        target_u.scatter_reduce_(0, inv, target_valid, reduce="amin", include_self=True)

        # Now perform EMA update ONCE per unique index
        cur_u = self._c_i[idx_u]
        clamped_u = torch.minimum(cur_u, target_u)
        upd_u = clamped_u < cur_u

        if upd_u.any():
            new_u = cur_u.clone()
            new_u[upd_u] = (1.0 - ema) * cur_u[upd_u] + ema * clamped_u[upd_u]
            self._c_i[idx_u] = torch.clamp(new_u, min=c_min, max=c_max)

        # guard for this step & record post-press center value
        self._no_update_mask[env_ids] = True
        self._last_update_ci[env_ids] = self._c_i[self._sel_idx[env_ids]]


    # -------------------------------------------------------------------------
    # Metrics update & logging
    # -------------------------------------------------------------------------
    def _update_metrics(self):
        super()._update_metrics()
        self.metrics["error_obj_pos"] = torch.norm(
            self.robot_obj_pos - self.motion_obj_pos, dim=-1
        )
        self.metrics["error_obj_rot"] = quat_error_magnitude(
            self.robot_obj_rot, self.motion_obj_rot
        )
        
        self.metrics["error_surface_dist"] = torch.sum(
            torch.norm(
                self.motion_obj_surface_points_pos
                - self.robot_obj_surface_points_pos,
                dim=-1,
            ),
            dim=-1,
        )
        
        self.metrics["contact_aligned"] = torch.sum(
            self.robot_smplx_contact * self.motion_smplx_contact,
            dim=-1,
            dtype=torch.float32,
        )
        
        self.metrics["gen_traj_eplen"][:] = 0. if len(self.gen_trajs_eplen_buffer)==0 else sum(self.gen_trajs_eplen_buffer)/len(self.gen_trajs_eplen_buffer)

        self.metrics["obj_env_completion_rate"][:] = 0. if len(self.obj_env_complete_buffer)==0 else sum(self.obj_env_complete_buffer)/len(self.obj_env_complete_buffer)
        self.metrics["non_obj_env_completion_rate"][:] = 0. if len(self.non_obj_env_complete_buffer)==0 else sum(self.non_obj_env_complete_buffer)/len(self.non_obj_env_complete_buffer)


        self.metrics["obj_lifted"][:] = 0. if len(self.object_lifted)==0 else sum(self.object_lifted)/len(self.object_lifted)

        if self.cfg.obj_state_stop_prob > 0:
            self.metrics["obj_state_stopped_traj_eplen"][:] =  0. if len(self.obj_stop_eplen_buffer)==0 else sum(self.obj_stop_eplen_buffer)/len(self.obj_stop_eplen_buffer)
            self.metrics["obj_state_notstopped_traj_eplen"][:] = 0. if len(self.obj_nostop_eplen_buffer)==0 else sum(self.obj_nostop_eplen_buffer)/len(self.obj_nostop_eplen_buffer)


        motion_mesh_dist, robot_mesh_dist = self.motion_smplx_to_obj_mesh_b, self.robot_smplx_to_obj_mesh_b
        gt_contact = self.motion_smplx_contact
        will_contact = (self.about_to_contact.unsqueeze(1) & self._smplx_to_body_mat.unsqueeze(0)).any(-1)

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
        self.metrics["error_contact_dist"] = (err * active).sum(-1) / n_act.clamp(min=1.0)
        if self.cfg.filter_outside_contact:
            self.metrics["bad_contact"] = self._bad_hand_contact.sum(dim=-1).float()
        try:
            mean_per_contact = self._env._contact_log_matrix / torch.clamp(self._env._contact_log_count, min=1.0)
            valid_mask = self._env._contact_log_count > 0

            mean_valid_contact_force = (mean_per_contact * valid_mask).sum(dim=1) / torch.clamp(valid_mask.sum(dim=1), min=1)
            self.metrics["mean_valid_contact_force"] = mean_valid_contact_force
        except:
            pass
        
        if self.cfg.eval_mode:
            # (A) object env 중 아직 done 아닌 env만 누적
            move_start = torch.any((self.motion_obj_pos - self.prev_motion_obj_pos)>1e-4, dim=-1)
            self.move_start = self.move_start | move_start

            update_mask = (~self._eval_done_masks) & self.obj_env_mask & self.move_start

            if update_mask.any():
                upd_ids = torch.nonzero(update_mask, as_tuple=False).squeeze(-1)
                
                # object pose error 계산
                obj_pos_err = torch.norm(
                    self.motion_obj_pos[upd_ids] - self.robot_obj_pos[upd_ids],
                    dim=-1
                )
                obj_pos_err = torch.nan_to_num(obj_pos_err, nan=0.0, posinf=1e6, neginf=1e6)
                
                # Check if error exceeds threshold (25cm)
                exceeded_30cm = obj_pos_err > 0.3
                if exceeded_30cm.any():
                    print("EXCEED 25cm!!", upd_ids[exceeded_30cm])
                    self._eval_ever_exceeded_30cm[upd_ids[exceeded_30cm]] = True
                
                # ===== 수정: failure 이후는 집계 제외 =====
                # Filter: only envs that have NEVER exceeded
                valid_mask = ~self._eval_ever_exceeded_30cm[upd_ids]
                
                if valid_mask.any():
                    valid_ids = upd_ids[valid_mask]
                    obj_pos_err_valid = obj_pos_err[valid_mask]
                    
                    # 15cm tracking (valid envs only)
                    within_15cm = (obj_pos_err_valid <= 0.12)
                    self._eval_15cm_step_count[valid_ids] += 1
                    self._eval_15cm_within_count[valid_ids] += within_15cm.to(torch.int64)
                    
                    # orientation error (valid envs only)
                    obj_ori_err = quat_error_magnitude(
                        self.motion_obj_rot[valid_ids],
                        self.robot_obj_rot[valid_ids],
                    )
                    obj_ori_err = torch.nan_to_num(obj_ori_err, nan=0.0, posinf=1e6, neginf=1e6)
                    
                    # accumulate (valid envs only)
                    self._eval_metrics["obj_pos_sum"] += obj_pos_err_valid.sum(dtype=torch.float64)
                    print(obj_pos_err_valid.mean(), obj_pos_err_valid.max())
                    self._eval_metrics["obj_pos_cnt"] += torch.tensor(valid_ids.numel(), dtype=torch.int64, device=self.device)
                    self._eval_metrics["obj_ori_sum"] += obj_ori_err.sum(dtype=torch.float64)
                    self._eval_metrics["obj_ori_cnt"] += torch.tensor(valid_ids.numel(), dtype=torch.int64, device=self.device)

                dt = self._dt
                
                # ============ 수정: table z 좌표로 removal 체크 ============
                # table의 실제 z 좌표가 0보다 작으면 제거된 것
                table_z = self.table.data.root_pos_w[self.obj_env_ids, 2]
                table_removed = torch.zeros(len(self.obj_env_ids), dtype=torch.bool, device=self.device)
                table_removed = (table_z < 0.0)
                has_contact = self.robot_contact[self.obj_env_ids,-16:].any(dim=1) & (self.object.data.root_pos_w[self.obj_env_ids, 2] > 0.1)
                # has_contact = self.object.data.root_pos_w[self.obj_env_ids, 2] > self.init_table_height
                
                # ============ grasp 판정 로직 ============
                # table removal 최초 진입 시 분모 카운트
                new_table_removed = table_removed & (~self._grasp_removable_mask[self.obj_env_ids])
                if new_table_removed.any():
                    new_ids = self.obj_env_ids[new_table_removed]
                    self._grasp_removable_mask[new_ids] = True
                    self._eval_metrics["grasp_removable_cnt"] += torch.tensor(
                        int(new_table_removed.sum().item()),
                        device=self.device,
                        dtype=torch.int64,
                    )
                
                # table 제거되지 않았으면 타이머 리셋
                self._grasp_timer[self.obj_env_ids[~table_removed]] = 0.0
                
                # table 제거 후 contact이 있을 때만 타이머 증가
                contact_active = table_removed & has_contact
                self._grasp_timer[self.obj_env_ids[contact_active]] += dt
                
                # contact이 끊기면 타이머 리셋
                contact_lost = table_removed & (~has_contact)
                self._grasp_timer[self.obj_env_ids[contact_lost]] = 0.0
                
                # 0.5초 동안 지속적으로 contact이 있었는지 확인
                new_grasp_success = (
                    contact_active
                    & (self._grasp_timer[self.obj_env_ids] >= 0.5)
                    & (~self._grasp_succ_mask[self.obj_env_ids])
                )

                if new_grasp_success.any():
                    succ_ids = self.obj_env_ids[new_grasp_success]
                    self._grasp_succ_mask[succ_ids] = True
                    self._eval_metrics["grasp_succ_sum"] += torch.tensor(
                        int(new_grasp_success.sum().item()),
                        device=self.device,
                        dtype=torch.int64,
                    )

            update_mask = (~self._eval_done_masks) & self.obj_env_mask & (~self._eval_ever_exceeded_30cm)
            if update_mask.any():
                upd_ids = torch.nonzero(update_mask, as_tuple=False).squeeze(-1)
                hand_contact_to_body = self._contact_to_body_mat[-16:, :]  # [16, N_bx]

                # hand와 관련된 body들의 마스크 [N_bx]
                hand_body_mask = hand_contact_to_body.any(dim=0)  # [N_bx]

                # body to object mesh distance
                body_mesh_dist = self.robot_body_to_obj_mesh_b[upd_ids]  # [E, N_bx, 3]
                contact_dists = torch.norm(body_mesh_dist, dim=-1)  # [E, N_bx]

                # hand body만 선택 [E, num_hand_bodies]
                hand_dists = contact_dists[:, hand_body_mask]  # [E, num_hand_bodies]

                # 각 env의 최소 hand-object distance
                min_dists, _ = hand_dists.min(dim=-1)  # [E]

                # 모든 값 누적
                self._eval_metrics["hand_min_contact_dist_sum"] += min_dists.sum(dtype=torch.float64)
                self._eval_metrics["hand_min_contact_dist_cnt"] += torch.tensor(
                    upd_ids.numel(),
                    dtype=torch.int64,
                    device=self.device
                )

            # (B) 현재까지 평균/성공률 출력
            def _safe_mean(sum_t, cnt_t):
                c = int(cnt_t.item())
                return float(sum_t.item() / c) if c > 0 else float("nan")

            def _safe_rate(num_t, den_t):
                d = int(den_t.item())
                return float(num_t.item() / d) if d > 0 else float("nan")

            cur_obj_pos = _safe_mean(self._eval_metrics["obj_pos_sum"], self._eval_metrics["obj_pos_cnt"])  # m
            cur_obj_ori = _safe_mean(self._eval_metrics["obj_ori_sum"], self._eval_metrics["obj_ori_cnt"])  # rad
            cur_succ_rate = _safe_rate(self._eval_metrics["succ_sum"], self._eval_metrics["succ_cnt"])
            cur_grasp_rate = _safe_rate(
                self._eval_metrics["grasp_succ_sum"],
                self._eval_metrics["grasp_removable_cnt"],
            )

            print(f"Grasp success rate: {cur_grasp_rate:.4f}")


            # Print current stats (before final check)
            def _safe_mean_15cm():
                cnt = int(self._eval_metrics["15cm_ratio_cnt"].item())
                if cnt > 0:
                    return float(self._eval_metrics["15cm_ratio_sum"].item() / cnt)
                return float("nan")
            
            cur_15cm_ratio = _safe_mean_15cm()
    
            cur_hand_min_contact_dist = _safe_mean(
                self._eval_metrics["hand_min_contact_dist_sum"],
                self._eval_metrics["hand_min_contact_dist_cnt"]
            )

            print(f"Grasp success rate: {cur_grasp_rate:.4f}")
            print("==== Current object statistics ====")
            print(f"Obj Pos Err (m): {cur_obj_pos:.6f}")
            print(f"Obj Ori Err (rad): {cur_obj_ori:.6f}")
            print(f"Success rate (motion_complete): {cur_succ_rate:.4f}")
            print(f"15cm Error Ratio (successful episodes): {cur_15cm_ratio:.4f}")
            print(f"Hand Min Contact Dist (m): {cur_hand_min_contact_dist:.6f}")  # 추가

            if torch.all(self._eval_done_masks):
                # Helper function for safe mean calculation
                def _safe_mean_15cm():
                    cnt = int(self._eval_metrics["15cm_ratio_cnt"].item())
                    if cnt > 0:
                        return float(self._eval_metrics["15cm_ratio_sum"].item() / cnt)
                    return float("nan")
                
                cur_15cm_ratio = _safe_mean_15cm()
                
                print("==== FINAL object EVAL RESULT ====")
                print(f"Obj Pos Err (m): {cur_obj_pos:.6f}")
                print(f"Obj Ori Err (rad): {cur_obj_ori:.6f}")
                print(f"Success rate (motion_complete): {cur_succ_rate:.4f}")
                print(f"Grasp success rate: {cur_grasp_rate:.4f}")
                print(f"15cm Error Ratio (successful episodes only): {cur_15cm_ratio:.4f}")
                print(f"Hand Min Contact Dist (m): {cur_hand_min_contact_dist:.6f}")  # 추가

    #########################
    # Object-related updates
    #########################
    
    def _update_motion_mesh_dist(self, env_ids: torch.Tensor | None = None):
        device = self.device

        if env_ids is None:
            env_ids = self.obj_env_ids.to(device=device, dtype=torch.long)
        else:
            env_ids = env_ids.to(device=device, dtype=torch.long)
            env_ids = env_ids[self.obj_env_mask[env_ids]]

        if env_ids.numel() == 0:
            return

        # --- 1. body pos (motion) ---
        motion_body_pos = torch.cat(
            [
                self.motion_body_pos_w_extend_seq[env_ids, -1],
                self.motion_body_pos_w_extend_seq_extra[env_ids, -1],
            ],
            dim=1,
        )

        # --- 2. mesh & normals (object motion) ---
        motion_mesh_world, motion_norm_world = self._compute_obj_mesh_world(
            obj_pos=self.motion_obj_pos_seq[env_ids, -1],
            obj_rot=self.motion_obj_rot_seq[env_ids, -1],
            env_ids=env_ids,
        )
        
        self._motion_mesh_points_w[env_ids] = self._compute_obj_mesh_world(
            obj_pos=self.motion_obj_pos_seq[env_ids, 0],
            obj_rot=self.motion_obj_rot_seq[env_ids, 0],
            env_ids=env_ids,
        )[0]

        # --- 3. signed SDF & vector ---
        motion_sdf, motion_vec = compute_sdf(
            motion_body_pos, motion_mesh_world, motion_norm_world
        )

        # --- 4. inside mask ---
        motion_mask = (motion_sdf > 0.0).unsqueeze(-1)
        motion_vec_clamped = motion_vec * motion_mask

        # --- 5. world 기준 저장 (subset만) ---
        self.motion_body_to_obj_mesh_seq[env_ids, -1] = motion_vec_clamped
        self.motion_body_sdf_seq[env_ids, -1] = motion_sdf

        # --- 6. heading frame 회전 (subset만) ---
        anchor_quat_w = self.motion_anchor_quat_w_seq[env_ids, 0]
        robot_anchor_quat_w = self.robot_anchor_quat_w[env_ids]

        delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w, quat_inv(anchor_quat_w)))

        _, H, N_body, _ = self.motion_body_to_obj_mesh_seq[env_ids].shape
        delta_ori_expand = delta_ori_w.view(-1, 1, 1, 4).expand(-1, H, N_body, 4)

        motion_vec_heading_seq = quat_apply(
            delta_ori_expand.reshape(-1, 4),
            self.motion_body_to_obj_mesh_seq[env_ids].reshape(-1, 3),
        ).view(-1, H, N_body, 3)

        self.motion_body_to_obj_mesh_seq_b[env_ids] = motion_vec_heading_seq

    def _update_robot_mesh_dist(self):
        fname = "_update_robot_mesh_dist"

        # --- 1. body pos (robot) ---
        robot_body_pos = self.robot_body_pos_w_all

        # --- 2. mesh & normals ---
        robot_mesh_world, robot_norm_world = self._compute_obj_mesh_world(
            obj_pos=self.robot_obj_pos,
            obj_rot=self.robot_obj_rot
        )
        
        self._robot_mesh_points_w.copy_(robot_mesh_world)

        # --- 3. signed SDF & vector ---
        robot_sdf, robot_vec = compute_sdf(
            robot_body_pos, robot_mesh_world, robot_norm_world
        )

        # --- 4. inside mask ---
        robot_mask = (robot_sdf > 0.0).unsqueeze(-1)

        robot_vec_clamped = robot_vec * robot_mask

        self.robot_body_sdf_buf = robot_sdf

        # --- 5. heading frame delta ---
        # TODO!!! 
        # print("Wrong robot mesh")
        anchor_quat_w = self.motion_anchor_quat_w_seq[:, 0]
        robot_anchor_quat_w = self.robot_anchor_quat_w
 

        delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w, quat_inv(anchor_quat_w)))

        N, N_body, _ = robot_vec_clamped.shape
        robot_delta_ori_expand = delta_ori_w.view(N, 1, 4).expand(N, N_body, 4)

        robot_vec_heading_old = quat_apply(
            robot_delta_ori_expand.reshape(-1, 4),
            robot_vec_clamped.reshape(-1, 3),
        ).view(N, N_body, 3)

        self.robot_body_to_obj_mesh_b_buf_old = robot_vec_heading_old
        
        # this one is correct
        q_rw_yaw = yaw_quat(self.robot_anchor_quat_w)     # (N,4)
        q_wr = quat_inv(q_rw_yaw)                         # world -> robotHeading

        N, N_body, _ = robot_vec_clamped.shape
        q_wr_expand = q_wr.view(N, 1, 4).expand(N, N_body, 4)

        robot_vec_heading = quat_apply(
            q_wr_expand.reshape(-1, 4),
            robot_vec_clamped.reshape(-1, 3),
        ).view(N, N_body, 3)

        self.robot_body_to_obj_mesh_b_buf = robot_vec_heading

    def _prefetch_mesh_dist(self, env_ids: torch.Tensor):
        fname = "_prefetch_mesh_dist"

        if env_ids.numel() == 0:

            return


        device = self.device
        H = self.H

        # --- 1) motion body pos ---
        motion_body_pos_ext = self.motion_body_pos_w_extend_seq[env_ids]
        motion_body_pos_ext_extra = self.motion_body_pos_w_extend_seq_extra[env_ids]


        motion_body_pos = torch.cat(
            [motion_body_pos_ext, motion_body_pos_ext_extra], dim=2
        )

        # object pose seq
        obj_pos_seq = self.motion_obj_pos_seq[env_ids]
        obj_rot_seq = self.motion_obj_rot_seq[env_ids]

        # mesh offset / normal
        mesh_offset = self._mesh_points_offset[env_ids]
        mesh_normal_local = self._mesh_points_normal[env_ids]


        E, _, N_body, _ = motion_body_pos.shape
        _, N_mesh, _ = mesh_offset.shape

        # --- 2) expand offsets & normals ---
        mesh_offset_rep = mesh_offset.unsqueeze(1).expand(E, H, N_mesh, 3)
        mesh_normal_rep = mesh_normal_local.unsqueeze(1).expand(E, H, N_mesh, 3)


        # flatten
        obj_pos_flat = obj_pos_seq.reshape(-1, 3)
        obj_rot_flat = obj_rot_seq.reshape(-1, 4)
        mesh_offset_flat = mesh_offset_rep.reshape(-1, 3)
        mesh_normal_flat = mesh_normal_rep.reshape(-1, 3)


        # repeated transforms
        obj_pos_flat_rep = obj_pos_flat.repeat_interleave(N_mesh, dim=0)
        obj_rot_flat_rep = obj_rot_flat.repeat_interleave(N_mesh, dim=0)


        # local → world transform
        mesh_rel_flat = quat_apply(obj_rot_flat_rep, mesh_offset_flat)
        mesh_world_flat = obj_pos_flat_rep + mesh_rel_flat

        normal_world_flat = quat_apply(obj_rot_flat_rep, mesh_normal_flat)
        normal_world_flat = torch.nn.functional.normalize(normal_world_flat, dim=-1)


        mesh_world = mesh_world_flat.view(E * H, N_mesh, 3)
        normal_world = normal_world_flat.view(E * H, N_mesh, 3)


        # --- 3) compute signed SDF ---
        body_pos_flat = motion_body_pos.reshape(E * H, N_body, 3)

        sdf_flat, vec_flat = compute_sdf(
            body_pos_flat, mesh_world, normal_world
        )

        mask_flat = (sdf_flat > 0.0).unsqueeze(-1)

        vec_flat_clamped = vec_flat * mask_flat

        # reshape
        sdf_seq = sdf_flat.view(E, H, N_body)
        vec_seq = vec_flat_clamped.view(E, H, N_body, 3)


        # --- 4) save ---
        self.motion_body_sdf_seq[env_ids] = sdf_seq
        self.motion_body_to_obj_mesh_seq[env_ids] = vec_seq
        
    def _update_obj_surface_points(self, env_ids: torch.Tensor | None = None, update_motion=True):
        """
        self._surface_points_offset (로컬 object frame 상의 offset)을 이용해서
        - self.motion_obj_surface_points_pos_seq : [N, H, N_surf, 3]
        - self.robot_obj_surface_points_pos     : [N, N_surf, 3]
        를 갱신한다.
        """
        if env_ids is None:
            # self.obj_env_ids가 있으면 이게 제일 깔끔
            env_ids = self.obj_env_ids.to(device=self.device, dtype=torch.long)
        else:
            env_ids = env_ids.to(device=self.device, dtype=torch.long)
            # caller가 전체 env를 줘도 obj env만 남김
            env_ids = env_ids[self.obj_env_mask[env_ids]]

        E = env_ids.numel()
        H = self.H

        # [E, N_surf, 3]
        surf_offset = self._surface_points_offset[env_ids]

        # -----------------------
        # 1) motion 시퀀스 쪽 업데이트
        # -----------------------
        # [E, H, 3], [E, H, 4]
        N_surf = surf_offset.shape[1]
        
        if update_motion:
            obj_pos_seq = self.motion_obj_pos_seq[env_ids]       # (E,H,3)
            obj_rot_seq = self.motion_obj_rot_seq[env_ids]       # (E,H,4)

            # [E, 1, N_surf, 3] -> [E, H, N_surf, 3]
            surf_offset_rep = surf_offset.unsqueeze(1).expand(E, H, N_surf, 3)

            # 회전 적용: flatten 후 quat_apply
            rot_flat = obj_rot_seq.reshape(-1, 4)                # (E*H,4)
            offset_flat = surf_offset_rep.reshape(-1, 3)         # (E*H*N_surf,3)

            # 각 time step에서 동일한 offset들을 돌려야 하므로, rot을 repeat_interleave
            rot_flat_rep = rot_flat.repeat_interleave(N_surf, dim=0)  # (E*H*N_surf,4)

            surf_world_rel_flat = quat_apply(rot_flat_rep, offset_flat)  # (E*H*N_surf,3)
            surf_world_rel = surf_world_rel_flat.view(E, H, N_surf, 3)

            # 최종 월드 좌표 = root_pos + rotated_offset
            obj_pos_seq_exp = obj_pos_seq.unsqueeze(2)  # (E,H,1,3)
            surf_world = obj_pos_seq_exp + surf_world_rel  # (E,H,N_surf,3)

            self.motion_obj_surface_points_pos_seq[env_ids] = surf_world

        # -----------------------
        # 2) 실제 시뮬레이터 상 object (robot_obj_*) 업데이트
        # -----------------------
        # [E, 3], [E, 4]
        rob_pos = self.robot_obj_pos[env_ids]       # (E,3)
        rob_rot = self.robot_obj_rot[env_ids]       # (E,4)

        # (E,N_surf,3) -> (E*N_surf,3)
        surf_offset_flat = surf_offset.reshape(-1, 3)   # (E*N_surf,3)

        # rot repeat
        rob_rot_flat = rob_rot.repeat_interleave(N_surf, dim=0)  # (E*N_surf,4)

        surf_world_rel_robot_flat = quat_apply(rob_rot_flat, surf_offset_flat)  # (E*N_surf,3)
        surf_world_rel_robot = surf_world_rel_robot_flat.view(E, N_surf, 3)

        rob_pos_exp = rob_pos.unsqueeze(1)  # (E,1,3)
        surf_world_robot = rob_pos_exp + surf_world_rel_robot  # (E,N_surf,3)

        self.robot_obj_surface_points_pos[env_ids] = surf_world_robot

    def _update_obj_pose_diff(self):
        env_ids = torch.arange(self.num_envs, device=self.device)
        env_ids_obj = env_ids[self.obj_env_mask[env_ids]]

        # Δpos in prev-anchor frame: R(prev_anchor)^T * (pos_cur - pos_prev)
        self._robot_obj_pos_diff_b[env_ids_obj] = quat_apply(
            quat_inv(self._prev_robot_anchor_quat_w[env_ids_obj]),
            self.robot_obj_pos[env_ids_obj] - self._prev_robot_obj_pos_w[env_ids_obj],
        )

        self._robot_obj_rot_diff_b[env_ids_obj] = quat_mul_norm(
            quat_inv(
                quat_mul_norm(
                    quat_inv(self._prev_robot_anchor_quat_w[env_ids_obj]),
                    self._prev_robot_obj_rot_w[env_ids_obj],
                    w_last=False
                ),
            ), 
            quat_mul_norm(
                quat_inv(self._prev_robot_anchor_quat_w[env_ids_obj]),
                self.robot_obj_rot[env_ids_obj],
                w_last=False
            ), w_last=False
        )

        if self.cfg.randomize_anchor_offset:
            # --- masks (env_ids_obj 기준) ---
            skip_obj  = self.skip_obj_pose[env_ids_obj]    # shape [N], bool
            skip_robot = self.skip_robot_pose[env_ids_obj] # shape [N], bool

            # shifted anchor in world (offset is in robot/anchor local frame)
            qA_prev = quat_mul_norm(
                self._prev_robot_anchor_quat_w[env_ids_obj],
                self.anchor_offset_rot[env_ids_obj],
                w_last=False,
            )

            qA_cur_raw = quat_mul_norm(
                self.robot_anchor_quat_w[env_ids_obj],
                self.anchor_offset_rot[env_ids_obj],
                w_last=False,
            )

            # skip_robot_pose: anchor frame은 prev를 사용 (즉 qA_cur = qA_prev)
            qA_cur = torch.where(skip_robot.unsqueeze(-1), qA_prev, qA_cur_raw)

            # --- object pose effective current (skip_obj_pose면 prev 사용) ---
            obj_pos_cur = torch.where(skip_obj.unsqueeze(-1), self._prev_robot_obj_pos_w[env_ids_obj], self.robot_obj_pos[env_ids_obj])
            obj_rot_cur = torch.where(skip_obj.unsqueeze(-1), self._prev_robot_obj_rot_w[env_ids_obj], self.robot_obj_rot[env_ids_obj])

            # pos diff: in prev shifted-anchor frame, using shifted-anchor positions
            self._robot_obj_pos_diff_b_shifted[env_ids_obj] = quat_apply(quat_inv(qA_prev), obj_pos_cur - self._prev_robot_obj_pos_w[env_ids_obj])

            # rot diff: compare obj orientation relative to shifted anchor at each time
            q_rel_prev = quat_mul_norm(quat_inv(qA_prev), self._prev_robot_obj_rot_w[env_ids_obj], w_last=False)
            q_rel_cur = quat_mul_norm(quat_inv(qA_cur), obj_rot_cur, w_last=False)

            self._robot_obj_rot_diff_b_shifted[env_ids_obj] = quat_mul_norm(quat_inv(q_rel_prev), q_rel_cur, w_last=False)

        self.last_pose_diff_update_timestamp = self._env.common_step_counter
        # if self.cfg.randomize_anchor_offset:                
        #     # shifted anchor in world (offset is in robot/anchor local frame)
        #     qA_prev = quat_mul_norm(self._prev_robot_anchor_quat_w[env_ids_obj], self.anchor_offset_rot[env_ids_obj], w_last=False)
        #     qA_cur  = quat_mul_norm(self.robot_anchor_quat_w[env_ids_obj],      self.anchor_offset_rot[env_ids_obj], w_last=False)

        #     # pos diff: in prev shifted-anchor frame, using shifted-anchor positions
        #     self._robot_obj_pos_diff_b_shifted[env_ids_obj] = quat_apply(
        #         quat_inv(qA_prev),
        #         self.robot_obj_pos[env_ids_obj] - self._prev_robot_obj_pos_w[env_ids_obj],
        #     )

        #     # rot diff: compare obj orientation relative to shifted anchor at each time
        #     q_rel_prev = quat_mul_norm(quat_inv(qA_prev), self._prev_robot_obj_rot_w[env_ids_obj], w_last=False)
        #     q_rel_cur  = quat_mul_norm(quat_inv(qA_cur),  self.robot_obj_rot[env_ids_obj],        w_last=False)
        #     self._robot_obj_rot_diff_b_shifted[env_ids_obj] = quat_mul_norm(quat_inv(q_rel_prev), q_rel_cur, w_last=False)

    def _set_table_pose(self):
        # table이 존재하는 env만
        obj_env_ids = self.obj_env_ids  # torch.LongTensor, shape [num_obj_envs]
        if obj_env_ids.numel() == 0:
            return

        # object env만 테이블 포즈 계산
        table_pos = self.motion_table_pos_seq[obj_env_ids, 0].clone()
        table_pos[:, 2] -= self.cfg.table_z_offset

        # generated trajectory env: table removal (object env로 제한)
        if hasattr(self, "traj_generator") and hasattr(self, "generated_traj_env_mask"):
            gen_mask_full = self.generated_traj_env_mask  # [num_envs] bool
            # obj env subset에서만 판단
            gen_mask = gen_mask_full[obj_env_ids]         # [num_obj_envs] bool

            if gen_mask.any():
                ts = (self._curr_idx - self._start_idx).to(torch.float32)  # [num_envs]
                t_now = ts * float(self._dt)                               # [num_envs]
                t_now_obj = t_now[obj_env_ids]                             # [num_obj_envs]

                remove_t = self.traj_generator._time_until_table_removal   # [num_envs] 라고 가정
                remove_t_obj = remove_t[obj_env_ids]                       # [num_obj_envs]

                remove_mask = gen_mask & (t_now_obj >= remove_t_obj)
                if remove_mask.any():
                    table_pos[remove_mask, 2] -= 10.0

        table_rot = self.motion_table_rot_seq[obj_env_ids, 0]              # [num_obj_envs, 4]
        root_pose = torch.cat([table_pos, table_rot], dim=-1)              # [num_obj_envs, 7]

        self.table.write_root_link_pose_to_sim(root_pose, env_ids=obj_env_ids)

    #########################
    # Contact-related updates
    #########################

    def _update_about_to_contact(self) -> None:
        contact_window = getattr(self.cfg, "contact_window", 0.0)
        device = self.device

        N_env = self.num_envs
        N_bx = self._contact_to_body_mat.shape[1]

        # 기본 출력은 전부 False로 초기화
        self.about_to_contact = torch.zeros((N_env, N_bx), device=device, dtype=torch.bool)

        # window 없으면 그대로 False 유지
        if contact_window <= 0.0:
            return

        dt = float(self._cliplib._sim_dt)
        window_steps = int(math.ceil(contact_window / dt))
        if window_steps <= 0:
            return

        # obj env만 계산
        env_ids = self.obj_env_ids.to(device=device, dtype=torch.long)
        if env_ids.numel() == 0:
            return

        # 1) 현재 ref frame 기준 contact window (SMPL-X 기준)
        frame_idx_abs = self._curr_idx[env_ids].to(device).long()  # [E_obj]
        cms_window_smplx = self._cliplib.get_contact_window(frame_idx_abs, window_steps)
        # 기대 shape: [E_obj, W, N_smplx]

        # 2) valid mask (현재는 window_steps 전부 유효)
        t_idx = torch.arange(window_steps, device=device).view(1, window_steps, 1)  # [1,W,1]
        valid_mask = t_idx < window_steps  # broadcast -> [E_obj, W, 1]

        # 3) masked window
        masked_cms_smplx = cms_window_smplx & valid_mask

        # 4) SMPL-X -> robot contact window
        cms_window_robot = self._smplx_contact_to_robot(masked_cms_smplx)  # [E_obj, W, Nc]

        # 5) 시간축 OR
        about_nc = cms_window_robot.any(dim=1)  # [E_obj, Nc]

        # 6) contact body -> 실제 body 매핑
        mat = self._contact_to_body_mat  # [Nc, N_bx]
        about_bx = (about_nc.unsqueeze(-1) & mat.unsqueeze(0)).any(dim=1)  # [E_obj, N_bx]

        # obj env 위치에만 write
        self.about_to_contact[env_ids] = about_bx

      
    def _update_contact(self, threshold: float = 0.1):
        """ref에서 contact 해야 하는데 실제로는 안 닿은 연속 프레임 수를 카운트."""
        env = self._env
        contact_sensor: ContactSensor = env.scene.sensors[self.cfg.contact_sensor_name]
        net_forces = contact_sensor.data.force_matrix_w[:, 0, :]
        self.robot_contact_forces = net_forces

        on_contact = torch.any(torch.abs(net_forces) > threshold, dim=-1)  # bool [N_env, Nc]
        # print("FORCE:",torch.sum(torch.norm(net_forces,dim=-1),dim=-1))

        if self.cfg.filter_outside_contact:
            hid = self._hand_contact_ids   # [Nh]
            bid = self._hand_body_ids      # [Nh]
            n_l = self._hand_normals_l     # [Nh,3]

            # hand에 해당하는 힘/컨택포인트/바디포즈 추출
            f_h = net_forces[:, hid, :]  # [N, Nh, 3]
            has_force = torch.any(torch.abs(f_h) > threshold, dim=-1)  # [N, Nh]

            cp_w = contact_sensor.data.contact_pos_w[:, 0, hid, :]  # [N, Nh, 3] (질문 shape: [1,1,49,3])
            p_w = self.robot.data.body_pose_w[:, bid, :][..., 0:3]      # [N, Nh, 3]
            q_w = self.robot.data.body_pose_w[:, bid, :][..., 3:7]      # [N, Nh, 4] (wxyz)

            n_w = quat_apply(q_w, n_l.unsqueeze(0).expand_as(p_w))  # [N, Nh, 3]
            v = cp_w - p_w  # [N, Nh, 3]
            
            signed = torch.sum(v * n_w, dim=-1)  # [N, Nh]
            hand_valid = has_force & (signed > 0.0)
            # 
            self._bad_hand_contact[:] = has_force & (~hand_valid)
            on_contact[:, hid] = hand_valid

        
        self._robot_contact_buf = on_contact
        self.robot_smplx_contact_buf = self._robot_contact_to_smplx(on_contact)

        gt_contact = self.gt_contact_masks  # bool [N_env, Nc]
        lost = gt_contact & (~on_contact)   # bool [N_env, Nc]
        lost_int = lost.to(torch.int32)
        self._contact_lost_counter_buf = (self._contact_lost_counter_buf + lost_int) * lost_int
        # need refactoring

    # smplx_contact : [B, H, N_smplx] or [B, N_smplx]
    def _smplx_contact_to_robot(self, smplx_contact: torch.Tensor) -> torch.Tensor:
        mat = self._smplx_to_robot_mat  # [N_smplx, Nc]

        if smplx_contact.dim() == 3:
            B, H, J = smplx_contact.shape
            smplx_flat = smplx_contact.view(-1, J)           # [B*H, J]
            # [B*H, J, 1] & [1, J, Nc] -> [B*H, J, Nc]
            tmp = smplx_flat.unsqueeze(-1) & mat.unsqueeze(0)
            robot_flat = tmp.any(dim=1)                      # [B*H, Nc]
            return robot_flat.view(B, H, self.Nc)            # [B, H, Nc]
        elif smplx_contact.dim() == 2:
            B, J = smplx_contact.shape
            tmp = smplx_contact.unsqueeze(-1) & mat.unsqueeze(0)  # [B, J, Nc]
            return tmp.any(dim=1)                                 # [B, Nc]
        else:
            raise ValueError(f"Unexpected dim for smplx_contact: {smplx_contact.shape}")

    # robot_contact : [B, Nc]
    def _robot_contact_to_smplx(self, robot_contact: torch.Tensor) -> torch.Tensor:
        # robot_contact[b, c] 가 True고, smplx_to_robot_mat[j, c] 가 True인 j들에 대해
        # joint contact를 True로 본다.
        mat = self._smplx_to_robot_mat  # [N_smplx, Nc]
        B, Nc = robot_contact.shape
        tmp = robot_contact.unsqueeze(1) & mat.unsqueeze(0)  # [B, N_smplx, Nc]
        return tmp.any(dim=-1)                              # [B, N_smplx]

    #########################
    ## Trajectory generators
    #########################

    def _set_trajectory_generator(self, generated_traj_ratio):
        if hasattr(self, 'traj_generator') or not self.cfg.use_gen_trajs:
            return
        
        self.traj_generator = TrajGenerator3D(
            num_envs = self.num_envs,
            device = self.device,
            traj_config = self.cfg.traj_gen_config,
            dt = self._dt,
            is_large = self._is_large,
            surf_pts = self._surface_points_offset
        )
        self.generated_traj_ratio = generated_traj_ratio
        self._table_h_abs_buf = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        self._table_dz_buf = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)

    def _update_generated_traj_ratio(self, change):
        if self.cfg.fixed_gen_trajs_ratio>=0.:
            return
        self.generated_traj_ratio = min(max(self.generated_traj_ratio+change, 0), 1)

    def _pad_time_series(self, arr: np.ndarray, T: int) -> np.ndarray:
        # Pad/truncate a [T0, ...] array to length T by repeating the last frame.
        T0 = int(arr.shape[0])
        if T0 == T:
            out = arr
        elif T0 > T:
            out = arr[:T]
        else:
            out = np.empty((T,) + arr.shape[1:], dtype=arr.dtype)
            out[:T0] = arr
            out[T0:] = arr[T0 - 1]
        if out.dtype == np.float64:
            out = out.astype(np.float32)
        return out
    
    def _buffer_generated_trajs(
        self,
        traj_env_ids: torch.Tensor,
        dof_pos0: torch.Tensor,
        dof_vel0: torch.Tensor,
        root_pos0: torch.Tensor,
        root_rot0: torch.Tensor,
        root_lin_vel0: torch.Tensor,
        root_ang_vel0: torch.Tensor,
    ):
        if (not self.cfg.save_generated_trajs) or traj_env_ids.numel() == 0:
            return
        if self._gen_traj_dumped:
            return
        # expected object list (lazy)
        if self._gen_traj_expected_obj_names is None:
            self._gen_traj_expected_obj_names = list(self._unique_obj_names)

        target = int(self._gen_traj_target_per_obj)

        # --- generated object trajectory (batch) ---
        T_save = int(self.traj_generator._max_episode_length) + 1
        times_1 = torch.arange(T_save, device=self.device, dtype=torch.float32) * float(self._dt)  # [T]
        Nt = int(traj_env_ids.numel())

        traj_ids = traj_env_ids.to(torch.long).repeat_interleave(T_save)  # [Nt*T]
        times = times_1.repeat(Nt)                                        # [Nt*T]

        gen = self.traj_generator.get_motion_state(traj_ids, times)
        gen_obj_pos = (gen["o_rb_pos"].view(Nt, T_save, 3) - self._env.scene.env_origins[traj_env_ids][:,None,:]).detach().cpu().numpy().astype(np.float32)
        gen_obj_rot = gen["o_rb_rot"].view(Nt, T_save, 4).detach().cpu().numpy().astype(np.float32)[..., [1,2,3,0]]

        # motion identity (clip key / motion index)
        sel_idx = self._sel_idx[traj_env_ids].to(torch.long)
        motion_keys = self._cliplib.get_clip_keys(sel_idx).tolist()
        motion_i = self._cliplib._discrete_to_motion_index(sel_idx).detach().cpu().numpy().astype(np.int64)

        dof_pos0_np = dof_pos0.detach().cpu().numpy().astype(np.float32)
        root_pos0_np = (root_pos0-self._env.scene.env_origins[traj_env_ids]).detach().cpu().numpy().astype(np.float32)
        root_rot0_np = root_rot0.detach().cpu().numpy().astype(np.float32)[...,[1,2,3,0]]

        dof_vel0_np = dof_vel0.detach().cpu().numpy().astype(np.float32)
        root_lin_vel0_np = root_lin_vel0.detach().cpu().numpy().astype(np.float32)
        root_ang_vel0_np = root_ang_vel0.detach().cpu().numpy().astype(np.float32)

        # ------------------------------------------------------------
        # table trajectory (aligned with _set_table_pose): build once
        # ------------------------------------------------------------
        # base: first-frame table pose (same as _set_table_pose for obj envs)
        table_pos0_full = self.motion_table_pos_seq[traj_env_ids, 0]-self._env.scene.env_origins[traj_env_ids]
        # table_pos0_full[:, 2] -= self.cfg.table_z_offset
        table_rot0_full = self.motion_table_rot_seq[traj_env_ids, 0].clone()[...,[1,2,3,0]]

        # expand to [Nt, T, ...]
        table_pos_traj = table_pos0_full[:, None, :].repeat(1, T_save, 1)  # [Nt, T, 3]
        table_rot_traj = table_rot0_full[:, None, :].repeat(1, T_save, 1)  # [Nt, T, 4]

        # apply removal for generated traj envs (traj_env_ids are generated-traj envs)
        remove_t = self.traj_generator._time_until_table_removal[traj_env_ids].to(torch.float32)  # [Nt]
        rm_mask = times_1[None, :] >= remove_t[:, None]  # [Nt, T]
        if rm_mask.any():
            table_pos_traj[..., 2] = table_pos_traj[..., 2] + (rm_mask.to(table_pos_traj.dtype) * (-10.0))

        table_pos_traj_np = table_pos_traj.detach().cpu().numpy().astype(np.float32)
        table_rot_traj_np = table_rot_traj.detach().cpu().numpy().astype(np.float32)

        # ------------------------------------------------------------
        # per-sample export
        # ------------------------------------------------------------
        for k in range(Nt):
            base = self._cliplib._motions[int(motion_i[k])]
            obj_name = str(base.get("obj_name", "unknown"))

            cnt = int(self._gen_traj_save_counts.get(obj_name, 0))
            if cnt >= target:
                continue

            base_T = int(base["dof_pos"].shape[0])

            # 1) base motion을 obj traj 길이(T_save)로 통일
            new_m: dict = {}
            for kk, vv in base.items():
                if isinstance(vv, np.ndarray) and vv.shape[0] == base_T:
                    new_m[kk] = self._pad_time_series(vv, T_save)
                else:
                    new_m[kk] = vv

            # 2) overwrite: first frame robot init (randomize 이후 값)
            Ndof = int(new_m["dof_pos"].shape[1])
            new_m["dof_pos"][:, :Ndof] = dof_pos0_np[k, :Ndof]
            new_m["dof_vel"] = new_m["dof_pos"].copy()
            new_m["dof_vel"][:, :Ndof] = dof_vel0_np[k, :Ndof]

            new_m["global_translation_extend"][:, 0, :3] = root_pos0_np[k, :3]
            new_m["global_rotation_extend"][:, 0, :4] = root_rot0_np[k, :4]
            new_m["global_velocity_extend"] = new_m["global_translation_extend"].copy()
            new_m["global_velocity_extend"][:, 0, :3] = root_lin_vel0_np[k, :3]
            new_m["global_angular_velocity_extend"] = new_m["global_translation_extend"].copy()
            new_m["global_angular_velocity_extend"][:, 0, :3] = root_ang_vel0_np[k, :3]

            # 3) overwrite: generated object trajectory
            new_m["obj_name"] = obj_name
            new_m["obj_pos"] = gen_obj_pos[k]  # (T_save, 3)
            new_m["obj_rot"] = gen_obj_rot[k]  # (T_save, 4)

            # 4) overwrite: table trajectory aligned with _set_table_pose
            new_m["table_pos"] = table_pos_traj_np[k]  # (T_save, 3)
            new_m["table_rot"] = table_rot_traj_np[k]  # (T_save, 4)

            key = f"{obj_name}__gen__{cnt:04d}__{str(motion_keys[k])}"
            self._gen_traj_save_buf.setdefault(obj_name, []).append((key, new_m))
            self._gen_traj_save_counts[obj_name] = cnt + 1
            print(f"SAVED {self._gen_traj_save_counts[obj_name]} trajs for {obj_name}")

        self._maybe_dump_saved_trajs()

    def _maybe_dump_saved_trajs(self):
        if not self.cfg.save_generated_trajs:
            return

        if self._gen_traj_dumped:
            return

        # expected object list (lazy)
        if self._gen_traj_expected_obj_names is None:
            self._gen_traj_expected_obj_names = list(self._unique_obj_names)

        per_obj = int(self._gen_traj_target_per_obj)
        expected = self._gen_traj_expected_obj_names

        # 아직 어떤 obj라도 per_obj를 못 채웠으면 dump 하지 않음
        for obj_name in expected:
            if int(self._gen_traj_save_counts.get(obj_name, 0)) < per_obj:
                return

        # --- flatten (obj별 per_obj까지만) ---
        out: dict[str, dict] = {}
        for obj_name in expected:
            items = self._gen_traj_save_buf.get(obj_name, [])
            for key, m in items[:per_obj]:
                out[key] = m

        if not out:
            return

        now = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = f"gen_trajs_{per_obj}_{now}"
        pkl_path = os.path.join(self._gen_traj_save_dir, base + ".pkl")
        json_path = os.path.join(self._gen_traj_save_dir, base + ".json")

        joblib.dump(out, pkl_path)

        meta = {
            "datetime": now,
            "per_obj": per_obj,
            "counts": {k: int(self._gen_traj_save_counts.get(k, 0)) for k in expected},
            "unique_obj_names": list(expected),
            "num_trajs": int(len(out)),
            "pkl_file": os.path.basename(pkl_path),
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"SAVED TRAJS to {pkl_path}. {json_path}")
        import time
        time.sleep(120)

        self._gen_traj_dumped = True
        self._gen_traj_save_buf.clear()

        # counts가 per_obj를 넘는 경우가 없도록 캡 (안전장치)
        for obj_name in expected:
            c = int(self._gen_traj_save_counts.get(obj_name, 0))
            if c > per_obj:
                self._gen_traj_save_counts[obj_name] = per_obj

    def _set_debug_vis_impl(self, debug_vis: bool):
        super()._set_debug_vis_impl(debug_vis)

        device = self.device
        H = self.H

        if debug_vis:
            # ------------------------------------------------------------
            # 항상(=obj_env_ids 세팅 전이어도) obj 관련 마커들을 전부 만들어 둔다.
            # 실제로 띄울 env만 callback에서 골라서 업데이트하고,
            # 나머지는 callback에서 underground로 보내서 숨긴다.
            # ------------------------------------------------------------
            self._traj_vis_horizon_s = getattr(self.cfg, "traj_vis_horizon_s", 10.0)
            self._traj_vis_dt = getattr(self.cfg, "traj_vis_dt", 0.04)
            self._traj_vis_N = int(math.floor(self._traj_vis_horizon_s / self._traj_vis_dt)) + 1

            # ===== 1) traj object root goal visualizers (항상 생성) =====
            if not hasattr(self, "traj_obj_goal_visualizers"):
                base_cfg = self.cfg.goal_visualizer_cfg
                self.traj_obj_goal_visualizers = []

                base_marker = base_cfg.markers["target"]
                base_r = float(base_marker.radius) * 0.4

                c0 = torch.tensor([0.0, 1.0, 0.0], device=device)      # 가까운 미래
                c1 = torch.tensor([0.14, 0.47, 0.0], device=device)    # 먼 미래

                radius = base_r
                for k in range(self._traj_vis_N):
                    t = 0.0 if self._traj_vis_N == 1 else k / (self._traj_vis_N - 1)
                    color = (1 - t) * c0 + t * c1

                    cfg_k = base_cfg.replace(
                        prim_path=f"/Visuals/Command/goal/traj_obj_root_{k}",
                    )
                    cfg_k.markers["target"].radius = radius
                    cfg_k.markers["target"].visual_material = sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(float(color[0]), float(color[1]), float(color[2]))
                    )
                    self.traj_obj_goal_visualizers.append(VisualizationMarkers(cfg_k))

                for vis in self.traj_obj_goal_visualizers:
                    vis.set_visibility(True)
            else:
                for vis in self.traj_obj_goal_visualizers:
                    vis.set_visibility(True)

            if len(self.cfg.longer_obj_command_ids)>0 and not hasattr(self, "long_obj_goal_visualizers"):
                base_cfg = self.cfg.goal_visualizer_cfg
                self.long_obj_goal_visualizers = []

                base_marker = base_cfg.markers["target"]
                base_r = float(base_marker.radius) * 0.6

                c0 = torch.tensor([0.0, 0.0, 1.0], device=device)      # 가까운 미래
                c1 = torch.tensor([0.14, 0., 0.47], device=device)    # 먼 미래

                radius = base_r
                vis_n = len(self.cfg.longer_obj_command_ids)
                for k in range(vis_n):
                    t = 0.0 if vis_n == 1 else k / (vis_n - 1)
                    color = (1 - t) * c0 + t * c1

                    cfg_k = base_cfg.replace(
                        prim_path=f"/Visuals/Command/goal/traj_obj_root_{k}",
                    )
                    cfg_k.markers["target"].radius = radius
                    cfg_k.markers["target"].visual_material = sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(float(color[0]), float(color[1]), float(color[2]))
                    )
                    self.long_obj_goal_visualizers.append(VisualizationMarkers(cfg_k))

                for vis in self.long_obj_goal_visualizers:
                    vis.set_visibility(True)
            else:
                for vis in self.long_obj_goal_visualizers:
                    vis.set_visibility(True)

            # ===== 2) object surface visualizers (current + goals) (항상 생성) =====
            if not hasattr(self, "current_obj_surface_visualizer"):
                # current object surface
                surf_cur_cfg = self.cfg.body_visualizer_cfg.replace(
                    prim_path="/Visuals/Command/current/object_surface",
                )
                if "target" in surf_cur_cfg.markers:
                    surf_cur_cfg.markers["target"].radius *= 0.2

                self.current_obj_surface_visualizer = VisualizationMarkers(surf_cur_cfg)

                # goal object surface (H개)
                self.obj_surface_goal_visualizers = []
                radius = surf_cur_cfg.markers["target"].radius

                c1 = torch.tensor([1.0, 0.3, 0.3], device=device)
                c0 = torch.tensor([0.5, 0.0, 0.0], device=device)

                for h in range(H):
                    t = 0.0 if H == 1 else h / (H - 1)
                    color = (1 - t) * c0 + t * c1

                    surf_goal_cfg = self.cfg.goal_visualizer_cfg.replace(
                        prim_path=f"/Visuals/Command/goal/object_surface_{h}",
                    )
                    surf_goal_cfg.markers["target"].radius = radius
                    surf_goal_cfg.markers["target"].visual_material = sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(float(color[0]), float(color[1]), float(color[2]))
                    )

                    self.obj_surface_goal_visualizers.append(VisualizationMarkers(surf_goal_cfg))
                    radius *= 0.8

                self.current_obj_surface_visualizer.set_visibility(True)
                for vis in self.obj_surface_goal_visualizers:
                    vis.set_visibility(True)
            else:
                self.current_obj_surface_visualizer.set_visibility(True)
                for vis in self.obj_surface_goal_visualizers:
                    vis.set_visibility(True)

            # ===== 3) idle tracking error visualizers (ok/bad) (항상 생성) =====
            if not hasattr(self, "idle_ok_visualizer") or not hasattr(self, "idle_bad_visualizer"):
                idle_base_cfg = self.cfg.body_visualizer_cfg.replace(
                    prim_path="/Visuals/Command/current/idle_tracking_error",
                )
                idle_base_cfg.markers["target"].radius *= 1.5

                idle_green_cfg = idle_base_cfg.replace(
                    prim_path="/Visuals/Command/current/idle_tracking_error_green",
                )
                idle_green_cfg.markers["target"].visual_material = sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.0, 1.0, 0.0)
                )
                self.idle_ok_visualizer = VisualizationMarkers(idle_green_cfg)

                idle_red_cfg = idle_base_cfg.replace(
                    prim_path="/Visuals/Command/current/idle_tracking_error_red",
                )
                idle_red_cfg.markers["target"].visual_material = sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(1.0, 0.0, 0.0)
                )
                self.idle_bad_visualizer = VisualizationMarkers(idle_red_cfg)

                self.idle_ok_visualizer.set_visibility(True)
                self.idle_bad_visualizer.set_visibility(True)
            else:
                self.idle_ok_visualizer.set_visibility(True)
                self.idle_bad_visualizer.set_visibility(True)

            # is_bad는 env별 상태이므로 전체 shape 유지 (없으면 생성)
            if not hasattr(self, "is_bad"):
                self.is_bad = torch.full((self.num_envs,), False, device=device)

            # # ===== 4) about_to_contact visualizer (항상 생성) =====
            if not hasattr(self, "about_to_contact_visualizer"):
                atc_cfg = self.cfg.body_visualizer_cfg.replace(
                    prim_path="/Visuals/Command/current/about_to_contact",
                )
                if "target" in atc_cfg.markers:
                    atc_cfg.markers["target"].radius *= 0.4
                    atc_cfg.markers["target"].visual_material = sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.0, 1.0, 0.8)
                    )
                self.about_to_contact_visualizer = VisualizationMarkers(atc_cfg)

            self.about_to_contact_visualizer.set_visibility(True)

            if self.cfg.vis_all and not hasattr(self, "_vis_all_motion_buf"):
                self._vis_all_init_buffers(2000)

                # -------- vis_all trail markers --------
                if not hasattr(self, "vis_all_motion_trail_visualizers"):
                    base_cfg = self.cfg.goal_visualizer_cfg
                    self.vis_all_motion_trail_visualizers = []

                    c0 = torch.tensor([0.07, 0.54, 0.157], device=device)
                    c1 = torch.tensor([0.07, 0.54, 0.157], device=device)

                    r = base_cfg.markers["target"].radius * 1.0
                    for k in range(self._vis_all_L):
                        t = k / max(1, self._vis_all_L - 1)
                        color = (1 - t) * c0 + t * c1

                        cfg_k = base_cfg.replace(
                            prim_path=f"/Visuals/Command/history/motion_obj_root_{k}",
                        )
                        cfg_k.markers["target"].radius = r
                        cfg_k.markers["target"].visual_material = sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(float(color[0]), float(color[1]), float(color[2]))
                        )
                        self.vis_all_motion_trail_visualizers.append(VisualizationMarkers(cfg_k))

                for vis in self.vis_all_motion_trail_visualizers:
                    vis.set_visibility(True)


                if not hasattr(self, "vis_all_robot_trail_visualizers"):
                    base_cfg = self.cfg.goal_visualizer_cfg
                    self.vis_all_robot_trail_visualizers = []

                    c0 = torch.tensor([0.0, 0.0, 1.0], device=device)
                    c1 = torch.tensor([0.14, 0.0, 0.47], device=device)

                    r = base_cfg.markers["target"].radius * 0.35
                    for k in range(self._vis_all_L):
                        t = k / max(1, self._vis_all_L - 1)
                        color = (1 - t) * c0 + t * c1

                        cfg_k = base_cfg.replace(
                            prim_path=f"/Visuals/Command/history/robot_obj_root_{k}",
                        )
                        cfg_k.markers["target"].radius = r
                        cfg_k.markers["target"].visual_material = sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(float(color[0]), float(color[1]), float(color[2]))
                        )
                        self.vis_all_robot_trail_visualizers.append(VisualizationMarkers(cfg_k))

                for vis in self.vis_all_robot_trail_visualizers:
                    vis.set_visibility(True)


            self.idle_ok_visualizer.set_visibility(False)
            self.idle_bad_visualizer.set_visibility(False)
            # self.is_bad_visualizer.set_visibility(False)
            self.about_to_contact_visualizer.set_visibility(False)
            self.current_anchor_visualizer.set_visibility(False)
            # for vis in self.goal_anchor_visualizers:
            #     vis.set_visibility(False)

            # for vis in self.current_body_visualizers:
            #     vis.set_visibility(False)
            # for body_goal_list in self.goal_body_visualizers:
            #     for vis in body_goal_list:
            #         vis.set_visibility(False)


            # for i in range(len(self.cfg.tracked_body_names)):
            #     self.current_body_visualizers[i].set_visibility(False)
            #     self.goal_body_visualizers[i].set_visibility(False)

            # for i in range(len(self.cfg.tracked_body_names)):
            #     self.current_body_visualizers[i].set_visibility(False)
            #     self.goal_body_visualizers[i].set_visibility(False)

            # for vis in self.traj_obj_goal_visualizers:
            #     vis.set_visibility(False)

            # for vis in self.long_obj_goal_visualizers:
            #     vis.set_visibility(False)

            self.current_obj_surface_visualizer.set_visibility(False)
            # for vis in self.obj_surface_goal_visualizers:
            #     vis.set_visibility(False)

            if self.cfg.vis_all:
                # ------------------------------------------------------------
                # 기존 body/anchor 관련 시각화 OFF (원본 유지)
                # ------------------------------------------------------------
                self.current_anchor_visualizer.set_visibility(False)
                for vis in self.goal_anchor_visualizers:
                    vis.set_visibility(False)

                for vis in self.current_body_visualizers:
                    vis.set_visibility(False)
                for body_goal_list in self.goal_body_visualizers:
                    for vis in body_goal_list:
                        vis.set_visibility(False)
                        
                self.idle_ok_visualizer.set_visibility(False)
                self.idle_bad_visualizer.set_visibility(False)
                self.about_to_contact_visualizer.set_visibility(False)

                for vis in self.traj_obj_goal_visualizers:
                    vis.set_visibility(False)

                for vis in self.long_obj_goal_visualizers:
                    vis.set_visibility(False)

                self.current_obj_surface_visualizer.set_visibility(False)
                for vis in self.obj_surface_goal_visualizers:
                    vis.set_visibility(False)
            # ------------------------------------------------------------
            # NOTE:
            # 여기서는 bury/underground 처리 "안 함".
            # (set 시점에 visualize 호출 자체를 피하고, callback에서만 갱신/숨김)
            # ------------------------------------------------------------

        else:
            # debug_vis 끌 때: obj 관련 마커 cleanup
            if hasattr(self, "traj_obj_goal_visualizers"):
                for vis in self.traj_obj_goal_visualizers:
                    vis.clear()
                del self.traj_obj_goal_visualizers

            if hasattr(self, "current_obj_surface_visualizer"):
                self.current_obj_surface_visualizer.clear()
                del self.current_obj_surface_visualizer

            if hasattr(self, "obj_surface_goal_visualizers"):
                for vis in self.obj_surface_goal_visualizers:
                    vis.clear()
                del self.obj_surface_goal_visualizers

            if hasattr(self, "idle_ok_visualizer"):
                self.idle_ok_visualizer.clear()
                del self.idle_ok_visualizer

            if hasattr(self, "idle_bad_visualizer"):
                self.idle_bad_visualizer.clear()
                del self.idle_bad_visualizer

            if hasattr(self, "is_bad"):
                del self.is_bad

            if hasattr(self, "about_to_contact_visualizer"):
                self.about_to_contact_visualizer.clear()
                del self.about_to_contact_visualizer

            if hasattr(self, "obj_root_seq_visualizer"):
                del self.obj_root_seq_visualizer

    def _debug_vis_callback(self, event):
        super()._debug_vis_callback(event)
        if not self.robot.is_initialized:
            return

        device = self.device
        H = self.H

        # ------------------------------------------------------------
        # obj_env_ids 세팅 전이면: obj 관련 마커들을 전부 underground로 보냄
        # (함수 없이 여기서 직접 처리)
        # ------------------------------------------------------------
        if not hasattr(self, "obj_env_ids") or self.obj_env_ids is None:
            obj_env_ids = None
        else:
            obj_env_ids = self.obj_env_ids.to(device=device, dtype=torch.long)
            if obj_env_ids.numel() == 0:
                obj_env_ids = None

        # underground 1개 점(최소 호출용)
        ug_pos = torch.tensor([[0.0, 0.0, -10.0]], device=device, dtype=torch.float32)
        ug_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)

        if obj_env_ids is None:
            # traj
            if hasattr(self, "traj_obj_goal_visualizers"):
                for vis in self.traj_obj_goal_visualizers:
                    vis.visualize(ug_pos, ug_quat)  # 혹은 translations/orientations 시그니처면 아래처럼 바꾸세요.
                    # vis.visualize(translations=ug_pos, orientations=ug_quat)

            # surface
            if hasattr(self, "current_obj_surface_visualizer"):
                self.current_obj_surface_visualizer.visualize(ug_pos, ug_quat)
            if hasattr(self, "obj_surface_goal_visualizers"):
                for vis in self.obj_surface_goal_visualizers:
                    vis.visualize(ug_pos, ug_quat)

            # idle
            if hasattr(self, "idle_ok_visualizer"):
                self.idle_ok_visualizer.visualize(ug_pos, ug_quat)
            if hasattr(self, "idle_bad_visualizer"):
                self.idle_bad_visualizer.visualize(ug_pos, ug_quat)

            # about_to_contact
            if hasattr(self, "about_to_contact_visualizer"):
                self.about_to_contact_visualizer.visualize(ug_pos, ug_quat)

            return

        # ============================================================
        # A) traj goal viz: generated_traj env 중에서도 obj env만
        # ============================================================
        if hasattr(self, "traj_generator") and hasattr(self, "generated_traj_env_mask") and hasattr(self, "traj_obj_goal_visualizers"):
            traj_mask_local = self.generated_traj_env_mask[obj_env_ids]  # [E_obj]
            if traj_mask_local.any():
                traj_env_ids = obj_env_ids[traj_mask_local]
                Nt = traj_env_ids.numel()

                ts = (self._curr_idx - self._start_idx).to(torch.float32)  # [N_env]
                t_now = (ts * float(self._dt))[traj_env_ids]               # [Nt]

                t_grid = torch.arange(self._traj_vis_N, device=device, dtype=torch.float32) * float(self._traj_vis_dt)
                t_future = t_now.unsqueeze(1) + t_grid.unsqueeze(0)        # [Nt, N_vis]

                traj_ids = traj_env_ids.repeat_interleave(self._traj_vis_N)
                times = t_future.reshape(-1)

                st = self.traj_generator.get_motion_state(traj_ids, times)
                obj_pos = st["o_rb_pos"].view(Nt, self._traj_vis_N, 3)

                quat_id = torch.zeros((Nt, 4), device=device, dtype=obj_pos.dtype)
                quat_id[:, 0] = 1.0

                for k in range(self._traj_vis_N):
                    self.traj_obj_goal_visualizers[k].visualize(
                        translations=obj_pos[:, k, :],
                        orientations=quat_id,
                    )
            else:
                # traj env가 없으면 traj 마커는 underground
                for vis in self.traj_obj_goal_visualizers:
                    vis.visualize(ug_pos, ug_quat)

        if len(self.cfg.longer_obj_command_ids) > 0 and hasattr(self, "long_obj_goal_visualizers"):
            if obj_env_ids.numel() > 0:
                obj_pos = self._motion_obj_long_command_pos[obj_env_ids]  # [E_obj, L, 3]

                if hasattr(self, "_motion_obj_long_command_rot"):
                    obj_rot = self._motion_obj_long_command_rot[obj_env_ids]  # [E_obj, L, 4]
                else:
                    Eo = obj_env_ids.numel()
                    L = obj_pos.shape[1]
                    obj_rot = torch.zeros((Eo, L, 4), device=device, dtype=obj_pos.dtype)
                    obj_rot[..., 0] = 1.0

                K = min(len(self.long_obj_goal_visualizers), obj_pos.shape[1])

                for k in range(K):
                    self.long_obj_goal_visualizers[k].visualize(
                        translations=obj_pos[:, k, :],
                        orientations=obj_rot[:, k, :],
                    )


        # ============================================================
        # B) object surface viz: obj env만
        # ============================================================
        if hasattr(self, "current_obj_surface_visualizer") and hasattr(self, "obj_surface_goal_visualizers"):
            self._update_obj_surface_points(env_ids=obj_env_ids, update_motion=True)

            pos_robot = self.robot_obj_surface_points_pos[obj_env_ids]  # [E_obj, N_surf, 3]
            E_obj, N_surf, _ = pos_robot.shape

            quat_robot = torch.zeros((E_obj, N_surf, 4), device=device, dtype=pos_robot.dtype)
            quat_robot[..., 0] = 1.0

            self.current_obj_surface_visualizer.visualize(
                pos_robot.reshape(-1, 3),
                quat_robot.reshape(-1, 4),
            )

            pos_motion_seq = self.motion_obj_surface_points_pos_seq[obj_env_ids]  # [E_obj, H, N_surf, 3]
            quat_motion_flat = quat_robot.reshape(-1, 4)  # same shape ok

            for h in range(H):
                pos_motion = pos_motion_seq[:, h]
                self.obj_surface_goal_visualizers[h].visualize(
                    pos_motion.reshape(-1, 3),
                    quat_motion_flat,
                )

        # ============================================================
        # C) idle ok/bad viz: obj env만
        # ============================================================
        if hasattr(self, "idle_ok_visualizer") and hasattr(self, "idle_bad_visualizer") and hasattr(self, "is_bad"):
            err = torch.norm(
                self.motion_obj_surface_points_pos[obj_env_ids] - self.robot_obj_surface_points_pos[obj_env_ids],
                dim=-1,
            )  # [E_obj, N_surf]

            bad_local = torch.any(err > self.cfg.eval_threshold, dim=-1)
            self.is_bad[obj_env_ids[bad_local]] = True
            self.is_bad[obj_env_ids[self._curr_idx[obj_env_ids] <= self._start_idx[obj_env_ids] + 1]] = False

            bad_mask = self.is_bad[obj_env_ids]
            ok_mask = ~bad_mask

            base_pos = self.robot.data.root_pos_w[obj_env_ids]
            offset = torch.tensor([0.0, 0.0, 0.8], device=device, dtype=base_pos.dtype)

            if ok_mask.any():
                pos_ok = base_pos[ok_mask] + offset
                N = pos_ok.shape[0]
                quat_ok = torch.zeros((N, 4), device=device, dtype=pos_ok.dtype)
                quat_ok[:, 0] = 1.0
                self.idle_ok_visualizer.visualize(pos_ok, quat_ok)
            else:
                self.idle_ok_visualizer.visualize(ug_pos, ug_quat)

            if bad_mask.any():
                pos_bad = base_pos[bad_mask] + offset
                N = pos_bad.shape[0]
                quat_bad = torch.zeros((N, 4), device=device, dtype=pos_bad.dtype)
                quat_bad[:, 0] = 1.0
                self.idle_bad_visualizer.visualize(pos_bad, quat_bad)
            else:
                self.idle_bad_visualizer.visualize(ug_pos, ug_quat)

        if self.cfg.vis_all:
            # --- accum ---
            self._vis_all_accum_t[obj_env_ids] += self._dt
            do_sample = self._vis_all_accum_t[obj_env_ids] >= self._vis_all_vis_dt

            # --- update buffer only when sampled ---
            if do_sample.any():
                sample_env_ids = obj_env_ids[do_sample]
                self._vis_all_accum_t[sample_env_ids] -= self._vis_all_vis_dt

                ts = self._curr_idx - self._start_idx
                t_now = ts * self._dt

                motion_now = self.motion_obj_pos[sample_env_ids]
                robot_now = self.robot_obj_pos[sample_env_ids]

                cur = self._vis_all_cursor[sample_env_ids]
                self._vis_all_motion_buf[sample_env_ids, cur] = motion_now
                self._vis_all_robot_buf[sample_env_ids, cur] = robot_now
                self._vis_all_cursor[sample_env_ids] = (cur + 1) % self._vis_all_L
                self._vis_all_filled[sample_env_ids] = torch.clamp(
                    self._vis_all_filled[sample_env_ids] + 1, max=self._vis_all_L
                )

            # --- render EVERY frame (no return) ---
            cursor = self._vis_all_cursor[obj_env_ids]
            filled = self._vis_all_filled[obj_env_ids]

            idx = (torch.arange(self._vis_all_L, device=device)[None, :] + cursor[:, None]) % self._vis_all_L

            m = self._vis_all_motion_buf[obj_env_ids].gather(1, idx[..., None].expand(-1, -1, 3))
            r = self._vis_all_robot_buf[obj_env_ids].gather(1, idx[..., None].expand(-1, -1, 3))

            valid = torch.arange(self._vis_all_L, device=device)[None, :] >= (self._vis_all_L - filled)[:, None]

            quat = torch.zeros((obj_env_ids.numel(), 4), device=device, dtype=m.dtype)
            quat[:, 0] = 1.0

            for k in range(self._vis_all_L):
                mask = valid[:, k]
                if mask.any():
                    self.vis_all_motion_trail_visualizers[k].visualize(m[mask, k], quat[mask])
                    self.vis_all_robot_trail_visualizers[k].visualize(r[mask, k], quat[mask])
                else:
                    self.vis_all_motion_trail_visualizers[k].visualize(ug_pos, ug_quat)
                    self.vis_all_robot_trail_visualizers[k].visualize(ug_pos, ug_quat)
        
    def _vis_all_init_buffers(self, L: int):
        assert isinstance(L, int) and L > 0
        device = self.device
        self._vis_all_L = L
        self._vis_all_motion_buf = torch.zeros((self.num_envs, L, 3), device=device, dtype=torch.float32)
        self._vis_all_robot_buf  = torch.zeros((self.num_envs, L, 3), device=device, dtype=torch.float32)
        self._vis_all_cursor = torch.zeros((self.num_envs,), device=device, dtype=torch.long)
        self._vis_all_filled = torch.zeros((self.num_envs,), device=device, dtype=torch.long)
        self._vis_all_accum_t = torch.zeros((self.num_envs,), device=device, dtype=torch.float32)
        self._vis_all_vis_dt = self._traj_vis_dt

