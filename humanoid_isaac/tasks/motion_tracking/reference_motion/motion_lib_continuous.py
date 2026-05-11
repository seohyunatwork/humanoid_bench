import glob
import os.path as osp
import gc
import numpy as np
import joblib
import torch
import os
import time
from isaaclab.utils.math import axis_angle_from_quat, quat_conjugate, quat_mul
from concurrent.futures import ThreadPoolExecutor, as_completed
import json

JOINT_NAMES = [ "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "jaw", "left_eye_smplhf", "right_eye_smplhf", "left_index1", "left_index2", "left_index3", "left_middle1", "left_middle2", "left_middle3", "left_pinky1", "left_pinky2", "left_pinky3", "left_ring1", "left_ring2", "left_ring3", "left_thumb1", "left_thumb2", "left_thumb3", "right_index1", "right_index2", "right_index3", "right_middle1", "right_middle2", "right_middle3", "right_pinky1", "right_pinky2", "right_pinky3", "right_ring1", "right_ring2", "right_ring3", "right_thumb1", "right_thumb2", "right_thumb3", ]
# TODO move this somewhere

def to_torch(tensor):
    if torch.is_tensor(tensor):
        return tensor
    else:
        return torch.from_numpy(tensor)

def _pick_motion_from_loaded_obj(loaded_obj, base_key: str):
    """
    joblib.load() 결과에서 실제 motion dict을 골라낸다.
    - 디렉터리 모드의 .pkl에 여러 키가 들어있는 경우 base_key 우선,
      없으면 첫 값 사용.
    - 단일 dict인 경우 그대로 반환.
    """
    # Needed?
    if isinstance(loaded_obj, dict):
        if len(loaded_obj) == 1:
            return next(iter(loaded_obj.values()))
        # 여러 엔트리: base_key 우선 선택
        return loaded_obj.get(base_key, next(iter(loaded_obj.values())))
    # 혹시 dict가 아닌 형태로 저장된 레거시 케이스도 대비
    return loaded_obj

def angvel_from_xyzw_pair(q_prev_xyzw: torch.Tensor,
                          q_next_xyzw: torch.Tensor,
                          dt: float) -> torch.Tensor:
    q_prev = q_prev_xyzw[..., [3, 0, 1, 2]]
    q_next = q_next_xyzw[..., [3, 0, 1, 2]]
    q_rel = quat_mul(q_next, quat_conjugate(q_prev))
    return axis_angle_from_quat(q_rel) / (2.0 * dt)


class MotionClipLoaderContinuous: # better name
    """
    Precomputed version:
      - expects motions with keys:
        'global_translation','global_rotation','global_velocity','global_angular_velocity',
        'global_root_velocity','global_root_angular_velocity','local_rotation',
        'dof_pos','dof_vels', (optional *_extend),
        plus legacy 'pose_aa','root_trans_offset','root_rot','dof','fps'
      - all arrays are already resampled to sim fps -> runtime indexing only.
    """

    def __init__(self, motion_lib_cfg, min_clip_s, max_clip_s, device="cuda"):
        self.m_cfg = motion_lib_cfg
        self._device = torch.device(device)
        self._sim_dt = float(self.m_cfg.get("step_dt", 1/50))
        self._sim_fps = 1.0 / self._sim_dt

        self._load_all(self.m_cfg.motion_file)
        self._finalize_buffers()
        self._max_clip_s = max_clip_s
        self._min_clip_s = min_clip_s
        
        self.sample_high = self.get_discrete_sample_high()
        self._build_discrete_to_motion_lut()

        if self._max_clip_s == 0:
            # whole-motion mode → store maximum motion length
            self.max_clip_len = int(max(self._T_list))
        else:
            # clip mode → fixed size based on fps × seconds
            self.max_clip_len = int(round(self._sim_fps * self._max_clip_s))

    # ---------- data loading (precomputed) ----------

    def _load_all(self, motion_file: str, num_workers: int | None = None):
        # 필터 키
        target_motion_keys, unused_motion_keys = [], []
        
        if self.m_cfg.get('target_motion_keys', False) and len(self.m_cfg['target_motion_keys'])>0:
            if type(self.m_cfg['target_motion_keys'])==list:
                target_motion_keys = self.m_cfg['target_motion_keys']
            else:
                with open(self.m_cfg['target_motion_keys'], "r") as f:
                    target_motion_keys = json.load(f)
        
        if self.m_cfg.get('filter_motion_keys', False) and len(self.m_cfg['filter_motion_keys'])>0:
            if type(self.m_cfg['filter_motion_keys'])==list:
                unused_motion_keys = self.m_cfg['filter_motion_keys']
            else:
                with open(self.m_cfg['filter_motion_keys'], "r") as f:
                    unused_motion_keys = json.load(f)

        print("Loading motions...")
        t0 = time.time()
        if osp.isfile(motion_file):
            raw = joblib.load(motion_file)
            assert isinstance(raw, dict) and len(raw) > 0, f"Invalid file format: {motion_file}"
            items = list(raw.items())
        else:
            paths = sorted(glob.glob(osp.join(motion_file, "*.pkl")))
            assert len(paths) > 0, f"No pkl files in {motion_file}"
            n_jobs = num_workers or max(os.cpu_count() - 1, 1)

            def _load_one(p):
                base = osp.splitext(osp.basename(p))[0]
                obj = joblib.load(p)
                m = _pick_motion_from_loaded_obj(obj, base)
                return base, m

            items = []
            with ThreadPoolExecutor(max_workers=n_jobs) as ex:
                futures = [ex.submit(_load_one, p) for p in paths]
                for fu in as_completed(futures):
                    items.append(fu.result())

        # 필터링
        if target_motion_keys:
            items = [(k, v) for k, v in items if k in target_motion_keys]
            
        if unused_motion_keys:
            items = [(k, v) for k, v in items if k not in unused_motion_keys]

        assert len(items) > 0, "No motions after filtering."
        self._keys = [k for k, _ in items]
        self._motions = [v for _, v in items]
        self._num_motions = len(self._motions)
        print(f"[MotionLoader] Loaded meta for {self._num_motions} motions in {time.time()-t0:.2f}s")

        copy_start = time.time()
        # 메타/형상 파악
        self._fps = []
        self._T_list = []
        Ndof = None
        Nb = None

        self._has_dofv, self._has_gts_t = True, True
        self._has_grs_t, self._has_gvs_t, self._has_gavs_t = True, True, True

        self._has_gots_t, self._has_gors_t = True, True
        self._has_gtts_t, self._has_gtrs_t = False, False

        self._has_cms_t = True
            
        for m in self._motions:
            T = int(m["dof_pos"].shape[0])
            self._T_list.append(T)
            if Ndof is None:
                Ndof = int(m["dof_pos"].shape[1])

            if Nb is None:
                for name in ("global_translation_extend","global_rotation_extend",
                             "global_velocity_extend","global_angular_velocity_extend"):
                    if name in m:
                        Nb = int(m[name].shape[1]); break
                if Nb is None: Nb = 0

            self._fps.append(int(m.get("fps", round(self._sim_fps))))
            self._has_dofv  &= ("dof_vels" in m)
            self._has_gts_t &= ("global_translation_extend" in m)
            self._has_grs_t &= ("global_rotation_extend" in m)
            self._has_gvs_t &= ("global_velocity_extend" in m)
            self._has_gavs_t&= ("global_angular_velocity_extend" in m)
            self._has_gots_t&= ("obj_pos" in m)
            self._has_gors_t&= ("obj_rot" in m)
            # self._has_gtts_t |= ("table_pos" in m)
            # self._has_gtrs_t |= ("table_rot" in m)
            self._has_cms_t&= ("contact_mask" in m)

        if self._has_gots_t:
            self._obj_names = [
                m["obj_name"] for m in self._motions
            ]
            
        self._has_gtts_t = self._has_gots_t
        self._has_gtrs_t = self._has_gors_t

        assert Ndof is not None
        self._Ndof, self._Nb = Ndof, Nb
        self._fps = torch.tensor(self._fps, dtype=torch.float32, device="cpu")
        self._motion_starts_cpu = [1]  # 경계 패딩 때문에 1부터
        for i in range(self._num_motions - 1):
            self._motion_starts_cpu.append(self._motion_starts_cpu[-1] + self._T_list[i] + 2)
        self._T_total = int(np.sum(self._T_list)) + 2 * self._num_motions

        # 대형 버퍼 (numpy)
        self._dof_pos_buf = np.empty((self._T_total, Ndof), dtype=np.float32)
        self._dof_vel_buf = np.empty((self._T_total, Ndof), dtype=np.float32) if self._has_dofv else None
        self._gts_buf = np.empty((self._T_total, Nb, 3), dtype=np.float32) if (self._has_gts_t and Nb > 0) else None
        self._grs_buf = np.empty((self._T_total, Nb, 4), dtype=np.float32) if (self._has_grs_t and Nb > 0) else None
        self._gvs_buf = np.empty((self._T_total, Nb, 3), dtype=np.float32) if (self._has_gvs_t and Nb > 0) else None
        self._gavs_buf= np.empty((self._T_total, Nb, 3), dtype=np.float32) if (self._has_gavs_t and Nb > 0) else None
        
        self._gots_buf= np.empty((self._T_total, 3), dtype=np.float32) if (self._has_gots_t and Nb > 0) else None
        self._gors_buf= np.empty((self._T_total, 4), dtype=np.float32) if (self._has_gors_t and Nb > 0) else None
        self._gtts_buf= np.empty((self._T_total, 3), dtype=np.float32) if (self._has_gtts_t and Nb > 0) else None
        self._gtrs_buf= np.empty((self._T_total, 4), dtype=np.float32) if (self._has_gtrs_t and Nb > 0) else None
        self._cms_buf= np.empty((self._T_total, len(JOINT_NAMES)), dtype=bool) if (self._has_cms_t and Nb > 0) else None

        starts = np.array(self._motion_starts_cpu, dtype=np.int64)
        T_list = np.array(self._T_list, dtype=np.int64)

        def _copy_aug(src, dst, s, e):
            src_arr = np.asarray(src)
            if src_arr.dtype == np.float64:
                src_arr = src_arr.astype(np.float32)

            np.copyto(dst[s:e], src_arr, casting='safe')

            # padding
            dst[s-1] = dst[s]
            dst[e]   = dst[e-1]

        def _fill_default(dst, s, e, value):
            # value: shape (D,) e.g. (3,) or (4,)
            dst[s:e] = value
            dst[s-1] = dst[s]
            dst[e]   = dst[e-1]

        def _fill(i: int):
            m = self._motions[i]
            s = starts[i]; e = s + T_list[i]
            _copy_aug(m["dof_pos"], self._dof_pos_buf, s, e)
            if self._dof_vel_buf is not None:
                _copy_aug(m["dof_vels"], self._dof_vel_buf, s, e)
            if self._gts_buf is not None:
                _copy_aug(m["global_translation_extend"], self._gts_buf, s, e)
            if self._grs_buf is not None:
                _copy_aug(m["global_rotation_extend"], self._grs_buf, s, e)
            if self._gvs_buf is not None:
                _copy_aug(m["global_velocity_extend"], self._gvs_buf, s, e)
            if self._gavs_buf is not None:
                _copy_aug(m["global_angular_velocity_extend"], self._gavs_buf, s, e)
            if self._gots_buf is not None:
                _copy_aug(m["obj_pos"], self._gots_buf, s, e)
            if self._gors_buf is not None:
                _copy_aug(m["obj_rot"], self._gors_buf, s, e)
            # if self._gtts_buf is not None:
            #     _copy_aug(m["table_pos"], self._gtts_buf, s, e)
            # if self._gtrs_buf is not None:
            #     _copy_aug(m["table_rot"], self._gtrs_buf, s, e)
            if self._gtts_buf is not None:
                if "table_pos" in m:
                    _copy_aug(m["table_pos"], self._gtts_buf, s, e)
                else:
                    # 옵션 1) 고정 위치 (0,0,-10)
                    _fill_default(self._gtts_buf, s, e, np.array([0.0, 0.0, -10.0], dtype=np.float32))

            if self._gtrs_buf is not None:
                if "table_rot" in m:
                    _copy_aug(m["table_rot"], self._gtrs_buf, s, e)
                else:
                    _fill_default(self._gtrs_buf, s, e, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))

            if self._cms_buf is not None:
                _copy_aug(m["contact_mask"], self._cms_buf, s, e)

        n_jobs = num_workers or max(os.cpu_count() - 1, 1)
        with ThreadPoolExecutor(max_workers=n_jobs) as ex:
            futures = [ex.submit(_fill, i) for i in range(self._num_motions)]
            for fu in as_completed(futures):
                fu.result()
        print(f"[MotionLoader] Loading took {time.time()-copy_start:.3f} secs")


    def _finalize_buffers(self):
        # torch 텐서 이동
        def _to_torch(arr):
            t = torch.from_numpy(arr)
            try: t = t.pin_memory()
            except: pass
            return t.to(self._device, non_blocking=True)

        self.dof_pos = _to_torch(self._dof_pos_buf); self._dof_pos_buf = None
        if self._dof_vel_buf is not None:
            self.dvs = _to_torch(self._dof_vel_buf); self._dof_vel_buf = None
        if self._gts_buf is not None:
            self.gts = _to_torch(self._gts_buf); self._gts_buf = None
        if self._grs_buf is not None:
            self.grs = _to_torch(self._grs_buf); self._grs_buf = None
        if self._gvs_buf is not None:
            self.gvs = _to_torch(self._gvs_buf); self._gvs_buf = None
        if self._gavs_buf is not None:
            self.gavs = _to_torch(self._gavs_buf); self._gavs_buf = None
        if self._gots_buf is not None:
            self.gots = _to_torch(self._gots_buf); self._gots_buf = None
        if self._gors_buf is not None:
            self.gors = _to_torch(self._gors_buf); self._gors_buf = None
        if self._gtts_buf is not None:
            self.gtts = _to_torch(self._gtts_buf); self._gtts_buf = None
        if self._gtrs_buf is not None:
            self.gtrs = _to_torch(self._gtrs_buf); self._gtrs_buf = None
        if self._cms_buf is not None:
            self.cms = _to_torch(self._cms_buf); self._cms_buf = None

        self.motion_starts = torch.tensor(self._motion_starts_cpu, device=self._device, dtype=torch.long)
        self.motion_lengths = torch.tensor(self._T_list, device=self._device, dtype=torch.long)
        self.motion_fps = self._fps.to(self._device)
        self.key_to_index = {k: i for i, k in enumerate(self._keys)}
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()


    def _build_valid_discrete_indices(self):
        """
        self.sample_high (= 연속 샘플 개수)는 건드리지 않고,
        그 위에 길이 sample_high인 bool mask와
        True 인 인덱스들의 리스트를 precompute 한다.
        """
        # is_valid 가 전 모션에 존재하는지 확인 (부분만 있으면 정책에 따라 처리)
        self._has_is_valid = all(("is_valid" in m) for m in self._motions)
        self.valid_discrete_mask = None
        # self.valid_discrete_indices = None
        if not self._has_is_valid or self._max_clip_s == 0:
            return

        M = self._num_motions
        T = np.array(self._T_list, dtype=np.int64)

        # ---- clip 모드 (기존 연속 샘플 로직을 그대로 따라감) ----
        fps = self.motion_fps.cpu().numpy().astype(np.float32)
        excl = np.ceil(fps * self._min_clip_s).astype(np.int64)
        excl = np.clip(excl, 0, None)
        count_i = np.clip(T - excl, 0, None)          # 각 모션별 샘플 개수
        total_samples = int(count_i.sum())
        assert total_samples == self.sample_high

        cum = np.cumsum(count_i)                      # (M,)
        base = np.empty(M, dtype=np.int64)
        base[0] = 0
        base[1:] = cum[:-1]

        valid_mask = np.zeros(total_samples, dtype=bool)

        for i, m in enumerate(self._motions):
            ci = count_i[i]
            if ci == 0:
                continue
            mask_i = np.asarray(m["is_valid"], dtype=bool)
            assert mask_i.shape[0] == T[i]
            # 연속 샘플 공간에서 쓰는 시작 프레임은 0 .. ci-1 이므로
            local_valid = mask_i[:ci]                # shape: (ci,)
            start = base[i]
            valid_mask[start:start+ci] = local_valid

        self.valid_discrete_mask = torch.from_numpy(valid_mask).to(self._device)
        # self.valid_discrete_indices = torch.nonzero(
        #     self.valid_discrete_mask, as_tuple=False
        # ).squeeze(1)


    @torch.no_grad()
    def get_motion_state(
        self,
        frame_idx_abs: torch.Tensor,
        offset: torch.Tensor | None = None,
        device=None,
        only_obj: bool = False,
    ):
        if device is None:
            device = self._device

        f = frame_idx_abs.to(self._device, dtype=torch.long)
        dt = self._sim_dt

        def G(x): 
            return x[f]

        # ------------------------------------------------------------
        # 1) Object state: compute once (shared by both paths)
        # ------------------------------------------------------------
        obj_pos = G(self.gots) if hasattr(self, "gots") else None
        obj_rot = G(self.gors) if hasattr(self, "gors") else None

        if hasattr(self, "gors"):
            Ttot = self.gors.shape[0]
            bad = (f <= 0) | (f >= Ttot - 1)
            if torch.any(bad):
                print("BAD f detected:", f[bad][:20])  # 너무 많을까봐 20개만
                raise ValueError("Frame index out of bounds for object rotation data.")

        obj_vel = (
            (self.gots[f + 1] - self.gots[f - 1]) / (2.0 * dt)
            if obj_pos is not None
            else None
        )
        obj_ang_vel = (
            angvel_from_xyzw_pair(self.gors[f - 1], self.gors[f + 1], dt)
            if obj_rot is not None
            else None
        )

        # offset: object에 적용 (only_obj 여부와 무관하게 가능하면 적용)
        if offset is not None and obj_pos is not None:
            off_obj = offset.to(self._device, dtype=torch.float32)
            obj_pos = obj_pos + off_obj

        # only_obj면 여기서 종료 (table/contact 등은 반환/계산하지 않음)
        if only_obj:
            out = {
                "obj_pos": obj_pos,
                "obj_rot": obj_rot,
                "obj_vel": obj_vel,
                "obj_ang_vel": obj_ang_vel,
            }
            return {
                k: (v if device == self._device else v.to(device))
                for k, v in out.items()
                if v is not None
            }

        # ------------------------------------------------------------
        # 2) Full state: compute remaining parts
        # ------------------------------------------------------------
        rg_pos = G(self.gts) if hasattr(self, "gts") else None
        rg_rot = G(self.grs) if hasattr(self, "grs") else None
        dof_pos = G(self.dof_pos)

        table_pos = G(self.gtts) if hasattr(self, "gtts") else None
        table_rot = G(self.gtrs) if hasattr(self, "gtrs") else None
        contact_mask = G(self.cms) if hasattr(self, "cms") else None

        # velocities
        if hasattr(self, "gvs"):
            body_vel = G(self.gvs)
        elif rg_pos is not None:
            body_vel = (self.gts[f + 1] - self.gts[f - 1]) / (2.0 * dt)
        else:
            body_vel = None

        if hasattr(self, "gavs"):
            body_ang_vel = G(self.gavs)
        elif rg_rot is not None:
            body_ang_vel = angvel_from_xyzw_pair(self.grs[f - 1], self.grs[f + 1], dt)
        else:
            body_ang_vel = None

        if hasattr(self, "dvs"):
            dof_vel = G(self.dvs)
        else:
            dof_vel = (self.dof_pos[f + 1] - self.dof_pos[f - 1]) / (2.0 * dt)

        # offset: root/table에도 적용 (기존 로직 유지)
        if offset is not None and rg_pos is not None:
            off = offset.to(self._device, dtype=torch.float32)

            if table_pos is not None:
                table_pos = table_pos + off

            # rg_pos broadcast 맞추기 (기존 코드 유지)
            if off.dim() == f.dim():
                off_rg = off.unsqueeze(-2)  # (...,1,3)
            elif off.dim() == 2:
                extra_ndim = f.dim() - 1
                off_rg = off.view(f.shape[0], *([1] * extra_ndim), 1, 3)
            else:
                off_rg = off

            rg_pos = rg_pos + off_rg

        # root extraction
        root_pos = rg_pos[..., 0, :].clone() if rg_pos is not None else None
        root_rot = rg_rot[..., 0, :].clone() if rg_rot is not None else None
        root_vel = body_vel[..., 0, :].clone() if body_vel is not None else None
        root_ang_vel = body_ang_vel[..., 0, :].clone() if body_ang_vel is not None else None

        out = {
            "root_pos": root_pos,
            "root_rot": root_rot,
            "dof_pos": dof_pos,
            "root_vel": root_vel,
            "root_ang_vel": root_ang_vel,
            "dof_vel": dof_vel.view(*dof_vel.shape[:-1], -1),
            "rg_pos_t": rg_pos,
            "rg_rot_t": rg_rot,
            "body_vel_t": body_vel,
            "body_ang_vel_t": body_ang_vel,
            "obj_pos": obj_pos,
            "obj_rot": obj_rot,
            "obj_vel": obj_vel,
            "obj_ang_vel": obj_ang_vel,
            "table_pos": table_pos,
            "table_rot": table_rot,
            "contact_mask": contact_mask,
        }

        return {
            k: (v if device == self._device else v.to(device))
            for k, v in out.items()
            if v is not None
        }

    @torch.no_grad()
    def get_contact_window(
        self,
        frame_idx_abs: torch.Tensor,   # (N,) 절대 프레임 인덱스 (패딩 포함)
        window_steps: int,             # 앞으로 몇 스텝까지 볼지 (현재 포함)
    ) -> torch.Tensor:
        """
        frame_idx_abs 각각에 대해 [t, t+window_steps) 구간의 contact mask 반환.
        반환 shape: (N, window_steps, Nc) bool
        - 모션 경계 바깥으로 나가는 부분은 buffer padding (마지막 프레임 복제) 덕분에
          알아서 정리되므로, 여기서는 T_total-1 로만 clamp 해주면 됨.
        """
        if not hasattr(self, "cms"):
            raise RuntimeError("contact_mask(cms)가 없는 모션 라이브러리입니다.")

        device = self.cms.device
        f0 = frame_idx_abs.to(device=device, dtype=torch.long).view(-1)  # (N,)

        if window_steps <= 0:
            # 빈 윈도우 -> False
            Nc = self.cms.shape[1]
            return torch.zeros(f0.numel(), 0, Nc, dtype=torch.bool, device=device)

        N = f0.numel()
        offs = torch.arange(window_steps, device=device, dtype=torch.long)  # (W,)
        idxs = f0[:, None] + offs[None, :]                                  # (N, W)
        # 버퍼 범위로만 clamp (모션 padding 덕에 실제 모션 끝 이후는 마지막 프레임 반복)
        idxs = idxs.clamp(min=0, max=self.cms.shape[0] - 1)

        cms_window = self.cms[idxs]                                         # (N, W, Nc)
        return cms_window

    @torch.no_grad()
    def map_discrete_index_to_range(self, idx: torch.Tensor):
        shape = idx.shape
        i = idx.to(self._device, dtype=torch.long).view(-1)  # (N,)
        M = self._num_motions
        device = self._device

        fps    = self.motion_fps if hasattr(self, "motion_fps") \
                else torch.full((M,), self._sim_fps, device=device)
        T      = self.motion_lengths.to(device)            # (M,)
        starts = self.motion_starts.to(device)             # (M,)

        # ▶ Whole-motion 모드: 모션 전체 범위를 선택
        if self._max_clip_s == 0:
            mi = i.clamp(min=0, max=M-1)                      # (N,)
            start_abs = starts[mi]                            # (N,)
            last_abs  = starts[mi] + T[mi] - 1               # (N,)
            # 샘플 공간에서 이 모션이 차지하는 구간: 한 점(본 샘플 인덱스)으로 둡니다.
            sample_L  = mi
            sample_R  = mi
            return (
                start_abs.view(shape),
                last_abs.view(shape),
                sample_L.view(shape),
                sample_R.view(shape),
            )

        # ---- 기존 로직 (클립 모드) ----
        excl = torch.clamp((fps * self._min_clip_s).ceil().to(torch.long), min=0)  # (M,)
        count_i = torch.clamp(T - excl, min=0).to(torch.long)                      # (M,)
        if count_i.sum().item() == 0:
            raise RuntimeError("No valid start frames after excluding tail.")

        cum = torch.cumsum(count_i, dim=0)                  # (M,)
        # mi  = torch.bucketize(i, cum, right=True).clamp(max=M - 1)           # (N,)
        mi = self._discrete_to_motion_index(i)

        cum_prev = torch.zeros_like(cum)
        cum_prev[1:] = cum[:-1]
        base  = cum_prev[mi]                                # (N,)
        local = (i - base).clamp(min=torch.zeros_like(i), max=(count_i[mi] - 1).clamp_min(0))

        start_abs = starts[mi] + local                      # (N,)
        if self._max_clip_s == 0:
            frames_clip = T[mi].clone()
        else:
            frames_clip = torch.clamp(
                
                torch.round(self._max_clip_s * fps[mi]).to(torch.long),
                min=1
            )
        motion_end_abs = starts[mi] + T[mi] - 1
        last_abs  = torch.minimum(start_abs + frames_clip - 1, motion_end_abs)

        count_sel = count_i[mi]
        sample_L  = base
        sample_R  = base + torch.clamp(count_sel - 1, min=0)

        return (
            start_abs.view(shape),
            last_abs.view(shape),
            sample_L.view(shape),
            sample_R.view(shape),
        )

    @torch.no_grad()
    def get_valid_motion_indices(self) -> torch.Tensor:
        """
        max_clip_s==0 (whole-motion) 이면 모든 모션이 유효.
        clip 모드면, count_i = T - ceil(fps * min_clip_s) > 0 인 모션만 유효.
        반환: (M_valid,) long (device=self._device)
        """
        if self._max_clip_s == 0:
            return torch.arange(self._num_motions, device=self._device, dtype=torch.long)

        device = self._device
        M = self._num_motions
        fps = self.motion_fps if hasattr(self, "motion_fps") \
              else torch.full((M,), self._sim_fps, device=device)
        T = self.motion_lengths.to(device)
        excl = torch.clamp((fps * self._min_clip_s).ceil().to(torch.long), min=0)
        count_i = torch.clamp(T - excl, min=0).to(torch.long)
        return torch.nonzero(count_i > 0, as_tuple=False).squeeze(1)

    @torch.no_grad()
    def get_first_discrete_index_for_motion(self, mi: torch.Tensor) -> torch.Tensor:
        """
        주어진 모션 인덱스(mi)에 대응하는 '연속 샘플 공간'의 첫 유효 시작 인덱스(base)를 반환.
        whole-motion 모드라면 base == mi.
        입력/반환 모두 (N,) long tensor.
        """
        mi = mi.to(self._device, dtype=torch.long).view(-1)
        M = self._num_motions

        # whole-motion 모드: 샘플 공간이 모션 집합과 1:1
        if self._max_clip_s == 0:
            return mi.clamp(min=0, max=M-1)

        device = self._device
        fps = self.motion_fps if hasattr(self, "motion_fps") \
              else torch.full((M,), self._sim_fps, device=device)
        T = self.motion_lengths.to(device)
        excl = torch.clamp((fps * self._min_clip_s).ceil().to(torch.long), min=0)
        count_i = torch.clamp(T - excl, min=0).to(torch.long)
        # 누적합으로 샘플 공간에서 각 모션 구간의 시작(base)을 만든다
        cum = torch.cumsum(count_i, dim=0)                    # (M,)
        cum_prev = torch.zeros_like(cum)
        cum_prev[1:] = cum[:-1]
        base = cum_prev[mi]                                   # (N,)
        return base

    def _build_discrete_to_motion_lut(self):
        """
        discrete sample index [0, sample_high) -> motion index [0, M) LUT 생성.
        clip 모드에서만 생성. whole-motion 모드에서는 None.
        """
        if self._max_clip_s == 0:
            self._discrete2mi = None
            return

        device = self._device
        M = self._num_motions

        fps = self.motion_fps if hasattr(self, "motion_fps") \
            else torch.full((M,), self._sim_fps, device=device)
        T = self.motion_lengths.to(device)

        excl = torch.clamp((fps * self._min_clip_s).ceil().to(torch.long), min=0)
        count_i = torch.clamp(T - excl, min=0).to(torch.long)  # (M,)

        total = int(count_i.sum().item())
        assert total == int(self.sample_high), f"LUT size mismatch: {total} vs {self.sample_high}"
        assert total > 0, "No valid start frames after excluding the tail."

        # 구간을 반복으로 확장 -> LUT
        mi = torch.arange(M, device=device, dtype=torch.long)    # (M,)
        self._discrete2mi = mi.repeat_interleave(count_i)        # (sample_high,)
        assert self._discrete2mi.numel() == total


    @torch.no_grad()
    def get_discrete_sample_high(self) -> torch.Tensor:
        M = self._num_motions

        # ▶ Whole-motion 모드: 샘플 공간 = 모션 집합
        if self._max_clip_s == 0:
            return int(M)

        # 기존 로직 (클립 모드)
        fps = self.motion_fps.cpu().float().numpy() if hasattr(self, "motion_fps") \
            else np.full((M,), self._sim_fps, dtype=np.float32)
        T = self.motion_lengths.cpu().long().numpy()

        excl = np.ceil(fps * self._min_clip_s).astype(np.int64)
        excl = np.clip(excl, 0, None)
        count_i = np.clip(T - excl, 0, None)

        high = int(count_i.sum())
        return high

    # @torch.no_grad()
    # def _discrete_to_motion_index(
    #     self,
    #     idx: torch.Tensor,
    # ) -> torch.Tensor:
    #     i = idx.to(self._device, dtype=torch.long).view(-1)
    #     M = self._num_motions

    #     # ▶ Whole-motion 모드: i 자체가 모션 인덱스
    #     if self._max_clip_s == 0:
    #         return i.clamp(min=0, max=M-1)

    #     # 기존 로직 (클립 모드)
    #     device = self._device
    #     fps    = self.motion_fps if hasattr(self, "motion_fps") \
    #             else torch.full((M,), self._sim_fps, device=device)
    #     T      = self.motion_lengths.to(device)
    #     excl   = torch.clamp((fps * self._min_clip_s).ceil().to(torch.long), min=0)
    #     count_i = torch.clamp(T - excl, min=0).to(torch.long)
    #     if count_i.sum().item() == 0:
    #         raise RuntimeError("No valid start frames after excluding the tail.")
    #     cum = torch.cumsum(count_i, dim=0)
    #     mi  = torch.bucketize(i, cum, right=True).clamp(max=M - 1)           # (N,)
    #     return mi

    @torch.no_grad()
    def _discrete_to_motion_index(self, idx: torch.Tensor) -> torch.Tensor:
        i = idx.to(self._device, dtype=torch.long).view(-1)
        assert 0 <= i.min().item()

        M = self._num_motions

        # Whole-motion 모드
        if self._max_clip_s == 0:
            return i.clamp(min=0, max=M - 1)

        # Clip 모드: LUT 사용
        assert hasattr(self, "_discrete2mi") and self._discrete2mi is not None
        i = i.clamp(min=0, max=self._discrete2mi.numel() - 1)
        return self._discrete2mi[i]

    @torch.no_grad()
    def get_clip_keys(
        self,
        clip_indices: torch.Tensor,
        min_clip_s: float | None = None,
    ):
        """
        연속 로더에서도 동일한 이름으로 제공.
        - 여기서 clip_indices는 '연속 샘플 공간의 start 인덱스' (정수)들.
        - 각 인덱스가 어떤 모션에서 뽑혔는지의 key를 반환.
        반환: numpy.ndarray(dtype=object) of keys
        """
        mi = self._discrete_to_motion_index(clip_indices)
        motion_indices = mi.detach().to("cpu").numpy()
        keys_arr = np.array(self._keys, dtype=object)
        return keys_arr[motion_indices]

    @torch.no_grad()
    def print_sampled_motion_keys(
        self,
        clip_indices: torch.Tensor,
        max_show: int = 20,
        min_clip_s: float | None = None,
    ):
        """
        샘플된 인덱스들에서 실제 모션 key를 예쁘게 출력(중복 제거, 최대 max_show개).
        """
        motion_keys = self.get_clip_keys(clip_indices, min_clip_s=min_clip_s)

        uniq_keys = []
        for k in motion_keys:
            if k not in uniq_keys:
                uniq_keys.append(k)
        uniq_keys = uniq_keys[:max_show]

        print(f"\n[MotionClipLoaderContinuous] Sampled {len(uniq_keys)} unique motions (showing up to {max_show}):")
        for i, key in enumerate(uniq_keys):
            print(f"  {i+1:2d}. {key}")

        if len(motion_keys) > len(uniq_keys):
            print(f"  ... ({len(motion_keys) - len(uniq_keys)} more samples from the same motions)")