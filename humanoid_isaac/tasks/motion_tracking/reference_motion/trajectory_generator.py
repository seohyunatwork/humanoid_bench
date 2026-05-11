import math
import numpy as np
import torch
from scipy.interpolate import PchipInterpolator


import time
DEBUG_TIME = True

class TimeDebugger:
    def __init__(self):
        self.prev_time = time.time()
    
    def __call__(self, name):
        if not DEBUG_TIME:
            return
        new_time = time.time()
        print(f"{name} took {new_time-self.prev_time:.4f}.")
        self.prev_time = new_time
    
    def reset(self):
        if not DEBUG_TIME:
            return
        print("=====================================")
        self.prev_time = time.time()
    
    def __enter__(self, name):
        self.prev = time.time()
        self.block_name = name
        return self

    def __exit__(self, *args):
        if DEBUG_TIME:
            print(f"{self.block_name} took {time.time() - self.prev:.4f}s")

td = TimeDebugger()


def reflect_to_range(z: torch.Tensor, z_min: float, z_max: float) -> torch.Tensor:
    a = torch.as_tensor(z_min, device=z.device, dtype=z.dtype)
    b = torch.as_tensor(z_max, device=z.device, dtype=z.dtype)
    R = b - a
    twoR = 2 * R
    u = torch.remainder(z - a, twoR)
    return torch.where(u <= R, a + u, b - (u - R))

def torch_pchip(
    x: torch.Tensor,          # [K]
    y: torch.Tensor,          # [..., K]
    xv: torch.Tensor,         # [M]
    save_memory: bool = True,
    new_y_max_numel: int = 4194304,
) -> torch.Tensor:
    """
    PCHIP interpolation in torch
    Originated from https://github.com/MedMaxLab/selfEEG/blob/7bf7681429e67b5b66c608166e5a07763d03e43f/selfeeg/utils/utils.py#L510C1-L668C17
    """

    if x.ndim != 1:
        raise ValueError(f"Expected 1D Tensor for x but received {x.ndim}D")
    if xv.ndim != 1:
        raise ValueError(f"Expected 1D Tensor for xv but received {xv.ndim}D")
    if x.shape[0] != y.shape[-1]:
        raise ValueError("x must have the same length as the last dimension of y")
    if x.numel() < 2:
        raise ValueError("x must contain at least 2 points")

    # output shape: [..., M]
    Ndim = y.ndim
    new_y = torch.empty((*y.shape[: Ndim - 1], xv.shape[0]), device=y.device, dtype=y.dtype)

    # optional recursion to save memory
    if save_memory and Ndim > 1:
        base = int(torch.numel(y) // y.shape[-1])  # product of leading dims
        if base * xv.shape[0] > new_y_max_numel:
            for i in range(new_y.shape[0]):
                new_y[i] = torch_pchip(x, y[i], xv, save_memory=save_memory, new_y_max_numel=new_y_max_numel)
            return new_y

    # bucket: for each xv, find interval [x[b], x[b+1]]
    bucket = torch.bucketize(xv, x) - 1
    bucket = torch.clamp(bucket, 0, x.shape[0] - 2)  # [M]

    tv = (xv - x[bucket])  # [M]
    tvm = tv.unsqueeze(1)  # [M, 1]
    infer_tv = torch.cat(
        (tvm**3, tvm**2, tvm, torch.ones_like(tvm)),
        dim=1
    )  # [M, 4]

    h = x[1:] - x[:-1]  # [K-1]
    if torch.any(h <= 0):
        raise ValueError("x must be strictly increasing")

    # secant slopes
    Delta = (y[..., 1:] - y[..., :-1]) / h  # [..., K-1]

    # interior slopes: weighted harmonic mean where Delta changes sign does not happen
    k = (torch.sign(Delta[..., :-1] * Delta[..., 1:]) > 0)  # [..., K-2]
    w1 = 2 * h[1:] + h[:-1]   # [K-2]
    w2 = h[1:] + 2 * h[:-1]   # [K-2]
    whmean = (w1 / Delta[..., :-1] + w2 / Delta[..., 1:]) / (w1 + w2)  # [..., K-2]

    slope = torch.zeros_like(y)  # [..., K]
    slope_mid = slope[..., 1:-1]  # [..., K-2]
    slope_mid[k] = whmean[k].reciprocal()

    # ---- endpoint slopes (Fritsch-Carlson) ----
    # start
    slope0 = ((2*h[0] + h[1]) * Delta[..., 0] - h[0] * Delta[..., 1]) / (h[0] + h[1])
    cond = torch.sign(slope0) != torch.sign(Delta[..., 0])
    slope0 = torch.where(cond, torch.zeros_like(slope0), slope0)
    cond = (torch.sign(Delta[..., 0]) != torch.sign(Delta[..., 1])) & (torch.abs(slope0) > torch.abs(3 * Delta[..., 0]))
    slope0 = torch.where(cond, 3 * Delta[..., 0], slope0)
    slope[..., 0] = slope0

    # end
    slopeN = ((2*h[-1] + h[-2]) * Delta[..., -1] - h[-1] * Delta[..., -2]) / (h[-1] + h[-2])
    cond = torch.sign(slopeN) != torch.sign(Delta[..., -1])
    slopeN = torch.where(cond, torch.zeros_like(slopeN), slopeN)
    cond = (torch.sign(Delta[..., -1]) != torch.sign(Delta[..., -2])) & (torch.abs(slopeN) > torch.abs(3 * Delta[..., -1]))
    slopeN = torch.where(cond, 3 * Delta[..., -1], slopeN)
    slope[..., -1] = slopeN

    # polynomial coefficients per segment
    # t = (m_k + m_{k+1} - 2*Delta_k)/h_k
    t = (slope[..., :-1] + slope[..., 1:] - 2 * Delta) / h  # [..., K-1]
    a = t / h                                                # [..., K-1]
    b = (Delta - slope[..., :-1]) / h - t                    # [..., K-1]

    # coefficients: a, b, c=m_k, d=y_k
    py_coef = torch.stack((a, b, slope[..., :-1], y[..., :-1]), dim=-1)  # [..., K-1, 4]

    # gather segment coeffs for each xv: [..., M, 4]
    coef = py_coef.index_select(dim=-2, index=bucket)  # index_select works with 1D index on that dim

    # evaluate cubic: sum_{i=0..3} coef_i * [t^3, t^2, t, 1]
    new_y = (coef * infer_tv).sum(dim=-1)  # [..., M]
    return new_y

class TrajGenerator3D:
    """
    Minimal 3D trajectory generator without external dependencies like
    torch_utils.slerp, SkeletonMotion, flags, joblib, requests, etc.
    Originated from https://github.com/ZhengyiLuo/Omnigrasp/blob/master/phc/utils/traj_generator_3d.py
    """

    def __init__(self, num_envs, device, traj_config, dt, is_large, surf_pts):
        self._device = device
        num_verts = traj_config.max_episode_length // 2
        episode_dur = traj_config.max_episode_length * dt
        self._dt = episode_dur / (num_verts - 1)
        self._dtheta_max = traj_config.dtheta_max
        self._speed_min = traj_config.speed_min
        self._speed_max = traj_config.speed_max
        self._accel_max = traj_config.accel_max
        self._max_episode_length = traj_config.max_episode_length
        self._sharp_turn_prob = traj_config.sharp_turn_prob
        self._table_removal_time_interval = traj_config.table_removal_time_interval
        self._z_range = traj_config.z_range
        self._dz_max = traj_config.dz_max
        self._lift_xy_limit = traj_config.lift_xy_limit
        self._rotation_change_interval = traj_config.rotation_change_interval
        self._w_max = traj_config.w_max
        self._alpha_max = traj_config.alpha_max
        self._lift_only = traj_config.lift_only

        # --- Large drag params ---
        self._drag_prob_L = traj_config.drag_prob
        self._speed_min_drag = traj_config.speed_min_drag
        self._speed_max_drag = traj_config.speed_max_drag
        self._accel_max_drag = traj_config.accel_max_drag
        self._w_max_drag = traj_config.w_max_drag
        self._alpha_max_drag = traj_config.alpha_max_drag
        self._sharp_turn_prob_drag = traj_config.sharp_turn_prob_drag
        self._dtheta_max_drag = traj_config.dtheta_max_drag

        assert 0.0 <= float(self._drag_prob_L) <= 1.0
        assert self._speed_min_drag <= self._speed_max_drag

        assert self._table_removal_time_interval[0] < self._table_removal_time_interval[1]
        assert self._rotation_change_interval[0] < self._rotation_change_interval[1]
        assert self._rotation_change_interval[0] > 1e-6
        
        # lift_only mode: table never disappears, so initialize to inf
        init_removal = float('inf') if self._lift_only else 0.0
        self._time_until_table_removal = torch.full((num_envs,), init_removal, dtype=torch.float32, device=self._device)
        # self.big_obj_mode = traj_config.get("big_obj_mode", False)
        
        self.gts_flat = torch.zeros((num_envs * num_verts, 3), dtype=torch.float32, device=self._device)
        self.grs_flat = torch.zeros((num_envs * num_verts, 4), dtype=torch.float32, device=self._device)
        self.gavs_flat = torch.zeros((num_envs * num_verts, 3), dtype=torch.float32, device=self._device)
        self.gvs_flat = torch.zeros((num_envs * num_verts, 3), dtype=torch.float32, device=self._device)

        self.gts = self.gts_flat.view(num_envs, num_verts, 3)   # position
        self.grs = self.grs_flat.view(num_envs, num_verts, 4)   # rotation (quat)
        self.gavs = self.gavs_flat.view(num_envs, num_verts, 3) # linear velocity
        self.gvs = self.gvs_flat.view(num_envs, num_verts, 3)   # angular velocity
        
        self.raise_time = traj_config.raise_time # 초기 lift 구간
        
        # self._is_large = is_large.to(device=self._device, dtype=torch.bool)
        self._is_large = torch.tensor(is_large, device=self._device, dtype=torch.bool)
        self._dtheta_max_L = traj_config.dtheta_max_L
        self._speed_min_L = traj_config.speed_min_L
        self._speed_max_L = traj_config.speed_max_L
        self._accel_max_L = traj_config.accel_max_L
        self._sharp_turn_prob_L = traj_config.sharp_turn_prob_L
        self._z_range_L = traj_config.z_range_L
        self._dz_max_L = traj_config.dz_max_L
        self._w_max_L = traj_config.w_max_L
        self._alpha_max_L = traj_config.alpha_max_L
        
        # trap/smooth warp params (cfg optional)
        self._trap_alpha_base = float(getattr(traj_config, "trap_alpha_base", 0.20))
        self._trap_alpha_jitter = float(getattr(traj_config, "trap_alpha_jitter", 0.06))
        self._trap_alpha_lo = float(getattr(traj_config, "trap_alpha_lo", 0.10))
        self._trap_alpha_hi = float(getattr(traj_config, "trap_alpha_hi", 0.35))

        self._trap_alpha_base_L = float(getattr(traj_config, "trap_alpha_base_L", 0.20))
        self._trap_alpha_jitter_L = float(getattr(traj_config, "trap_alpha_jitter_L", 0.06))
        self._trap_alpha_lo_L = float(getattr(traj_config, "trap_alpha_lo_L", 0.10))
        self._trap_alpha_hi_L = float(getattr(traj_config, "trap_alpha_hi_L", 0.35))
        self.raise_time_L = float(getattr(traj_config, "raise_time_L", self.raise_time))

        assert 0.0 < self._trap_alpha_lo < self._trap_alpha_hi < 0.5
        assert 0.0 <= self._trap_alpha_jitter

        # (권장) traj_config에 env별 bbox corner를 넣어둔다고 가정
        # shape: [num_envs, 8, 3], 로컬 프레임 기준 bbox 8 코너
        # 없으면 에러내거나 default로 None 처리
        self._surf_pts = surf_pts
        self._surf_pts_z_offset = traj_config.surf_pts_z_offset

        # ground params (필요시 traj_config로)
        self._ground_z = float(getattr(traj_config, "ground_z", 0.0))
        self._ground_margin = float(getattr(traj_config, "ground_margin", 0.01))
        

    # ------------------------------------------------------------------
    # 기본 유틸
    # ------------------------------------------------------------------
    def get_num_verts(self):
        return self.gts.shape[1]

    def get_num_segs(self):
        return self.get_num_verts() - 1

    def get_num_envs(self):
        return self.gts.shape[0]

    def get_traj_duration(self):
        num_verts = self.get_num_verts()
        # dur = num_verts * self._dt
        dur = (num_verts - 1) * self._dt
        return dur

    def get_traj_verts(self, traj_id):
        return self.gts[traj_id]

    # ------------------------------------------------------------------
    # 방향/속도 샘플링
    # ------------------------------------------------------------------
    def sample_dtheta_dspeed(self, n, *, dtheta_max, speed_min, speed_max, accel_max, sharp_turn_prob):
        num_verts = self.get_num_verts()

        dtheta = 2 * torch.rand([n, num_verts - 1], device=self._device) - 1.0
        dtheta *= dtheta_max * self._dt

        dtheta_sharp = math.pi * (2 * torch.rand([n, num_verts - 1], device=self._device) - 1.0)
        sharp_probs = sharp_turn_prob * torch.ones_like(dtheta)
        sharp_mask = torch.bernoulli(sharp_probs) == 1.0
        dtheta[sharp_mask] = dtheta_sharp[sharp_mask]

        dtheta[:, 0] = math.pi * (2 * torch.rand([n], device=self._device) - 1.0)

        dspeed = 2 * torch.rand([n, num_verts - 1], device=self._device) - 1.0
        dspeed *= accel_max * self._dt

        dspeed[:, 0] = (speed_max - speed_min) * torch.rand([n], device=self._device) + speed_min

        speed = torch.zeros_like(dspeed)
        speed[:, 0] = dspeed[:, 0]
        for i in range(1, dspeed.shape[-1]):
            speed[:, i] = torch.clamp(speed[:, i - 1] + dspeed[:, i], speed_min, speed_max)

        dtheta = torch.cumsum(dtheta, dim=-1)
        return speed, dspeed, dtheta


    # ------------------------------------------------------------------
    # Quaternion / slerp / velocity 계산 유틸
    # ------------------------------------------------------------------
    @staticmethod
    def quat_normalize(q):
        return q / (q.norm(dim=-1, keepdim=True) + 1e-8)

    @staticmethod
    def quat_mul(q1, q2):
        """
        quaternion 곱: (w, x, y, z) 기준
        q = q1 * q2
        """
        w1, x1, y1, z1 = q1.unbind(-1)
        w2, x2, y2, z2 = q2.unbind(-1)
        w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
        return torch.stack([w, x, y, z], dim=-1)

    @staticmethod
    def quat_conj(q):
        """
        quaternion 켤레: (w, -x, -y, -z)
        """
        w, x, y, z = q.unbind(-1)
        return torch.stack([w, -x, -y, -z], dim=-1)

    @staticmethod
    def slerp(q0, q1, t):
        """
        q0, q1: [N, 4]
        t: [N, 1] 또는 broadcast 가능한 shape, 값 범위 [0, 1]
        """
        q0 = TrajGenerator3D.quat_normalize(q0)
        q1 = TrajGenerator3D.quat_normalize(q1)

        dot = (q0 * q1).sum(dim=-1, keepdim=True)  # [N, 1]

        # shortest path 보장
        mask = dot < 0.0
        q1 = torch.where(mask, -q1, q1)
        dot = torch.abs(dot)

        dot = torch.clamp(dot, -1.0, 1.0)
        theta_0 = torch.acos(dot)          # [N, 1]
        sin_theta_0 = torch.sin(theta_0)

        # 작은 각도에서는 lerp로 근사
        small_angle = sin_theta_0 < 1e-6

        # 일반적인 slerp
        theta_t = theta_0 * t
        sin_theta_t = torch.sin(theta_t)

        s0 = torch.sin(theta_0 - theta_t) / (sin_theta_0 + 1e-8)
        s1 = sin_theta_t / (sin_theta_0 + 1e-8)

        out = s0 * q0 + s1 * q1

        # 작은 각도인 경우 → lerp 후 normalize
        if small_angle.any():
            lerp = (1.0 - t) * q0 + t * q1
            lerp = TrajGenerator3D.quat_normalize(lerp)
            out = torch.where(small_angle, lerp, out)

        return TrajGenerator3D.quat_normalize(out)

    @staticmethod
    def compute_linear_velocity(p, dt):
        """
        p: [B, T, 3]
        반환: [B, T, 3]
        """
        vel = torch.zeros_like(p)
        vel[:, 1:] = (p[:, 1:] - p[:, :-1]) / dt
        vel[:, 0] = vel[:, 1]
        return vel

    @staticmethod
    def compute_angular_velocity(q, dt):
        """
        q: [B, T, 4] (unit quaternions)
        각속도 ω: [B, T, 3]
        """
        q = TrajGenerator3D.quat_normalize(q)

        q0 = q[:, :-1]  # [B, T-1, 4]
        q1 = q[:, 1:]   # [B, T-1, 4]

        # relative rotation: q_rel = q1 * conj(q0)
        q_rel = TrajGenerator3D.quat_mul(q1, TrajGenerator3D.quat_conj(q0))
        q_rel = TrajGenerator3D.quat_normalize(q_rel)

        # 스칼라 부분이 음수면 반대로 flip해서 shortest path
        mask = q_rel[..., 0:1] < 0
        q_rel = torch.where(mask, -q_rel, q_rel)

        qw = torch.clamp(q_rel[..., 0], -1.0, 1.0)  # [B, T-1]
        angle = 2.0 * torch.acos(qw)                # [B, T-1]
        sin_half = torch.sqrt(torch.clamp(1.0 - qw * qw, min=1e-8))  # [B, T-1]

        axis = q_rel[..., 1:] / sin_half.unsqueeze(-1)  # [B, T-1, 3]
        ang_vel = axis * (angle / dt).unsqueeze(-1)     # [B, T-1, 3]

        # 마지막 프레임은 마지막 값 복사
        ang_vel_full = torch.zeros_like(q[..., :3])
        ang_vel_full[:, 1:] = ang_vel
        ang_vel_full[:, 0] = ang_vel_full[:, 1]
        return ang_vel_full

    @staticmethod
    def quat_log(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """
        q: [...,4] unit quaternion (w,x,y,z), assumed shortest-path (w >= 0)
        return: [...,3] so(3) vector v, where exp(v) = q
        """
        q = TrajGenerator3D.quat_normalize(q)
        w = torch.clamp(q[..., 0], -1.0, 1.0)
        v = q[..., 1:]
        v_norm = torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(eps)

        theta = 2.0 * torch.acos(w).unsqueeze(-1)  # [...,1] angle in [0, pi]
        axis = v / v_norm
        return axis * (0.5 * theta)  # so(3) log: axis * (theta/2)

    @staticmethod
    def quat_exp(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """
        v: [...,3] so(3) vector
        return: [...,4] unit quaternion
        """
        half_theta = torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(eps)  # [...,1]
        axis = v / half_theta
        w = torch.cos(half_theta)
        xyz = axis * torch.sin(half_theta)
        q = torch.cat([w, xyz], dim=-1)
        return TrajGenerator3D.quat_normalize(q)
    

    @staticmethod
    def integrate_quat(q: torch.Tensor, omega: torch.Tensor, dt: float) -> torch.Tensor:
        """
        q: [...,4] current
        omega: [...,3] body/world ang vel (small-angle; here treated in world frame for simplicity)
        """
        dq = TrajGenerator3D.quat_exp(0.5 * omega * dt)
        return TrajGenerator3D.quat_normalize(TrajGenerator3D.quat_mul(dq, q))

    @staticmethod
    def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
        # q: [...,4] (w,x,y,z)
        q = TrajGenerator3D.quat_normalize(q)
        w, x, y, z = q.unbind(-1)
        ww, xx, yy, zz = w*w, x*x, y*y, z*z

        R = torch.stack([
            1 - 2*(yy + zz), 2*(x*y - w*z),     2*(x*z + w*y),
            2*(x*y + w*z),   1 - 2*(xx + zz),   2*(y*z - w*x),
            2*(x*z - w*y),   2*(y*z + w*x),     1 - 2*(xx + yy),
        ], dim=-1).reshape(q.shape[:-1] + (3, 3))
        return R

    def z_required_from_surf(self, q: torch.Tensor, surf_offset: torch.Tensor) -> torch.Tensor:
        """
        q: [n, V, 4] (wxyz)
        surf_offset: [n, N, 3] (local surface offsets)
        return: [n, V] required world z so that min(surface_z) >= ground_z (+margins)
        """
        R = self.quat_to_rotmat(q)  # [n,V,3,3]
        # rotate offsets: [n,V,N,3]
        ro = torch.einsum("nvij,nkj->nvki", R, surf_offset)
        min_z = ro[..., 2].min(dim=-1).values  # [n,V]
        return (self._ground_z + self._ground_margin + self._surf_pts_z_offset) - min_z

    # ------------------------------------------------------------------
    # reset : 새로운 trajectory 생성
    # ------------------------------------------------------------------
    def reset(self, env_ids: torch.Tensor, init_pos: torch.Tensor, init_rot: torch.Tensor):
        td.reset()
        if env_ids.numel() == 0:
            return

        # env별 large 여부
        large_mask = self._is_large[env_ids]  # [n] bool

        if large_mask.any():
            large_ids = env_ids[large_mask]
            self._reset_large(large_ids, init_pos[large_mask], init_rot[large_mask])

        if (~large_mask).any():
            small_ids = env_ids[~large_mask]
            self._reset_small(small_ids, init_pos[~large_mask], init_rot[~large_mask])
    
    def _reset_small(self, env_ids: torch.Tensor, init_pos: torch.Tensor, init_rot: torch.Tensor):
        """
        Omnigrasp-style reset:
        - table removal 직전까지 정지
        - 이후 trajectory 시작
        - Z는 절대 z 범위에서 PCHIP로 보간
        - raise는 init_pos 기준 상승량(Δz)으로 강제 (절대 아래로 안 감)
        - lift 구간에서 XY도 함께 이동하여 곡선 생성
        - lift -> main 구간 XY에서 C0 + (근사)C1 연속성 보장(velocity-aware blend)
        """
        if env_ids.numel() == 0:
            return

        device = self._device
        n = env_ids.numel()
        num_verts = self.get_num_verts()
        T = num_verts - 1
        dt = self._dt

        # --------------------------------------------------
        # lift_only: fixed table-removal mid + vertical 0.2m lift only
        # --------------------------------------------------
        if self._lift_only:
            # 1) sample lift start time from table_removal_time_interval; table NEVER disappears
            self.sample_table_removal_time(env_ids)
            t_lift_start = self._time_until_table_removal[env_ids].clone()  # [n]
            # Override so _set_table_pose never hides the table
            self._time_until_table_removal[env_ids] = float('inf')

            starting_still_frames = torch.floor(t_lift_start / dt).to(torch.long)
            starting_still_frames = torch.clamp(starting_still_frames, 0, num_verts - 1)

            # 2) motion vertices in "motion space" (applied after still)
            vert_pos = init_pos[:, None, :].expand(n, T, 3).clone()

            lift_steps = max(2, int(self.raise_time / dt))
            lift_steps = min(lift_steps, T)

            z0 = init_pos[:, 2:3]  # [n,1]
            dz = 0.2

            u = torch.linspace(0.0, 1.0, steps=lift_steps, device=device, dtype=init_pos.dtype).view(1, -1, 1)
            s = 6 * u**5 - 15 * u**4 + 10 * u**3  # smoothstep5
            z_lift = z0.unsqueeze(1) + s * dz  # [n, lift_steps, 1]  (z0: [n,1,1], s: [1,lift_steps,1])

            # (선택) z_range 안에만 있도록 클램프
            z_min, z_max = self._z_range
            z_lift = torch.clamp(z_lift, min=float(z_min), max=float(z_max))

            vert_pos[:, :lift_steps, 2] = z_lift.squeeze(-1)
            if lift_steps < T:
                z_top = torch.clamp(z0 + dz, min=float(z_min), max=float(z_max))
                vert_pos[:, lift_steps:, 2] = z_top.expand(n, T - lift_steps)

            # 3) still + motion 합성 (기존 방식 유지)
            t_idx = torch.arange(num_verts, device=device).view(1, -1).expand(n, -1)  # [n, V]
            ss = starting_still_frames.view(n, 1)                                     # [n, 1]
            still_mask = t_idx < ss                                                   # [n, V]

            j = (t_idx - ss).clamp(0, T - 1).to(torch.long)                           # [n, V]
            pos_motion = vert_pos.gather(1, j.unsqueeze(-1).expand(-1, -1, 3))         # [n, V, 3]
            pos_full = torch.where(still_mask.unsqueeze(-1), init_pos[:, None, :], pos_motion)

            # 4) rotation: keep constant (init_rot)
            rot_full = init_rot[:, None, :].expand(n, num_verts, 4).clone()

            # 5) write back + velocities
            self.grs[env_ids] = rot_full
            self.gts[env_ids] = pos_full
            self.gavs[env_ids] = self.compute_linear_velocity(self.gts[env_ids], dt)
            self.gvs[env_ids] = self.compute_angular_velocity(self.grs[env_ids], dt)
            return


        # --------------------------------------------------
        # 1) env별 table removal time 샘플링
        # --------------------------------------------------
        self.sample_table_removal_time(env_ids)
        t_remove = self._time_until_table_removal[env_ids]  # [n]

        starting_still_frames = torch.floor((t_remove - self.raise_time) / dt).to(torch.long)
        starting_still_frames = torch.clamp(starting_still_frames, 0, num_verts - 1)

        # --------------------------------------------------
        # 2) XY random walk (main trajectory)
        # --------------------------------------------------
        speed, dspeed, dtheta = self.sample_dtheta_dspeed(
            n, dtheta_max=self._dtheta_max, speed_min=self._speed_min, 
            speed_max=self._speed_max, accel_max=self._accel_max, 
            sharp_turn_prob=self._sharp_turn_prob,
        )
        seg_len = speed * dt
        td("small dtheta sample")
        dpos = torch.stack(
            [torch.cos(dtheta), -torch.sin(dtheta), torch.zeros_like(dtheta)],
            dim=-1
        )
        dpos = dpos * seg_len.unsqueeze(-1)
        vert_pos = torch.cumsum(dpos, dim=-2)  # [n, T, 3]

        # --- save main random-walk XY before lift overwrite ---
        rw_xy = vert_pos[:, :, :2].clone()  # [n, T, 2]

        # --------------------------------------------------
        # 3) Z trajectory using constrained relative profile + PCHIP
        # --------------------------------------------------
        z_min, z_max = self._z_range
        z0 = init_pos[:, 2:3]  # [n,1]

        # vertex 기준 raise 구간 길이(원래 코드와 동일한 기준)
        init_num_frames = max(2, int(self.raise_time / dt))
        lift_end = min(init_num_frames - 1, T - 1)  # vertex index in [0, T-1]

        # control points 개수 / 축
        divider = 10
        n_ctrl = max(T // divider, 4)
        x_ctrl = torch.arange(n_ctrl, device=device, dtype=torch.float32)
        xv = torch.linspace(0, n_ctrl - 1, steps=T, device=device, dtype=torch.float32)

        # raise_time이 control 축에서 어디쯤인지(원래 코드처럼 xv로 매핑)
        lift_xv = xv[lift_end]
        lift_ctrl_idx = int(torch.round(lift_xv).item())
        lift_ctrl_idx = max(1, min(lift_ctrl_idx, n_ctrl - 1))

        # (1) raise 목표 높이 샘플 (원래 분포 유지)
        raise_dz = 0.05 + (0.3 - 0.05) * torch.rand((n, 1), device=device, dtype=z0.dtype)  # [n,1]
        z_target = z0 + raise_dz  # [n,1]

        # (2) control point z_ctrl를 구성
        z_ctrl = torch.empty((n, n_ctrl), device=device, dtype=z0.dtype)

        # 2-1) raise 구간: z0 -> z_target을 smoothstep으로 강제 (control space에서)
        ctrl_ids = torch.arange(lift_ctrl_idx + 1, device=device, dtype=torch.float32)  # [0..lift_ctrl_idx]
        phase = ctrl_ids / float(lift_ctrl_idx)
        s = 6 * phase**5 - 15 * phase**4 + 10 * phase**3  # smoothstep
        z_ctrl[:, :lift_ctrl_idx + 1] = (z0 + s.view(1, -1) * (z_target - z0)).expand(-1, lift_ctrl_idx + 1)

        # 2-2) 그 이후: random-walk increments로 이어붙이기 (coarse에서)
        # dz_ctrl_scale은 기복 크기 튜닝 파라미터(필요시 0.5*self._dz_max 등으로 조절)
        dz_ctrl_scale = self._dz_max
        tail_len = n_ctrl - (lift_ctrl_idx + 1)
        if tail_len > 0:
            dz_tail = (2.0 * torch.rand((n, tail_len), device=device, dtype=z0.dtype) - 1.0) * dz_ctrl_scale
            # 누적해서 이어붙임 (첫 tail은 바로 직전 값에서 시작)
            z_tail_un = z_ctrl[:, lift_ctrl_idx:lift_ctrl_idx + 1] + torch.cumsum(dz_tail, dim=1)  # [n,tail_len]
            z_tail = reflect_to_range(z_tail_un, z_min, z_max)
            z_ctrl[:, lift_ctrl_idx + 1:] = z_tail

        # (3) 전체 control도 안전하게 range로 reflect
        z_ctrl = reflect_to_range(z_ctrl, z_min, z_max)

        # (4) PCHIP로 vertex 해상도(T)로 업샘플
        zs_abs = torch_pchip(x_ctrl, z_ctrl, xv, save_memory=True)  # [n,T]

        # (5) 보간 오버슈트 대비: 다시 reflect (또는 clamp)
        zs_abs = reflect_to_range(zs_abs, z_min, z_max)

        vert_pos[..., 2] = zs_abs
        td("z keyframe")
        # --------------------------------------------------
        # 4) XY lift offset (곡선) 생성 + 경계 연속성(C0/C1) 보정
        # --------------------------------------------------
        # lift 방향(처음 step 방향) 기반
        dir_xy = dpos[:, 0, :2]
        dir_xy = dir_xy / (dir_xy.norm(dim=-1, keepdim=True) + 1e-6)

        lift_xy_mag = self._lift_xy_limit * torch.rand((n, 1), device=device)
        lift_xy_offset = dir_xy * lift_xy_mag  # [n,2]

        u = torch.linspace(0.0, 1.0, steps=init_num_frames, device=device).view(1, -1, 1)
        s = 6 * u**5 - 15 * u**4 + 10 * u**3  # smoothstep

        # lift 구간 XY 덮어쓰기 (init_pos 기준)
        vert_pos[:, :init_num_frames, :2] = (
            init_pos[:, None, :2] + s[:, :, 0:1] * lift_xy_offset[:, None, :]
        )
        lift_xy = vert_pos[:, :init_num_frames, :2].clone()  # [n, L, 2]

        # ---- FIX: lift -> main XY discontinuity 제거 ----
        B = 8
        eps = 1e-6

        # C0: main(random-walk)을 lift_end 점에 앵커링
        anchor_rw = rw_xy[:, lift_end:lift_end + 1, :]      # [n,1,2]
        anchor_lift = lift_xy[:, lift_end:lift_end + 1, :]  # [n,1,2]
        main_xy = rw_xy - anchor_rw + anchor_lift           # [n,T,2]

        out_xy = main_xy
        out_xy[:, :init_num_frames, :] = lift_xy

        # (근사) C1: 경계 뒤 increments를 속도-aware하게 블렌딩
        if lift_end >= 1 and (lift_end + 2) < T:
            v_lift = (lift_xy[:, lift_end, :] - lift_xy[:, lift_end - 1, :]) / dt  # [n,2]
            v_main0 = (out_xy[:, lift_end + 1, :] - out_xy[:, lift_end, :]) / dt   # [n,2]

            s0 = (v_lift.norm(dim=-1) / (v_main0.norm(dim=-1) + eps)).clamp(0.5, 2.0)  # [n]

            inc = out_xy[:, 1:, :] - out_xy[:, :-1, :]  # [n, T-1, 2]
            blend_len = min(B, (T - 1) - lift_end)

            if blend_len > 0:
                w = torch.linspace(0.0, 1.0, steps=blend_len, device=device).view(1, blend_len, 1)
                scale = (s0.view(n, 1, 1) * (1.0 - w) + 1.0 * w)  # [n, blend_len, 1]
                inc[:, lift_end:lift_end + blend_len, :] *= scale

                out_xy2 = torch.zeros_like(out_xy)
                out_xy2[:, 0, :] = out_xy[:, 0, :]
                out_xy2[:, 1:, :] = torch.cumsum(inc, dim=1) + out_xy2[:, 0:1, :]

                # lift는 다시 강제
                out_xy2[:, :init_num_frames, :] = lift_xy
                out_xy = out_xy2

        vert_pos[:, :, :2] = out_xy

        # Clip velocity to fit a_max
        out_xy_feas = self._make_xy_feasible_follow(
            xy_waypoints=vert_pos[:, :, :2],  # 이미 out_xy가 들어간 상태
            dt=dt,
            v_max=self._speed_max,
            a_max=self._accel_max,
            start_from_rest=True,  # lift 시작이 정지에서 출발하는 게 자연스러움
        )
        vert_pos[:, :, :2] = out_xy_feas

        td("xyfeasible")

        # --------------------------------------------------
        # 5) init_pos 기준 정렬 (전체 3D를 시작점에 맞춤)
        # --------------------------------------------------
        vert_pos = vert_pos - (vert_pos[:, 0:1, :] - init_pos[:, None, :])

        rot_lo, rot_hi = self._rotation_change_interval
        t_end = (num_verts - 1) * self._dt
        t0 = starting_still_frames.to(torch.float32) * self._dt

        # 반올림/프레임 양자화 마진으로 1프레임 여유
        margin = rot_hi + self._dt

        assert torch.all((t_end - t0) >= margin), \
            "Rotation horizon too short after start_frame; check table_removal_time_interval/raise_time/dt."

        key_ids_pad, key_counts = self.sample_rotation_keyframes(
            n=n,
            num_verts=num_verts,
            start_frame=starting_still_frames,   # [n]
        )

        t_idx = torch.arange(num_verts, device=device).view(1, -1).expand(n, -1)   # [n, V]
        ss = starting_still_frames.view(n, 1)                                      # [n, 1]
        still_mask = t_idx < ss                                                    # [n, V]

        # vert_pos는 [n, T, 3], 여기서 T = num_verts - 1
        # motion index j = (t - ss), clamp to [0, T-1]
        j = (t_idx - ss).clamp(0, T - 1).to(torch.long)                            # [n, V]
        pos_motion = vert_pos.gather(1, j.unsqueeze(-1).expand(-1, -1, 3))         # [n, V, 3]
        pos_full = torch.where(still_mask.unsqueeze(-1), init_pos[:, None, :], pos_motion)

        Smax = key_ids_pad.shape[1]
        INF = num_verts + 1

        # padding(-1)을 INF로 바꿔 searchsorted가 padding을 무시하게 함
        keys = torch.where(key_ids_pad >= 0, key_ids_pad, torch.full_like(key_ids_pad, INF))
        keys, _ = torch.sort(keys, dim=1)  # 이미 packed된 경우라도 안전하게

        key_quats_pad = torch.empty((n, Smax, 4), device=device, dtype=init_rot.dtype)
        key_quats_pad[:, 0, :] = init_rot

        # trapezoid 보간 (uniform slerp보다 peak omega가 커짐)
        # --- randomized trapezoid alpha per segment ---
        alpha_base = self._trap_alpha_base
        alpha_jitter = self._trap_alpha_jitter
        alpha_lo, alpha_hi = self._trap_alpha_lo, self._trap_alpha_hi

        # segment-wise alpha: [n, Smax-1]
        alpha_seg = alpha_base + (2.0 * torch.rand((n, Smax - 1), device=device) - 1.0) * alpha_jitter
        alpha_seg = alpha_seg.clamp(alpha_lo, alpha_hi)

        # peak_gain per segment (trapezoid peak omega gain)
        peak_gain_seg = 1.0 / (1.0 - alpha_seg)  # [n, Smax-1]

        # env별 w_max (small은 동일)
        w_max_each = torch.full((n,), float(self._w_max), device=device, dtype=torch.float32)

        valid = keys < INF  # [n, Smax]
        assert torch.all(valid[:, 0])  # start key is always valid

        gap = (keys[:, 1:] - keys[:, :-1]).clamp_min(1).to(torch.float32)  # [n, Smax-1]
        dt_seg = gap * float(self._dt)                                     # [n, Smax-1]

        pair_valid = valid[:, :-1] & valid[:, 1:]  # [n, Smax-1]


        # 구간별 최대 회전각 (rad) - alpha_seg에 맞춰 보수화
        max_angle_seg = (w_max_each.view(n, 1) * dt_seg / peak_gain_seg).clamp(min=1e-4, max=math.pi)
        max_angle_seg = torch.where(pair_valid, max_angle_seg, torch.zeros_like(max_angle_seg))

        # 순차적으로 key quaternion 생성: q_next = dq * q_prev, angle(dq) <= max_angle_seg
        q_prev = init_rot
        for i in range(1, Smax):
            theta_max = max_angle_seg[:, i - 1]  # [n]
            q_next = self.random_step_quat_from_prev(q_prev, theta_max)

            # invalid key는 이전을 유지 (padding 구간)
            is_valid = valid[:, i]
            q_next = torch.where(is_valid.unsqueeze(-1), q_next, q_prev)

            # shortest-path 표준화(선택이지만 안정적)
            q_next = torch.where(q_next[:, 0:1] < 0, -q_next, q_next)

            key_quats_pad[:, i, :] = q_next
            q_prev = q_next

        td("alpha")

        # 프레임별 segment 찾기
        # seg = first index where keys >= t  (right=False) minus 1
        seg = torch.searchsorted(keys, t_idx, right=False) - 1
        seg = seg.clamp(0, Smax - 2)  # [n, V]

        a = keys.gather(1, seg)       # [n, V]
        b = keys.gather(1, seg + 1)   # [n, V]

        qa = key_quats_pad.gather(1, seg.unsqueeze(-1).expand(-1, -1, 4))          # [n, V, 4]
        qb = key_quats_pad.gather(1, (seg + 1).unsqueeze(-1).expand(-1, -1, 4))    # [n, V, 4]

        den = (b - a).to(torch.float32).clamp_min(1.0)
        # w = ((t_idx - a).to(torch.float32) / den).clamp(0.0, 1.0).unsqueeze(-1)    # [n, V, 1]

        w0 = ((t_idx - a).to(torch.float32) / den).clamp(0.0, 1.0)   # [n,V]

        # frame-wise alpha: gather segment alpha using seg
        alpha_t = alpha_seg.gather(1, seg)  # [n,V]  (seg is [n,V] in [0..Smax-2])

        w = self.trapezoid_warp(w0, alpha=alpha_t).unsqueeze(-1)                                       # [n,V,1]

        rot_full = self.slerp(
            qa.reshape(-1, 4),
            qb.reshape(-1, 4),
            w.reshape(-1, 1),
        ).reshape(n, num_verts, 4)

        # still 구간 강제 고정
        rot_full = torch.where(still_mask.unsqueeze(-1), init_rot[:, None, :], rot_full)

        # rot_full = self._make_rot_feasible_follow(
        #     q_targets=rot_full,
        #     dt=self._dt,
        #     w_max=self._w_max,           # 있으면 제한
        #     alpha_max=self._alpha_max,   # 예: 10 rad/s^2
        #     start_from_rest=True,
        # )

        self.grs[env_ids] = rot_full

        self.gts[env_ids] = pos_full
        # --------------------------------------------------
        # 7) velocity
        # --------------------------------------------------
        self.gavs[env_ids] = self.compute_linear_velocity(self.gts[env_ids], dt)
        self.gvs[env_ids] = self.compute_angular_velocity(self.grs[env_ids], dt)
        td("smalldone")

    def _reset_large(self, env_ids: torch.Tensor, init_pos: torch.Tensor, init_rot: torch.Tensor):
        """
        Large mode requirements:
        - still until t_remove (no raise_time subtraction)
        - no lift/raise
        - z constrained so rotated bbox does not penetrate ground AFTER motion starts
        - still segment can be penetrating (init_pos 그대로 사용)
        - large-only config (*_L) 적용
        """
        td("large")
        device = self._device
        n = env_ids.numel()
        num_verts = self.get_num_verts()
        T = num_verts - 1
        dt = self._dt

        # 1) start time 샘플링 (table remove time을 start trigger로 사용)
        self.sample_table_removal_time(env_ids)
        t_remove = self._time_until_table_removal[env_ids]  # [n]
        starting_still_frames = torch.floor(t_remove / dt).to(torch.long)
        starting_still_frames = torch.clamp(starting_still_frames, 0, num_verts - 1)

        drag_on = (torch.rand((n,), device=device) < float(self._drag_prob_L))  # [n] bool
        drag_ids_local = torch.nonzero(drag_on, as_tuple=False).squeeze(-1)     # indices in [0..n-1]
        free_ids_local = torch.nonzero(~drag_on, as_tuple=False).squeeze(-1)

        # 2) XY random walk (large config)
        vert_pos = torch.zeros((n, T, 3), device=device, dtype=init_pos.dtype)

        if free_ids_local.numel() > 0:
            nf = free_ids_local.numel()
            speed, dspeed, dtheta = self.sample_dtheta_dspeed(
                nf,
                dtheta_max=self._dtheta_max_L,
                speed_min=self._speed_min_L,
                speed_max=self._speed_max_L,
                accel_max=self._accel_max_L,
                sharp_turn_prob=self._sharp_turn_prob_L,
            )
            seg_len = speed * dt
            dpos = torch.stack([torch.cos(dtheta), -torch.sin(dtheta), torch.zeros_like(dtheta)], dim=-1)
            dpos = dpos * seg_len.unsqueeze(-1)  # [nf,T,3]
            vp = torch.cumsum(dpos, dim=-2)      # [nf,T,3]
            vert_pos[free_ids_local, :, :2] = vp[:, :, :2]
        td("large free dtheta sample")
        if drag_ids_local.numel() > 0:
            nd = drag_ids_local.numel()
            speed, dspeed, dtheta = self.sample_dtheta_dspeed(
                nd,
                dtheta_max=self._dtheta_max_drag,  # 회전 각 step 폭 상한은 기존 large의 dtheta_max_L 유지(원하면 drag 전용도 추가 가능)
                speed_min=self._speed_min_drag,
                speed_max=self._speed_max_drag,
                accel_max=self._accel_max_drag,
                sharp_turn_prob=self._sharp_turn_prob_drag,
            )
            seg_len = speed * dt
            dpos = torch.stack([torch.cos(dtheta), -torch.sin(dtheta), torch.zeros_like(dtheta)], dim=-1)
            dpos = dpos * seg_len.unsqueeze(-1)  # [nd,T,3]
            vp = torch.cumsum(dpos, dim=-2)      # [nd,T,3]
            vert_pos[drag_ids_local, :, :2] = vp[:, :, :2]
        td("large drag dtheta sample")
        # z는 아래에서 생성
        vert_pos[..., 2] = 0.0

        # 3) rot_full 생성 (기존 reset 로직에서 그대로 가져옴)
        rot_lo, rot_hi = self._rotation_change_interval
        t_end = (num_verts - 1) * dt
        t0 = starting_still_frames.to(torch.float32) * dt
        margin = rot_hi + dt
        assert torch.all((t_end - t0) >= margin), \
            "Rotation horizon too short after start_frame; check table_removal_time_interval/dt."

        key_ids_pad, key_counts = self.sample_rotation_keyframes(
            n=n,
            num_verts=num_verts,
            start_frame=starting_still_frames,
        )

        td("large sample rotation keyframe")

        t_idx = torch.arange(num_verts, device=device).view(1, -1).expand(n, -1)  # [n,V]
        ss = starting_still_frames.view(n, 1)
        still_mask = t_idx < ss  # [n,V]

        Smax = key_ids_pad.shape[1]
        INF = num_verts + 1

        keys = torch.where(key_ids_pad >= 0, key_ids_pad, torch.full_like(key_ids_pad, INF))
        keys, _ = torch.sort(keys, dim=1)

        key_quats_pad = torch.empty((n, Smax, 4), device=device, dtype=init_rot.dtype)
        key_quats_pad[:, 0, :] = init_rot

        # keys: [n,Smax] (이미 INF padding 포함, sort된 상태여야 함)
        # 여기서는 keys가 아래에서 이미 sort된 것으로 가정:
        # keys = torch.where(key_ids_pad >= 0, key_ids_pad, INF); keys, _ = torch.sort(keys, dim=1)

        # --- randomized trapezoid alpha per segment (large) ---
        alpha_base = self._trap_alpha_base_L
        alpha_jitter = self._trap_alpha_jitter_L
        alpha_lo, alpha_hi = self._trap_alpha_lo_L, self._trap_alpha_hi_L

        alpha_seg = alpha_base + (2.0 * torch.rand((n, Smax - 1), device=device) - 1.0) * alpha_jitter
        alpha_seg = alpha_seg.clamp(alpha_lo, alpha_hi)

        peak_gain_seg = 1.0 / (1.0 - alpha_seg)  # [n,Smax-1]

        # env별 w_max 선택 (free/drag)
        w_max_each = torch.empty((n,), device=device, dtype=torch.float32)
        if free_ids_local.numel() > 0:
            w_max_each[free_ids_local] = float(self._w_max_L)
        if drag_ids_local.numel() > 0:
            w_max_each[drag_ids_local] = float(self._w_max_drag)

        INF = num_verts + 1
        valid = keys < INF  # [n,Smax]
        assert torch.all(valid[:, 0])  # start는 항상 유효

        # 구간별 Δframe, Δt
        # gap[i] = keys[i+1] - keys[i] (프레임 단위)
        gap = (keys[:, 1:] - keys[:, :-1]).clamp_min(1).to(torch.float32)  # [n,Smax-1]
        dt_seg = gap * float(self._dt)                                     # [n,Smax-1]

        # 구간별 최대 회전각 (rad)
        # 같은 dt_seg에서 trapezoid warp면 peak omega가 올라가므로 angle 상한을 peak_gain으로 나눠 보수화
        max_angle_seg = (w_max_each.view(n, 1) * dt_seg / peak_gain_seg).clamp(min=1e-4, max=math.pi)

        # padding(INF) 구간은 사용되지 않지만 안전하게 처리
        pair_valid = valid[:, :-1] & valid[:, 1:]  # [n,Smax-1]
        max_angle_seg = torch.where(pair_valid, max_angle_seg, torch.zeros_like(max_angle_seg))

        # 제한된 step으로 key quats 생성
        q_prev = init_rot
        for i in range(1, Smax):
            # i-1 -> i 구간 상한 사용
            theta_max = max_angle_seg[:, i - 1]  # [n]
            q_next = self.random_step_quat_from_prev(q_prev, theta_max)
            # invalid 키는 prev 유지
            is_valid = valid[:, i]
            q_next = torch.where(is_valid.unsqueeze(-1), q_next, q_prev)
            key_quats_pad[:, i, :] = q_next
            q_prev = q_next

        td("large key quats")

        seg = torch.searchsorted(keys, t_idx, right=False) - 1
        seg = seg.clamp(0, Smax - 2)

        a = keys.gather(1, seg)
        b = keys.gather(1, seg + 1)

        qa = key_quats_pad.gather(1, seg.unsqueeze(-1).expand(-1, -1, 4))
        qb = key_quats_pad.gather(1, (seg + 1).unsqueeze(-1).expand(-1, -1, 4))

        den = (b - a).to(torch.float32).clamp_min(1.0)

        w0 = ((t_idx - a).to(torch.float32) / den).clamp(0.0, 1.0)  # [n,V]

        alpha_t = alpha_seg.gather(1, seg)                           # [n,V]
        w = self.trapezoid_warp(w0, alpha=alpha_t).unsqueeze(-1)
        td("large trapezoid warp")
        rot_full = self.slerp(
            qa.reshape(-1, 4),
            qb.reshape(-1, 4),
            w.reshape(-1, 1),
        ).reshape(n, num_verts, 4)
        td("large slerp")
        rot_full = torch.where(still_mask.unsqueeze(-1), init_rot[:, None, :], rot_full)

        # 4) Z 생성: base_z + bbox 제약
        # 4) Z 생성: bbox 제약 기반
        z_min, z_max = self._z_range_L
        dz_step = self._dz_max_L * dt

        # motion vertex j=0..T-1 에 대응하는 회전 샘플: t = ss + j
        t_motion = ss + torch.arange(T, device=device).view(1, T)  # [n,T]
        t_motion = t_motion.clamp(0, num_verts - 1)
        rot_motion = rot_full.gather(1, t_motion.unsqueeze(-1).expand(-1, -1, 4))  # [n,T,4]

        # bbox corners env별 gather
        surf = self._surf_pts[env_ids].to(device=device, dtype=init_pos.dtype)  # [n,N,3]
        z_req = self.z_required_from_surf(rot_motion, surf)  # [n,T]

        z_proj = torch.empty((n, T), device=device, dtype=init_pos.dtype)
        td("large bbox z proj")
        # ---- non-drag ----
        if free_ids_local.numel() > 0:
            nf = free_ids_local.numel()

            # ====== base_z: small과 동일한 raise + (coarse) cumsum + PCHIP ======
            z0 = init_pos[free_ids_local, 2:3]  # [nf,1]

            # lift 구간 길이 (small과 동일하게 raise_time/dt 기준)
            init_num_frames = max(2, int(self.raise_time_L / dt))
            lift_end = min(init_num_frames - 1, T - 1)

            divider = 10
            n_ctrl = max(T // divider, 4)
            x_ctrl = torch.arange(n_ctrl, device=device, dtype=torch.float32)
            xv = torch.linspace(0, n_ctrl - 1, steps=T, device=device, dtype=torch.float32)

            lift_xv = xv[lift_end]
            lift_ctrl_idx = int(torch.round(lift_xv).item())
            lift_ctrl_idx = max(1, min(lift_ctrl_idx, n_ctrl - 1))

            # raise 목표(원하면 분포는 large용으로 더 키워도 됨)
            raise_dz = 0.4 + (0.6 - 0.4) * torch.rand((nf, 1), device=device, dtype=z0.dtype)
            z_target = z0 + raise_dz

            z_ctrl = torch.empty((nf, n_ctrl), device=device, dtype=z0.dtype)

            # raise 구간 smoothstep
            ctrl_ids = torch.arange(lift_ctrl_idx + 1, device=device, dtype=torch.float32)
            phase = ctrl_ids / float(lift_ctrl_idx)
            s = 6 * phase**5 - 15 * phase**4 + 10 * phase**3
            z_ctrl[:, :lift_ctrl_idx + 1] = (z0 + s.view(1, -1) * (z_target - z0)).expand(-1, lift_ctrl_idx + 1)

            # 이후 coarse increments (large는 dz_max_L 사용)
            tail_len = n_ctrl - (lift_ctrl_idx + 1)
            if tail_len > 0:
                dz_tail = (2.0 * torch.rand((nf, tail_len), device=device, dtype=z0.dtype) - 1.0) * float(self._dz_max_L)
                z_tail_un = z_ctrl[:, lift_ctrl_idx:lift_ctrl_idx + 1] + torch.cumsum(dz_tail, dim=1)
                z_tail = reflect_to_range(z_tail_un, z_min, z_max)
                z_ctrl[:, lift_ctrl_idx + 1:] = z_tail

            z_ctrl = reflect_to_range(z_ctrl, z_min, z_max)

            base_z = torch_pchip(x_ctrl, z_ctrl, xv, save_memory=True)  # [nf,T]
            base_z = reflect_to_range(base_z, z_min, z_max)
            # ====== base_z 끝 ======

            # 기존 로직 그대로: z_req 반영 + dz_step 스무딩
            z_final = torch.maximum(base_z, z_req[free_ids_local])

            zp = z_final.clone()
            for i in range(1, T):
                zp[:, i] = torch.minimum(zp[:, i], zp[:, i - 1] + dz_step)
                zp[:, i] = torch.maximum(zp[:, i], zp[:, i - 1] - dz_step)
                zp[:, i] = torch.maximum(zp[:, i], z_req[free_ids_local, i])
            for i in range(T - 2, -1, -1):
                zp[:, i] = torch.minimum(zp[:, i], zp[:, i + 1] + dz_step)
                zp[:, i] = torch.maximum(zp[:, i], zp[:, i + 1] - dz_step)
                zp[:, i] = torch.maximum(zp[:, i], z_req[free_ids_local, i])

            zp = torch.minimum(zp, torch.as_tensor(z_max, device=device, dtype=zp.dtype))
            zp = torch.maximum(zp, torch.as_tensor(z_min, device=device, dtype=zp.dtype))
            z_proj[free_ids_local] = zp

        td("large free z final")
        # ---- drag ----
        if drag_ids_local.numel() > 0:
            zd_req = z_req[drag_ids_local]  # [nd, T]
            nd = zd_req.shape[0]
            assert zd_req.shape[1] == T

            # 1) 시작점 앵커: still 끝나고 motion 첫 프레임(j=0)은 init_pos.z와 일치시키기
            z0 = init_pos[drag_ids_local, 2].view(nd, 1)  # [nd,1]
            zd = zd_req.clone()
            zd[:, 0:1] = torch.maximum(z0, zd_req[:, 0:1])  # 관통 방지: 시작도 z>=z_req

            # 2) 프레임당 변화량 제한(dz_step) + 항상 z>=z_req
            for i in range(1, T):
                lo = zd[:, i - 1] - dz_step
                hi = zd[:, i - 1] + dz_step
                zd[:, i] = torch.clamp(zd[:, i], lo, hi)
                zd[:, i] = torch.maximum(zd[:, i], zd_req[:, i])

            # 3) z-range 클램프(기존과 동일)
            zd = torch.minimum(zd, torch.as_tensor(z_max, device=device, dtype=zd.dtype))
            zd = torch.maximum(zd, torch.as_tensor(z_min, device=device, dtype=zd.dtype))

            z_proj[drag_ids_local] = zd
        td("large drag z final")
        vert_pos[..., 2] = z_proj

        # 5) init_pos 기준 정렬: LARGE는 XY만 정렬 (z는 절대 유지)
        xy_shift = vert_pos[:, 0:1, :2] - init_pos[:, None, :2]
        vert_pos[:, :, :2] = vert_pos[:, :, :2] - xy_shift

        # Clip velocity to fit a_max
        xy_out = torch.empty_like(vert_pos[:, :, :2])

        if free_ids_local.numel() > 0:
            xy_out[free_ids_local] = self._make_xy_feasible_follow(
                xy_waypoints=vert_pos[free_ids_local, :, :2],
                dt=dt,
                v_max=self._speed_max_L,
                a_max=self._accel_max_L,
                start_from_rest=True,
            )

        if drag_ids_local.numel() > 0:
            xy_out[drag_ids_local] = self._make_xy_feasible_follow(
                xy_waypoints=vert_pos[drag_ids_local, :, :2],
                dt=dt,
                v_max=self._speed_max_drag,
                a_max=self._accel_max_drag,
                start_from_rest=True,
            )
        vert_pos[:, :, :2] = xy_out
        td("large feasible")
        # 6) pos_full 구성 (still은 init_pos 그대로, motion은 vert_pos gather)
        j = (t_idx - ss).clamp(0, T - 1).to(torch.long)  # [n,V]
        pos_motion = vert_pos.gather(1, j.unsqueeze(-1).expand(-1, -1, 3))  # [n,V,3]
        pos_full = torch.where(still_mask.unsqueeze(-1), init_pos[:, None, :], pos_motion)

        # 7) write back
        self.grs[env_ids] = rot_full
        self.gts[env_ids] = pos_full

        self.gavs[env_ids] = self.compute_linear_velocity(self.gts[env_ids], dt)
        self.gvs[env_ids] = self.compute_angular_velocity(self.grs[env_ids], dt)
        td("large done")
    @staticmethod
    def random_quat(n, device, dtype=torch.float32):
        """
        SciPy(sRot.random) 대체: uniform random unit quaternion (w,x,y,z)
        Shoemake 방식.
        """
        u1 = torch.rand((n, 1), device=device, dtype=dtype)
        u2 = torch.rand((n, 1), device=device, dtype=dtype)
        u3 = torch.rand((n, 1), device=device, dtype=dtype)

        sqrt1 = torch.sqrt(1.0 - u1)
        sqrt2 = torch.sqrt(u1)

        x = sqrt1 * torch.sin(2.0 * math.pi * u2)
        y = sqrt1 * torch.cos(2.0 * math.pi * u2)
        z = sqrt2 * torch.sin(2.0 * math.pi * u3)
        w = sqrt2 * torch.cos(2.0 * math.pi * u3)

        return torch.cat([w, x, y, z], dim=-1)
    
    def sample_table_removal_time(self, env_ids):
        lo, hi = self._table_removal_time_interval


        f_lo = int(math.ceil(lo / self._dt))
        f_hi = int(math.floor(hi / self._dt))
        if f_hi < f_lo:
            f_hi = f_lo

        frames = torch.randint(low=f_lo, high=f_hi + 1, size=(len(env_ids),), device=self._device)
        self._time_until_table_removal[env_ids] = frames.to(torch.float32) * self._dt
        
    # ------------------------------------------------------------------
    # 상태 질의
    # ------------------------------------------------------------------
    def get_motion_state(self, traj_ids, times):
        """
        traj_ids: [B] (env 인덱스)
        times: [B] (초 단위 시간)
        반환: dict of tensors: "o_ang_vel", "o_rb_rot", "o_rb_pos", "o_lin_vel"
               각 shape: [B, 1, ...]
        """
        traj_dur = self.get_traj_duration()
        num_verts = self.get_num_verts()
        num_segs = self.get_num_segs()

        traj_phase = torch.clamp(times / traj_dur, 0.0, 1.0)
        seg_idx = traj_phase * num_segs
        seg_id0 = torch.floor(seg_idx).long()
        seg_id1 = torch.ceil(seg_idx).long()
        lerp = seg_idx - seg_id0  # [B]

        # 위치 보간
        pos0 = self.gts_flat[traj_ids * num_verts + seg_id0]  # [B, 3]
        pos1 = self.gts_flat[traj_ids * num_verts + seg_id1]  # [B, 3]
        lerp_ = lerp.unsqueeze(-1)
        o_rb_pos = (1.0 - lerp_) * pos0 + lerp_ * pos1  # [B, 3]

        # 회전 보간 (slerp)
        rb_rot0 = self.grs_flat[traj_ids * num_verts + seg_id0]  # [B, 4]
        rb_rot1 = self.grs_flat[traj_ids * num_verts + seg_id1]  # [B, 4]
        o_rb_rot = self.slerp(rb_rot0, rb_rot1, lerp_.clone())   # [B, 4]

        # 속도도 같은 방식으로 보간
        ang_vel0 = self.gvs_flat[traj_ids * num_verts + seg_id0]  # [B, 3]
        ang_vel1 = self.gvs_flat[traj_ids * num_verts + seg_id1]  # [B, 3]
        lin_vel0 = self.gavs_flat[traj_ids * num_verts + seg_id0] # [B, 3]
        lin_vel1 = self.gavs_flat[traj_ids * num_verts + seg_id1] # [B, 3]

        o_lin_vel = (1.0 - lerp_) * lin_vel0 + lerp_ * lin_vel1
        o_ang_vel = (1.0 - lerp_) * ang_vel0 + lerp_ * ang_vel1

        over_mask = (times >= traj_dur).unsqueeze(-1)  # [B,1]
        o_lin_vel = torch.where(over_mask, torch.zeros_like(o_lin_vel), o_lin_vel)
        o_ang_vel = torch.where(over_mask, torch.zeros_like(o_ang_vel), o_ang_vel)

        return {
            "o_rb_pos": o_rb_pos.clone(),    # [B, 3]
            "o_rb_rot": o_rb_rot.clone(),    # [B, 4]
            "o_lin_vel": o_lin_vel.clone(),  # [B, 3]
            "o_ang_vel": o_ang_vel.clone(),  # [B, 3]
        }

    def sample_rotation_keyframes(
        self,
        n: int,
        num_verts: int,
        start_frame: torch.Tensor,  # [n] long, env별 ss
    ):
        """
        return:
        key_ids: [n, S_max] long (패딩은 -1)
        key_counts: [n] long (각 env의 유효 key 개수)
        """
        device = start_frame.device
        dt = self._dt

        # interval 설정
        lo, hi = self._rotation_change_interval

        # 시간 범위
        t0 = start_frame.to(torch.float32) * dt
        t_end = (num_verts - 1) * dt

        traj_dur = t_end  # start=0 기준 전체
        S_max = int(math.ceil(float(traj_dur) / lo)) + 2
        u = torch.rand((n, S_max - 1), device=device)
        deltas = lo + (hi - lo) * u

        t_cum = torch.cumsum(deltas, dim=1) + t0.unsqueeze(1)   # [n, S_max-1]
        valid = t_cum < t_end

        k = torch.round(t_cum / dt).to(torch.long)             # [n, S_max-1]
        k = torch.clamp(k, 0, num_verts - 1)
        k = torch.maximum(k, start_frame.unsqueeze(1))

        start = start_frame.unsqueeze(1)                       # [n,1]
        last = torch.full((n, 1), num_verts - 1, device=device, dtype=torch.long)
        k = torch.where(valid, k, torch.full_like(k, -1))

        keys = torch.cat([start, k, last], dim=1)
        keys_sorted, _ = torch.sort(keys, dim=1)

        # -1 제거 마스크
        nonneg = keys_sorted >= 0

        # 인접 중복 제거: 첫 원소 or 이전과 다르면 keep
        prev = torch.roll(keys_sorted, shifts=1, dims=1)
        is_first = torch.zeros_like(keys_sorted, dtype=torch.bool)
        is_first[:, 0] = True
        uniq = is_first | (keys_sorted != prev)

        keep = nonneg & uniq
        
        INF = num_verts + 1  # num_verts-1보다 큰 값이면 무엇이든 OK

        # keep인 값만 남기고 나머지는 INF로
        packed = torch.where(keep, keys_sorted, torch.full_like(keys_sorted, INF))

        # INF는 뒤로 가도록 정렬 -> 유효 key들이 앞쪽으로 몰림
        packed, _ = torch.sort(packed, dim=1)

        # 유효 key 개수
        key_counts = (packed < INF).sum(dim=1)

        # -1 패딩으로 변환(원래 인터페이스 유지)
        key_ids = torch.where(packed < INF, packed, torch.full_like(packed, -1))

        return key_ids, key_counts
    
    def _build_rotation_from_keys(self, key_ids: torch.Tensor, key_quats: torch.Tensor, num_verts: int):
        """
        key_ids: [S] (증가하는 인덱스)
        key_quats: [S,4]
        return: [num_verts,4]  (구간별 slerp로 채움)
        """
        device = key_quats.device
        out = torch.empty((num_verts, 4), device=device, dtype=key_quats.dtype)
        assert key_ids.numel() >= 2, f"need at least 2 keyframes, got {key_ids.numel()}: {key_ids}"

        for j in range(key_ids.numel() - 1):
            a = int(key_ids[j].item())
            b = int(key_ids[j + 1].item())
            qa = key_quats[j].view(1, 4)
            qb = key_quats[j + 1].view(1, 4)

            if b <= a:
                out[a] = qa
                continue

            steps = b - a + 1
            w = torch.linspace(0.0, 1.0, steps=steps, device=device, dtype=key_quats.dtype).view(-1, 1)
            qa_rep = qa.expand(steps, 4)
            qb_rep = qb.expand(steps, 4)
            out[a:b + 1] = self.slerp(qa_rep, qb_rep, w)

        # 혹시 빈 구간 방지
        out[0] = self.quat_normalize(out[0])
        return self.quat_normalize(out)
    
    @staticmethod
    def _clamp_norm(x: torch.Tensor, max_norm: float, eps: float = 1e-8) -> torch.Tensor:
        """
        x: [..., D]
        return: norm이 max_norm을 넘지 않게 스케일
        """
        max_n = torch.as_tensor(max_norm, device=x.device, dtype=x.dtype)
        n = torch.linalg.norm(x, dim=-1, keepdim=True).clamp_min(eps)
        scale = torch.minimum(torch.ones_like(n), max_n / n)
        return x * scale

    def _make_xy_feasible_follow(
        self,
        xy_waypoints: torch.Tensor,  # [n, T, 2]
        dt: float,
        v_max: float,
        a_max: float,
        start_from_rest: bool = True,
    ) -> torch.Tensor:
        assert xy_waypoints.ndim == 3 and xy_waypoints.shape[-1] == 2
        n, T, _ = xy_waypoints.shape
        assert T >= 2
        assert dt > 0.0
        assert a_max >= 0.0

        device = xy_waypoints.device
        dtype = xy_waypoints.dtype

        # desired velocities from waypoint increments
        inc_des = xy_waypoints[:, 1:, :] - xy_waypoints[:, :-1, :]   # [n, T-1, 2]
        v_des = inc_des / dt                                         # [n, T-1, 2]

        # initial velocity
        if start_from_rest:
            v0 = torch.zeros((n, 2), device=device, dtype=dtype)
        else:
            # 시작 속도를 그냥 첫 desired로 둠(가속도만 맞추는 옵션이므로 v_max는 신경 안 씀)
            v0 = v_des[:, 0, :]

        # dv_des: v_des - v_prev  (v_prev[0]=v0, 이후는 v_des의 이전 값)
        v_prev = torch.cat([v0.unsqueeze(1), v_des[:, :-1, :]], dim=1)  # [n, T-1, 2]
        dv_des = v_des - v_prev                                          # [n, T-1, 2]

        # clamp dv to acceleration step
        a_step = a_max * dt
        dv = self._clamp_norm(dv_des, a_step)                             # [n, T-1, 2]

        # reconstruct velocities
        v = v0.unsqueeze(1) + torch.cumsum(dv, dim=1)                     # [n, T-1, 2]

        # integrate to positions
        out = torch.empty_like(xy_waypoints)
        out[:, 0, :] = xy_waypoints[:, 0, :]
        out[:, 1:, :] = out[:, 0:1, :] + torch.cumsum(v * dt, dim=1)
        return out
    
    def _make_rot_feasible_follow(
        self,
        q_targets: torch.Tensor,   # [n, V, 4] desired orientations
        dt: float,
        w_max: float = None,       # optional ang-vel limit (rad/s)
        alpha_max: float = None,   # ang-accel limit (rad/s^2)
        start_from_rest: bool = True,
    ) -> torch.Tensor:
        """
        목표 q_targets를 최대한 추종하되,
        ||omega_t|| <= w_max (옵션)
        ||omega_t - omega_{t-1}|| <= alpha_max * dt (옵션)
        를 만족하는 feasible 회전 시퀀스 생성.
        """
        n, V, _ = q_targets.shape
        out = torch.empty_like(q_targets)
        out[:, 0, :] = self.quat_normalize(q_targets[:, 0, :])

        omega_prev = torch.zeros((n, 3), device=q_targets.device, dtype=q_targets.dtype)
        if not start_from_rest:
            # 첫 스텝은 target에 맞추는 omega로 시작(선택)
            q_rel0 = self.quat_mul(q_targets[:, 1, :], self.quat_conj(out[:, 0, :]))
            # shortest path
            q_rel0 = torch.where(q_rel0[:, 0:1] < 0, -q_rel0, q_rel0)
            v0 = self.quat_log(q_rel0)  # so(3)
            omega_prev = (2.0 * v0) / dt  # since log returns theta/2 * axis

        for t in range(1, V):
            q_cur = out[:, t - 1, :]
            q_tgt = self.quat_normalize(q_targets[:, t, :])

            # relative rotation to hit target in one step
            q_rel = self.quat_mul(q_tgt, self.quat_conj(q_cur))
            q_rel = torch.where(q_rel[:, 0:1] < 0, -q_rel, q_rel)  # shortest

            v = self.quat_log(q_rel)             # so(3): axis*(theta/2)
            omega_des = (2.0 * v) / dt           # axis*theta/dt

            # optional omega limit
            if w_max is not None:
                omega_des = self._clamp_norm(omega_des, w_max)

            omega = omega_des

            # optional ang-accel limit
            if alpha_max is not None:
                domega = omega_des - omega_prev
                domega = self._clamp_norm(domega, alpha_max * dt)
                omega = omega_prev + domega
                if w_max is not None:
                    omega = self._clamp_norm(omega, w_max)

            # integrate
            out[:, t, :] = self.integrate_quat(q_cur, omega, dt)
            omega_prev = omega

        return self.quat_normalize(out)

    def _random_quat_with_max_angle(
        self,
        q_prev: torch.Tensor,   # [n,4] (unit)
        max_angle: float,       # radians, in (0, pi]
    ) -> torch.Tensor:
        """
        q_prev에서 시작해서, 축은 랜덤, 회전각은 [0, max_angle]로 제한된 다음 quaternion 생성.
        반환도 unit quaternion (wxyz), shortest-path (w>=0) 보장.
        """
        assert 0.0 < float(max_angle) <= math.pi + 1e-6

        n = q_prev.shape[0]
        device = q_prev.device
        dtype = q_prev.dtype

        # random axis
        axis = torch.randn((n, 3), device=device, dtype=dtype)
        axis = axis / (torch.linalg.norm(axis, dim=-1, keepdim=True) + 1e-8)

        # random angle in [0, max_angle]
        ang = torch.rand((n, 1), device=device, dtype=dtype) * float(max_angle)

        half = 0.5 * ang
        dq = torch.cat([torch.cos(half), axis * torch.sin(half)], dim=-1)  # [n,4]
        dq = self.quat_normalize(dq)

        # next = dq * prev  (left-multiply convention consistent with quat_mul usage)
        q_next = self.quat_mul(dq, self.quat_normalize(q_prev))
        q_next = torch.where(q_next[:, 0:1] < 0, -q_next, q_next)  # shortest
        return self.quat_normalize(q_next)

    @staticmethod
    def trapezoid_warp(u: torch.Tensor, alpha) -> torch.Tensor:
        """
        u: [...], in [0,1]
        alpha: float or tensor broadcastable to u, 0 < alpha < 0.5

        Smooth-accel/decel trapezoid warp:
        - [0, a]        : smooth acceleration 0 -> vmax
        - [a, 1-a]      : constant velocity vmax
        - [1-a, 1]      : smooth deceleration vmax -> 0

        Returns y in [0,1]. dy/du is trapezoid-like but with smooth ramps.
        """
        u = u.clamp(0.0, 1.0)
        a = torch.as_tensor(alpha, device=u.device, dtype=u.dtype)
        assert torch.all(a > 0.0) and torch.all(a < 0.5)

        # vmax chosen so that total area under velocity = 1
        vmax = 1.0 / (1.0 - a)

        # normalized local coordinate for accel/decel ramps
        # s in [0,1] for ramps
        s1 = (u / a).clamp(0.0, 1.0)                      # accel region
        s3 = ((1.0 - u) / a).clamp(0.0, 1.0)              # decel region (reversed)

        # smoothstep integral proxy:
        # We want velocity ramp shape to be smoothstep-like.
        # Using smoothstep5(s) as "progress" inside the ramp ensures 0 slope at ends.
        # For accel region: y = (vmax * a / 2) * smoothstep5(s1) * 2  -> area scales correctly
        # More directly, make y as integral of a smooth ramp from 0 to vmax over length a.
        # If we set v(u)=vmax*smoothstep5(s), then integral is vmax*a*I(s),
        # where I(s)=∫_0^s smoothstep5(t) dt = s^6 - 3/2 s^5 + 5/2 s^4? (not nice).
        # Instead, we can construct y using a C1-continuous polynomial that matches:
        # y(0)=0, y(a)=vmax*a/2, y'(0)=0, y'(a)=vmax.
        #
        # Convenient closed form: use smoothstep5(s) for velocity, and precompute its integral:
        # ∫(6t^5 - 15t^4 + 10t^3) dt = t^6 - 3t^5 + (5/2)t^4
        # (since: ∫6t^5= t^6, ∫-15t^4=-3t^5, ∫10t^3= (10/4)t^4= (5/2)t^4)

        def int_smoothstep5(s: torch.Tensor) -> torch.Tensor:
            return s**6 - 3.0*s**5 + 2.5*s**4

        y = torch.empty_like(u)

        m1 = u <= a
        if m1.any():
            s = s1[m1]
            y[m1] = vmax[m1] * a[m1] * int_smoothstep5(s)

        m2 = (u > a) & (u < (1.0 - a))
        if m2.any():
            # value at u=a is vmax*a*int_smoothstep5(1) = vmax*a*(1 - 3 + 2.5)=vmax*a*0.5
            ya = vmax[m2] * a[m2] * 0.5
            y[m2] = ya + vmax[m2] * (u[m2] - a[m2])

        m3 = u >= (1.0 - a)
        if m3.any():
            # symmetric: y = 1 - integral of decel tail
            s = s3[m3]  # s= (1-u)/a in [0,1]
            tail = vmax[m3] * a[m3] * int_smoothstep5(s)
            y[m3] = 1.0 - tail

        return y.clamp(0.0, 1.0)
        
    @staticmethod
    def random_step_quat_from_prev(q_prev: torch.Tensor, max_angle: torch.Tensor) -> torch.Tensor:
        """
        q_prev: [n,4] (wxyz), unit
        max_angle: [n] (rad), each in (0, pi]
        return: [n,4] q_next = dq * q_prev, where angle(dq) <= max_angle
        """
        assert q_prev.ndim == 2 and q_prev.shape[-1] == 4
        assert max_angle.ndim == 1 and max_angle.shape[0] == q_prev.shape[0]

        device = q_prev.device
        dtype = q_prev.dtype

        # random axis
        axis = torch.randn((q_prev.shape[0], 3), device=device, dtype=dtype)
        axis = axis / (torch.linalg.norm(axis, dim=-1, keepdim=True) + 1e-8)

        # random theta in [0, max_angle]
        theta = torch.rand((q_prev.shape[0],), device=device, dtype=dtype) * max_angle
        half = 0.5 * theta
        w = torch.cos(half)
        xyz = axis * torch.sin(half).unsqueeze(-1)
        dq = torch.cat([w.unsqueeze(-1), xyz], dim=-1)

        dq = TrajGenerator3D.quat_normalize(dq)
        q_prev = TrajGenerator3D.quat_normalize(q_prev)
        q_next = TrajGenerator3D.quat_mul(dq, q_prev)
        return TrajGenerator3D.quat_normalize(q_next)
    
    @staticmethod
    def smoothstep5(u: torch.Tensor) -> torch.Tensor:
        u = u.clamp(0.0, 1.0)
        return 6*u**5 - 15*u**4 + 10*u**3
