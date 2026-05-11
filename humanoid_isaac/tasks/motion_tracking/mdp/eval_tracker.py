"""
EvalTracker
===========
Accumulates evaluation metrics across episodes and prints summaries.

Extracted from the eval-mode branches of MotionCommandContinuous._update_metrics
and _update_completion_level.
"""
from __future__ import annotations

import json
import os
import torch
from datetime import datetime
from typing import Optional


class EvalTracker:
    """
    Accumulates per-frame and per-episode eval metrics, prints running
    summaries, and dumps final results to JSON.

    This class owns NO simulation state — it only receives observations
    and records them.

    Parameters
    ----------
    num_envs : int
    num_bins : int — total motion bin count
    device : torch.device
    """

    def __init__(
        self,
        num_envs: int,
        num_bins: int,
        device: torch.device,
    ):
        self.num_envs = num_envs
        self.num_bins = num_bins
        self.device = device

        # ---- per-env state ----
        self.done_masks = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.cursor = torch.zeros(num_envs, dtype=torch.long, device=device)

        # ---- global eval counter (matches old _eval_idx behaviour) ----
        self._global_eval_idx = 0

        # ---- accumulation tensors ----
        self._sums = {}
        self._cnts = {}
        for name in [
            "mpkpe", "mpjpe", "vel", "yaw",
        ]:
            self._sums[name] = torch.tensor(0.0, dtype=torch.float64, device=device)
            self._cnts[name] = torch.tensor(0, dtype=torch.int64, device=device)

        self.n_frames = torch.tensor(0, dtype=torch.int64, device=device)

        # ---- per-motion tracking ----
        self.motion_seen = torch.zeros(num_bins, dtype=torch.bool, device=device)
        self.n_completed_motions = torch.tensor(0, dtype=torch.int64, device=device)
        self.complete_keys: list = []

        self._final_saved = False

    @property
    def is_all_done(self) -> bool:
        return bool(torch.all(self.done_masks).item())

    # ------------------------------------------------------------------
    # Per-step recording
    # ------------------------------------------------------------------

    def record_step(
        self,
        *,
        body_pos_err: torch.Tensor,       # (N, K) position errors per tracked body
        joint_err: torch.Tensor,           # (N, Jr) absolute joint errors
        lin_vel_err: torch.Tensor,         # (N,) anchor linear velocity error
        yaw_vel_err: torch.Tensor,         # (N,) anchor yaw velocity error
    ) -> None:
        """
        Record one step of eval metrics for all non-done envs.

        All inputs should be for ALL envs; this method internally
        filters out already-done envs.
        """
        active = ~self.done_masks
        if not active.any():
            return

        upd_ids = torch.nonzero(active, as_tuple=False).squeeze(-1)
        B = upd_ids.numel()

        # sanitize
        def _clean(t):
            return torch.nan_to_num(t, nan=0.0, posinf=1e6, neginf=1e6)

        # MPKPE (m)
        pe = _clean(body_pos_err[upd_ids])  # (B, K)
        K = pe.shape[1]
        self._sums["mpkpe"] += pe.sum(dtype=torch.float64)
        self._cnts["mpkpe"] += B * K

        # MPJPE (rad)
        je = _clean(joint_err[upd_ids])  # (B, Jr)
        Jr = je.shape[1]
        self._sums["mpjpe"] += je.sum(dtype=torch.float64)
        self._cnts["mpjpe"] += B * Jr

        # Linear vel (m/s)
        lve = _clean(lin_vel_err[upd_ids])  # (B,)
        self._sums["vel"] += lve.sum(dtype=torch.float64)
        self._cnts["vel"] += B

        # Yaw vel (rad/s)
        yve = _clean(yaw_vel_err[upd_ids])  # (B,)
        self._sums["yaw"] += yve.sum(dtype=torch.float64)
        self._cnts["yaw"] += B

        self.n_frames += B

    # ------------------------------------------------------------------
    # Episode boundary
    # ------------------------------------------------------------------

    def on_episode_end(
        self,
        env_ids: torch.Tensor,
        completed_mask: torch.Tensor,
        sel_bins: torch.Tensor,
        clip_key_fn,
    ) -> None:
        """
        Called when episodes end (both completed and terminated).

        Parameters
        ----------
        env_ids : (E,) long — env indices that just ended
        completed_mask : (E,) bool — which of them completed the motion
        sel_bins : (E,) long — the motion bin each env was running
        clip_key_fn : callable(bins) -> list[str] — maps bin ids to clip keys
        """
        # mark new motions as seen
        uniq_bins = torch.unique(sel_bins)
        new = ~self.motion_seen[uniq_bins]
        if new.any():
            new_bins = uniq_bins[new]
            self.motion_seen[new_bins] = True
            self.n_completed_motions += new_bins.numel()

            # track successfully completed keys among newly seen
            done_completed = completed_mask
            new_done_mask = torch.isin(sel_bins, new_bins)
            new_completed_bins = torch.unique(sel_bins[new_done_mask & done_completed])
            if new_completed_bins.numel() > 0:
                keys = clip_key_fn(new_completed_bins)
                if isinstance(keys, torch.Tensor):
                    keys = keys.tolist()
                self.complete_keys.extend(keys)

    def mark_overflow(self, env_ids: torch.Tensor) -> None:
        """Mark envs whose clip cursor has exceeded available motions."""
        self.done_masks[env_ids] = True

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def _safe_mean(self, name: str) -> float:
        c = int(self._cnts[name].item())
        return float(self._sums[name].item() / c) if c > 0 else float("nan")

    def print_running_summary(self, step: int) -> None:
        mpkpe_mm = self._safe_mean("mpkpe") * 1000.0
        mpjpe = self._safe_mean("mpjpe")
        vel = self._safe_mean("vel")
        yaw = self._safe_mean("yaw")

        print("==== Current eval statistics ====")
        print(f"# evaluated motions: {self.n_completed_motions.item()}")
        print(f"MPKPE (mm): {mpkpe_mm:.3f}")
        print(f"MPJPE (rad): {mpjpe:.5f}")
        print(f"Lin Vel Err (m/s): {vel:.4f}")
        print(f"Yaw Vel Err (rad/s): {yaw:.5f}")
        print(f"Step: {step}")

    def maybe_save_final(self, out_dir: str = "./tmp") -> Optional[str]:
        """
        If all envs are done and we haven't saved yet, dump results to JSON.
        Returns the output path, or None if not saved.
        """
        if not self.is_all_done or self._final_saved:
            return None

        self._final_saved = True
        os.makedirs(out_dir, exist_ok=True)

        mpkpe_mm = self._safe_mean("mpkpe") * 1000.0
        mpjpe = self._safe_mean("mpjpe")
        vel = self._safe_mean("vel")
        yaw = self._safe_mean("yaw")

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_file = os.path.join(out_dir, f"eval_result_{ts}.json")

        payload = {
            "mpkpe_mm": mpkpe_mm,
            "mpjpe_rad": mpjpe,
            "lin_vel_err_m_s": vel,
            "yaw_vel_err_rad_s": yaw,
            "n_completed_motions": int(self.n_completed_motions.item()),
            "n_frames": int(self.n_frames.item()),
            "success_keys": list(self.complete_keys),
        }

        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=4)

        print("==== FINAL EVAL RESULT ====")
        print(f"MPKPE (mm): {mpkpe_mm:.3f}")
        print(f"MPJPE (rad): {mpjpe:.5f}")
        print(f"Lin Vel Err (m/s): {vel:.4f}")
        print(f"Yaw Vel Err (rad/s): {yaw:.5f}")
        print(f"Saved to {os.path.abspath(out_file)}")

        return out_file