# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import omni.log

import isaaclab.utils.string as string_utils
from isaaclab.assets.articulation import Articulation
from isaaclab.managers.action_manager import ActionTerm

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.envs.utils.io_descriptors import GenericActionIODescriptor

    from . import actions_cfg

from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.utils import configclass

class RandomizedJointPositionAction(JointPositionAction):
    """Joint action term that applies processed actions as position commands,
    with optional per-step randomization on a subset of joints.
    """

    cfg: RandomizedJointPositionActionCfg

    def __init__(self, cfg: RandomizedJointPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        # use default joint positions as offset
        if cfg.use_default_offset:
            self._offset = self._asset.data.default_joint_pos[:, self._joint_ids].clone()

        # Resolve which joints (within this action term) to randomize
        self._rand_index_list = []
        self._rand_joint_names = []
        if getattr(cfg, "randomize_joint_names", ""):
            # Match against the already-resolved joint names of this action term
            # (i.e., indices are in [0, action_dim) not global joint ids).
            self._rand_index_list, self._rand_joint_names = string_utils.resolve_matching_names(
                cfg.randomize_joint_names, self._joint_names
            )

        # Cache joint limits for the joints controlled by this action term
        # Expect shape to be [num_envs, num_total_joints, 2] or [num_total_joints, 2]
        jl = getattr(self._asset.data, "joint_limits", None)
        if jl is None:
            raise RuntimeError(
                f"{self.__class__.__name__}: asset.data.joint_limits not found. "
                "Required to compute randomization ranges."
            )

        # Normalize limits to [num_envs, action_dim, 2] aligned with this action term's joints
        if isinstance(self._joint_ids, slice):
            # all joints
            limits = jl
        else:
            limits = jl[:, self._joint_ids] if jl.dim() == 3 else jl[self._joint_ids]

        if limits.dim() == 2:
            # [action_dim, 2] -> [num_envs, action_dim, 2]
            limits = limits.unsqueeze(0).repeat(self.num_envs, 1, 1)

        self._joint_limits = limits  # [num_envs, action_dim, 2]
        self._joint_lower = self._joint_limits[..., 0]
        self._joint_upper = self._joint_limits[..., 1]
        self._joint_range = (self._joint_upper - self._joint_lower).clamp_min(1e-6)

        # Validate range config
        rr = getattr(cfg, "randomize_range", [0.0, 0.0])
        if not (isinstance(rr, (list, tuple)) and len(rr) == 2):
            raise ValueError(
                f"{self.__class__.__name__}: cfg.randomize_range must be [low, high], got: {rr}"
            )

        # Logging
        if self._rand_index_list:
            omni.log.info(
                f"[{self.__class__.__name__}] Randomizing joints: {self._rand_joint_names} "
                f"(indices in action space: {self._rand_index_list}) "
                f"range={cfg.randomize_range}, dist={cfg.randomize_dist}, method={cfg.randomize_method}"
            )

    def _sample_percentage(self, shape: tuple[int, ...]) -> torch.Tensor:
        """Sample a percentage (fraction of joint range) according to cfg.randomize_dist."""
        low, high = float(self.cfg.randomize_range[0]), float(self.cfg.randomize_range[1])

        if self.cfg.randomize_dist.lower() == "uniform":
            # U(low, high)
            u = torch.rand(shape, device=self.device)
            return low + (high - low) * u

        if self.cfg.randomize_dist.lower() in ("normal", "gaussian"):
            # Interpret [low, high] as a symmetric-ish band around 0 if user provides e.g. [-0.1, 0.1].
            # If user provides [0, 0.1], mean=0, std ~ high/2.
            mean = 0.0
            std = max(abs(low), abs(high)) / 2.0 if max(abs(low), abs(high)) > 0 else 0.0
            x = torch.randn(shape, device=self.device) * std + mean
            # Clamp into [min(low, high), max(low, high)] for safety
            lo, hi = (low, high) if low <= high else (high, low)
            return torch.clamp(x, lo, hi)

        raise ValueError(
            f"{self.__class__.__name__}: Unsupported randomize_dist={self.cfg.randomize_dist}. "
            "Use 'uniform' or 'normal'."
        )

    def _apply_joint_randomization(self, targets: torch.Tensor) -> torch.Tensor:
        """Apply randomization on selected joints.

        - method='add': target_j += pct * joint_range_j
        - method='absolute': target_j = lower_j + pct * joint_range_j

        Note: pct comes from cfg.randomize_range and is interpreted as a *fraction of joint range*.
        """
        if not self._rand_index_list:
            return targets

        idx = self._rand_index_list
        # Sample percentage per env per randomized joint
        pct = self._sample_percentage((self.num_envs, len(idx)))  # [E, K]

        if self.cfg.randomize_method.lower() == "add":
            delta = pct * self._joint_range[:, idx]  # [E, K]
            targets[:, idx] = targets[:, idx] + delta

        elif self.cfg.randomize_method.lower() in ("absolute", "abs"):
            targets[:, idx] = self._joint_lower[:, idx] + pct * self._joint_range[:, idx]

        else:
            raise ValueError(
                f"{self.__class__.__name__}: Unsupported randomize_method={self.cfg.randomize_method}. "
                "Use 'add' or 'absolute'."
            )

        # Safety clamp to joint limits for those joints
        targets[:, idx] = torch.clamp(
            targets[:, idx], min=self._joint_lower[:, idx], max=self._joint_upper[:, idx]
        )
        return targets

    def apply_actions(self):
        # Start from processed actions (includes scale/offset/clip from JointAction)
        targets = self.processed_actions

        # Apply randomization to subset
        targets = self._apply_joint_randomization(targets)
        # Set position targets
        self._asset.set_joint_position_target(targets, joint_ids=self._joint_ids)


@configclass
class RandomizedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type[ActionTerm] = RandomizedJointPositionAction

    # Pattern string passed to string_utils.resolve_matching_names
    # Matches within this action term's resolved joint_names.
    randomize_joint_names: str = ""

    # [low, high] percentage (fraction) among joint limit range
    # Examples:
    #  add: [-0.05, 0.05] => add +/-5% of joint range
    #  absolute: [0.0, 1.0] => sample anywhere in full joint range
    randomize_range: list[float] = [0.0, 0.0]

    # "uniform" or "normal"
    randomize_dist: str = "uniform"

    # "add" or "absolute"
    randomize_method: str = "add"