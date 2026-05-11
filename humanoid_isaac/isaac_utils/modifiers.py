from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.utils.buffers import DelayBuffer

from isaaclab.utils.modifiers.modifier_base import ModifierBase
from isaaclab.utils import configclass
from isaaclab.utils.modifiers import modifier_cfg

class DelayedObservation(ModifierBase):
    r"""A modifier used to return a stochastically delayed (stale) version of
    an observation term. This can also be used to model multi-rate
    observations for non-sensor terms, e.g., pure MDP terms or proprioceptive terms.

    This modifier takes an existing observation term/function, pushes each new batched
    observation into a DelayBuffer, and returns an older sample according to a
    per-environment integer time-lag. Lags are drawn uniformly from
    [min_lag, max_lag], with an optional probability to *hold* the previous lag (to
    mimic repeated frames). With 'update_period>0' (multi-rate), new lags are applied only
    on refresh ticks, which occur every update_period policy steps. Between refreshes the
    realised lag can increase at most by +1 (frame hold). This process is
    causal: the lag for each environment can only increase by 1 each step,
    ensuring that the returned observation is never older than the previous
    step's lagged observation.

    Shapes are preserved: the returned tensor has the exact shape of the wrapped
    term (``[num_envs, *obs_shape]``).

    ***Configuration:***
    min_lag (int): Minimum time-lag (in steps) to sample. Default 0.
    max_lag (int): Maximum time-lag (in steps) to sample. Default 3.
    per_env (bool): If True, sample a different lag for each environment.
        If False, use the same lag for all envs. Default True.
    hold_prob (float): Probability in [0, 1] of holding the previous lag
        instead of sampling a new one. Default 0.0 (always sample new).
    update_period (int): If > 0, apply new lags every `update_period`
        policy steps (models a lower sensor cadence). Between updates, the
        lag can increase by at most +1 each step (frame hold). If 0 (default),
        update every step.
    per_env_phase (bool): Only relevant if `update_period > 0`. If True,
        each environment has a different random phase offset for lag updates.
        If False, all envs update their lag simultaneously. Default True.

    ***Example:***
    .. code-block:: python

        # create a height_scan observation using the delayed observation modifier
        from isaaclab.utils.modifiers import DelayedObservation

        height_scan = ObservationTermCfg(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            noise=Unoise(n_min=-0.1, n_max=0.1),
            clip=(-1.0, 1.0),
            modifiers=[
                modifiers.DelayedObservationCfg(
                    min_lag=0,
                    max_lag=3,
                    per_env=True,
                    hold_prob=0.66,
                    update_period=3,
                    per_env_phase=True,
                )
            ],
        )
    """

    def __init__(self, cfg: modifier_cfg.DelayedObservationCfg, data_dim: tuple[int, ...], device: str):
        """Initialize the DelayedObservation modifier.

        Args:
            cfg: Configuration parameters.
        """
        # initialize parent class
        super().__init__(cfg, data_dim, device)
        if cfg.min_lag < 0 or cfg.max_lag < cfg.min_lag:
            raise ValueError("StochasticDelay: require 0 <= min_lag <= max_lag.")
        if cfg.hold_prob < 0.0 or cfg.hold_prob > 1.0:
            raise ValueError("StochasticDelay: hold_prob must be in [0, 1].")
        if cfg.update_period < 0:
            raise ValueError("StochasticDelay: update_period must be non-negative.")
        if cfg.update_period > 0 and cfg.update_period > cfg.max_lag:
            raise ValueError("StochasticDelay: update_period must be <= max_lag.")

        self._batch_size = data_dim[0]
        self._expand_1d = len(data_dim) == 1  # e.g., input shape (N,)
        self._feature_shape = (
            (1,) if self._expand_1d else data_dim[1:]
        )  # ensure at least one feature dim for DelayBuffer resets

        # state
        self._buf = DelayBuffer(history_length=cfg.max_lag + 1, batch_size=self._batch_size, device=device)
        self._prev_realized_lags: torch.Tensor | None = None  # [N]
        self._phases: torch.Tensor | None = None  # [N] if multi-rate
        self._step: int = 0

        # prefill buffer with zeros so early delays are valid
        zeros = torch.zeros((self._batch_size, *self._feature_shape), device=device)
        for _ in range(cfg.max_lag + 1):
            self._buf.compute(zeros)

    def reset(self, env_ids: Sequence[int] | None = None):
        """Resets the delay buffer and internal state. Since the DelayBuffer
        does not support partial resets, if env_ids is not None, only the
        previous lags for those envs are reset to zero, forcing the
        latest observation to be returned on the next call preventing
        observations from before the reset being returned.

        Args:
            env_ids: The environment ids. Defaults to None, in which case
                all environments are considered.
        """
        if env_ids is None:
            self._buf.reset()
            self._prev_realized_lags = None
            self._phases = None
            self._step = 0
            # prefill again with zeros
            zeros = torch.zeros((self._batch_size, *self._feature_shape), device=self._device)
            for _ in range(self._cfg.max_lag + 1):
                self._buf.compute(zeros)
        else:
            if self._prev_realized_lags is not None:
                self._prev_realized_lags[env_ids] = 0

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        """Add the current data to the delay buffer and return a stale sample
        according to the current lag for each environment.

        Args:
            data: The data to apply delay to.

        Returns:
            Delayed data. Shape is the same as data.
        """
        cfg = self._cfg
        self._step += 1

        data_in = data.unsqueeze(-1) if (self._expand_1d and data.dim() == 1) else data

        # initialize phases for multi-rate on first use
        if cfg.update_period > 0 and self._phases is None:
            if cfg.per_env_phase:
                self._phases = torch.randint(0, cfg.update_period, (self._data_dim[0],), device=self._device)
            else:
                self._phases = torch.zeros(self._data_dim[0], dtype=torch.long, device=self._device)

        # sample desired lags in [min_lag, max_lag]
        if cfg.min_lag == cfg.max_lag:
            desired_lags = torch.full((self._data_dim[0],), cfg.max_lag, dtype=torch.long, device=self._device)
        else:
            desired_lags = torch.randint(cfg.min_lag, cfg.max_lag + 1, (self._data_dim[0],), device=self._device)

        if not cfg.per_env:
            desired_lags = torch.full_like(desired_lags, desired_lags[0])

        # optional: hold previous realized lag
        if cfg.hold_prob > 0.0 and self._prev_realized_lags is not None:
            hold_mask = torch.rand((self._data_dim[0],), device=self._device) < cfg.hold_prob
            desired_lags = torch.where(hold_mask, self._prev_realized_lags, desired_lags)

        # multi-rate update behavior
        if cfg.update_period > 0:
            refresh_mask = ((self._step - self._phases) % cfg.update_period) == 0
            if self._prev_realized_lags is None:
                realized_lags = desired_lags
            else:
                # between refreshes, lag can only increase by +1 (clamped)
                hold_realized_lags = (self._prev_realized_lags + 1).clamp(max=cfg.max_lag)
                realized_lags = torch.where(refresh_mask, desired_lags, hold_realized_lags)
        else:
            # every step: causal clamp (at most +1 step older)
            if self._prev_realized_lags is None:
                realized_lags = desired_lags
            else:
                realized_lags = torch.minimum(desired_lags, self._prev_realized_lags + 1)

        realized_lags = realized_lags.clamp(min=cfg.min_lag, max=cfg.max_lag)
        self._prev_realized_lags = realized_lags

        # return stale sample
        self._buf.set_time_lag(realized_lags)
        out = self._buf.compute(data_in)

        if self._expand_1d and out.dim() == 2 and data.dim() == 1:
            out = out.squeeze(-1)
        return out
    
@configclass
class DelayedObservationCfg(modifier_cfg.ModifierCfg):
    """Configuration parameters for a delayed observation modifier.

    For more information, please check the :class:`DelayedObservation` class.
    """

    func: type[DelayedObservation] = DelayedObservation
    """The delayed observation function to be called for applying the delay."""

    # Lag parameters
    min_lag: int = 0
    """The minimum lag (in number of policy steps) to be applied to the observations. Defaults to 0."""

    max_lag: int = 3
    """The maximum lag (in number of policy steps) to be applied to the observations.

    This value must be greater than or equal to :attr:`min_lag`.
    """

    per_env: bool = True
    """Whether to use a separate lag for each environment."""

    hold_prob: float = 0.0
    """The probability of holding the previous lag when updating the lag."""

    # multi-rate emulation parameters (optional)
    update_period: int = 1
    """The period (in number of policy steps) at which the lag is updated.

    If set to 0, the lag is sampled once at the beginning and remains constant throughout the simulation.
    If set to a positive integer, the lag is updated every `update_period` policy steps. Defaults to 1.

    This value must be less than or equal to :attr:`max_lag` if it is greater than 0.
    """

    per_env_phase: bool = True
    """Whether to use a separate phase for each environment when updating the lag.

    If set to True, each environment will have its own phase when updating the lag. If set to False, all
    environments will share the same phase. Defaults to True.
    """