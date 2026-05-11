# Copyright (c) 2021-2025, ETH Zurich and NVIDIA
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch.distributions import Normal

from rsl_rl.utils import resolve_nn_activation


# -----------------------------------------------------------------------------
# Utils
# -----------------------------------------------------------------------------

def _prod(shape) -> int:
    if isinstance(shape, int):
        return int(shape)
    if isinstance(shape, (tuple, list)):
        p = 1
        for d in shape:
            p *= int(d)
        return int(p)
    raise ValueError(f"Unsupported shape type: {type(shape)} ({shape})")


def mlp(in_dim: int, hidden_dims: list[int], out_dim: int, activation: nn.Module) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = in_dim
    for h in hidden_dims:
        layers += [nn.Linear(last, h), activation]
        last = h
    layers += [nn.Linear(last, out_dim)]
    return nn.Sequential(*layers)


# -----------------------------------------------------------------------------
# DP3 Encoder (with FeatureNorm)
# -----------------------------------------------------------------------------

class FeatureNorm(nn.Module):
    """Normalization that works for:
      - [B, D] (MLP features)
      - [B, N, D] (point-wise features)
    """
    def __init__(self, dim: int, normalization_type: str):
        super().__init__()
        nt = normalization_type.lower()
        self.nt = nt
        if nt in ("none", "null", ""):
            self.norm = None
        elif nt in ("layernorm", "ln"):
            self.norm = nn.LayerNorm(dim)
        elif nt in ("batchnorm", "bn", "batchnorm1d"):
            self.norm = nn.BatchNorm1d(dim)
        else:
            raise ValueError(f"Unsupported normalization_type: {normalization_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.norm is None:
            return x
        if self.nt in ("layernorm", "ln"):
            return self.norm(x)
        # BatchNorm1d path
        if x.ndim == 2:
            return self.norm(x)
        if x.ndim == 3:
            b, n, d = x.shape
            x2 = x.reshape(b * n, d)
            x2 = self.norm(x2)
            return x2.reshape(b, n, d)
        raise RuntimeError(f"BatchNorm path expects 2D/3D tensor, got shape={tuple(x.shape)}")


class DP3Encoder(nn.Module):
    """Point cloud encoder: x: [B, N, C] -> emb: [B, E]."""
    def __init__(
        self,
        channels: int = 3,
        hidden_dims: list[int] = [64, 128, 256],
        emb_dim: int = 64,
        normalization_type: str = "layernorm",
        activation: nn.Module = nn.ReLU(),
    ):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = channels
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(FeatureNorm(h, normalization_type))
            layers.append(activation)
            in_dim = h

        self.mlp = nn.Sequential(*layers)
        self.projection = nn.Sequential(
            nn.Linear(hidden_dims[-1], emb_dim),
            FeatureNorm(emb_dim, normalization_type),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, C]
        x = self.mlp(x)             # [B, N, hidden_dims[-1]]
        x = torch.max(x, dim=1)[0]  # [B, hidden_dims[-1]]
        x = self.projection(x)      # [B, emb_dim]
        return x


# -----------------------------------------------------------------------------
# MoE building blocks (router + experts)
# -----------------------------------------------------------------------------

class SoftRouter(nn.Module):
    """Soft router: softmax over experts.
    If router_hidden_dims == [] -> single Linear(in_dim -> num_experts).
    Otherwise builds an MLP.
    """
    def __init__(
        self,
        in_dim: int,
        num_experts: int,
        activation: nn.Module,
        router_hidden_dims: list[int] | None = None,
    ):
        super().__init__()
        self.num_experts = num_experts
        if router_hidden_dims is None or len(router_hidden_dims) == 0:
            self.net = nn.Linear(in_dim, num_experts)
        else:
            self.net = mlp(in_dim, list(router_hidden_dims), num_experts, activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.net(x)                 # [B, E]
        return torch.softmax(logits, dim=-1) # [B, E]


class BigSoftMoE(nn.Module):
    """Big MoE: each expert is a full MLP.
    Forward: y = sum_e w_e(x) * f_e(x)
    """
    def __init__(
        self,
        in_dim: int,
        hidden_dims: list[int],
        out_dim: int,
        num_experts: int,
        activation: nn.Module,
        router_hidden_dims: list[int] | None = None,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.experts = nn.ModuleList([mlp(in_dim, list(hidden_dims), out_dim, activation) for _ in range(num_experts)])
        self.router = SoftRouter(in_dim, num_experts, activation, router_hidden_dims)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.router(x)  # [B, E]
        outs = torch.stack([expert(x) for expert in self.experts], dim=1)  # [B, E, Dout]
        y = torch.sum(weights.unsqueeze(-1) * outs, dim=1)  # [B, Dout]
        return y


# -----------------------------------------------------------------------------
# DP3-aware MoE: shared/unshared DP3 encoders (within actor OR within critic)
# -----------------------------------------------------------------------------

@dataclass
class DP3EncConfig:
    mode: str = "shared"  # "shared" or "unshared" (within this MoE only)
    pcd_key: str = "points"
    channels: int = 3
    hidden_dims: list[int] = None  # type: ignore
    emb_dim: int = 64
    normalization_type: str = "none"


class BigSoftMoEWithDP3Enc(nn.Module):
    """MoE where router/experts may use DP3 point encoder.

    - shared: one DP3Encoder instance shared by router + all experts (within this module)
    - unshared: router has its own DP3Encoder, and each expert has its own DP3Encoder

    Router input ALWAYS includes point embedding if dp3_cfg is provided.
    Observations can be:
      - Tensor [B, D] (already packed; assumes point embedding already included if desired)
      - dict with dp3_cfg.pcd_key: [B, N, C] plus other tensors (flattened and concatenated)
    """
    def __init__(
        self,
        other_in_dim: int,                 # non-point flattened dim
        hidden_dims: list[int],
        out_dim: int,
        num_experts: int,
        activation: nn.Module,
        router_hidden_dims: list[int] | None,
        dp3_cfg: DP3EncConfig | None,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.other_in_dim = int(other_in_dim)
        self.dp3_cfg = dp3_cfg
        self.pcd_key = dp3_cfg.pcd_key if dp3_cfg is not None else None
        
        self.emb_dim = int(dp3_cfg.emb_dim) if dp3_cfg is not None else 0

        in_dim_total = self.other_in_dim + self.emb_dim

        # Experts & Router operate on the same "packed" feature dim
        self.experts = nn.ModuleList([mlp(in_dim_total, list(hidden_dims), out_dim, activation) for _ in range(num_experts)])
        self.router = SoftRouter(in_dim_total, num_experts, activation, router_hidden_dims)

        # DP3 encoders
        # self.router_pcd_encoder: DP3Encoder | None = None
        # self.expert_pcd_encoders: nn.ModuleList | None = None

        self.shared_pcd_encoder: DP3Encoder | None = None
        self.router_pcd_encoder: DP3Encoder | None = None
        self.expert_pcd_encoders: nn.ModuleList | None = None

        if dp3_cfg is not None:
            assert dp3_cfg.hidden_dims is not None, "dp3_cfg.hidden_dims must be provided when dp3_cfg is not None"
            mode = dp3_cfg.mode.lower()
            if mode not in ("shared", "unshared"):
                raise ValueError(f"dp3_cfg.mode must be 'shared' or 'unshared', got {dp3_cfg.mode}")

            if mode == "shared":
                self.shared_pcd_encoder = DP3Encoder(
                    channels=dp3_cfg.channels,
                    hidden_dims=list(dp3_cfg.hidden_dims),
                    emb_dim=dp3_cfg.emb_dim,
                    normalization_type=dp3_cfg.normalization_type,
                    activation=activation,
                )

            else:
                self.router_pcd_encoder = DP3Encoder(
                    channels=dp3_cfg.channels,
                    hidden_dims=list(dp3_cfg.hidden_dims),
                    emb_dim=dp3_cfg.emb_dim,
                    normalization_type=dp3_cfg.normalization_type,
                    activation=activation,
                )
                self.expert_pcd_encoders = nn.ModuleList([
                    DP3Encoder(
                        channels=dp3_cfg.channels,
                        hidden_dims=list(dp3_cfg.hidden_dims),
                        emb_dim=dp3_cfg.emb_dim,
                        normalization_type=dp3_cfg.normalization_type,
                        activation=activation,
                    )
                    for _ in range(num_experts)
                ])

    def _pack_other(self, obs_dict: Mapping[str, torch.Tensor]) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        for k, v in obs_dict.items():
            if self.pcd_key is not None and k == self.pcd_key:
                continue
            if not torch.is_tensor(v):
                raise ValueError(f"obs dict value for key '{k}' must be Tensor, got {type(v)}")
            parts.append(v.reshape(v.shape[0], -1))
        if len(parts) == 0:
            # Allow purely point-based obs (other_in_dim == 0)
            if self.other_in_dim == 0 and self.pcd_key is not None and self.pcd_key in obs_dict:
                b = obs_dict[self.pcd_key].shape[0]
                return torch.zeros((b, 0), device=obs_dict[self.pcd_key].device, dtype=obs_dict[self.pcd_key].dtype)
            raise RuntimeError("observation dict produced empty non-point feature list")
        return torch.cat(parts, dim=-1)

    @staticmethod
    def _cat_with_emb(other: torch.Tensor, emb: torch.Tensor | None) -> torch.Tensor:
        if emb is None:
            return other
        return torch.cat([emb, other], dim=-1) if other.numel() > 0 else emb



    def forward(self, x: torch.Tensor | Mapping[str, torch.Tensor]) -> torch.Tensor:
        # Tensor input: assume already packed (includes point embedding if you want it)
        if torch.is_tensor(x):
            weights = self.router(x)  # [B, E]
            outs = torch.stack([expert(x) for expert in self.experts], dim=1)  # [B, E, Dout]
            return torch.sum(weights.unsqueeze(-1) * outs, dim=1)  # [B, Dout]

        if not isinstance(x, Mapping):
            raise ValueError(f"MoE expects Tensor or dict, got {type(x)}")

        other = self._pack_other(x)  # [B, other_in_dim]
        pcd = x.get(self.pcd_key, None) if self.pcd_key is not None else None

        # --- DP3 embedding ---
        # shared mode: self.shared_pcd_encoder != None
        # unshared mode: self.router_pcd_encoder != None and self.expert_pcd_encoders != None
        emb_shared: torch.Tensor | None = None

        if self.shared_pcd_encoder is not None:
            if pcd is None:
                raise ValueError(f"dp3 enabled but '{self.pcd_key}' missing from obs dict")
            emb_shared = self.shared_pcd_encoder(pcd)   # [B, emb_dim]
            emb_r = emb_shared                          # router uses shared emb
        elif self.router_pcd_encoder is not None:
            if pcd is None:
                raise ValueError(f"dp3 enabled but '{self.pcd_key}' missing from obs dict")
            emb_r = self.router_pcd_encoder(pcd)        # [B, emb_dim]
        else:
            emb_r = None                                # dp3 disabled

        # --- Router ---
        xr = self._cat_with_emb(other, emb_r)           # [B, other+emb]
        weights = self.router(xr)                       # [B, E]

        # --- Experts ---
        outs: list[torch.Tensor] = []

        if self.shared_pcd_encoder is not None:
            # reuse the same embedding for all experts (compute once)
            assert emb_shared is not None
            xe_shared = self._cat_with_emb(other, emb_shared)
            for expert in self.experts:
                outs.append(expert(xe_shared))
        elif self.expert_pcd_encoders is not None:
            # each expert has its own encoder
            assert pcd is not None
            for e, expert in enumerate(self.experts):
                emb_e = self.expert_pcd_encoders[e](pcd)    # [B, emb_dim]
                xe = self._cat_with_emb(other, emb_e)
                outs.append(expert(xe))
        else:
            # dp3 disabled: experts consume only 'other'
            for expert in self.experts:
                outs.append(expert(other))

        outs_stacked = torch.stack(outs, dim=1)          # [B, E, Dout]
        return torch.sum(weights.unsqueeze(-1) * outs_stacked, dim=1)  # [B, Dout]





# -----------------------------------------------------------------------------
# Main module: ActorCriticMoEWithDP3Enc (actor/critic DP3는 항상 분리)
# -----------------------------------------------------------------------------

class ActorCriticMoEWithDP3Enc(nn.Module):
    """Continuous-action Actor-Critic with optional MoE and DP3 point encoder.

    - actor/critic의 DP3Encoder는 항상 "서로 다른 인스턴스"를 사용합니다.
      (즉, actor<->critic 간 encoder 공유 옵션을 제거했습니다.)

    Supports:
      - observations: Tensor [B, D] OR dict (actor_pcd_key 포함 가능)
      - critic_observations: Tensor [B, D] OR dict (critic_pcd_key 포함 가능)

    DP3 mode (각각 actor, critic 내부에서만 적용):
      - shared: router + all experts share one DP3Encoder (within that head)
      - unshared: router has its own DP3Encoder, each expert has its own DP3Encoder
    """

    is_recurrent = False

    def __init__(
        self,
        num_actor_obs: int | dict[str, Any],
        num_critic_obs: int | dict[str, Any],
        num_actions: int,
        actor_hidden_dims: list[int] = [256, 256, 256],
        critic_hidden_dims: list[int] = [256, 256, 256],
        activation: str = "elu",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",  # "scalar" or "log"

        # MoE params
        num_experts: int = 4,
        use_moe_actor: bool = True,
        use_moe_critic: bool = False,
        router_hidden_dims: list[int] = [],
        actor_router_hidden_dims: list[int] | None = None,
        critic_router_hidden_dims: list[int] | None = None,

        # DP3 params
        actor_pcd_key: str = "points",
        critic_pcd_key: str = "critic_points",
        pcd_encoder_dims: list[int] = [64, 128, 256],
        pcd_embedding_dim: int = 64,
        dp3_normalization_type: str = "none",
        dp3_mode_actor: str = "shared",   # "shared" or "unshared"
        dp3_mode_critic: str = "shared",  # "shared" or "unshared"

        # noise
        fixed_noise_std: bool = False,
        small_gain_value: float | None = 1e-5,
        **kwargs,
    ):
        if kwargs:
            print(
                "ActorCriticMoEWithDP3Enc.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()

        act_fn = resolve_nn_activation(activation)

        self.actor_pcd_key = actor_pcd_key
        self.critic_pcd_key = critic_pcd_key

        self.actor_uses_dict = isinstance(num_actor_obs, dict)
        self.critic_uses_dict = isinstance(num_critic_obs, dict)

        # Router dims per head (fallback to shared)
        actor_rhd = list(router_hidden_dims if actor_router_hidden_dims is None else actor_router_hidden_dims)
        critic_rhd = list(router_hidden_dims if critic_router_hidden_dims is None else critic_router_hidden_dims)

        # ---- infer dims and DP3 encoder configs ----
        actor_other_dim, actor_channels = self._infer_other_dim_and_channels(num_actor_obs, self.actor_pcd_key)
        critic_other_dim, critic_channels = self._infer_other_dim_and_channels(num_critic_obs, self.critic_pcd_key)

        actor_dp3_cfg = None
        if self.actor_uses_dict and self._spec_has_key(num_actor_obs, self.actor_pcd_key):
            actor_dp3_cfg = DP3EncConfig(
                mode=dp3_mode_actor,
                pcd_key=self.actor_pcd_key,
                channels=int(actor_channels or 3),
                hidden_dims=list(pcd_encoder_dims),
                emb_dim=pcd_embedding_dim,
                normalization_type=dp3_normalization_type,
            )

        critic_dp3_cfg = None
        if self.critic_uses_dict and self._spec_has_key(num_critic_obs, self.critic_pcd_key):
            critic_dp3_cfg = DP3EncConfig(
                mode=dp3_mode_critic,
                pcd_key=self.critic_pcd_key,
                channels=int(critic_channels or 3),
                hidden_dims=list(pcd_encoder_dims),
                emb_dim=pcd_embedding_dim,
                normalization_type=dp3_normalization_type,
            )

        # ---- build actor ----
        if use_moe_actor:
            self.actor = BigSoftMoEWithDP3Enc(
                other_in_dim=actor_other_dim,
                hidden_dims=list(actor_hidden_dims),
                out_dim=num_actions,
                num_experts=num_experts,
                activation=act_fn,
                router_hidden_dims=actor_rhd,
                dp3_cfg=actor_dp3_cfg,
            )
        else:
            # Non-MoE actor: (dict일 경우) DP3 embedding을 concat해서 MLP에 넣음
            self.actor_pcd_encoder: DP3Encoder | None = None
            if actor_dp3_cfg is not None:
                self.actor_pcd_encoder = DP3Encoder(
                    channels=actor_dp3_cfg.channels,
                    hidden_dims=list(actor_dp3_cfg.hidden_dims),
                    emb_dim=actor_dp3_cfg.emb_dim,
                    normalization_type=actor_dp3_cfg.normalization_type,
                    activation=act_fn,
                )
            self.actor = mlp(
                actor_other_dim + (pcd_embedding_dim if actor_dp3_cfg is not None else 0),
                list(actor_hidden_dims),
                num_actions,
                act_fn,
            )

        # ---- build critic ----
        if use_moe_critic:
            self.critic = BigSoftMoEWithDP3Enc(
                other_in_dim=critic_other_dim,
                hidden_dims=list(critic_hidden_dims),
                out_dim=1,
                num_experts=num_experts,
                activation=act_fn,
                router_hidden_dims=critic_rhd,
                dp3_cfg=critic_dp3_cfg,
            )
        else:
            self.critic_pcd_encoder: DP3Encoder | None = None
            if critic_dp3_cfg is not None:
                self.critic_pcd_encoder = DP3Encoder(
                    channels=critic_dp3_cfg.channels,
                    hidden_dims=list(critic_dp3_cfg.hidden_dims),
                    emb_dim=critic_dp3_cfg.emb_dim,
                    normalization_type=critic_dp3_cfg.normalization_type,
                    activation=act_fn,
                )
            self.critic = mlp(
                critic_other_dim + (pcd_embedding_dim if critic_dp3_cfg is not None else 0),
                list(critic_hidden_dims),
                1,
                act_fn,
            )

        print(f"Actor: {'MoE+DP3' if use_moe_actor else 'MLP+DP3'}")
        print(self.actor)
        print(f"Critic: {'MoE+DP3' if use_moe_critic else 'MLP+DP3'}")
        print(self.critic)

        # ---- action noise (same API) ----
        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            std = init_noise_std * torch.ones(num_actions)
            if fixed_noise_std:
                self.register_buffer("std", std)
            else:
                self.std = nn.Parameter(std)
        elif self.noise_std_type == "log":
            log_std = torch.log(init_noise_std * torch.ones(num_actions))
            if fixed_noise_std:
                self.register_buffer("log_std", log_std)
            else:
                self.log_std = nn.Parameter(log_std)
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        # Distribution cache
        self.distribution: Normal | None = None
        Normal.set_default_validate_args(False)

        # Optional: initialize last linear with small gain (actor only, per your original)
        if small_gain_value is not None:
            def init_last_linear(module: nn.Module):
                last_linear = None
                for m in module.modules():
                    if isinstance(m, nn.Linear):
                        last_linear = m
                if last_linear is not None:
                    nn.init.xavier_uniform_(last_linear.weight, gain=small_gain_value)
                    nn.init.zeros_(last_linear.bias)

            # Actor init
            if isinstance(self.actor, (BigSoftMoE, BigSoftMoEWithDP3Enc)):
                if hasattr(self.actor, "experts"):
                    for expert in self.actor.experts:
                        init_last_linear(expert)
            else:
                init_last_linear(self.actor)

    # -------------------------------------------------------------------------
    # Spec helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _spec_has_key(spec: Any, key: str) -> bool:
        return isinstance(spec, dict) and key in spec

    @staticmethod
    def _infer_other_dim_and_channels(spec: int | dict[str, Any], pcd_key: str) -> tuple[int, int | None]:
        """Returns (other_dim, channels_if_pcd_present). other_dim excludes point embedding."""
        if isinstance(spec, int):
            return int(spec), None
        if not isinstance(spec, dict):
            raise ValueError(f"num_obs spec must be int or dict, got {type(spec)}")

        other_dim = 0
        channels = None
        for k, shape in spec.items():
            if k == pcd_key:
                if not (isinstance(shape, (tuple, list)) and len(shape) == 2):
                    raise ValueError(f"'{pcd_key}' spec must be (N, C), got {shape}")
                channels = int(shape[1])
            else:
                other_dim += _prod(shape)
        return int(other_dim), channels

    # -------------------------------------------------------------------------
    # Obs packing for non-MoE actor/critic (MoE handles dict internally)
    # -------------------------------------------------------------------------

    def _pack_other(self, obs_dict: Mapping[str, torch.Tensor], exclude_keys: set[str]) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        for k, v in obs_dict.items():
            if k in exclude_keys:
                continue
            if not torch.is_tensor(v):
                raise ValueError(f"obs dict value for key '{k}' must be Tensor, got {type(v)}")
            parts.append(v.reshape(v.shape[0], -1))
        if len(parts) == 0:
            # allow empty other
            b = None
            for v in obs_dict.values():
                if torch.is_tensor(v):
                    b = v.shape[0]
                    break
            if b is None:
                raise RuntimeError("could not infer batch size from obs dict")
            return torch.zeros((b, 0), device=next(self.parameters()).device)
        return torch.cat(parts, dim=-1)

    def _pack_actor_obs_for_mlp(self, observations: torch.Tensor | Mapping[str, torch.Tensor]) -> torch.Tensor:
        if torch.is_tensor(observations):
            return observations
        if not isinstance(observations, Mapping):
            raise ValueError(f"actor observations must be Tensor or dict, got {type(observations)}")

        other = self._pack_other(observations, exclude_keys={self.actor_pcd_key, self.critic_pcd_key})
        if getattr(self, "actor_pcd_encoder", None) is not None:
            if self.actor_pcd_key not in observations:
                raise ValueError(f"actor dp3 enabled but '{self.actor_pcd_key}' missing from obs dict")
            emb = self.actor_pcd_encoder(observations[self.actor_pcd_key])
            return torch.cat([emb, other], dim=-1) if other.numel() > 0 else emb
        return other

    def _pack_critic_obs_for_mlp(self, critic_observations: torch.Tensor | Mapping[str, torch.Tensor]) -> torch.Tensor:
        if torch.is_tensor(critic_observations):
            return critic_observations
        if not isinstance(critic_observations, Mapping):
            raise ValueError(f"critic observations must be Tensor or dict, got {type(critic_observations)}")

        other = self._pack_other(critic_observations, exclude_keys={self.actor_pcd_key, self.critic_pcd_key})
        if getattr(self, "critic_pcd_encoder", None) is not None:
            if self.critic_pcd_key not in critic_observations:
                raise ValueError(f"critic dp3 enabled but '{self.critic_pcd_key}' missing from critic obs dict")
            emb = self.critic_pcd_encoder(critic_observations[self.critic_pcd_key])
            return torch.cat([emb, other], dim=-1) if other.numel() > 0 else emb
        return other

    # -------------------------------------------------------------------------
    # rsl_rl PPO API (same contract as original continuous ActorCritic)
    # -------------------------------------------------------------------------

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        assert self.distribution is not None
        return self.distribution.mean

    @property
    def action_std(self):
        assert self.distribution is not None
        return self.distribution.stddev

    @property
    def entropy(self):
        assert self.distribution is not None
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observations: torch.Tensor | Mapping[str, torch.Tensor]):
        # Actor forward: MoE handles dict internally; MLP needs packing
        if isinstance(self.actor, BigSoftMoEWithDP3Enc):
            mean = self.actor(observations)  # type: ignore[arg-type]
        else:
            obs = self._pack_actor_obs_for_mlp(observations)
            mean = self.actor(obs)

        # std handling
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        elif self.noise_std_type == "log":
            log_std_clamped = self.log_std.clamp(-20.0, 2.0)
            std = log_std_clamped.exp().expand_as(mean)
        else:
            raise ValueError(f"Unknown std type: {self.noise_std_type}")

        self.distribution = Normal(mean, std)

    def act(self, observations: torch.Tensor | Mapping[str, torch.Tensor], **kwargs):
        self.update_distribution(observations)
        assert self.distribution is not None
        return self.distribution.sample()

    def get_actions_log_prob(self, actions: torch.Tensor):
        assert self.distribution is not None
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations: torch.Tensor | Mapping[str, torch.Tensor]):
        if isinstance(self.actor, BigSoftMoEWithDP3Enc):
            return self.actor(observations)  # type: ignore[arg-type]
        obs = self._pack_actor_obs_for_mlp(observations)
        return self.actor(obs)

    def evaluate(self, critic_observations: torch.Tensor | Mapping[str, torch.Tensor], **kwargs):
        if isinstance(self.critic, BigSoftMoEWithDP3Enc):
            return self.critic(critic_observations)  # type: ignore[arg-type]
        obs = self._pack_critic_obs_for_mlp(critic_observations)
        return self.critic(obs)

    def load_state_dict(self, state_dict, strict=True):
        super().load_state_dict({k: v for k, v in state_dict.items() if "_ref" not in k}, strict=strict)
        return True
