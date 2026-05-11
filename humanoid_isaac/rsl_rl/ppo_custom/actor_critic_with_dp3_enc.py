# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn as nn
from torch.distributions import Normal

from rsl_rl.utils import resolve_nn_activation


class FeatureNorm(nn.Module):
    """Normalization that works for:
      - [B, D] (MLP features)
      - [B, N, D] (point-wise features)
    """
    def __init__(self, dim: int, normalization_type: str):
        super().__init__()
        nt = (normalization_type or "").lower()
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
        # BatchNorm1d route
        if x.ndim == 2:
            return self.norm(x)
        elif x.ndim == 3:
            b, n, d = x.shape
            x2 = x.reshape(b * n, d)
            x2 = self.norm(x2)
            return x2.reshape(b, n, d)
        else:
            raise RuntimeError(f"BatchNorm path expects 2D/3D tensor, got shape={x.shape}")


def mlp_block(in_dim: int, out_dim: int, activation: nn.Module, normalization_type: str) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        FeatureNorm(out_dim, normalization_type),
        activation,
    )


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

        layers = []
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
        x = self.mlp(x)            # [B, N, hidden_dims[-1]]
        x = torch.max(x, dim=1)[0] # [B, hidden_dims[-1]]
        x = self.projection(x)     # [B, emb_dim]
        return x


class ActorCriticWithDP3Enc(nn.Module):
    """Continuous policy & critic for rsl_rl PPO with optional DP3 point cloud encoders.

    Observations:
      - observations can be Tensor [B, D] OR dict with keys including:
          'points'         : [B, N, 3] (actor pcd)
          'command_points' : [B, N, 3] (optional actor pcd)
        and other vector obs: 'proprio', 'task', 'command', ...
      - critic_observations can be Tensor [B, D] OR dict with keys including:
          'critic_points'         : [B, N, 3] (critic pcd)
          'critic_command_points' : [B, N, 3] (optional critic pcd)
        and other vector obs.

    Output contract (same as rsl_rl ActorCritic):
      - act(): action sample Tensor [B, num_actions]
      - get_actions_log_prob(): [B]
      - entropy: [B]
      - evaluate(): value [B, 1]
    """
    is_recurrent = False

    def __init__(
        self,
        num_actor_obs,    # int OR dict spec
        num_critic_obs,   # int OR dict spec
        num_actions: int,
        actor_hidden_dims: list[int] = [256, 256, 256],
        critic_hidden_dims: list[int] = [256, 256, 256],
        activation: str = "elu",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",      # "scalar" | "log"
        # DP3 options
        pcd_encoder_dims: list[int] = [64, 128, 256],
        pcd_embedding_dim: int = 64,
        normalization_type: str = "none",    # "none" | "layernorm" | "batchnorm"
        # point cloud key names (override 가능)
        actor_pcd_keys: list[str] | None = None,
        critic_pcd_keys: list[str] | None = None,
        **kwargs,
    ):
        if kwargs:
            print(
                "ActorCriticWithDP3Enc.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()
        act_fn = resolve_nn_activation(activation)

        self.normalization_type = normalization_type

        # pcd keys
        self.actor_pcd_keys = actor_pcd_keys if actor_pcd_keys is not None else ["points", "command_points"]
        self.critic_pcd_keys = critic_pcd_keys if critic_pcd_keys is not None else ["critic_points", "critic_command_points"]

        self.actor_uses_dict = isinstance(num_actor_obs, dict)
        self.critic_uses_dict = isinstance(num_critic_obs, dict)

        # DP3 encoders (per key)
        self.actor_pcd_encoders = nn.ModuleDict()
        self.critic_pcd_encoders = nn.ModuleDict()

        # infer flat dims and build encoders if needed
        mlp_input_dim_a = self._infer_flat_dim_and_build_encoders(
            spec=num_actor_obs,
            pcd_keys=self.actor_pcd_keys,
            which="actor",
            pcd_encoder_dims=pcd_encoder_dims,
            pcd_embedding_dim=pcd_embedding_dim,
            act_fn=act_fn,
        )
        mlp_input_dim_c = self._infer_flat_dim_and_build_encoders(
            spec=num_critic_obs,
            pcd_keys=self.critic_pcd_keys,
            which="critic",
            pcd_encoder_dims=pcd_encoder_dims,
            pcd_embedding_dim=pcd_embedding_dim,
            act_fn=act_fn,
        )

        # ---- Policy (actor) ----
        actor_layers: list[nn.Module] = []
        actor_layers.append(mlp_block(mlp_input_dim_a, actor_hidden_dims[0], act_fn, normalization_type))
        for i in range(len(actor_hidden_dims) - 1):
            actor_layers.append(mlp_block(actor_hidden_dims[i], actor_hidden_dims[i + 1], act_fn, normalization_type))

        actor_layers.append(nn.Linear(actor_hidden_dims[-1], num_actions))
        self.actor = nn.Sequential(*actor_layers)

        # ---- Value function (critic) ----
        critic_layers: list[nn.Module] = []
        critic_layers.append(mlp_block(mlp_input_dim_c, critic_hidden_dims[0], act_fn, normalization_type))
        for i in range(len(critic_hidden_dims) - 1):
            critic_layers.append(mlp_block(critic_hidden_dims[i], critic_hidden_dims[i + 1], act_fn, normalization_type))
        critic_layers.append(nn.Linear(critic_hidden_dims[-1], 1))
        self.critic = nn.Sequential(*critic_layers)

        print(f"Actor MLP: {self.actor}")
        print(f"Critic MLP: {self.critic}")
        print(f"Actor input dim: {mlp_input_dim_a} (dict={self.actor_uses_dict})")
        print(f"Critic input dim: {mlp_input_dim_c} (dict={self.critic_uses_dict})")
        if len(self.actor_pcd_encoders) > 0:
            print("Actor DP3Encoders keys:", self.actor_pcd_encoders)
        if len(self.critic_pcd_encoders) > 0:
            print("Critic DP3Encoders keys:", self.critic_pcd_encoders)

        # ---- Action noise ----
        self.noise_std_type = noise_std_type

        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        self.distribution: Normal | None = None
        Normal.set_default_validate_args(False)

    # ---------- spec helpers ----------
    def _infer_flat_dim_and_build_encoders(
        self,
        spec,
        pcd_keys: list[str],
        which: str,
        pcd_encoder_dims: list[int],
        pcd_embedding_dim: int,
        act_fn: nn.Module,
    ) -> int:
        """Returns flattened feature dim for MLP input.
        If `spec` is dict and contains pcd_key: (N, C), creates corresponding DP3Encoder and adds emb dim.
        All other keys are assumed to be flat vectors (shape like (D,) or (D1,D2,...) -> product).
        """
        if isinstance(spec, int):
            return spec
        if not isinstance(spec, dict):
            raise ValueError(f"{which}: num_obs spec must be int or dict, got {type(spec)}")

        flat_dim = 0
        pcd_keys_set = set(pcd_keys)

        for k, shape in spec.items():
            if k in pcd_keys_set:
                if not (isinstance(shape, (tuple, list)) and len(shape) == 2):
                    raise ValueError(f"{which}: '{k}' spec must be (N, C), got {shape}")

                n, c = int(shape[0]), int(shape[1])
                _ = n  # N is not needed at build time (only channels)

                enc = DP3Encoder(
                    channels=c,
                    hidden_dims=pcd_encoder_dims,
                    emb_dim=pcd_embedding_dim,
                    normalization_type=self.normalization_type,
                    activation=act_fn if isinstance(act_fn, nn.Module) else nn.ReLU(),
                )
                if which == "actor":
                    self.actor_pcd_encoders[k] = enc
                else:
                    self.critic_pcd_encoders[k] = enc

                flat_dim += pcd_embedding_dim
            else:
                if isinstance(shape, int):
                    flat_dim += int(shape)
                elif isinstance(shape, (tuple, list)):
                    prod = 1
                    for d in shape:
                        prod *= int(d)
                    flat_dim += prod
                else:
                    raise ValueError(f"{which}: unsupported shape for key '{k}': {shape}")

        return flat_dim

    # ---------- obs packing ----------
    def _pack_actor_obs(self, observations) -> torch.Tensor:
        """Tensor [B, D] or dict -> Tensor [B, mlp_input_dim_a]."""
        if torch.is_tensor(observations):
            return observations
        if not isinstance(observations, Mapping):
            raise ValueError(f"actor observations must be Tensor or dict, got {type(observations)}")

        parts = []
        pcd_skip = set(self.actor_pcd_keys) | set(self.critic_pcd_keys)

        # pcd embeddings first (stable order)
        for k in self.actor_pcd_keys:
            if k in observations:
                parts.append(self.actor_pcd_encoders[k](observations[k]))

        # other vector obs
        for k, v in observations.items():
            if k in pcd_skip:
                continue
            if not torch.is_tensor(v):
                raise ValueError(f"obs dict value for key '{k}' must be Tensor, got {type(v)}")
            parts.append(v.reshape(v.shape[0], -1))

        if len(parts) == 0:
            raise RuntimeError("actor observation dict produced empty feature list")
        return torch.cat(parts, dim=-1)

    def _pack_critic_obs(self, critic_observations) -> torch.Tensor:
        """Tensor [B, D] or dict -> Tensor [B, mlp_input_dim_c]."""
        if torch.is_tensor(critic_observations):
            return critic_observations
        if not isinstance(critic_observations, Mapping):
            raise ValueError(f"critic observations must be Tensor or dict, got {type(critic_observations)}")

        parts = []
        pcd_skip = set(self.actor_pcd_keys) | set(self.critic_pcd_keys)

        for k in self.critic_pcd_keys:
            if k in critic_observations:
                parts.append(self.critic_pcd_encoders[k](critic_observations[k]))

        for k, v in critic_observations.items():
            if k in pcd_skip:
                continue
            if not torch.is_tensor(v):
                raise ValueError(f"obs dict value for key '{k}' must be Tensor, got {type(v)}")
            parts.append(v.reshape(v.shape[0], -1))

        if len(parts) == 0:
            raise RuntimeError("critic observation dict produced empty feature list")
        return torch.cat(parts, dim=-1)

    # ---------- rsl_rl PPO API ----------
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

    def update_distribution(self, observations):
        obs = self._pack_actor_obs(observations)
        mean = self.actor(obs)

        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        elif self.noise_std_type == "log":
            log_std_clamped = self.log_std.clamp(-20.0, 2.0)
            std = log_std_clamped.exp().expand_as(mean)
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        self.distribution = Normal(mean, std)

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        assert self.distribution is not None
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        assert self.distribution is not None
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        obs = self._pack_actor_obs(observations)
        return self.actor(obs)

    def evaluate(self, critic_observations, **kwargs):
        cobs = self._pack_critic_obs(critic_observations)
        return self.critic(cobs)

    def load_state_dict(self, state_dict, strict=True):
        super().load_state_dict(state_dict, strict=strict)
        return True
