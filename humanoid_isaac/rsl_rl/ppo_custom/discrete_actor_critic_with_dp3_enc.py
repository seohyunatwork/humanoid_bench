from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical

from rsl_rl.utils import resolve_nn_activation
from collections.abc import Mapping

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
            # For [B, D]: BN1d expects [B, D]
            # For [B, N, D]: we will reshape to [B*N, D]
            self.norm = nn.BatchNorm1d(dim)
        else:
            raise ValueError(f"Unsupported normalization_type: {normalization_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.norm is None:
            return x
        if self.nt in ("layernorm", "ln"):
            # LayerNorm supports both [B, D] and [B, N, D] directly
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

class DiscreteActorCriticWithDP3Enc(nn.Module):
    """Discrete / Multi-Discrete policy & critic for rsl_rl PPO.

    - observations can be Tensor [B, D] OR dict with keys including:
        'points'         : [B, N, 3]   (actor pcd)
      and possibly other 1D vector obs: 'proprio', 'task', 'command', ...
    - critic_observations can be Tensor [B, D] OR dict with keys including:
        'critic_points'  : [B, N, 3]   (critic pcd)
      and possibly other 1D vector obs as well.

    Output contract (unchanged):
      - act(): LongTensor [B, num_branches] (single Discrete -> [B, 1])
      - get_actions_log_prob(actions): sum over branches -> [B]
      - entropy: sum over branches -> [B]
      - evaluate(): value -> [B, 1]
    """
    is_recurrent = False
    discrete_action = True

    def __init__(
        self,
        num_actor_obs,   # int OR dict spec like {'proprio': (..,), 'points': (1024,3), ...}
        num_critic_obs,  # int OR dict spec (user said scalar, but we support dict too)
        num_actions,     # int | list[int] | list[set({n})]
        actor_hidden_dims: list[int] = [256, 256, 256],
        critic_hidden_dims: list[int] = [256, 256, 256],
        pcd_encoder_dims: list[int] = [64, 128, 256],
        pcd_embedding_dim: int = 64,          # final DP3 embedding dim (actor/critic)
        activation: str = "elu",
        normalization_type: str = "none",
        actor_pcd_keys: list[str] = ["points", "command_points"],
        critic_pcd_keys: list[str] = ["critic_points", "critic_command_points"],
        **kwargs,
    ):
        if kwargs:
            print(
                "DiscreteActorCriticWithDP3Enc.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()
        act_fn = resolve_nn_activation(activation)
        self.normalization_type = normalization_type

        # ---- normalize action spec ----
        self.branch_sizes = self._normalize_action_spec(num_actions)
        self.num_branches = len(self.branch_sizes)

        # ---- build encoders (actor & critic) if dict spec includes pcd keys ----
        self.actor_uses_dict = isinstance(num_actor_obs, dict)
        self.critic_uses_dict = isinstance(num_critic_obs, dict)

        self.actor_pcd_keys = actor_pcd_keys
        self.critic_pcd_keys = critic_pcd_keys

        self.actor_pcd_encoders = nn.ModuleDict()
        self.critic_pcd_encoders = nn.ModuleDict()

        actor_in_dim = self._infer_flat_dim_and_build_encoders(
            spec=num_actor_obs,
            pcd_keys=self.actor_pcd_keys,
            which="actor",
            pcd_encoder_dims=pcd_encoder_dims,
            pcd_embedding_dim=pcd_embedding_dim,
            act_fn=act_fn,
        )
        critic_in_dim = self._infer_flat_dim_and_build_encoders(
            spec=num_critic_obs,
            pcd_keys=self.critic_pcd_keys,
            which="critic",
            pcd_encoder_dims=pcd_encoder_dims,
            pcd_embedding_dim=pcd_embedding_dim,
            act_fn=act_fn,
        )

        # ---- actor torso ----
        a_layers: list[nn.Module] = []
        a_layers.append(mlp_block(actor_in_dim, actor_hidden_dims[0], act_fn, normalization_type))
        for i in range(len(actor_hidden_dims) - 1):
            a_layers.append(mlp_block(actor_hidden_dims[i], actor_hidden_dims[i + 1], act_fn, normalization_type))
        self.actor_torso = nn.Sequential(*a_layers)

        # branch logits heads
        self.actor_heads = nn.ModuleList([nn.Linear(actor_hidden_dims[-1], n) for n in self.branch_sizes])

        # ---- critic ----
        c_layers: list[nn.Module] = []
        c_layers.append(mlp_block(critic_in_dim, critic_hidden_dims[0], act_fn, normalization_type))
        for i in range(len(critic_hidden_dims) - 1):
            c_layers.append(mlp_block(critic_hidden_dims[i], critic_hidden_dims[i + 1], act_fn, normalization_type))
        c_layers.append(nn.Linear(critic_hidden_dims[-1], 1))
        self.critic = nn.Sequential(*c_layers)

        # populated in update_distribution
        self.distributions: list[Categorical] | None = None
        self.logits: list[torch.Tensor] | None = None
        self.logits_split = list(self.branch_sizes)

        print(f"[Discrete] branches: {self.branch_sizes} (num_branches={self.num_branches})")
        print(f"[Discrete] Actor input dim: {actor_in_dim} (dict={self.actor_uses_dict})")
        print(f"[Discrete] Critic input dim: {critic_in_dim} (dict={self.critic_uses_dict})")
        print(f"[Discrete] Actor torso: {self.actor_torso}")
        print(f"[Discrete] Actor heads: {[h.out_features for h in self.actor_heads]}")
        print(f"[Discrete] Critic MLP: {self.critic}")
        if len(self.actor_pcd_encoders) > 0:
            print("[Discrete] Actor DP3Encoders keys:", self.actor_pcd_encoders)
        if len(self.critic_pcd_encoders) > 0:
            print("[Discrete] Critic DP3Encoders keys:", self.critic_pcd_encoders)
        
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
                # vector-like obs; product of dims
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

    @staticmethod
    def _normalize_action_spec(num_actions):
        if isinstance(num_actions, int):
            return [num_actions]
        if isinstance(num_actions, (list, tuple)) and all(isinstance(s, set) and len(s) == 1 for s in num_actions):
            return [next(iter(s)) for s in num_actions]
        if isinstance(num_actions, (list, tuple)) and all(isinstance(n, int) for n in num_actions):
            return list(num_actions)
        raise ValueError(f"Unsupported num_actions format: {num_actions!r}")

    # ---------- obs packing ----------
    def _pack_actor_obs(self, observations) -> torch.Tensor:
        """Tensor [B, D] or dict -> Tensor [B, actor_in_dim]."""
        if torch.is_tensor(observations):
            return observations

        if not isinstance(observations, Mapping):
            raise ValueError(f"actor observations must be Tensor or dict, got {type(observations)}")

        parts = []

        # pcd embedding first (if present)
        pcd_skip = set(self.actor_pcd_keys) | set(self.critic_pcd_keys)

        # pcd embeddings first
        for k in self.actor_pcd_keys:
            if k in observations:
                parts.append(self.actor_pcd_encoders[k](observations[k]))
                
        # then other non-pcd keys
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
        """Tensor [B, D] or dict -> Tensor [B, critic_in_dim]."""
        if torch.is_tensor(critic_observations):
            return critic_observations

        if not isinstance(critic_observations, Mapping):
            raise ValueError(f"critic observations must be Tensor or dict, got {type(critic_observations)}")

        parts = []

        # critic pcd embedding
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

    def update_distribution(self, observations):
        """Builds per-branch Categorical distributions from logits."""
        obs = self._pack_actor_obs(observations)          # [B, D_actor]
        feat = self.actor_torso(obs)                      # [B, H]
        dists, logits = [], []
        for head in self.actor_heads:
            logit = head(feat)                            # [B, n_i]
            dists.append(Categorical(logits=logit))
            logits.append(logit)
        self.distributions = dists
        self.logits = logits

    @property
    def entropy(self):
        ents = [d.entropy() for d in self.distributions]      # list of [B]
        return torch.stack(ents, dim=-1).mean(dim=-1)          # [B]

    @property
    def action_std(self) -> torch.Tensor:
        return self.entropy

    @property
    def action_logits_flat(self) -> torch.Tensor:
        return torch.cat(self.logits, dim=-1)

    def act(self, observations, **kwargs) -> torch.Tensor:
        self.update_distribution(observations)
        assert self.distributions is not None
        samples = [d.sample() for d in self.distributions]     # list of [B]
        actions = torch.stack(samples, dim=-1)                 # [B, num_branches]
        return actions

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        assert self.distributions is not None
        if actions.ndim == 1 and self.num_branches == 1:
            actions = actions.unsqueeze(-1)
        assert actions.shape[-1] == self.num_branches, f"Expected {self.num_branches} branches, got {actions.shape[-1]}"
        logps = []
        for b, d in enumerate(self.distributions):
            logps.append(d.log_prob(actions[..., b]))          # [B]
        return torch.stack(logps, dim=-1).sum(dim=-1)          # [B]

    def act_inference(self, observations) -> torch.Tensor:
        obs = self._pack_actor_obs(observations)
        feat = self.actor_torso(obs)
        greedy = [head(feat).argmax(dim=-1) for head in self.actor_heads]
        return torch.stack(greedy, dim=-1)

    def evaluate(self, critic_observations, **kwargs) -> torch.Tensor:
        cobs = self._pack_critic_obs(critic_observations)
        return self.critic(cobs)
