# Copyright (c) 2021-2025, ETH Zurich and NVIDIA
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from typing import List, Tuple

from rsl_rl.utils import resolve_nn_activation


# ----------------------------
# Expert block
# ----------------------------
class ExpertMLP(nn.Module):
    """
    Expert MLP: D_hidden -> ... -> D_hidden
    Depth/width are controlled by expert_hidden_dims.
    """
    def __init__(self, d_hidden: int, expert_hidden_dims: List[int], activation: nn.Module):
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = d_hidden
        for h in expert_hidden_dims:
            layers += [nn.Linear(in_dim, h), activation]
            in_dim = h
        layers += [nn.Linear(in_dim, d_hidden)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ----------------------------
# MoE layer with top-k router
# ----------------------------
class MoELayer(nn.Module):
    """
    One MoE layer:
      x -> LayerNorm -> Router(top-k) -> Experts -> Weighted sum -> + Residual
    Input/Output: D_hidden (residual-friendly).
    """
    def __init__(
        self,
        d_hidden: int,
        num_experts: int,
        k_top: int,
        expert_hidden_dims: List[int],
        activation: nn.Module,
        use_prenorm: bool = True,
    ):
        super().__init__()
        assert 1 <= k_top <= num_experts, "k_top must be in [1, num_experts]"
        self.num_experts = num_experts
        self.k_top = k_top

        self.prenorm = nn.LayerNorm(d_hidden) if use_prenorm else nn.Identity()
        self.router = nn.Linear(d_hidden, num_experts)
        self.experts = nn.ModuleList(
            [ExpertMLP(d_hidden, expert_hidden_dims, activation) for _ in range(num_experts)]
        )

    @torch.no_grad()
    def _masked_softmax_topk(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply top-k mask on logits and softmax over the selected experts.
        Returns:
            weights: (B, E) softmax over top-k only
            topk_idx: (B, k)
        """
        topk_vals, topk_idx = torch.topk(logits, self.k_top, dim=-1)  # (B, k), (B, k)
        # Build masked logits: set non-topk to -inf
        B, E = logits.shape
        masked = logits.new_full((B, E), float('-inf'))
        masked.scatter_(dim=-1, index=topk_idx, src=topk_vals)
        weights = F.softmax(masked, dim=-1)  # (B, E), non-topk become 0
        return weights, topk_idx

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, D_hidden)
        Returns:
            y: (B, D_hidden)  # residual output
            weights: (B, E)   # routing distribution (after masking & softmax)
        """
        h = self.prenorm(x)
        logits = self.router(h)              # (B, E)
        # top-k masked softmax
        # NOTE: keep this in autograd; use detach only if you track EMA stats elsewhere
        topk_vals, topk_idx = torch.topk(logits, self.k_top, dim=-1)
        B, E = logits.shape
        masked = logits.new_full((B, E), float('-inf'))
        masked.scatter_(dim=-1, index=topk_idx, src=topk_vals)
        weights = F.softmax(masked, dim=-1)  # (B, E)

        # Run experts only once and reuse outputs (batch-parallel)
        # Compute all expert outputs: stack -> (E, B, D) then weight/sum
        expert_outs = []
        for e in self.experts:
            expert_outs.append(e(h))         # each: (B, D)
        expert_outs = torch.stack(expert_outs, dim=1)  # (B, E, D)

        y = torch.sum(expert_outs * weights.unsqueeze(-1), dim=1)  # (B, D)
        y = x + y  # residual
        return y, weights


# ----------------------------
# Actor (MoE stack) + action head
# ----------------------------
class ActorMoE(nn.Module):
    """
    MoE-based actor:
      (optional) history encoder -> L x MoELayer(D,D) -> Linear(D, num_actions)
    """
    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        d_hidden: int,
        num_layers: int,
        num_experts: int,
        k_top: int,
        expert_hidden_dims: List[int],
        activation: nn.Module,
        use_input_proj: bool = True,
    ):
        super().__init__()
        self.input_proj = nn.Linear(obs_dim, d_hidden) if use_input_proj else nn.Identity()
        self.moe_layers = nn.ModuleList([
            MoELayer(d_hidden, num_experts, k_top, expert_hidden_dims, activation, use_prenorm=True)
            for _ in range(num_layers)
        ])
        self.head = nn.Linear(d_hidden, num_actions)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Returns:
            mean: (B, A)
            weights_all: list of length L, each (B, E)
        """
        h = self.input_proj(obs)
        weights_all: List[torch.Tensor] = []
        for layer in self.moe_layers:
            h, w = layer(h)
            weights_all.append(w)
        mean = self.head(h)
        return mean, weights_all


# ----------------------------
# Critic (plain MLP)
# ----------------------------
def build_mlp(in_dim: int, hidden_dims: List[int], out_dim: int, activation: nn.Module) -> nn.Sequential:
    layers: List[nn.Module] = [nn.Linear(in_dim, hidden_dims[0]), activation]
    for i in range(len(hidden_dims) - 1):
        layers += [nn.Linear(hidden_dims[i], hidden_dims[i + 1]), activation]
    layers += [nn.Linear(hidden_dims[-1], out_dim)]
    return nn.Sequential(*layers)


# ----------------------------
# Actor-Critic with MoE policy
# ----------------------------
class MoEActorCritic(nn.Module):
    is_recurrent = False

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        # MoE config
        moe_hidden_dim: int = 512,
        num_moe_layers: int = 3,
        num_experts: int = 4,
        k_top: int = 2,
        actor_hidden_dims: List[int] = (2048, 512, 512, 256),
        # Critic MLP
        critic_hidden_dims: List[int] = (512, 512, 256),
        # Misc
        activation: str = "gelu",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",  # 'scalar' or 'log'
        **kwargs,
    ):
        if kwargs:
            print("ActorCriticMoE.__init__ ignored unexpected args:", list(kwargs.keys()))
        super().__init__()

        act = resolve_nn_activation(activation)

        # Actor (MoE)
        self.actor = ActorMoE(
            obs_dim=num_actor_obs,
            num_actions=num_actions,
            d_hidden=moe_hidden_dim,
            num_layers=num_moe_layers,
            num_experts=num_experts,
            k_top=k_top,
            expert_hidden_dims=list(actor_hidden_dims),
            activation=act,
            use_input_proj=True,
        )

        # Critic (plain MLP)
        self.critic = build_mlp(num_critic_obs, list(critic_hidden_dims), 1, act)

        # Action noise params
        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError("noise_std_type must be 'scalar' or 'log'")

        # Distribution handle
        self.distribution = None
        Normal.set_default_validate_args(False)

    # ------------- API -------------
    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        return self.distribution.entropy().sum(dim=-1)

    def _policy_mean_and_weights(self, observations: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        mean, weights_all = self.actor(observations)
        return mean, weights_all

    def update_distribution(self, observations: torch.Tensor) -> None:
        mean, weights_all = self._policy_mean_and_weights(observations)
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        else:
            self.log_std = self.log_std.clamp(-20.0, 2.0)
            std = torch.exp(self.log_std).expand_as(mean)
        self.distribution = Normal(mean, std)
        self.weights_all = weights_all  # list of (B, E) for logging/balancing loss

    def act(self, observations: torch.Tensor, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
        mean, _ = self._policy_mean_and_weights(observations)
        return mean

    def evaluate(self, critic_observations: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.critic(critic_observations)

    def load_state_dict(self, state_dict, strict: bool = True):
        super().load_state_dict(state_dict, strict=strict)
        return True

    def balancing_loss(self, slack: float) -> torch.Tensor:
        """
        Encourage uniform expert usage per layer:
            L_balance = sum_l sum_e ( p_e^l * log p_e^l ), where p_e^l is batch-mean over weights.
        Returns 0 if update_distribution hasn't been called yet.
        """

        losses = []
        for w in self.weights_all:           # w: (B, E)
            p = w.mean(dim=0)                # (E,)
            E = p.numel()
            target = 1.0 / float(E)
            lower = (1.0 - slack) * target
            upper = (1.0 + slack) * target

            # use ReLU to ensure non-negative hinge
            hi = F.relu(p - upper)           # (E,)
            lo = F.relu(lower - p)           # (E,)
            layer_loss = (hi + lo).sum()

            layer_loss = layer_loss / float(E)
            losses.append(layer_loss)

        return sum(losses)