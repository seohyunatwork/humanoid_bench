# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical

from rsl_rl.utils import resolve_nn_activation


class DiscreteActorCritic(nn.Module):
    """Discrete / Multi-Discrete policy & critic for rsl_rl PPO.

    액션 스펙:
      - 단일 Discrete: int (예: 5)
      - Multi-Discrete: list[int] (예: [3, 4, 2])
      - set 단일원소 리스트: list[set] (예: [{1024}, {1024}, ...])  # 너의 현재 형태

    반환 형태:
      - act(): LongTensor [B, num_branches] (단일 Discrete면 [B, 1])
      - get_actions_log_prob(actions): 각 branch log_prob의 합 [B]
      - entropy: 각 branch entropy의 합 [B]
    """
    is_recurrent = False
    discrete_action = True

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions,  # int | list[int] | list[set({n})]
        actor_hidden_dims: list[int] = [256, 256, 256],
        critic_hidden_dims: list[int] = [256, 256, 256],
        activation: str = "elu",
        **kwargs,
    ):
        if kwargs:
            print(
                "DiscreteActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()
        activation = resolve_nn_activation(activation)

        # ---- normalize action spec ----
        self.branch_sizes = self._normalize_action_spec(num_actions)
        self.num_branches = len(self.branch_sizes)

        # ---- shared actor torso ----
        a_layers: list[nn.Module] = [nn.Linear(num_actor_obs, actor_hidden_dims[0]), activation]
        for i in range(len(actor_hidden_dims) - 1):
            a_layers += [nn.Linear(actor_hidden_dims[i], actor_hidden_dims[i + 1]), activation]
        self.actor_torso = nn.Sequential(*a_layers)

        # 각 branch마다 logits head
        self.actor_heads = nn.ModuleList(
            [nn.Linear(actor_hidden_dims[-1], n) for n in self.branch_sizes]
        )

        # ---- critic ----
        c_layers: list[nn.Module] = [nn.Linear(num_critic_obs, critic_hidden_dims[0]), activation]
        for i in range(len(critic_hidden_dims) - 1):
            c_layers += [nn.Linear(critic_hidden_dims[i], critic_hidden_dims[i + 1]), activation]
        c_layers += [nn.Linear(critic_hidden_dims[-1], 1)]
        self.critic = nn.Sequential(*c_layers)

        # populated in update_distribution
        self.distributions: list[Categorical] | None = None
        self.logits_split = [next(iter(action_shape)) for action_shape in num_actions]
        print(f"[Discrete] branches: {self.branch_sizes} (num_branches={self.num_branches})")
        print(f"[Discrete] Actor torso: {self.actor_torso}")
        print(f"[Discrete] Actor heads: {[h.out_features for h in self.actor_heads]}")
        print(f"[Discrete] Critic MLP: {self.critic}")

    # ---- utils ----
    @staticmethod
    def _normalize_action_spec(num_actions):
        # int -> [int]
        if isinstance(num_actions, int):
            return [num_actions]
        # list[set] with singletons -> list[int]
        if isinstance(num_actions, (list, tuple)) and all(isinstance(s, set) and len(s) == 1 for s in num_actions):
            return [next(iter(s)) for s in num_actions]
        # list[int]
        if isinstance(num_actions, (list, tuple)) and all(isinstance(n, int) for n in num_actions):
            return list(num_actions)
        raise ValueError(f"Unsupported num_actions format: {num_actions!r}")

    # ---- API compatible with rsl_rl PPO ----
    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    def update_distribution(self, observations: torch.Tensor):
        """Builds per-branch Categorical distributions from logits."""
        feat = self.actor_torso(observations)  # [B, H]
        dists, logits = [], []
        for head in self.actor_heads:
            logit = head(feat)  # [B, n_i]
            dists.append(Categorical(logits=logit))
            logits.append(logit)
        self.distributions = dists
        self.logits = logits

    @property
    def entropy(self):
        # sum entropies across branches
        ents = [d.entropy() for d in self.distributions]  # list of [B]
        return torch.stack(ents, dim=-1).sum(dim=-1)      # [B]

    @property
    def action_std(self) -> torch.Tensor:
        """Surrogate"""
        return self.entropy

    @property
    def action_logits_flat(self) -> torch.Tensor:
        """[B, sum(n_i)] — 브랜치 로짓 concat (KL/스토리지 저장용)."""
        return torch.cat(self.logits, dim=-1)

    def act(self, observations: torch.Tensor, **kwargs) -> torch.Tensor:
        """Sample discrete actions. Returns LongTensor [B, num_branches]."""
        self.update_distribution(observations)
        assert self.distributions is not None
        samples = [d.sample() for d in self.distributions]      # list of [B]
        
        actions = torch.stack(samples, dim=-1)                  # [B, num_branches]
        return actions

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        """Sum of log probs across branches. actions: [B, num_branches] (Long)."""
        assert self.distributions is not None
        if actions.ndim == 1 and self.num_branches == 1:
            actions = actions.unsqueeze(-1)
        assert actions.shape[-1] == self.num_branches, f"Expected {self.num_branches} branches, got {actions.shape[-1]}"
        logps = []
        for b, d in enumerate(self.distributions):
            logps.append(d.log_prob(actions[..., b]))  # [B]
        return torch.stack(logps, dim=-1).sum(dim=-1)  # [B]

    def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
        """Greedy actions (argmax over logits). Returns LongTensor [B, num_branches]."""
        feat = self.actor_torso(observations)
        greedy = [head(feat).argmax(dim=-1) for head in self.actor_heads]  # list of [B]
        return torch.stack(greedy, dim=-1)

    def evaluate(self, critic_observations: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.critic(critic_observations)

    def load_state_dict(self, state_dict, strict=True):
        super().load_state_dict(state_dict, strict=strict)
        return True
    
    # def get_teacher_actions(self, privileged_obs: torch.Tensor, **kwargs):
    #     if not hasattr(self, 'teacher_residual'):
    #         with torch.no_grad():
    #             return self.teacher(privileged_obs)
    #     else:
    #         assert type(privileged_obs) == list, "Residual needs list of observations"
    #         with torch.no_grad():
    #             return self.teacher(privileged_obs[0]) + self.teacher_residual(privileged_obs[1])
    