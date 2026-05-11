# Copyright (c) 2021-2025, ETH Zurich and NVIDIA
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal
from collections import OrderedDict
from rsl_rl.utils import resolve_nn_activation
from torch.func import functional_call, vmap, stack_module_state

def mlp(
    in_dim: int,
    hidden_dims: list[int],
    out_dim: int,
    activation: nn.Module,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = in_dim
    for h in hidden_dims:
        layers += [nn.Linear(last, h), activation]
        last = h
    layers += [nn.Linear(last, out_dim)]
    return nn.Sequential(*layers)


class SoftRouter(nn.Module):
    """Soft router: softmax over experts.
    If router_hidden_dims == [], it reduces to a single Linear(in_dim -> num_experts).
    Otherwise builds an MLP: in -> hidden... -> num_experts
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
        if router_hidden_dims is None:
            self.net = nn.Linear(in_dim, num_experts)
        else:
            self.net = mlp(in_dim, router_hidden_dims, num_experts, activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, D] -> logits: [B, E] -> weights: [B, E]
        logits = self.net(x)
        return torch.softmax(logits, dim=-1)


class BigSoftMoE(nn.Module):
    """Big MoE: each expert is a full MLP (the original trunk).
    Forward: y = sum_e w_e(x) * f_e(x)
    """
    class _InFeatureProxy:
        def __init__(self, in_features: int):
            self.in_features = in_features
    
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
        self.in_dim = in_dim
        self.num_experts = num_experts
        # Experts
        self.experts = nn.ModuleList([
            mlp(in_dim, hidden_dims, out_dim, activation) for _ in range(num_experts)
        ])
        # self._ref_expert = mlp(in_dim, hidden_dims, out_dim, activation)
        # Router
        self.router = SoftRouter(
            in_dim=in_dim,
            num_experts=num_experts,
            activation=activation,
            router_hidden_dims=router_hidden_dims,
        )

    def __getitem__(self, idx: int):
        if idx == 0:
            return BigSoftMoE._InFeatureProxy(self.in_dim)
        raise IndexError
    # def _experts_forward_batched(self, x: torch.Tensor) -> torch.Tensor:
    #     """
    #     x: [B, Din]
    #     return: [E, B, Dout]
    #     """
    #     params_batched, buffers_batched = stack_module_state(self.experts)  # pytree with leading dim E

    #     def single_expert_apply(params_e, buffers_e, x_in):
    #         # torch.func.functional_call은 params+buffers를 합친 dict를 받음
    #         params_and_buffers = {**params_e, **buffers_e}
    #         return functional_call(self._ref_expert, params_and_buffers, (x_in,))

    #     outs = vmap(single_expert_apply, in_dims=(0, 0, None))(params_batched, buffers_batched, x)
    #     return outs

    # def forward(self, x: torch.Tensor) -> torch.Tensor:
    #     """
    #     x: [B, Din]
    #     y = sum_e w_e(x) * f_e(x)
    #     """
    #     # router [B, E]
    #     weights = self.router(x)
    #     # expert [E, B, Dout] -> [B, E, Dout]
    #     outs_e = self._experts_forward_batched(x).transpose(0, 1)
    #     # [B, E, 1] * [B, E, Dout] -> [B, Dout]
    #     y = torch.sum(weights.unsqueeze(-1) * outs_e, dim=1)
    #     return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, Din]
        # weights: [B, E]
        weights = self.router(x)  # softmax
        # expert outputs: list of [B, Dout] -> stack -> [B, E, Dout]
        outs = torch.stack([expert(x) for expert in self.experts], dim=1)
        # weighted sum over experts: (B, E, 1) * (B, E, Dout) -> sum_E -> (B, Dout)
        y = torch.sum(weights.unsqueeze(-1) * outs, dim=1)
        return y


class ActorCriticMoE(nn.Module):
    is_recurrent = False

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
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
        router_hidden_dims: list[int] = [],   # shared for actor/critic by default
        actor_router_hidden_dims: list[int] | None = None,
        critic_router_hidden_dims: list[int] | None = None,
        fixed_noise_std: bool = False,
        small_gain_value: float | None = 1e-5,
        **kwargs,
    ):
        if kwargs:
            print(
                "ActorCriticMoE.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()

        act = resolve_nn_activation(activation)

        # Router dims per head (fallback to shared)
        actor_rhd = tuple(router_hidden_dims if actor_router_hidden_dims is None else actor_router_hidden_dims)
        critic_rhd = tuple(router_hidden_dims if critic_router_hidden_dims is None else critic_router_hidden_dims)

        # === Actor ===
        if use_moe_actor:
            self.actor = BigSoftMoE(
                in_dim=num_actor_obs,
                hidden_dims=tuple(actor_hidden_dims),
                out_dim=num_actions,
                num_experts=num_experts,
                activation=act,
                router_hidden_dims=actor_rhd,
            )
        else:
            self.actor = mlp(num_actor_obs, actor_hidden_dims, num_actions, act)

        # === Critic ===
        if use_moe_critic:
            self.critic = BigSoftMoE(
                in_dim=num_critic_obs,
                hidden_dims=tuple(critic_hidden_dims),
                out_dim=1,
                num_experts=num_experts,
                activation=act,
                router_hidden_dims=critic_rhd,
            )
        else:
            self.critic = mlp(num_critic_obs, critic_hidden_dims, 1, act)

        print(f"Actor: {'BigSoftMoE' if use_moe_actor else 'MLP'}")
        print(self.actor)
        print(f"Critic: {'BigSoftMoE' if use_moe_critic else 'MLP'}")
        print(self.critic)

        # === Action noise (same as 원본) ===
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
            raise ValueError(
                f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'"
            )

        # Distribution cache
        self.distribution = None
        Normal.set_default_validate_args(False)

        if small_gain_value is not None:
            def init_last_linear(module: nn.Module):
                last_linear = None
                for m in module.modules():
                    if isinstance(m, nn.Linear):
                        last_linear = m
                if last_linear is not None:
                    nn.init.xavier_uniform_(last_linear.weight, gain=small_gain_value)
                    nn.init.zeros_(last_linear.bias)

            if isinstance(self.actor, BigSoftMoE):
                for expert in self.actor.experts:
                    init_last_linear(expert)
            else:
                init_last_linear(self.actor)


    # ---- API 동일 ----
    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observations: torch.Tensor):
        # mean from (MoE or MLP) actor
        mean = self.actor(observations)
        # std handling
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        elif self.noise_std_type == "log":
            log_std_clamped = self.log_std.clamp(-20., 2.)
            std = log_std_clamped.exp().expand_as(mean)
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")
        self.distribution = Normal(mean, std)

    def act(self, observations: torch.Tensor, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions: torch.Tensor):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations: torch.Tensor):
        return self.actor(observations)

    def evaluate(self, critic_observations: torch.Tensor, **kwargs):
        return self.critic(critic_observations)

    def load_state_dict(self, state_dict, strict: bool = True):
        if not isinstance(state_dict, dict):
            raise TypeError(f"state_dict must be a dict, got {type(state_dict)}")

        has_student = any(k.startswith("student.") for k in state_dict.keys())
        if not has_student:
            # return super().load_state_dict(state_dict, strict=strict)
            return super().load_state_dict({key: val for key,val in state_dict.items() if 'critic' not in key}, strict=False)
        
        new_sd = OrderedDict()
        for k, v in state_dict.items():
            if k.startswith("student."):
                k = "actor." + k[len("student."):]
                new_sd[k] = v
        super().load_state_dict(new_sd, strict=False)
        return False
    # def load_state_dict(self, state_dict, strict=True):
    #     # temporary
    #     super().load_state_dict({k:v for k,v in state_dict.items() if '_ref' not in k and 'std' not in k}, strict=False)
    #     # super().load_state_dict(state_dict, strict=strict)
    #     return True

    # def load_state_dict(self, state_dict, strict=True):
    #     # temporary
    #     super().load_state_dict({k:v for k,v in state_dict.items() if '_ref' not in k}, strict=strict)
        
        
    #     # super().load_state_dict(state_dict, strict=strict)
    #     return True
    


# import os
# import matplotlib.pyplot as plt
# from types import MethodType

# # 한 그래프에 사용할 샘플 개수
# _ROUTER_PLOT_N = 1000

# def _patched_act_inference(self: ActorCriticMoE, observations: torch.Tensor):
#     """
#     원래 act_inference와 동일하게 mean을 반환하되,
#     n_envs == 1 (즉, observations.shape == [1, obs_dim])일 때
#     router가 내는 weight를 매 호출마다 기록했다가
#     1000개 쌓이면 /tmp/graphs_{k}.png로 플롯을 저장.
#     """
#     # --- 원래 기능: actor 출력 반환 ---
#     out = self.actor(observations)

#     # --- MoE가 아니거나 batch size가 1이 아니면 아무 것도 안 함 ---
#     if not isinstance(self.actor, BigSoftMoE):
#         return out

#     if observations.ndim != 2 or observations.shape[0] != 1:
#         return out

#     # --- 라우터 weight 추출 ---
#     with torch.no_grad():
#         # [1, E] -> [E]
#         weights = self.actor.router(observations)[0].detach().cpu()

#     return out, weights

# # === 몽키패치 적용 ===
# ActorCriticMoE.act_inference = _patched_act_inference