# Copyright (c) 2021-2025, ETH Zurich and NVIDIA
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal

from rsl_rl.utils import resolve_nn_activation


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
    If router_hidden_dims is None -> Linear(in_dim -> num_experts)
    Else -> MLP(in -> hidden... -> num_experts)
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
            self.net = mlp(in_dim, list(router_hidden_dims), num_experts, activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.net(x)  # [B, E]
        return torch.softmax(logits, dim=-1)


class BigSoftMoE(nn.Module):
    """Big MoE: each expert is a full MLP trunk.
    y = sum_e w_e(x) * f_e(x)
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

        self.experts = nn.ModuleList(
            [mlp(in_dim, list(hidden_dims), out_dim, activation) for _ in range(num_experts)]
        )

        self.router = SoftRouter(
            in_dim=in_dim,
            num_experts=num_experts,
            activation=activation,
            router_hidden_dims=router_hidden_dims,
        )

    def __getitem__(self, idx: int):
        # Some codebases expect actor[0].in_features style access
        if idx == 0:
            return BigSoftMoE._InFeatureProxy(self.in_dim)
        raise IndexError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.router(x)  # [B, E]
        outs = torch.stack([expert(x) for expert in self.experts], dim=1)  # [B, E, Dout]
        y = torch.sum(weights.unsqueeze(-1) * outs, dim=1)  # [B, Dout]
        return y


class ActorDistillMoE(nn.Module):
    """Distillation-only module: student actor (+ optional action distribution helpers) and teacher hook.

    - Student: self.student
    - Teacher: self.teacher (must be injected by upstream code)
    - No critic

    Load behavior:
    - RL checkpoint: expects keys like "actor.*" -> loads into teacher only (mapped by stripping "actor.")
    - Distillation checkpoint: expects keys like "student.*" (and optionally teacher-related flags) -> loads into self
    """

    is_recurrent = False  # keep API compatibility if runner checks it

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,  # not used here
        num_actions: int,
        actor_hidden_dims: list[int] = [256, 256, 256],
        critic_hidden_dims: list[int] = [],  # not used here
        activation: str = "elu",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",  # "scalar" or "log"
        fixed_noise_std: bool = False,
        small_gain_value: float | None = 1e-5,
        # Student MoE params
        num_experts: int = 4,
        use_moe_student: bool = True,
        router_hidden_dims: list[int] = [],
        student_router_hidden_dims: list[int] | None = None,
        **kwargs,
    ):
        if kwargs:
            print(
                "ActorDistillMoE.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()

        act = resolve_nn_activation(activation)

        # router dims (fallback)
        rhd = list(router_hidden_dims if student_router_hidden_dims is None else student_router_hidden_dims)

        # === Student actor ===
        if use_moe_student:
            self.student = BigSoftMoE(
                in_dim=num_actor_obs,
                hidden_dims=list(actor_hidden_dims),
                out_dim=num_actions,
                num_experts=num_experts,
                activation=act,
                router_hidden_dims=rhd,
            )
        else:
            self.student = mlp(num_actor_obs, actor_hidden_dims, num_actions, act)

        print(f"Student: {'BigSoftMoE' if use_moe_student else 'MLP'}")
        print(self.student)

        # === Teacher is injected externally ===
        # Upstream should set: self.teacher = <nn.Module>
        self.teacher = None
        self.loaded_teacher = False
        self.teacher_recurrent = False  # keep for compatibility; not used here

        # === Optional action noise distribution helpers (if you still need sampling API) ===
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

        self.distribution = None
        Normal.set_default_validate_args(False)

        # small-gain init on student's last linear (matches your prior pattern)
        if small_gain_value is not None:
            def init_last_linear(module: nn.Module):
                last_linear = None
                for m in module.modules():
                    if isinstance(m, nn.Linear):
                        last_linear = m
                if last_linear is not None:
                    nn.init.xavier_uniform_(last_linear.weight, gain=small_gain_value)
                    nn.init.zeros_(last_linear.bias)

            if isinstance(self.student, BigSoftMoE):
                for expert in self.student.experts:
                    init_last_linear(expert)
            else:
                init_last_linear(self.student)

    # ---- API helpers (optional; keep if runner expects these) ----
    def reset(self, dones=None, hidden_states=None):
        pass

    def get_hidden_states(self):
        return None

    def detach_hidden_states(self, dones=None):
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
        mean = self.student(observations)
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        elif self.noise_std_type == "log":
            log_std_clamped = self.log_std.clamp(-20.0, 2.0)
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
        return self.student(observations)

    # ---- Distillation API you requested ----
    def evaluate(self, teacher_observations: torch.Tensor):
        if self.teacher is None:
            raise RuntimeError(
                "Teacher is not set. Inject teacher module via `model.teacher = teacher_actor` before calling evaluate()."
            )
        with torch.no_grad():
            actions = self.teacher(teacher_observations)
        return actions

    def load_state_dict(self, state_dict, strict: bool = True):
        """Load the parameters of the student and teacher networks.

        Args:
            state_dict (dict): State dictionary of the model.
            strict (bool): Whether to strictly enforce that the keys in state_dict match the keys returned by this
                           module's state_dict() function.

        Returns:
            bool: Whether this training resumes a previous training. This flag is used by the `load()` function of
                  `OnPolicyRunner` to determine how to load further parameters.
        """
        if self.teacher is None:
            # we can still load student-only checkpoints, but RL->teacher load needs teacher
            # Keep error only when we actually need teacher load path.
            pass

        # RL checkpoint path: contains "actor.*" keys (original training)
        if any("actor" in key for key in state_dict.keys()):
            if self.teacher is None:
                raise RuntimeError(
                    "state_dict looks like an RL checkpoint (contains 'actor.*'), but teacher is not set."
                )

            teacher_state_dict = {}
            for key, value in state_dict.items():
                if "actor." in key:
                    teacher_state_dict[key.replace("actor.", "")] = value

            self.teacher.load_state_dict(teacher_state_dict, strict=strict)

            if self.is_recurrent and self.teacher_recurrent:
                raise NotImplementedError("Loading recurrent memory for the teacher is not implemented yet")

            self.loaded_teacher = True
            self.teacher.eval()
            return False

        # Distillation checkpoint path: contains "student.*" keys
        elif any("student" in key for key in state_dict.keys()):
            super().load_state_dict(state_dict, strict=False)
            self.loaded_teacher = True  # matches your original behavior
            if self.teacher is not None:
                self.teacher.eval()
            return True

        else:
            raise ValueError("state_dict does not contain student or teacher parameters")
