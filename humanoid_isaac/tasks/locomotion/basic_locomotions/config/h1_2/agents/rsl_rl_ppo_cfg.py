# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from dataclasses import MISSING
from typing import List, Sequence, Optional

@configclass
class RslRlPpoMoEActorCriticCfg(RslRlPpoActorCriticCfg):
    class_name: str = "ActorCriticMoE"
    num_experts: int = MISSING
    use_moe_actor: bool = True
    use_moe_critic: bool = False
    router_hidden_dims: list[int] = []   # shared for actor/critic by default
    actor_router_hidden_dims: list[int] | None = None
    critic_router_hidden_dims: list[int] | None = None
# @configclass
# class RslRlPpoMoEActorCriticCfg(RslRlPpoActorCriticCfg):
#     class_name: str = "MoEActorCritic"
#     num_experts: int = MISSING
#     num_moe_layers: int = MISSING
#     moe_hidden_dim: int = MISSING
#     k_top: int = MISSING

# @configclass
# class RslRlPpoMoEAlgorithmCfg(RslRlPpoAlgorithmCfg):
#     class_name: str = "PPOMoE"
#     balancing_coef: float = MISSING
#     balance_slack: float = MISSING
    
@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 25
    max_iterations = 100000
    save_interval = 500
    experiment_name = "h1-2_run"
    empirical_normalization = True
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[1024, 1024, 512],
        critic_hidden_dims=[1024, 1024, 512],
        # actor_hidden_dims=[1024, 1024, 512, 512],
        # critic_hidden_dims=[1024, 1024, 512, 512],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
    logger = "wandb"
    wandb_project = "humanoid_isaac_run"
    
@configclass
class PPOMoERunnerCfg(PPORunnerCfg):
    experiment_name = "h1-2_track_flat_moe"
    policy = RslRlPpoMoEActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        num_experts=6,
        activation="elu",
    )