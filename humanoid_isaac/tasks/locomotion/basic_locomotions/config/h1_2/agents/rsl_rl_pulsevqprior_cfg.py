# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

@configclass
class RslRlPpoCustomActorCriticCfg(RslRlPpoActorCriticCfg):
    """Configuration for the PPO actor-critic networks."""

    class_name: str = "ActorCriticCustom"
    """The policy class name. Default is ActorCritic."""

    fixed_noise_std: bool = False

@configclass
class PulseVQPriorRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 25
    max_iterations = 50000
    save_interval = 500
    experiment_name = "g1_run"
    # empirical_normalization = True
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        class_name="DiscreteActorCritic",
        init_noise_std=1.0,
        noise_std_type='scalar',
        actor_hidden_dims=[1024, 1024, 512],
        critic_hidden_dims=[1024, 1024, 512],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPOCustom",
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