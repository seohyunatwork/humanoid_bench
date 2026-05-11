# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from dataclasses import MISSING
from typing import List, Sequence, Optional, Literal
from humanoid_isaac.robots.g1 import G1_HANDS_TRUNK_GROUP_CFG, G1_HAND_TRUNK_GROUP_CFG, G1_GROUP_CFG
from typing import Callable, Dict
# from humanoid_isaac.tasks.motion_tracking.config.g1.agents.mirror_func import mirror_g1_rhand_action, mirror_proprio

@configclass
class RslRlDistillationPulsePolicyCfg:
    """Configuration for the distillation student-teacher networks."""

    class_name: str = "CVAEStudentTeacher"
    """The policy class name. Default is StudentTeacher."""

    init_noise_std: float = MISSING
    """The initial noise standard deviation for the student policy."""

    noise_std_type: Literal["scalar", "log"] = "scalar"
    """The type of noise standard deviation for the policy. Default is scalar."""

    student_encoder_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the student encoder network."""
    
    student_embedding_dim: int = MISSING
    """Size of the latent embedding"""

    student_decoder_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the student encoder network."""

    # teacher_hidden_dims: list[int] = MISSING
    # """The hidden dimensions of the teacher network."""

    student_activation: str = MISSING
    """The activation function for the student networks."""
    
    # teacher_activation: str = MISSING
    # """The activation function for the teacher networks."""
    
    inference_dist: Literal["posterior", "prior"] = "posterior"
    """Distribution to sample action from. Default is posterior"""

@configclass
class RslRlDistillationPLTPolicyCfg:
    """Configuration for the distillation student-teacher networks."""

    class_name: str = "PLTStudentTeacher"
    """The policy class name. Default is StudentTeacher."""

    init_noise_std: float = MISSING
    """The initial noise standard deviation for the student policy."""

    noise_std_type: Literal["scalar", "log"] = "scalar"
    """The type of noise standard deviation for the policy. Default is scalar."""

    student_encoder_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the student encoder network."""

    student_decoder_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the student encoder network."""
    
    student_activation: str = MISSING
    """The activation function for the student networks."""
    
    fixed_log_std: float | None = None
    
    inference_dist: Literal["posterior", "prior"] = "posterior"
    """Distribution to sample action from. Default is posterior"""
    
    code_num: int = 1024             # codebook size
    
    num_quants: int = 8              # RVQ depth
    
    quantize_dropout: bool = True
    
    random_sampling: bool = False
    
    action_group_cfg: list[list[int]] = MISSING

@configclass
class RslRlDistillationDMPPriorPolicyCfg:
    """Configuration for the distillation student-teacher networks."""

    class_name: str = "DmpPolicy"
    """The policy class name. Default is StudentTeacher."""

    init_noise_std: float = MISSING
    """The initial noise standard deviation for the student policy."""

    noise_std_type: Literal["scalar", "log"] = "scalar"
    """The type of noise standard deviation for the policy. Default is scalar."""

    student_encoder_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the student encoder network."""
    
    student_embedding_dim: int = MISSING
    """Size of the latent embedding"""

    student_decoder_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the student encoder network."""

    prior_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the prior network."""

    student_activation: str = MISSING
    """The activation function for the student networks."""
    
    inference_dist: Literal["posterior", "prior"] = "posterior"
    """Distribution to sample action from. Default is posterior"""

    quantizer_type = "ResidualVQ"
    code_num: int = 1024
    levels: list[int] = [8, 5, 5, 5]
    num_quants: int = 8
    quantize_dropout: bool = True
    prior_layers: int = 1
    recon_loss_coef: float = 1.0
    vq_loss_coef: float = 1.0
    training_type: str = "distillation"
    action_horizon: int = 1
    
    action_group_cfg: list[list[int]] = MISSING
    task_keys_per_data: list[list[str]] = MISSING
    proprio_group_keys: list[list[str]] = MISSING
    
    wholebody : bool = False
    use_teacher : bool = False
    active_group_mask_per_data : list[list[int]] | None = None
    no_decouple : bool = False
    prior_per_dataset : bool = True
    encoder_per_group : bool = True


@configclass
class RslRlDistillationDMPPulsePriorPolicyCfg:
    """Configuration for the distillation student-teacher networks."""

    class_name: str = "DmpCvaePolicy"
    """The policy class name. Default is StudentTeacher."""

    init_noise_std: float = MISSING
    """The initial noise standard deviation for the student policy."""

    noise_std_type: Literal["scalar", "log"] = "scalar"
    """The type of noise standard deviation for the policy. Default is scalar."""

    student_encoder_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the student encoder network."""
    
    student_embedding_dim: int = MISSING
    """Size of the latent embedding"""

    student_decoder_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the student encoder network."""

    prior_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the prior network."""

    student_activation: str = MISSING
    """The activation function for the student networks."""
    
    
    inference_dist: Literal["posterior", "prior"] = "posterior"
    """Distribution to sample action from. Default is posterior"""

    quantizer_type = "ResidualVQ"
    code_num: int = 1024
    levels: list[int] = [8, 5, 5, 5]
    num_quants: int = 8
    quantize_dropout: bool = True
    prior_layers: int = 1
    recon_loss_coef: float = 1.0
    vq_loss_coef: float = 1.0
    training_type: str = "distillation"
    action_horizon: int = 1
    
    action_group_cfg: list[list[int]] = MISSING
    task_keys_per_data: list[list[str]] = MISSING
    proprio_group_keys: list[list[str]] = MISSING
    
    wholebody : bool = False
    use_teacher : bool = False
    prior_per_dataset: bool=False

@configclass
class RslRlDistillationPLTAlgorithmCfg:
    """Configuration for the distillation algorithm."""

    class_name: str = "PLTDistillation"
    """The algorithm class name. Default is Distillation."""

    num_learning_epochs: int = MISSING
    """The number of updates performed with each sample."""

    learning_rate: float = MISSING
    """The learning rate for the student policy."""

    mini_batch_size: int = MISSING
    max_grad_norm: float = MISSING
    refine_coef: float = MISSING
    commit_coef: bool = MISSING
    reg_coef: float = MISSING
    use_latent_regularize: bool = True
    use_teacher: bool = False

@configclass
class RslRlDistillationPulseAlgorithmCfg:
    """Configuration for the distillation algorithm."""

    class_name: str = "PulseDistillation"
    """The algorithm class name. Default is Distillation."""

    num_learning_epochs: int = MISSING
    """The number of updates performed with each sample."""

    learning_rate: float = MISSING
    """The learning rate for the student policy."""

    # gradient_length: int = MISSING
    # """The number of environment steps the gradient flows back."""
    mini_batch_size: int = MISSING
    max_grad_norm: float = MISSING
    kld_coef: float = MISSING
    kld_coef_min: float = MISSING
    kld_anneal: bool = True
    ar1_coef: float = MISSING
    use_teacher: bool = False
    kld_anneal_start: int = 1000
    kld_anneal_start: int = 2000


@configclass
class RslRlDMPPpoActorCriticCfg:
    """Configuration for the PPO actor-critic networks."""

    class_name: str = "DiscreteActorCriticWithDP3Enc"
    """The policy class name. Default is ActorCritic."""

    init_noise_std: float = MISSING
    """The initial noise standard deviation for the policy."""

    noise_std_type: Literal["scalar", "log"] = "scalar"
    """The type of noise standard deviation for the policy. Default is scalar."""

    actor_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the actor network."""

    critic_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the critic network."""

    activation: str = MISSING
    """The activation function for the actor and critic networks."""
    
    pcd_encoder_dims : list[int] = [64,128,256]
    
    pcd_embedding_dim : int = 64
    
    normalization_type : str = "none" # layernorm. batchnorm?

    actor_pcd_keys: list[str] = ["points", "command_points"]
    critic_pcd_keys: list[str] = ["critic_points", "critic_command_points"]

@configclass
class DMPPriorRunnerCfg(RslRlOnPolicyRunnerCfg):
    distill_type = "pulse"
    teacher_checkpoint = None
    student_rollout_start = 0
    student_policy_root_path = None
    student_policy_append_timestamp = True # TODO remove?
    """After how many iterations we begin to use student policy to rollout."""
    # 
    # --- top-level runner ---
    # modify this!
    num_steps_per_env = 32
    max_iterations = 10000000
    save_interval = 500
    experiment_name = "pulse_rl"
    empirical_normalization = True
    resume = False
    load_run = None
    load_checkpoint = None
    logger = "wandb"
    wandb_project = "humanoid_isaac_pulse_distillation"
    neptune_project = None
    run_name="DMPPrior"
    policy = RslRlDistillationDMPPriorPolicyCfg(
        init_noise_std= 0.001,
        student_encoder_hidden_dims=[1536, 1024, 512, 160],
        student_embedding_dim=32, # not used
        student_decoder_hidden_dims=[3096, 2048, 1024],
        # teacher_hidden_dims=[512, 256, 128],
        student_activation='silu',
        action_group_cfg=G1_HANDS_TRUNK_GROUP_CFG,
        proprio_group_keys = ["proprio_body", "proprio_hand"],
        task_keys_per_data=[
            ["task_body", "command_body"],
            ["task", "command"]
        ],
        active_group_mask_per_data = [
            # gid: 0=body, 1=hand
            [True,  False],  # dt=0: body task -> body only
            [True,  True ],  # dt=1: full task -> body+hand
        ]
    )
    
    algorithm = RslRlDistillationPulseAlgorithmCfg(
        class_name="DmpDistillation",
        num_learning_epochs=6,
        learning_rate=2e-5,
        mini_batch_size=16384,
        max_grad_norm=50,
        kld_coef=1.,
        kld_coef_min=1.,
        kld_anneal=False,
        ar1_coef=0.005
    )

@configclass
class DMPPulsePriorRunnerCfg(RslRlOnPolicyRunnerCfg):
    distill_type = "pulse"
    teacher_checkpoint = None
    student_rollout_start = 0
    student_policy_root_path = None
    student_policy_append_timestamp = True # TODO remove?
    """After how many iterations we begin to use student policy to rollout."""
    # 
    # --- top-level runner ---
    # modify this!
    num_steps_per_env = 32
    max_iterations = 10000000
    save_interval = 500
    experiment_name = "pulse_rl"
    empirical_normalization = True
    resume = False
    load_run = None
    load_checkpoint = None
    logger = "wandb"
    wandb_project = "humanoid_isaac_pulse_distillation"
    neptune_project = None
    run_name="DMPPulsePrior"
    

    policy = RslRlDistillationDMPPriorPolicyCfg(
        class_name="DmpCvaePolicy",
        init_noise_std= 0.001,
        student_encoder_hidden_dims=[3096, 2048, 1024],
        student_embedding_dim=32, # not used
        student_decoder_hidden_dims=[3096, 2048, 1024],
        # teacher_hidden_dims=[512, 256, 128],
        student_activation='silu',
        action_group_cfg=G1_HANDS_TRUNK_GROUP_CFG,
        proprio_group_keys = ["proprio_body", "proprio_hand"],
        task_keys_per_data=[
            ["task_body", "command_body"],
            ["task", "command"]
        ],
        active_group_mask_per_data = [
            # gid: 0=body, 1=hand
            [True,  False],  # dt=0: body task -> body only
            [True,  True ],  # dt=1: full task -> body+hand
        ],
        prior_per_dataset=True
    )
    
    algorithm = RslRlDistillationPulseAlgorithmCfg(
        class_name="DmpCvaeDistillation",
        num_learning_epochs=6,
        learning_rate=2e-5,
        mini_batch_size=16384,
        max_grad_norm=50,
        kld_coef=0.01,
        kld_coef_min=0.001,
        kld_anneal=True,
        ar1_coef=0.005
    )


@configclass
class DMPEachhandPriorRunnerCfg(RslRlOnPolicyRunnerCfg):
    distill_type = "pulse"
    teacher_checkpoint = None
    student_rollout_start = 0
    student_policy_root_path = None
    student_policy_append_timestamp = True # TODO remove?
    """After how many iterations we begin to use student policy to rollout."""
    # 
    # --- top-level runner ---
    # modify this!
    num_steps_per_env = 32
    max_iterations = 10000000
    save_interval = 500
    experiment_name = "pulse_rl"
    empirical_normalization = True
    resume = False
    load_run = None
    load_checkpoint = None
    logger = "wandb"
    wandb_project = "humanoid_isaac_pulse_distillation"
    neptune_project = None
    run_name="DMPPrior"
    policy = RslRlDistillationDMPPriorPolicyCfg(
        init_noise_std= 0.001,
        student_encoder_hidden_dims=[1536, 1024, 512, 160],
        student_embedding_dim=32, # not used
        student_decoder_hidden_dims=[3096, 2048, 1024],
        # teacher_hidden_dims=[512, 256, 128],
        student_activation='silu',
        action_group_cfg=G1_HAND_TRUNK_GROUP_CFG,
        proprio_group_keys = ["proprio_body", "proprio_lhand", "proprio_rhand"],
        task_keys_per_data=[
            ["task_body", "command_body"],
            ["task", "command"]
        ],
        active_group_mask_per_data = [
            # gid: 0=body, 1=hand
            [True,  False, False],  # dt=0: body task -> body only
            [True,  True , True ],  # dt=1: full task -> body+hand
        ]
    )
    
    algorithm = RslRlDistillationPulseAlgorithmCfg(
        class_name="DmpDistillation",
        num_learning_epochs=6,
        learning_rate=2e-5,
        mini_batch_size=16384,
        max_grad_norm=50,
        kld_coef=1.,
        kld_coef_min=1.,
        kld_anneal=False,
        ar1_coef=0.005
    )

@configclass
class DMPMirrorPriorRunnerCfg(RslRlOnPolicyRunnerCfg):
    distill_type = "pulse"
    teacher_checkpoint = None
    student_rollout_start = 0
    student_policy_root_path = None
    student_policy_append_timestamp = True # TODO remove?
    """After how many iterations we begin to use student policy to rollout."""
    # 
    # --- top-level runner ---
    # modify this!
    num_steps_per_env = 32
    max_iterations = 10000000
    save_interval = 500
    experiment_name = "pulse_rl"
    empirical_normalization = True
    resume = False
    load_run = None
    load_checkpoint = None
    logger = "wandb"
    wandb_project = "humanoid_isaac_pulse_distillation"
    neptune_project = None
    run_name="DMPPrior"
    policy = RslRlDistillationDMPPriorPolicyCfg(
        init_noise_std= 0.001,
        student_encoder_hidden_dims=[2048, 1024, 512, 512],
        student_embedding_dim=256,
        student_decoder_hidden_dims=[3096, 2048, 1024],
        student_activation='silu',
        action_group_cfg=G1_HAND_TRUNK_GROUP_CFG,
        proprio_group_keys = ["proprio_body", "proprio_lhand", "proprio_rhand"],
        task_keys_per_data=[
            ["task_body", "command_body"],
            ["task", "command"]
        ],
    )
    
    algorithm = RslRlDistillationPulseAlgorithmCfg(
        class_name="DmpDistillation",
        num_learning_epochs=6,
        learning_rate=2e-5,
        mini_batch_size=16384,
        max_grad_norm=50,
        kld_coef=0.01,
        kld_coef_min=0.001,
        kld_anneal=True,
        ar1_coef=0.005
    )

    # mirror_obs_func = {'proprio_body': None, 
    #                    'proprio_lhand': None, 
    #                    'proprio_rhand': None,
    #                    'task_body': None,
    #                    'command_body': None,
    #                    'task': None,
    #                    'command': None
    #                    }
    # action joint orders : 
    # LH : [31, 37, 41, 30, 36, 29, 35] / RH : [34, 40, 42, 32, 38, 33, 39]

    def __post_init__(self):
        super().__post_init__()
        self.policy.mirror_suffix = "_mirror"
        self.policy.mirror_action_func = "mirror_g1_rhand_action"
        self.policy.mirror_group_idx = [(1,2)]
        self.policy.prior_prop_mirror_func = "mirror_proprio"

@configclass
class DMPRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 25
    max_iterations = 50000
    save_interval = 500
    experiment_name = "g1_dmp"
    empirical_normalization = True
    # empirical_normalization = False
    
    policy = RslRlDMPPpoActorCriticCfg(
        # actor_hidden_dims=[2048, 2048, 1024, 1024, 512, 512],
        # critic_hidden_dims=[2048, 2048, 1024, 1024, 512, 512],
        actor_hidden_dims=[1024, 1024, 512, 512],
        critic_hidden_dims=[1024, 1024, 512, 512],
        activation="silu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="DAggerPPO",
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
    wandb_project = "humanoid_isaac_dmp"
        
    motion_completion_threshold = 0.7
    distillation_decay_step = 1000
    n_action_tokens = 1
    distillation_coef_init = 0.1
    traj_gen_ratio_step = 0.1
    ignore_gen_traj_ckpt = False
    min_gen_traj_start = 4500
    disable_rl = False
    
    use_extra = False # this makes no decay / steady teacher guidance on ungenerated trajs (motions)
    # decay_schedule="linear"
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.use_teacher = False
        self.algorithm.residual_decay_weight = 0.7

@configclass
class DMPPulseRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 25
    max_iterations = 50000
    save_interval = 500
    experiment_name = "g1_dmp"
    empirical_normalization = True
    # empirical_normalization = False
    
    policy = RslRlDMPPpoActorCriticCfg(
        class_name = "ActorCriticWithDP3Enc",
        # actor_hidden_dims=[2048, 2048, 1024, 1024, 512, 512],
        # critic_hidden_dims=[2048, 2048, 1024, 1024, 512, 512],
        actor_hidden_dims=[1024, 1024, 512, 512],
        critic_hidden_dims=[1024, 1024, 512, 512],
        activation="silu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="DAggerPPO",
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
    wandb_project = "humanoid_isaac_dmp"
        
    motion_completion_threshold = 0.7
    distillation_decay_step = 1000
    n_action_tokens = 1
    distillation_coef_init = 0.1
    traj_gen_ratio_step = 0.1
    disable_rl = False
    
    use_extra = False # this makes no decay / steady teacher guidance on ungenerated trajs (motions)
    # decay_schedule="linear"
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.use_teacher = False
        self.algorithm.residual_decay_weight = 0.7


# @configclass
# class DMPRunnerCfg(RslRlOnPolicyRunnerCfg):
#     num_steps_per_env = 25
#     max_iterations = 50000
#     save_interval = 500
#     experiment_name = "g1_dmp"
#     empirical_normalization = True
#     # empirical_normalization = False
    
#     policy = RslRlDMPPpoActorCriticCfg(
#         # actor_hidden_dims=[2048, 2048, 1024, 1024, 512, 512],
#         # critic_hidden_dims=[2048, 2048, 1024, 1024, 512, 512],
#         actor_hidden_dims=[1024, 1024, 512, 512],
#         critic_hidden_dims=[1024, 1024, 512, 512],
#         activation="silu",
#     )
#     algorithm = RslRlPpoAlgorithmCfg(
#         class_name="DAggerPPO",
#         value_loss_coef=1.0,
#         use_clipped_value_loss=True,
#         clip_param=0.2,
#         entropy_coef=0.005,
#         num_learning_epochs=5,
#         num_mini_batches=4,
#         learning_rate=1.0e-3,
#         schedule="adaptive",
#         gamma=0.99,
#         lam=0.95,
#         desired_kl=0.01,
#         max_grad_norm=1.0,
#     )
#     logger = "wandb"
#     wandb_project = "humanoid_isaac_dmp"
        
#     motion_completion_threshold = 0.7
#     distillation_decay_step = 1000
#     n_action_tokens = 1
#     distillation_coef_init = 0.1
#     traj_gen_ratio_step = 0.1
#     disable_rl = False
    
#     use_extra = False # this makes no decay / steady teacher guidance on ungenerated trajs (motions)
#     # decay_schedule="linear"
#     def __post_init__(self):
#         super().__post_init__()
#         self.algorithm.use_teacher = False

@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 25
    max_iterations = 50000
    save_interval = 500
    experiment_name = "g1_dmp"
    empirical_normalization = True
    # empirical_normalization = False
    
    policy = RslRlDMPPpoActorCriticCfg(
        # actor_hidden_dims=[2048, 2048, 1024, 1024, 512, 512],
        # critic_hidden_dims=[2048, 2048, 1024, 1024, 512, 512],
        class_name="ActorCriticWithDP3Enc",
        init_noise_std=1.0,
        actor_hidden_dims=[1024, 1024, 512, 512],
        critic_hidden_dims=[1024, 1024, 512, 512],
        activation="silu",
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
    wandb_project = "humanoid_isaac_dmp"
        
    motion_completion_threshold = 0.7
    distillation_decay_step = 1000
    n_action_tokens = 1
    distillation_coef_init = 0.1
    traj_gen_ratio_step = 0.1
    disable_rl = False
    
    use_extra = False # this makes no decay / steady teacher guidance on ungenerated trajs (motions)
    # decay_schedule="linear"


@configclass
class PulsePriorRunnerCfg(RslRlOnPolicyRunnerCfg):
    distill_type = "pulse" # TODO remove
    teacher_checkpoint = None
    student_rollout_start = 0
    student_policy_root_path = None
    student_policy_append_timestamp = True # TODO remove?
    """After how many iterations we begin to use student policy to rollout."""
    # 
    # --- top-level runner ---
    # modify this!
    num_steps_per_env = 32
    max_iterations = 10000000
    save_interval = 500
    experiment_name = "dexamass_pulse"
    empirical_normalization = True
    resume = False
    load_run = None
    load_checkpoint = None
    logger = "wandb"
    wandb_project = "humanoid_isaac_dexamass_pulse_distillation"
    neptune_project = None
    run_name="DexAMASSPulsePrior"
    policy = RslRlDistillationPulsePolicyCfg(
        init_noise_std= 0.001,
        # student_encoder_hidden_dims=[2048, 1536, 1024, 512, 160],
        # student_embedding_dim=32,
        student_encoder_hidden_dims=[2048, 1024, 512, 512],
        student_embedding_dim=256,
        student_decoder_hidden_dims=[3096, 2048, 1024],
        # student_decoder_hidden_dims=[3096, 2048, 1024],
        # teacher_hidden_dims=[1024, 1024, 512, 512], # TODO read this automatically
        # teacher_hidden_dims=[512, 256, 128],
        student_activation='silu',
        # teacher_activation='elu'
    )
    
    algorithm = RslRlDistillationPulseAlgorithmCfg(
        class_name="PulseDistillation",
        num_learning_epochs=6,
        learning_rate=2e-5,
        mini_batch_size=16384,
        max_grad_norm=50,
        kld_coef=0.01,
        kld_coef_min=0.001,
        kld_anneal=True,
        ar1_coef=0.005
    )
    
@configclass
class PltPriorRunnerCfg(RslRlOnPolicyRunnerCfg):
    distill_type = "pulse" # TODO remove
    teacher_checkpoint = None
    student_rollout_start = 0
    student_policy_root_path = None
    student_policy_append_timestamp = True # TODO remove?
    """After how many iterations we begin to use student policy to rollout."""
    # 
    # --- top-level runner ---
    # modify this!
    num_steps_per_env = 32
    max_iterations = 10000000
    save_interval = 500
    experiment_name = "dexamass_plt"
    empirical_normalization = True
    resume = False
    load_run = None
    load_checkpoint = None
    logger = "wandb"
    wandb_project = "humanoid_isaac_dexamass_plt_distillation"
    neptune_project = None
    run_name="DexAMASSPltPrior"
    policy = RslRlDistillationPLTPolicyCfg(
        init_noise_std= 0.001,
        student_encoder_hidden_dims=[1024, 1024, 512, 64],
        student_decoder_hidden_dims=[1024, 1024, 512],
        student_activation='silu',
        code_num=1024,
        num_quants=8,
        quantize_dropout=True,
        random_sampling=False,
        action_group_cfg=G1_GROUP_CFG
    )
    
    algorithm = RslRlDistillationPLTAlgorithmCfg(
        num_learning_epochs=6,
        learning_rate=2e-5,
        mini_batch_size=16384,
        max_grad_norm=50,
        reg_coef=0.05,
        commit_coef=1.0,
        refine_coef=0.1,
    )

@configclass
class RslRlPpoCustomActorCriticCfg(RslRlPpoActorCriticCfg):
    """Configuration for the PPO actor-critic networks."""

    class_name: str = "ActorCriticCustom"
    """The policy class name. Default is ActorCritic."""

    fixed_noise_std: bool = False
    
    pcd_encoder_dims : list[int] = [64,128,256]
    
    pcd_embedding_dim : int = 64
    
    normalization_type : str = "none" # layernorm. batchnorm?


@configclass
class PulseDownstreamRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 25
    max_iterations = 50000
    save_interval = 500
    experiment_name = "g1_dexamass_downstream"
    empirical_normalization = True
    policy = RslRlPpoCustomActorCriticCfg(
        class_name= "ActorCriticWithDP3Enc",
        init_noise_std=0.37,
        noise_std_type='scalar',
        fixed_noise_std=True,
        actor_hidden_dims=[1024, 1024, 512],
        critic_hidden_dims=[1024, 1024, 512],
        activation="silu",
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
    logger = 'wandb'
    wandb_project = "humanoid_isaac_dexamass_pulse"
    run_name = "pulse"

@configclass
class PLTDownstreamRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 25
    max_iterations = 50000
    save_interval = 500
    experiment_name = "g1_dexamass_downstream"
    empirical_normalization = True
    policy = RslRlPpoCustomActorCriticCfg(
        class_name="DiscreteActorCriticWithDP3Enc",
        init_noise_std=1.0,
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
    logger = 'wandb'
    wandb_project = "humanoid_isaac_dexamass_plt"
    run_name = "plt"