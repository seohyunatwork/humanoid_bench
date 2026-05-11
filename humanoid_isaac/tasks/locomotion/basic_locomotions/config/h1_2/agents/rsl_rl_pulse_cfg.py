# my_project/cfgs/ppo_runner_cfg.py
# SPDX-License-Identifier: BSD-3-Clause
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg

from dataclasses import MISSING
from typing import Literal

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

    teacher_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the teacher network."""

    student_activation: str = MISSING
    """The activation function for the student networks."""
    
    teacher_activation: str = MISSING
    """The activation function for the teacher networks."""
    
    inference_dist: Literal["posterior", "prior"] = "posterior"
    """Distribution to sample action from. Default is posterior"""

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
    mini_batch_size: int = MISSING,
    max_grad_norm: float = MISSING,
    kld_coef: float = MISSING,
    kld_coef_min: float = MISSING,
    kld_anneal: bool = True,
    ar1_coef: float = MISSING,


@configclass
# class PulseRunnerCfg(StudentPolicyTrainerCfg):
class PulseRunnerCfg(RslRlOnPolicyRunnerCfg):
    # --- for distillation ---
    distill_type = "pulse"
    teacher_checkpoint = None
    student_rollout_start = 0
    student_policy_root_path = None
    student_policy_append_timestamp = True
    """After how many iterations we begin to use student policy to rollout."""
    # 
    # --- top-level runner ---
    # modify this!
    num_steps_per_env = 32
    max_iterations = 10000000
    save_interval = 500
    experiment_name = "pulse_rl"
    empirical_normalization = False
    resume = False
    load_run = None
    load_checkpoint = None
    run_name = ""
    logger = "wandb"
    wandb_project = "humanoid_isaac_pulse_distillation"
    neptune_project = None
    
    policy = RslRlDistillationPulsePolicyCfg(
        init_noise_std= 0.001,
        student_encoder_hidden_dims=[1536, 1024, 512, 160],
        student_embedding_dim=32,
        student_decoder_hidden_dims=[3096, 2048, 1024],
        teacher_hidden_dims=[512, 256, 128],
        student_activation='silu',
        teacher_activation='elu'
    )
    
    algorithm = RslRlDistillationPulseAlgorithmCfg(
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
class PulseRunnerPriorEvalCfg(PulseRunnerCfg):
    def __post_init__(self):
        self.policy.inference_dist = "prior"