# my_project/cfgs/ppo_runner_cfg.py
# SPDX-License-Identifier: BSD-3-Clause
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg

from dataclasses import MISSING
from typing import Literal
from humanoid_isaac.robots.g1 import G1_GROUP_CFG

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

    teacher_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the teacher network."""

    student_activation: str = MISSING
    """The activation function for the student networks."""
    
    teacher_activation: str = MISSING
    """The activation function for the teacher networks."""
    
    fixed_log_std: float | None = None
    
    inference_dist: Literal["posterior", "prior"] = "posterior"
    """Distribution to sample action from. Default is posterior"""
    
    code_num: int = 1024             # codebook size
    
    num_quants: int = 8              # RVQ depth
    
    quantize_dropout: bool = True
    
    random_sampling: bool = False
    
    action_group_cfg: list[list[int]] = MISSING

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


@configclass
# class PulseRunnerCfg(StudentPolicyTrainerCfg):
class PLTRunnerCfg(RslRlOnPolicyRunnerCfg):
    # --- for distillation ---
    distill_type = "plt"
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
    
    policy = RslRlDistillationPLTPolicyCfg(
        init_noise_std= 0.001,
        student_encoder_hidden_dims=[1024, 1024, 512, 64],
        student_decoder_hidden_dims=[1024, 1024, 512],
        teacher_hidden_dims=[512, 256, 128],
        student_activation='silu',
        teacher_activation='elu',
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
        reg_coef=0.05,                    # 요청 기본값
        commit_coef=1.0,                  # 요청 기본값
        refine_coef=0.1,                  # 요청 기본값
    )
    
@configclass
class PLTRunnerPriorEvalCfg(PLTRunnerCfg):
    def __post_init__(self):
        self.policy.random_sampling = True
 
# @configclass
# class PulseRunnerPriorEvalCfg(PulseRunnerCfg):
#     def __post_init__(self):
#         self.policy.inference_dist = "prior"