from __future__ import annotations

import torch
from collections import deque

import rsl_rl
from rsl_rl.algorithms import PPO, Distillation
from rsl_rl.env import VecEnv
from rsl_rl.modules import (
    ActorCritic,
    ActorCriticRecurrent,
    EmpiricalNormalization,
    StudentTeacher,
    StudentTeacherRecurrent,
)

from humanoid_isaac.rsl_rl.pulse import CVAEStudentTeacher, PulseDistillation, VQPolicy, PulseVQDistillation, PulseMSVQDistillation, DmpPolicy
from humanoid_isaac.rsl_rl.multi_critic import ActorMultiCritic, MultiCriticPPO
from humanoid_isaac.rsl_rl.gmt import ActorCriticGMT
from humanoid_isaac.rsl_rl.moe import ActorCriticMoE
from humanoid_isaac.rsl_rl.plt import PLTStudentTeacher, PLTDistillation
from humanoid_isaac.rsl_rl.ppo_custom import PPOCustom, DiscreteActorCritic, ActorCriticCustom, DiscreteActorCriticWithDP3Enc
from humanoid_isaac.rsl_rl.dagger_ppo import DAggerPPO

from rsl_rl.runners import OnPolicyRunner
from collections.abc import Mapping
import time
import os
from rsl_rl.utils import store_code_state
import torch.nn as nn
import yaml
import time
import gymnasium as gym
from collections import OrderedDict
from tensordict import TensorDict
from humanoid_isaac.rsl_rl.prior_wrapper import PriorWrapper, load_normalizer_dict

DEBUG_TIME = False

class TimeDebugger:
    def __init__(self):
        self.prev_time = time.time()
    
    def __call__(self, name):
        if not DEBUG_TIME:
            return
        new_time = time.time()
        print(f"{name} took {new_time-self.prev_time:.4f}.")
        self.prev_time = new_time
    
    def reset(self):
        if not DEBUG_TIME:
            return
        print("===============================================")
        self.prev_time = time.time()
    
    def __enter__(self, name):
        self.prev = time.time()
        self.block_name = name
        return self

    def __exit__(self, *args):
        if DEBUG_TIME:
            print(f"{self.block_name} took {time.time() - self.prev:.4f}s")

td = TimeDebugger()

class DictEmpiricalNormalizer(nn.Module):
    def __init__(self, shape: dict, until:int):
        super().__init__()
        # total_shape = torch.cat([v for v in shape.values()], dim=-1)
        # self.normalizer = Emp
        self.normalizer = nn.ModuleDict()
        for k, v in shape.items():
            self.normalizer[k] = EmpiricalNormalization([v] if type(v)==int else v, until=until)
        
    def forward(self, obs):
        return TensorDict({k: self.normalizer[k](v) for k, v in obs.items()})
        

class DmpRunner(OnPolicyRunner):
    """On-policy runner for training and evaluation."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu"):
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env
        self.use_gen_traj = False

        # check if multi-gpu is enabled
        self._configure_multi_gpu()

        # resolve dimensions of observations

        obs, extras = self.env.get_observations()
        
        if not isinstance(obs, Mapping):
            num_obs = obs.shape[1]
        else:
            num_obs = {obs_key: tuple(obs_val.shape[1:]) for obs_key, obs_val in obs.items()}

        # self.num_teacher_residual_obs = None
        critic_obs = extras["observations"]["critic"]
        if not isinstance(critic_obs, Mapping):
            self.num_critic_obs = critic_obs.shape[1]
        else:
            self.num_critic_obs = {obs_key: tuple(obs_val.shape[1:]) for obs_key, obs_val in critic_obs.items()}
        
        # self.num_teacher_obs = extras["observations"]["teacher"].shape[1]
        
        # self.num_teacher_residual_obs = None
        # if "teacher_residual" in extras["observations"]:
        #     self.num_teacher_residual_obs = extras["observations"]["teacher_residual"].shape[1]
        #     self.teacher_residual_obs_normalizer = torch.nn.Identity().to(self.device)

        policy_class = eval(self.policy_cfg.pop("class_name"))
    
        policy: DiscreteActorCritic = policy_class(num_obs, 
                                                   self.num_critic_obs, 
                                                   self.env.num_actions, 
                                                   **self.policy_cfg).to(self.device)

        # resolve dimension of rnd gated state
        if "rnd_cfg" in self.alg_cfg and self.alg_cfg["rnd_cfg"] is not None:
            # check if rnd gated state is present
            rnd_state = extras["observations"].get("rnd_state")
            if rnd_state is None:
                raise ValueError("Observations for the key 'rnd_state' not found in infos['observations'].")
            # get dimension of rnd gated state
            num_rnd_state = rnd_state.shape[1]
            # add rnd gated state to config
            self.alg_cfg["rnd_cfg"]["num_states"] = num_rnd_state
            # scale down the rnd weight with timestep (similar to how rewards are scaled down in legged_gym envs)
            self.alg_cfg["rnd_cfg"]["weight"] *= env.unwrapped.step_dt

        # if using symmetry then pass the environment config object
        if "symmetry_cfg" in self.alg_cfg and self.alg_cfg["symmetry_cfg"] is not None:
            # this is used by the symmetry function for handling different observation terms
            self.alg_cfg["symmetry_cfg"]["_env"] = env

        # initialize algorithm
        alg_class = eval(self.alg_cfg.pop("class_name"))
        self.alg: DAggerPPO = alg_class(
            policy, device=self.device, **self.alg_cfg, multi_gpu_cfg=self.multi_gpu_cfg
        )

        #####
        self.motion_completion_threshold = self.cfg["motion_completion_threshold"] # threshold that starts ppo
        self.distillation_decay_step = self.cfg["distillation_decay_step"] # steps that need to decay distillation_coef from 1 to 0
        self.distillation_decay = False
        self.alg.n_action_tokens = self.cfg["n_action_tokens"]
        self.alg.distillation_coef = self.cfg["distillation_coef_init"]
        self.alg.disable_rl = self.cfg["disable_rl"]
        self.alg.use_extra = self.cfg["use_extra"]
        #####

        # store training configuration
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        self.empirical_normalization = self.cfg["empirical_normalization"]
        normalize_until = self.cfg.get("empirical_normalization_until", 1e8)
        priv_normalize_until = self.cfg.get("priv_empirical_normalization_until", 1e8)
        
        if self.empirical_normalization:
            if type(num_obs) == dict:
                self.obs_normalizer = DictEmpiricalNormalizer(shape=num_obs, until=normalize_until).to(self.device)
            else:
                self.obs_normalizer = EmpiricalNormalization(shape=[num_obs], until=normalize_until).to(self.device)
            
            if type(self.num_critic_obs) == dict:
                self.critic_obs_normalizer = DictEmpiricalNormalizer(shape=self.num_critic_obs, until=priv_normalize_until).to(self.device)
            else:
                self.critic_obs_normalizer = EmpiricalNormalization(shape=[self.num_critic_obs], until=priv_normalize_until).to(self.device)
        
        else:
            self.obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
            self.critic_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization

        env = self.env
        for i in range(10):
            if isinstance(env, PriorWrapper):
                self.alg.get_latent_actions = env.infer_encoder
                # self.alg.get_teacher_actions = env.act_inference_from_encoder
                self.alg.prior_action_normalizer = env.prior_action_normalizer
                self.alg.is_residual = hasattr(env.prior_actor, 'quantizer_type') and 'Residual' in env.prior_actor.quantizer_type
                self.num_base_obs = env.num_base_obs
                self.get_base_observations = env.get_base_observations
                break

            env = env.env

        # teacher_ prefix obs 감지: load_teacher() 호출 시 get_base_observations 교체에 사용
        self._teacher_obs_keys = []
        if hasattr(self.env.unwrapped, 'observation_manager'):
            _obs_space = self.env.unwrapped.observation_manager.group_obs_dim
            self._teacher_obs_keys = [k for k in _obs_space.keys() if k.startswith('teacher_')]
            if self._teacher_obs_keys:
                self._num_teacher_obs = {
                    k.replace('teacher_', ''): tuple(_obs_space[k])
                    for k in self._teacher_obs_keys
                }
                _unwrapped = self.env.unwrapped
                _keys = self._teacher_obs_keys

                def _get_teacher_observations():
                    # Keep all teacher_* tensors from the same observation snapshot.
                    obs_dict = _unwrapped.observation_manager.compute()
                    return TensorDict(
                        {k.replace("teacher_", ""): obs_dict[k].clone() for k in _keys}
                    )

                self._get_teacher_observations = _get_teacher_observations
        
        self.num_teacher_actions = self.env.unwrapped.action_manager._action.shape[1]
        # init storage and model
        self.alg.init_storage(
            "dmp",
            self.env.num_envs,
            self.num_steps_per_env,
            [num_obs],
            [self.num_critic_obs],
            [self.env.num_actions], # latent action
            [self.num_teacher_actions], # joint action
            [self.num_base_obs] # normalized obs for the prior
        )

        # Decide whether to disable logging
        # We only log from the process with rank 0 (main process)
        self.disable_logs = self.is_distributed and self.gpu_global_rank != 0
        # Logging
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        
        self.git_status_repos = [rsl_rl.__file__]
        

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):  # noqa: C901
        # initialize writer
        if self.log_dir is not None and self.writer is None and not self.disable_logs:
            # Launch either Tensorboard or Neptune & Tensorboard summary writer(s), default: Tensorboard.
            self.logger_type = self.cfg.get("logger", "tensorboard")
            self.logger_type = self.logger_type.lower()

            if self.logger_type == "neptune":
                from rsl_rl.utils.neptune_utils import NeptuneSummaryWriter

                self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "wandb":
                from rsl_rl.utils.wandb_utils import WandbSummaryWriter

                self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "tensorboard":
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                raise ValueError("Logger type not found. Please choose 'neptune', 'wandb' or 'tensorboard'.")

        # # check if teacher is loaded
        # if not self.alg.policy.loaded_teacher:
        #     raise ValueError("Teacher model parameters not loaded. Please load a teacher model to distill.")

        # randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )
        try:
            if hasattr(self.env.unwrapped.command_manager.get_term('motion'), 'traj_generator'):
                self.use_gen_traj = True
        except:
            self.use_gen_traj = False

        # start learning
        obs, extras = self.env.get_observations()
        critic_obs = extras["observations"].get("critic", obs)
        # teacher_obs = extras["observations"]["teacher"]
        
        base_obs = self.get_base_observations()

        obs, critic_obs = obs.to(self.device), critic_obs.to(self.device)

        # normalize the first observation
        obs = self.obs_normalizer(obs)
        critic_obs = self.critic_obs_normalizer(critic_obs)
        # teacher_obs = self.teacher_obs_normalizer(teacher_obs)

        # if teacher_residual_obs is not None:
        #     teacher_residual_obs = self.teacher_residual_obs_normalizer(teacher_residual_obs)
        #     teacher_obs = [teacher_obs, teacher_residual_obs]

        self.train_mode()  # switch to train mode (for dropout for example)
        
        # Book keeping
        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # create buffers for logging extrinsic and intrinsic rewards
        if self.alg.rnd:
            erewbuffer = deque(maxlen=100)
            irewbuffer = deque(maxlen=100)
            cur_ereward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
            cur_ireward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Ensure all parameters are in-synced
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()
            # TODO: Do we need to synchronize empirical normalizers?
            #   Right now: No, because they all should converge to the same values "asymptotically".

        # Start training
        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        self.last_update_it = start_iter
        
        for it in range(start_iter, tot_iter):
            start = time.time()
            # Rollout
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    td.reset()
                    # Sample actions
                    # actions = self.alg.act(obs, critic_obs, teacher_obs)
                    if self.alg.use_extra:
                        teacher_valid = ~self.env.unwrapped.command_manager.get_term('motion').generated_traj_env_mask.clone().to(self.device)
                    
                    if self.alg.disable_rl:
                        # everything should be valid
                        teacher_valid = torch.ones(self.env.num_envs, dtype=torch.bool, device=self.device)

                    actions = self.alg.act(obs, critic_obs, base_obs)
                    td("act")
                    # Step the environment
                    if hasattr(self.alg, 'action_normalizer'):
                        actions = self.alg.action_normalizer.inverse(actions)
                    
                    obs, rewards, dones, infos = self.env.step(actions.to(self.env.device))
                            
                    td("step")
                    
                    if self.alg.use_extra:
                        infos["teacher_valid"] = teacher_valid.unsqueeze(-1)
                    
                    # Move to device
                    obs, rewards, dones = (obs.to(self.device), rewards.to(self.device), dones.to(self.device))
                    base_obs = self.get_base_observations().to(self.device)

                    # perform normalization
                    critic_obs = infos["observations"].get("critic", obs).to(self.device)
                    critic_obs = self.critic_obs_normalizer(critic_obs)
                    obs = self.obs_normalizer(obs)

                    # process the step
                    self.alg.process_env_step(rewards, dones, infos)

                    # Extract intrinsic rewards (only for logging)
                    intrinsic_rewards = self.alg.intrinsic_rewards if self.alg.rnd else None

                    # book keeping
                    if self.log_dir is not None:
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        elif "log" in infos:
                            ep_infos.append(infos["log"])
                        # Update rewards
                        if self.alg.rnd:
                            cur_ereward_sum += rewards
                            cur_ireward_sum += intrinsic_rewards  # type: ignore
                            cur_reward_sum += rewards + intrinsic_rewards
                        else:
                            cur_reward_sum += rewards
                        # Update episode length
                        cur_episode_length += 1
                        # Clear data for completed episodes
                        # -- common
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0
                        # -- intrinsic and extrinsic rewards
                        if self.alg.rnd:
                            erewbuffer.extend(cur_ereward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            irewbuffer.extend(cur_ireward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            cur_ereward_sum[new_ids] = 0
                            cur_ireward_sum[new_ids] = 0

                stop = time.time()
                collection_time = stop - start
                start = stop

                # compute returns
                self.alg.compute_returns(critic_obs)

            # update policy
            loss_dict = self.alg.update()
            td("update")
            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it
            # log info
            try:
                if not self.alg.use_extra:
                    if ep_infos[-1]['Episode_Termination/motion_complete'] > self.motion_completion_threshold or (it> self.cfg.min_gen_traj_start):
                        self.distillation_decay = True
                        
                    if self.distillation_decay:
                        self.alg.distillation_coef = max(0, self.alg.distillation_coef-self.cfg["distillation_coef_init"]/self.distillation_decay_step)
                        
                    if self.alg.distillation_coef == 0:
                        self.env.unwrapped.command_manager.get_term('motion')._set_trajectory_generator(True)
                
                else:
                    motion_command = self.env.unwrapped.command_manager.get_term('motion')

                    if self.use_gen_traj:
                        motion_command._update_generated_traj_ratio(self.cfg["traj_gen_ratio_step"])
                    else:    
                        if ep_infos[-1]['Episode_Termination/motion_complete'] > self.motion_completion_threshold:
                            if not motion_command.cfg.use_gen_trajs:
                                print("Only usable when use_gen_trajs. Changing...")
                                motion_command.cfg.use_gen_trajs=True
                            
                            if not hasattr(motion_command, 'traj_generator'):
                                self.env.unwrapped.command_manager.get_term('motion')._set_trajectory_generator(self.cfg["traj_gen_ratio_step"])
                                self.last_update_it = it
                                self.use_gen_traj = True
                        
                        # else:
                        #     if it > self.last_update_it + 100:
                        #         motion_command._update_generated_traj_ratio(self.cfg["traj_gen_ratio_step"])
                        #         self.last_update_it = it
                    if self.log_dir is not None and not self.disable_logs:
                        self.writer.add_scalar(f"Gen traj ratio", getattr(motion_command, 'generated_traj_ratio', 0.), it)
                
            except:
                pass 
            if self.log_dir is not None and not self.disable_logs:
                # Log information
                if self.empirical_normalization:
                    if type(self.obs_normalizer) == EmpiricalNormalization:
                        self.writer.add_scalar("ObsNorm/MeanMean", self.obs_normalizer._mean.mean().item(), it)
                        self.writer.add_scalar("ObsNorm/MeanMax ", self.obs_normalizer._mean.max().item(), it)
                        self.writer.add_scalar("ObsNorm/Std Mean  ", self.obs_normalizer._std.mean().item(), it)
                    else:
                        for key, obs_norm in self.obs_normalizer.normalizer.items():
                            self.writer.add_scalar(f"ObsNorm/MeanMean{key}", obs_norm._mean.mean().item(), it)
                            self.writer.add_scalar(f"ObsNorm/MeanMax {key}", obs_norm._mean.max().item(), it)
                            self.writer.add_scalar(f"ObsNorm/Std Mean{key}  ", obs_norm._std.mean().item(), it)
                    
                    print(f"Log at: {self.log_dir}")
                    
                    self.writer.add_scalar(f"Distillation ratio", self.alg.distillation_coef, it)
                
                self.log(locals())
                # Save model
                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))


            # Clear episode infos
            ep_infos.clear()
            
            # Save code state
            # if it == start_iter and not self.disable_logs:
            #     # obtain all the diff files
            #     git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
            #     # if possible store them to wandb
            #     if self.logger_type in ["wandb", "neptune"] and git_file_paths:
            #         for path in git_file_paths:
            #             self.writer.save_file(path)

        # Save the final model after training
        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def train_mode(self):
        # -- PPO
        self.alg.policy.train()
        # -- RND
        if self.alg.rnd:
            self.alg.rnd.train()
        # -- Normalization
        if self.empirical_normalization:
            self.obs_normalizer.train()
            self.critic_obs_normalizer.train()

    def save(self, path: str, infos=None):
        # -- Save model
        saved_dict = {
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
            # "gen_trajs_ratio": getattr(self.env.unwrapped.command_manager.get_term('motion'), 'generated_traj_ratio', 0.)
        }
        # -- Save RND model if used
        if self.alg.rnd:
            saved_dict["rnd_state_dict"] = self.alg.rnd.state_dict()
            saved_dict["rnd_optimizer_state_dict"] = self.alg.rnd_optimizer.state_dict()
        # -- Save observation normalizer if used
        # if self.empirical_normalization:
        if self.empirical_normalization:
            saved_dict["obs_norm_state_dict"] = self.obs_normalizer.state_dict()
            saved_dict["critic_obs_norm_state_dict"] = self.critic_obs_normalizer.state_dict()

        if hasattr(self.alg, 'action_normalizer'):
            saved_dict['action_norm_state_dict'] = self.alg.action_normalizer.state_dict()

        # save model
        torch.save(saved_dict, path)

        # upload model to external logging service
        # if self.logger_type in ["neptune", "wandb"] and not self.disable_logs:
        #     self.writer.save_model(path, self.current_learning_iteration)

    def load(self, path: str, load_optimizer: bool = True):
        loaded_dict = torch.load(path, weights_only=False)
        # -- Load model
        resumed_training = self.alg.policy.load_state_dict(loaded_dict["model_state_dict"])

        # -- Load RND model if used
        if self.alg.rnd:
            self.alg.rnd.load_state_dict(loaded_dict["rnd_state_dict"])
        # -- Load observation normalizer if used

        if hasattr(self.alg, 'action_normalizer'):
            self.alg.action_normalizer.load_state_dict(loaded_dict["action_norm_state_dict"])
            self.alg.action_normalizer.until = 0
            
        if self.empirical_normalization:
            if resumed_training:
                # if a previous training is resumed, the actor/student normalizer is loaded for the actor/student
                # and the critic/teacher normalizer is loaded for the critic/teacher
                self.obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
                self.critic_obs_normalizer.load_state_dict(loaded_dict["critic_obs_norm_state_dict"])
            # else:
            #     # if the training is not resumed but a model is loaded, this run must be distillation training following
            #     # an rl training. Thus the actor normalizer is loaded for the teacher model. The student's normalizer
            #     # is not loaded, as the observation space could differ from the previous rl training.
            #     self.teacher_obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
        # -- load optimizer if used
        if load_optimizer and resumed_training:
            # -- algorithm optimizer
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            # -- RND optimizer if used
            if self.alg.rnd:
                self.alg.rnd_optimizer.load_state_dict(loaded_dict["rnd_optimizer_state_dict"])
        # -- load current learning iteration
        if resumed_training:
            self.current_learning_iteration = loaded_dict["iter"]
        
        if resumed_training and ('gen_trajs_ratio' in loaded_dict) and not self.cfg.get("ignore_gen_traj_ckpt", False):
            self.env.unwrapped.command_manager.get_term('motion')._set_trajectory_generator(loaded_dict['gen_trajs_ratio'])
            self.last_update_it = self.current_learning_iteration
            
        return loaded_dict["infos"]
    
    def get_inference_policy(self, device=None):
        self.eval_mode()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.policy.to(device)
        policy = self.alg.policy.act_inference
        if hasattr(self.alg, 'action_normalizer'):
            act_normalizer_inv = self.alg.action_normalizer.inverse
        else:
            act_normalizer_inv = nn.Identity()

        if self.cfg["empirical_normalization"]:
            if device is not None:
                self.obs_normalizer.to(device)
            policy = lambda x: act_normalizer_inv(self.alg.policy.act_inference(self.obs_normalizer(x))) # noqa: E731
        return policy

    def eval_mode(self):
        # -- PPO
        self.alg.policy.eval()
        # -- RND
        if self.alg.rnd:
            self.alg.rnd.eval()
        # -- Normalization
        if self.empirical_normalization:
            self.obs_normalizer.eval()
            self.critic_obs_normalizer.eval()

    def load_teacher(self, path: str):
        loaded_dict = torch.load(path, weights_only=False)

        teacher_cfg_path = os.path.join(os.path.dirname(path), 'params', 'agent.yaml')
        teacher_cfg = yaml.load(open(teacher_cfg_path, "r"), Loader=yaml.FullLoader)['policy']
        teacher_cls = teacher_cfg.pop('class_name')

        yaml.FullLoader.add_constructor(
            "tag:yaml.org,2002:python/object/apply:builtins.slice",
            lambda loader, node: slice(*loader.construct_sequence(node)),
        )
        teacher_env_cfg_path = os.path.join(os.path.dirname(path), 'params', 'env.yaml')
        teacher_env_cfg = yaml.load(open(teacher_env_cfg_path, "r"), Loader=yaml.FullLoader)
        teacher_flatten_obs = teacher_env_cfg.get("flatten_obs", False)

        if self._teacher_obs_keys:
            num_teacher_obs = self._num_teacher_obs
        else:
            num_teacher_obs = {k.replace('base_', ''): v for k, v in self.num_base_obs.items()}

        teacher_state_dict = {k.replace('actor.', ''): v for k, v in loaded_dict['model_state_dict'].items() if 'actor' in k}

        teacher = eval(teacher_cls)(
            num_teacher_obs,
            0,
            self.env.num_actions,
            **teacher_cfg
        )

        teacher.load_state_dict(OrderedDict(teacher_state_dict), strict=False)
        teacher.to(self.device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False

        if "obs_norm_state_dict" in loaded_dict:
            self.teacher_obs_normalizer = load_normalizer_dict(loaded_dict["obs_norm_state_dict"]).to(self.device)
            if teacher_flatten_obs:
                self.alg.teacher = lambda obs_dict: teacher.act_inference(
                    self.teacher_obs_normalizer(torch.cat(list(obs_dict.values()), dim=-1))
                )
            else:
                self.alg.teacher = lambda obs_dict: teacher.act_inference(self.teacher_obs_normalizer(obs_dict))
        else:
            self.alg.teacher = teacher.act_inference

        if self._teacher_obs_keys:
            self.get_base_observations = self._get_teacher_observations
            self.num_base_obs = self._num_teacher_obs

        return loaded_dict["infos"]