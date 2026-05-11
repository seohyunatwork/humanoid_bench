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

from humanoid_isaac.rsl_rl.pulse import CVAEStudentTeacher, PulseDistillation, VQPolicy, PulseVQDistillation, PulseMSVQDistillation, DmpDistillation, DmpPolicy, DmpCvaePolicy, DmpCvaeDistillation
from humanoid_isaac.rsl_rl.multi_critic import ActorMultiCritic, MultiCriticPPO
from humanoid_isaac.rsl_rl.gmt import ActorCriticGMT
from humanoid_isaac.rsl_rl.moe import ActorCriticMoE
from humanoid_isaac.rsl_rl.plt import PLTStudentTeacher, PLTDistillation
from humanoid_isaac.rsl_rl.ppo_custom import PPOCustom, DiscreteActorCritic, ActorCriticCustom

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

class TeacherPolicy(nn.Module):
    def __init__(self, actor: nn.Module, env_num_actions: int, action_dim: int, all_joints: bool):
        super().__init__()
        self.actor = actor
        self.env_num_actions = env_num_actions
        self.action_dim = action_dim
        self.all_joints = all_joints

    def forward(self, obs):
        if self.all_joints:
            return self.actor(obs)
        full_action = torch.zeros((obs.shape[0], self.env_num_actions), device=obs.device, dtype=obs.dtype)
        a = self.actor(obs)
        full_action[:, :self.action_dim] = a
        return full_action

class DictEmpiricalNormalizer(nn.Module):
    def __init__(self, shape: dict, until:int):
        super().__init__()
        # total_shape = torch.cat([v for v in shape.values()], dim=-1)
        # self.normalizer = Emp
        self.normalizer = nn.ModuleDict()
        for k, v in shape.items():
            if k == 'data_type_idx':
                self.normalizer[k] = torch.nn.Identity()
            else:    
                self.normalizer[k] = EmpiricalNormalization([v] if type(v)==int else v, until=until)
        
    def forward(self, obs):
        return TensorDict({k: self.normalizer[k](v) for k, v in obs.items()})
        

class DmpPriorRunner(OnPolicyRunner):
    """On-policy runner for training and evaluation."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu"):
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env

        # check if multi-gpu is enabled
        self._configure_multi_gpu()

        # resolve training type depending on the algorithm
        if "PPO" in self.alg_cfg["class_name"]:
            self.training_type = "rl"
        elif "Distillation" in self.alg_cfg["class_name"]:
            self.training_type = "distillation"
        else:
            raise ValueError(f"Training type not found for algorithm {self.alg_cfg['class_name']}.")

        # resolve dimensions of observations

        obs, extras = self.env.get_observations()
        
        # self.motion_command = self.env.unwrapped.command_manager.get_term('motion')
        # self.obj_env_ids = self.motion_command.obj_env_ids
        # self.obj_env_mask = torch.full((self.env.num_envs, ), False, device=self.device)
        # self.obj_env_mask[self.obj_env_ids] = True

        if not isinstance(obs, Mapping):
            num_obs = obs.shape[1]
        else:
            num_obs = {obs_key: tuple(obs_val.shape[1:]) for obs_key, obs_val in obs.items()}
        self.num_privileged_residual_obs = None
        
        # resolve type of privileged observations
        if self.training_type == "rl":
            if "critic" in extras["observations"]:
                self.privileged_obs_type = "critic"  # actor-critic reinforcement learnig, e.g., PPO
            else:
                self.privileged_obs_type = None
        if self.training_type == "distillation":
            if "teacher" in extras["observations"]:
                self.privileged_obs_type = "teacher"  # policy distillation
            else:
                self.privileged_obs_type = None
                
            if "teacher_residual" in extras["observations"]:
                self.num_privileged_residual_obs = extras["observations"]["teacher_residual"].shape[1]
                self.privileged_residual_obs_normalizer = None 

        # resolve dimensions of privileged observations
        if self.privileged_obs_type is not None:
            num_privileged_obs = extras["observations"][self.privileged_obs_type].shape[1]
        else:
            num_privileged_obs = num_obs
            
        self.num_privileged_obs = num_privileged_obs

        # evaluate the policy class
        self.is_multi_critic = False
        if self.alg_cfg["class_name"] == "MultiCriticPPO":
            self.is_multi_critic = True
            try:
                group_names = env.unwrapped.reward_manager.active_groups
                group_weights = env.unwrapped.reward_manager.group_weights
                if "rnd_cfg" in self.alg_cfg and self.alg_cfg["rnd_cfg"] is not None:
                    # not tried.
                    group_names.append("intrinsic")
                    group_weights['intrinsic'] = self.alg_cfg.get("intrinsic_weight", 1.0)
                self.policy_cfg["critic_keys"] = group_names
                self.policy_cfg["critic_weights"] = group_weights
            except:
                raise ValueError('Cannot get reward groups when using MultiCriticPPO')


        policy_class = eval(self.policy_cfg.pop("class_name"))

        policy: ActorCritic | ActorCriticRecurrent | StudentTeacher | \
                StudentTeacherRecurrent | CVAEStudentTeacher | ActorMultiCritic \
                = policy_class(num_obs, 
                               num_privileged_obs, 
                               self.env.num_actions, 
                               **self.policy_cfg).to(self.device)

        # sde
        self._use_gsde = getattr(policy, "use_gsde", False)
        if self._use_gsde:
            self._sde_sample_freq = getattr(policy, "sde_sample_freq", 1)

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

        if hasattr(self.env, "action_horizon"):
            self.alg_cfg["action_horizon"] = self.env.action_horizon

        # initialize algorithm
        alg_class = eval(self.alg_cfg.pop("class_name"))
        self.alg: PPO | MultiCriticPPO | Distillation | PulseDistillation = alg_class(
            policy, device=self.device, **self.alg_cfg, multi_gpu_cfg=self.multi_gpu_cfg
        )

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
            
            if type(num_privileged_obs) == dict:
                self.privileged_obs_normalizer = DictEmpiricalNormalizer(shape=num_privileged_obs, until=priv_normalize_until).to(self.device)
            else:
                self.privileged_obs_normalizer = EmpiricalNormalization(shape=[num_privileged_obs], until=priv_normalize_until).to(self.device)
        
        else:
            self.obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
            self.privileged_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization

        # init storage and model
        self.alg.init_storage(
            self.training_type,
            self.env.num_envs,
            self.num_steps_per_env,
            [num_obs],
            [num_privileged_obs],
            [self.env.num_actions],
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

        # check if teacher is loaded
        if self.training_type == "distillation" and not self.alg.policy.loaded_teacher:
            raise ValueError("Teacher model parameters not loaded. Please load a teacher model to distill.")

        # randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )
            

        # start learning
        obs, extras = self.env.get_observations()
        privileged_obs = extras["observations"].get(self.privileged_obs_type, obs)
        obs, privileged_obs = obs.to(self.device), privileged_obs.to(self.device)
        
        if self.num_privileged_residual_obs is not None and hasattr(self.alg.policy, 'teacher_residual'):
            privileged_obs_residual = extras["observations"]["teacher_residual"].to(self.device)
            try:
                data_type_idx = extras["observations"]["data_type_idx"].to(self.device)
            except:
                data_type_idx = None
        else:
            privileged_obs_residual = None
            data_type_idx = None
        
        if hasattr(self.alg, 'action_horizon'):
            chunk_start = torch.full((self.env.num_envs, ), True, device=self.device)
        else:
            chunk_start = None
        
        # normalize the first observation
        obs = self.obs_normalizer(obs)
        if self.privileged_obs_type is not None:
            privileged_obs = self.privileged_obs_normalizer(privileged_obs)
        else:
            privileged_obs = obs

        # if privileged_obs_residual is not None:
        #     privileged_obs_residual = self.privileged_residual_obs_normalizer(privileged_obs_residual)
        #     privileged_obs = [privileged_obs, privileged_obs_residual]

        if data_type_idx is not None:
            privileged_obs_residual = self._apply_residual_norm_by_type(privileged_obs_residual, data_type_idx)
            
        
        if privileged_obs_residual is not None:
            privileged_obs = [privileged_obs, privileged_obs_residual]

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
        tot_steps = 0
        
        for it in range(start_iter, tot_iter):
            start = time.time()
            # Rollout
            with torch.inference_mode():
                if self._use_gsde:
                    self.alg.policy.reset_noise(batch_size=self.env.num_envs)
                
                
                for _ in range(self.num_steps_per_env):
                    td.reset()
                    if self._use_gsde:
                        freq = getattr(self.alg.policy, "sde_sample_freq", 0)
                        if freq > 0 and (tot_steps % freq == 0):
                            self.alg.policy.reset_noise(batch_size=self.env.num_envs)
                    
                    # Sample actions
                    # if chunk_start is not None:
                    #     actions = self.alg.act(obs, privileged_obs, chunk_start)
                    # else:
                    #     actions = self.alg.act(obs, privileged_obs)
                    
                    actions = self.alg.act(obs, privileged_obs)
                    
                    td("act")
                    # Step the environment
                    if hasattr(self.alg, 'action_normalizer'):
                        actions = self.alg.action_normalizer.inverse(actions)
                    
                    obs, rewards, dones, infos = self.env.step(actions.to(self.env.device))
                    
                    tot_steps += 1     
                    td("step")
                    
                    if chunk_start is not None:
                        chunk_start = infos["chunk_start"]
                    
                    # Move to device
                    obs, rewards, dones = (obs.to(self.device), rewards.to(self.device), dones.to(self.device))
                    # perform normalization
                    if self.privileged_obs_type is not None:
                        privileged_obs = infos["observations"][self.privileged_obs_type].to(self.device)
                    else:
                        privileged_obs = obs.clone()
                        
                    privileged_obs = self.privileged_obs_normalizer(privileged_obs)
                    obs = self.obs_normalizer(obs)
                    
                    if self.num_privileged_residual_obs is not None and hasattr(self.alg.policy, 'teacher_residual'):
                        privileged_obs_residual = infos["observations"]["teacher_residual"].to(self.device)
                        try:
                            data_type_idx = infos["observations"]["data_type_idx"].to(self.device)
                            privileged_obs_residual = self._apply_residual_norm_by_type(privileged_obs_residual, data_type_idx)
                        except:
                            pass
                        privileged_obs = [privileged_obs, privileged_obs_residual]

                    # process the step
                    if self.is_multi_critic:
                        # get the total reward
                        rewards = self.alg.process_env_step(rewards, dones, infos)
                    else:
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
                if self.training_type == "rl":
                    self.alg.compute_returns(privileged_obs)

            # update policy
            loss_dict = self.alg.update()
            td("update")
            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it
            # log info
            if self.log_dir is not None and not self.disable_logs:
                # Log information
                print(f"Log at: {self.log_dir}")
                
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


    def save(self, path: str, infos=None):
        # -- Save model
        saved_dict = {
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        # -- Save RND model if used
        if self.alg.rnd:
            saved_dict["rnd_state_dict"] = self.alg.rnd.state_dict()
            saved_dict["rnd_optimizer_state_dict"] = self.alg.rnd_optimizer.state_dict()
        # -- Save observation normalizer if used
        # if self.empirical_normalization:
        if self.empirical_normalization:
            saved_dict["obs_norm_state_dict"] = self.obs_normalizer.state_dict()
            saved_dict["privileged_obs_norm_state_dict"] = self.privileged_obs_normalizer.state_dict()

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
        # previous rsl_rl's normalization loading didn't support when student do not want to use normalization
        try:
            if self.training_type == "distillation":
                if not resumed_training and "obs_norm_state_dict" in loaded_dict:
                    # if the training is not resumed but a model is loaded, this run must be distillation training following
                    # an rl training. Thus the actor normalizer is loaded for the teacher model. The student's normalizer
                    # is not loaded, as the observation space could differ from the previous rl training.
                    # until is zero to freeze normalizer
                    self.privileged_obs_normalizer = EmpiricalNormalization(shape=[self.alg.policy.teacher[0].in_features], 
                                                                            until=0).to(self.device)
                    self.privileged_obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
                
                if resumed_training and "privileged_obs_norm_state_dict" in loaded_dict and not self.alg.policy.loaded_teacher:
                    self.privileged_obs_normalizer = EmpiricalNormalization(shape=[self.alg.policy.teacher[0].in_features], 
                                                                            until=0).to(self.device)
                    self.privileged_obs_normalizer.load_state_dict(loaded_dict["privileged_obs_norm_state_dict"])
        except:
            print("Privileged obs normalizer not loaded")

        if hasattr(self.alg, 'action_normalizer'):
            self.alg.action_normalizer.load_state_dict(loaded_dict["action_norm_state_dict"])
            self.alg.action_normalizer.until = 0
            
        if self.empirical_normalization:
            if resumed_training:
                # if a previous training is resumed, the actor/student normalizer is loaded for the actor/student
                # and the critic/teacher normalizer is loaded for the critic/teacher
                self.obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
                self.privileged_obs_normalizer.load_state_dict(loaded_dict["privileged_obs_norm_state_dict"])
            # else:
            #     # if the training is not resumed but a model is loaded, this run must be distillation training following
            #     # an rl training. Thus the actor normalizer is loaded for the teacher model. The student's normalizer
            #     # is not loaded, as the observation space could differ from the previous rl training.
            #     self.privileged_obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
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

    def load_teacher(self, path: str|list[str], load_optimizer: bool = True, residual=False):
        if residual:
            assert self.alg.policy.loaded_teacher, "Base policy not loaded"
            assert isinstance(path, list) and len(path) > 0, "residual path must be a non-empty list[str]"
        else:
            assert isinstance(path, str), "base teacher path must be a str"

        paths = path if residual else [path]
        teacher_attr_name = 'teacher' if not residual else 'teacher_residual'

        teachers = []
        residual_norms = []

        ref_teacher_cls = None
        ref_action_joint_names = None
        ref_action_dim = None
        ref_all_joints = None

        for p in paths:
            ckpt = torch.load(p, map_location=self.device, weights_only=False)

            teacher_cfg_path = os.path.join(os.path.dirname(p), 'params', 'agent.yaml')
            teacher_cfg = yaml.load(open(teacher_cfg_path, "r"), Loader=yaml.FullLoader)['policy']
            teacher_cls = teacher_cfg.pop('class_name')

            teacher_env_cfg_path = os.path.join(os.path.dirname(p), 'params', 'env.yaml')
            teacher_env_cfg = yaml.load(open(teacher_env_cfg_path, "r"), Loader=yaml.UnsafeLoader)

            action_joint_names = teacher_env_cfg['actions']['joint_pos']['joint_names']
            if action_joint_names != [".*"]:
                action_dim = len(action_joint_names)
                all_joints = False
            else:
                action_dim = self.env.num_actions
                all_joints = True

            # 동일성 assert (residual만 의미 있지만, base도 통과 가능)
            if ref_teacher_cls is None:
                ref_teacher_cls = teacher_cls
                ref_action_joint_names = action_joint_names
                ref_action_dim = action_dim
                ref_all_joints = all_joints
            else:
                assert teacher_cls == ref_teacher_cls
                assert action_joint_names == ref_action_joint_names
                assert action_dim == ref_action_dim
                assert all_joints == ref_all_joints

            teacher_actor = eval(teacher_cls)(
                self.num_privileged_obs if not residual else self.num_privileged_residual_obs,
                0,
                action_dim,
                **teacher_cfg
            ).actor

            teacher = TeacherPolicy(
                actor=teacher_actor,
                env_num_actions=self.env.num_actions,
                action_dim=action_dim,
                all_joints=all_joints,
            )

            src_sd = ckpt["model_state_dict"]
            actor_sd = OrderedDict({
                k.replace('actor.', '', 1): v
                for k, v in src_sd.items()
                if k.startswith('actor.')
            })
            teacher.actor.load_state_dict(actor_sd, strict=False)

            teacher.to(self.device)
            teacher.eval()
            teachers.append(teacher)

            # normalizer 로드: residual은 teacher별로 다르게 보관해야 함
            if "obs_norm_state_dict" in ckpt:
                if not residual:
                    self.privileged_obs_normalizer = EmpiricalNormalization(
                        shape=[self.num_privileged_obs], until=0
                    ).to(self.device)
                    self.privileged_obs_normalizer.load_state_dict(ckpt["obs_norm_state_dict"])
                else:
                    n = EmpiricalNormalization(
                        shape=[self.num_privileged_residual_obs], until=0
                    ).to(self.device)
                    n.load_state_dict(ckpt["obs_norm_state_dict"])
                    residual_norms.append(n)
            else:
                # 사용자 가정상 항상 있을 수도 있지만, 없으면 명확히 터뜨리는 게 안전
                if residual:
                    assert False, f"Missing obs_norm_state_dict in residual ckpt: {p}"

        if not residual:
            setattr(self.alg.policy, teacher_attr_name, teachers[0])
        else:
            setattr(self.alg.policy, teacher_attr_name, nn.ModuleList(teachers))
            self.privileged_residual_obs_normalizer = nn.ModuleList(residual_norms)

        self.alg.policy.loaded_teacher = True
        return ckpt.get("infos", {})

    def _apply_residual_norm_by_type(self, residual_obs: torch.Tensor, data_type_idx: torch.Tensor) -> torch.Tensor:
        """
        residual_obs: (N, D)
        data_type_idx: (N,) or (N,1) integer-like. 0은 'residual 없음/기본'으로 취급(=그대로 통과).
        1 -> normalizer[0], 2 -> normalizer[1], ...
        """
        assert self.privileged_residual_obs_normalizer is not None
        assert isinstance(self.privileged_residual_obs_normalizer, nn.ModuleList)
        assert residual_obs.ndim == 2

        if data_type_idx.ndim == 2:
            assert data_type_idx.shape[1] == 1
            data_type_idx = data_type_idx[:, 0]
        assert data_type_idx.ndim == 1
        assert data_type_idx.shape[0] == residual_obs.shape[0]

        # 정수 인덱스
        dt = data_type_idx.to(dtype=torch.long)

        out = residual_obs.clone()

        # 0은 normalize 하지 않음(요구사항: 0 제외)
        max_required = int(dt.max().item()) if dt.numel() > 0 else 0
        assert max_required <= len(self.privileged_residual_obs_normalizer), \
            f"data_type_idx max={max_required} requires at least {max_required} residual normalizers, got {len(self.privileged_residual_obs_normalizer)}"

        for t in range(1, max_required + 1):
            mask = (dt == t)
            if mask.any():
                norm = self.privileged_residual_obs_normalizer[t - 1]
                out[mask] = norm(residual_obs[mask])

        return out

    # def load_teacher(self, path: str|list[str], load_optimizer: bool = True, residual=False):
    #     if residual:
    #         assert self.alg.policy.loaded_teacher, "Base policy not loaded"

    #     ckpt = torch.load(path, map_location=self.device, weights_only=False)

    #     teacher_cfg_path = os.path.join(os.path.dirname(path), 'params', 'agent.yaml')
    #     teacher_cfg = yaml.load(open(teacher_cfg_path, "r"), Loader=yaml.FullLoader)['policy']
    #     teacher_cls = teacher_cfg.pop('class_name')

    #     teacher_env_cfg_path = os.path.join(os.path.dirname(path), 'params', 'env.yaml')
    #     teacher_env_cfg = yaml.load(open(teacher_env_cfg_path, "r"), Loader=yaml.UnsafeLoader)

    #     action_joint_names = teacher_env_cfg['actions']['joint_pos']['joint_names']

    #     if action_joint_names != [".*"]:
    #         action_dim = len(action_joint_names)
    #         all_joints = False
    #     else:
    #         action_dim = self.env.num_actions
    #         all_joints = True

    #     teacher_attr_name = 'teacher' if not residual else 'teacher_residual'

    #     teacher_actor = eval(teacher_cls)(
    #         self.num_privileged_obs if not residual else self.num_privileged_residual_obs,
    #         0,
    #         action_dim,
    #         **teacher_cfg
    #     ).actor

    #     teacher = TeacherPolicy(
    #         actor=teacher_actor,
    #         env_num_actions=self.env.num_actions,
    #         action_dim=action_dim,
    #         all_joints=all_joints,
    #     )
    #     setattr(self.alg.policy, teacher_attr_name, teacher)

    #     src_sd = ckpt["model_state_dict"]
    #     actor_sd = OrderedDict({
    #         k.replace('actor.', '', 1): v
    #         for k, v in src_sd.items()
    #         if k.startswith('actor.')
    #     })

    #     teacher.actor.load_state_dict(actor_sd, strict=False)

    #     teacher.to(self.device)
    #     teacher.eval()

    #     # 4) normalizer 로드 (원 코드 유지)
    #     if "obs_norm_state_dict" in ckpt:
    #         if not residual:
    #             self.privileged_obs_normalizer = EmpiricalNormalization(
    #                 shape=[self.num_privileged_obs], until=0
    #             ).to(self.device)
    #             self.privileged_obs_normalizer.load_state_dict(ckpt["obs_norm_state_dict"])
    #         else:
    #             self.privileged_residual_obs_normalizer = EmpiricalNormalization(
    #                 shape=[self.num_privileged_residual_obs], until=0
    #             ).to(self.device)
    #             self.privileged_residual_obs_normalizer.load_state_dict(ckpt["obs_norm_state_dict"])

    #     self.alg.policy.loaded_teacher = True
    #     return ckpt.get("infos", {})
