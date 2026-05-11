# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Wrapper to configure an :class:`ManagerBasedRLEnv` instance to RSL-RL vectorized environment.

The following example shows how to wrap an environment for RSL-RL:

.. code-block:: python

    from isaaclab_tasks.utils.wrappers.rsl_rl import RslRlVecEnvWrapper

    env = RslRlVecEnvWrapper(env)

"""


import gymnasium as gym
import torch

from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from functools import cached_property
import numpy as np
from tensordict import TensorDict

import time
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
        print("*****")
        self.prev_time = time.time()
    
    def __enter__(self, name):
        self.prev = time.time()
        self.block_name = name
        return self

    def __exit__(self, *args):
        if DEBUG_TIME:
            print(f"{self.block_name} took {time.time() - self.prev:.4f}s")
td = TimeDebugger()

class CustomRslRlVecEnvWrapper(RslRlVecEnvWrapper):
    """
    Wrapper to handle 'prop', 'task' observations.
    """
    def __init__(self, env: DirectRLEnv | ManagerBasedRLEnv, 
                 clip_actions: float | None = None):
        """Initializes the wrapper.

        Note:
            The wrapper calls :meth:`reset` at the start since the RSL-RL runner does not call reset.

        Args:
            env: The environment to wrap around.
        """
        if not isinstance(env.unwrapped, ManagerBasedRLEnv) and not isinstance(env.unwrapped, DirectRLEnv):
            raise ValueError(
                "The environment must be inherited from ManagerBasedRLEnv or DirectRLEnv. Environment type:"
                f" {type(env)}"
            )
        # initialize the wrapper
        self.env = env
        self.clip_actions = clip_actions

        # store information required by wrapper
        self.num_envs = self.unwrapped.num_envs
        self.device = self.unwrapped.device
        self.max_episode_length = self.unwrapped.max_episode_length
        
        if hasattr(self.env, 'action_horizon'):
            self.action_horizon = self.env.action_horizon

        # obtain dimensions of the environment
        if hasattr(self.env, 'num_actions'):
            self.num_actions = self.env.num_actions
        elif hasattr(self.unwrapped, "action_manager"):
            self.num_actions = self.unwrapped.action_manager.total_action_dim
        else:
            self.num_actions = gym.spaces.flatdim(self.unwrapped.single_action_space)
        
        self.flatten_obs = self.unwrapped.cfg.flatten_obs
        # self.obs_keys = ["proprio", "task"]

        if hasattr(self.unwrapped, "observation_manager"):
            group_obs_dim = self.unwrapped.observation_manager.group_obs_dim
            # self.obs_keys = [key for key in group_obs_dim.keys() if key not in ["critic", "teacher", "teacher_residual"] and "base" not in key] # base only used for prior
            self.obs_keys = [key for key in group_obs_dim.keys() if not key.startswith("critic") and not key.startswith("teacher") and not key.startswith("base")]
            if self.flatten_obs:
                self.num_obs = sum([val[0] for key, val in group_obs_dim.items() if key in self.obs_keys])
            else:
                self.num_obs = {key: val[0] for key, val in group_obs_dim.items() if key in self.obs_keys}
                
        else:
            single_obs_space = self.unwrapped.single_observation_space
            # self.obs_keys = [key for key in single_obs_space.keys() if key not in ["critic", "teacher", "teacher_residual"]]
            self.obs_keys = [key for key in single_obs_space.keys() if not key.startswith("critic") and not key.startswith("teacher") and not key.startswith("base")]
            if self.flatten_obs:
                self.num_obs = sum([gym.spaces.flatdim(val) for key, val in single_obs_space.items() if key in self.obs_keys])
            else:
                self.num_obs = {key: gym.spaces.flatdim(val) for key, val in single_obs_space.items() if key in self.obs_keys}
        
        print("[INFO] Obs keys", self.obs_keys)
            # self.num_obs = gym.spaces.flatdim(self.unwrapped.single_observation_space["policy"])
        # -- privileged observations
        
        self.critic_keys = []

        if hasattr(self.unwrapped, "observation_manager"):
            group_obs_dim = self.unwrapped.observation_manager.group_obs_dim
            self.critic_keys = [k for k in group_obs_dim.keys() if k.startswith("critic")]

            if len(self.critic_keys) == 1 and self.critic_keys[0] == "critic":
                self.num_privileged_obs = group_obs_dim["critic"][0]
            elif len(self.critic_keys) > 0:
                self.num_privileged_obs = {k: group_obs_dim[k][0] for k in self.critic_keys}
            else:
                self.num_privileged_obs = 0

        else:
            single_obs_space = self.unwrapped.single_observation_space
            keys = list(single_obs_space.keys()) if hasattr(single_obs_space, "keys") else []
            self.critic_keys = [k for k in keys if k.startswith("critic")]
            if len(self.critic_keys) == 1 and self.critic_keys[0] == "critic":
                self.num_privileged_obs = gym.spaces.flatdim(single_obs_space["critic"])
            elif len(self.critic_keys) > 0:
                self.num_privileged_obs = {k: gym.spaces.flatdim(single_obs_space[k]) for k in self.critic_keys}
            else:
                self.num_privileged_obs = 0

        # modify the action space to the clip range
        self._modify_action_space()

        # reset at the start since the RSL-RL runner does not call reset
        self.env.reset()

    @cached_property
    def observation_space(self) -> gym.Space:
        base_space = self.env.observation_space
        new_dict = {}

        # 1) policy 구성 (critic 계열 제외)
        policy_keys = [k for k in self.obs_keys if k in base_space and not k.startswith("critic")]

        if self.flatten_obs:
            total_dim = sum(base_space[k].shape[-1] for k in policy_keys)
            new_dict["policy"] = gym.spaces.Box(
                low=-np.inf, high=np.inf, shape=(self.num_envs, total_dim), dtype=np.float32
            )
        else:
            new_dict["policy"] = gym.spaces.Dict({k: base_space[k] for k in policy_keys})

        critic_present = [k for k in self.critic_keys if k in base_space]
        if len(critic_present) == 1 and critic_present[0] == "critic":
            new_dict["critic"] = base_space["critic"]
        elif len(critic_present) > 0:
            new_dict["critic"] = gym.spaces.Dict({k: base_space[k] for k in critic_present})
            
        for k, v in base_space.items():
            if k in policy_keys or k.startswith("critic"):
                continue
            new_dict[k] = v

        return gym.spaces.Dict(new_dict)

    def compute_critic_obs(self, obs_dict: dict) -> None:
        """
        - critic 키가 1개("critic"만)면 그대로 둔다.
        - critic 키가 여러 개면 obs_dict["critic"] 아래로 중첩 dict로 묶고,
        최상위 critic* 키들은 제거한다.
        """
        present = [k for k in self.critic_keys if k in obs_dict]
        if present and present != ["critic"]:
            obs_dict["critic"] = TensorDict({k: obs_dict.pop(k) for k in present})

    def compute_policy_obs(self, obs_dict):
        if self.flatten_obs:
            policy_obs = torch.cat([obs_dict[key] for key in self.obs_keys], dim=-1)
            obs_dict["policy"] = policy_obs
        else:
            policy_obs = TensorDict({key: obs_dict[key] for key in self.obs_keys})
            obs_dict["policy"] = policy_obs

    def get_observations(self) -> tuple[torch.Tensor, dict]:
        """Returns the current observations of the environment."""
        if hasattr(self.unwrapped, "observation_manager"):
            obs_dict = self.unwrapped.observation_manager.compute()
        else:
            obs_dict = self.unwrapped._get_observations()
        
        self.compute_policy_obs(obs_dict)
        self.compute_critic_obs(obs_dict)
        return obs_dict["policy"], {"observations": obs_dict}
    
    def reset(self) -> tuple[torch.Tensor, dict]:  # noqa: D102
        obs_dict, info = self.env.reset()
        self.compute_policy_obs(obs_dict)
        self.compute_critic_obs(obs_dict)
        # return observations
        extra = {"observations": obs_dict}
        if "chunk_start" in info:
            extra["chunk_start"] = info["chunk_start"]
        return obs_dict["policy"], extra
    

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        # clip actions
        td.reset()
        td("vecenv_start")
        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        # print(abs(actions).mean().item())
        # record step information
        obs_dict, rew, terminated, truncated, extras = self.env.step(actions)
        td("vecenv_step")
        # compute dones for compatibility with RSL-RL
        dones = (terminated | truncated).to(dtype=torch.long)
        # move extra observations to the extras dict
        self.compute_policy_obs(obs_dict)
        self.compute_critic_obs(obs_dict)
        td("vecenv_compute")
        obs = obs_dict["policy"]
        extras["observations"] = obs_dict
        # move time out information to the extras dict
        # this is only needed for infinite horizon tasks
        if not self.unwrapped.cfg.is_finite_horizon:
            extras["time_outs"] = truncated

        # return the step information
        td("return")
        return obs, rew, dones, extras