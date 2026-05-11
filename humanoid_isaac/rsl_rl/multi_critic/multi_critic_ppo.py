from __future__ import annotations

from rsl_rl.algorithms import PPO
from typing import TYPE_CHECKING, Mapping
from humanoid_isaac.rsl_rl.custom_rollout_storage import CustomRolloutStorage
import torch
import torch.nn as nn

if TYPE_CHECKING:
    from .actor_multi_critic import ActorMultiCritic

class MultiCriticPPO(PPO):
    "Multi Critic Actor Learning algorithm (https://openreview.net/pdf?id=rJvY_5OzoI)"
    policy : ActorMultiCritic
    
    def init_storage(
        self, training_type, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, actions_shape
    ):
        # create memory for RND as well :)
        if self.rnd:
            rnd_state_shape = [self.rnd.num_states]
        else:
            rnd_state_shape = None
        # create rollout storage
        self.storage = CustomRolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            actions_shape,
            rnd_state_shape,
            self.device,
            self.policy.critic_keys,
            self.policy.critic_weights,
        )
        

    def process_env_step(self, rewards, dones, infos):
        self.transition.rewards = {k: v.clone() for k, v in rewards.items()}
        self.transition.dones = dones

        if self.rnd:
            # Not used, but still support. Another critic for intrinsic
            rnd_state = infos["observations"]["rnd_state"]
            self.intrinsic_rewards, rnd_state = self.rnd.get_intrinsic_reward(rnd_state)

            if "intrinsic" not in self.transition.rewards:
                
                self.transition.rewards["intrinsic"] = self.intrinsic_rewards.clone()
            else:
                self.transition.rewards["intrinsic"] = self.transition.rewards["intrinsic"] + self.intrinsic_rewards

            self.transition.rnd_state = rnd_state.clone()

        if "time_outs" in infos:
            time_outs = infos["time_outs"].unsqueeze(1).to(self.device)  # [N,1]
            # for k, v in self.transition.values.items():
            for i, k in enumerate(self.policy.critic_keys):
                self.transition.rewards[k] += self.gamma * torch.squeeze(self.transition.values[:,i:i+1] * time_outs, 1)

        total_reward = sum(self.transition.rewards.values())
        
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)
        return total_reward