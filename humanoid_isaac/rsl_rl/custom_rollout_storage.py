# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from collections.abc import Mapping

from rsl_rl.utils import split_and_pad_trajectories
from tensordict import TensorDict

# Helper to split/pad dict-or-tensor observations
def _split_and_pad_obs(obs, dones_):
    if isinstance(obs, Mapping):
        padded = {}
        # compute masks from any representative leaf
        _any = next(iter(obs.values()))
        _, traj_masks = split_and_pad_trajectories(_any, dones_)
        for k, v in obs.items():
            padded[k], _ = split_and_pad_trajectories(v, dones_)
        return padded, traj_masks
    else:
        padded, traj_masks = split_and_pad_trajectories(obs, dones_)
        return padded, traj_masks


class CustomRolloutStorage:
    class Transition:
        def __init__(self):
            self.observations = None
            self.privileged_observations = None
            self.actions = None
            self.privileged_actions = None
            # rewards: Tensor or dict[str, Tensor] (when dict_reward=True)
            self.rewards = None
            self.dones = None
            # values: Tensor or dict[str, Tensor] (when dict_reward=True & RL)
            self.values = None
            self.actions_log_prob = None
            self.action_mean = None
            self.action_sigma = None
            self.hidden_states = None
            self.rnd_state = None
            self.action_logits = None
            self.chunk_start = None
            self.macro_valid = None
            self.macro_discount = None
            # for prior
            self.prior_obs = None
            self.teacher_valid = None

        def clear(self):
            self.__init__()

    def __init__(
        self,
        training_type,
        num_envs,
        num_transitions_per_env,
        obs_shape,
        privileged_obs_shape,
        actions_shape,
        rnd_state_shape=None,
        device="cpu",
        critic_keys=None,
        critic_weights=None,
        discrete_action=False,
        chunked_action=False,
        prior_obs_shape=None,
        use_teacher_mask=False,
    ):
        # store inputs
        self.training_type = training_type
        self.device = device
        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs
        self.obs_shape = obs_shape
        self.privileged_obs_shape = privileged_obs_shape
        self.rnd_state_shape = rnd_state_shape
        self.actions_shape = actions_shape
        self.critic_keys = critic_keys
        if critic_weights is not None:
            self.critic_weights = torch.tensor([critic_weights[key] for key in self.critic_keys], device=self.device)

        # ---------------- Core buffers ----------------
        # Observations (tensor or dict-of-tensor by feature; this is *not* about rewards)
        if isinstance(obs_shape[0], dict):
            self.observations = {
                k: torch.zeros(num_transitions_per_env, num_envs, *v, device=self.device)
                for k, v in obs_shape[0].items()
            }
        else:
            self.observations = torch.zeros(num_transitions_per_env, num_envs, *obs_shape, device=self.device)

        # Privileged observations
        if privileged_obs_shape is not None:
            if isinstance(privileged_obs_shape[0], dict):
                self.privileged_observations = {
                    k: torch.zeros(num_transitions_per_env, num_envs, *v, device=self.device)
                    for k, v in privileged_obs_shape[0].items()
                }
            else:
                self.privileged_observations = torch.zeros(
                    num_transitions_per_env, num_envs, *privileged_obs_shape, device=self.device
                )
        else:
            self.privileged_observations = None

        self.num_critics = len(critic_keys) if critic_keys else 1
        self.rewards = torch.zeros(num_transitions_per_env, num_envs, self.num_critics, device=self.device)

        # actions (discrete too)
        self.discrete_action = discrete_action

        if self.discrete_action:
            self.actions = torch.zeros(num_transitions_per_env, num_envs, len(actions_shape[0]), device=self.device, dtype=torch.long)
        else:
            self.actions = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        
        self.dones = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device).byte()
        
        self.chunked_action = chunked_action
        if chunked_action:
            self.chunk_start = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device).byte()
            self.macro_valid = torch.zeros(
                num_transitions_per_env, num_envs, 1, device=self.device, dtype=torch.bool
            )
            self.macro_discount = torch.ones(num_transitions_per_env, num_envs, 1, device=self.device)

        # Distillation-specific
        if training_type == "distillation":
            self.privileged_actions = torch.zeros(
                num_transitions_per_env, num_envs, *actions_shape, device=self.device
            )

        if training_type == "dmp":
            self.privileged_actions = torch.zeros_like(self.actions)
            # assert privileged_actions_shape is not None
            # self.privileged_actions = torch.zeros(
            #     num_transitions_per_env, num_envs, *privileged_actions_shape, device=self.device
            # )
    
        # Reinforcement learning-specific
        if training_type in ["rl", "dmp"]:
            self.values = torch.zeros(num_transitions_per_env, num_envs, self.num_critics, device=self.device)
            self.returns = torch.zeros(num_transitions_per_env, num_envs, self.num_critics, device=self.device)
                
            self.advantages = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
            if self.num_critics > 1:
                self.advantages_group = torch.zeros(num_transitions_per_env, num_envs, self.num_critics, device=self.device)

            self.actions_log_prob = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
            if self.discrete_action:
                logits_shape = sum([next(iter(action_shape)) for action_shape in actions_shape[0]])
                self.action_logits = torch.zeros(num_transitions_per_env, num_envs, logits_shape, device=self.device)
            else:
                self.mu = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
                self.sigma = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)

        if training_type == "dmp":
            assert prior_obs_shape is not None
            if isinstance(prior_obs_shape[0], dict):
                self.prior_observations = {
                    k: torch.zeros(num_transitions_per_env, num_envs, *v, device=self.device)
                    for k, v in prior_obs_shape[0].items()
                }
            else:
                self.prior_observations = torch.zeros(num_transitions_per_env, num_envs, *prior_obs_shape, device=self.device)

        if use_teacher_mask:
            self.teacher_valid = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device, dtype=bool)
        else:
            self.teacher_valid = None

        # RND
        if rnd_state_shape is not None:
            self.rnd_state = torch.zeros(num_transitions_per_env, num_envs, *rnd_state_shape, device=self.device)

        # RNN
        self.saved_hidden_states_a = None
        self.saved_hidden_states_c = None

        # counter
        self.step = 0

    # -------------- public API --------------
    def add_transitions(self, transition: Transition):
        # print(self.step)
        # bounds
        if self.step >= self.num_transitions_per_env:
            raise OverflowError("Rollout buffer overflow! You should call clear() before adding new transitions.")

        # Observations
        if isinstance(self.observations, dict):
            for k in self.observations.keys():
                self.observations[k][self.step].copy_(transition.observations[k])
        else:
            self.observations[self.step].copy_(transition.observations)

        # Privileged obs
        if self.privileged_observations is not None:
            if isinstance(self.privileged_observations, dict):
                for k in self.privileged_observations.keys():
                    self.privileged_observations[k][self.step].copy_(transition.privileged_observations[k])
            else:
                self.privileged_observations[self.step].copy_(transition.privileged_observations)

        # Actions / done
        self.actions[self.step].copy_(transition.actions)
        self.dones[self.step].copy_(transition.dones.view(-1, 1))

        # Rewards (tensor OR dict)
        if self.critic_keys is not None:
            for k, r in transition.rewards.items():
                self.rewards[self.step, :, self.critic_keys.index(k)].copy_(r)
        else:
            self.rewards[self.step].copy_(transition.rewards.view(-1, 1))

        # Distillation
        if transition.privileged_actions is not None:
            if transition.privileged_actions.ndim==1:
                self.privileged_actions[self.step].copy_(transition.privileged_actions[:,None])
            else:
                self.privileged_actions[self.step].copy_(transition.privileged_actions)

        # RL
        if transition.values is not None:
            self.actions_log_prob[self.step].copy_(transition.actions_log_prob.view(-1, 1))
            if self.discrete_action:
                self.action_logits[self.step].copy_(transition.action_logits)
            else:
                self.mu[self.step].copy_(transition.action_mean)
                self.sigma[self.step].copy_(transition.action_sigma)
            self.values[self.step].copy_(transition.values)

        if transition.prior_obs is not None:
            if isinstance(self.prior_observations, dict):
                for k in self.prior_observations.keys():
                    self.prior_observations[k][self.step].copy_(transition.prior_obs[k])
            else:
                self.prior_observations[self.step].copy_(transition.prior_obs)
            # self.prior_observations[self.step].copy_(transition.prior_obs)

        # RND
        if self.rnd_state_shape is not None:
            self.rnd_state[self.step].copy_(transition.rnd_state)

        # RNN
        self._save_hidden_states(transition.hidden_states)

        if transition.teacher_valid is not None:
            self.teacher_valid[self.step].copy_(transition.teacher_valid)

        # chunk start / macro_valid
        if self.chunked_action:
            cs = transition.chunk_start.view(-1, 1)
            self.chunk_start[self.step].copy_(cs)
            if getattr(transition, "macro_valid", None) is not None:
                self.macro_valid[self.step].copy_(transition.macro_valid.view(-1, 1).bool())
            else:
                # 기본적으로 chunk_start>0 인 곳이 유효 macro step 이라고 가정
                self.macro_valid[self.step].copy_(cs.bool())

            if getattr(transition, "macro_discount", None) is not None:
                self.macro_discount[self.step].copy_(transition.macro_discount.view(-1, 1))
            else:
                self.macro_discount[self.step].fill_(1.0)

        self.step += 1

    def _save_hidden_states(self, hidden_states):
        if hidden_states is None or hidden_states == (None, None):
            return
        # make tuple out of GRU state to match LSTM format
        hid_a = hidden_states[0] if isinstance(hidden_states[0], tuple) else (hidden_states[0],)
        hid_c = hidden_states[1] if isinstance(hidden_states[1], tuple) else (hidden_states[1],)
        # initialize if needed
        # NOTE: observations can be dict; get time-length from any leaf
        time_len = self.num_transitions_per_env
        if self.saved_hidden_states_a is None:
            self.saved_hidden_states_a = [
                torch.zeros(time_len, *hid_a[i].shape, device=self.device) for i in range(len(hid_a))
            ]
            self.saved_hidden_states_c = [
                torch.zeros(time_len, *hid_c[i].shape, device=self.device) for i in range(len(hid_c))
            ]
        # copy
        for i in range(len(hid_a)):
            self.saved_hidden_states_a[i][self.step].copy_(hid_a[i])
            self.saved_hidden_states_c[i][self.step].copy_(hid_c[i])

    def clear(self):
        self.step = 0
        if self.chunked_action:
            # macro 관련 마스크/discount 초기화
            self.macro_valid.zero_()
            self.chunk_start.zero_()
            self.macro_discount.fill_(1.0)

    def compute_returns(self, last_values, gamma, lam, normalize_advantage: bool = True):
        """
        Supports:
        - Scalar reward (Tensor), scalar value (Tensor)
        - Dict reward (dict[str, Tensor]), dict value (dict[str, Tensor])
        """
        if self.critic_keys is None:
            advantage = 0
            for step in reversed(range(self.num_transitions_per_env)):
                next_values = last_values if step == self.num_transitions_per_env - 1 else self.values[step + 1]
                next_is_not_terminal = 1.0 - self.dones[step].float()
                delta = self.rewards[step] + next_is_not_terminal * gamma * next_values - self.values[step]
                advantage = delta + next_is_not_terminal * gamma * lam * advantage
                self.returns[step] = advantage + self.values[step]
            self.advantages = self.returns - self.values
            if normalize_advantage:
                self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)
            return

        advantage = 0
        for step in reversed(range(self.num_transitions_per_env)):
            if step == self.num_transitions_per_env - 1:
                next_values = last_values
            else:
                next_values = self.values[step + 1]
            next_is_not_terminal = 1.0 - self.dones[step].float()
            delta = self.rewards[step] + next_is_not_terminal * gamma * next_values - self.values[step]
            advantage = delta + next_is_not_terminal * gamma * lam * advantage
            self.returns[step] = advantage + self.values[step]

            # Compute and normalize the advantages for each critic
            for critic_idx in range(self.num_critics):
                advantage_i = self.returns[:, :, critic_idx] - self.values[:, :, critic_idx]
                self.advantages_group[:, :, critic_idx] = (advantage_i - advantage_i.mean()) / (advantage_i.std() + 1e-8)
 
        self.advantages = torch.sum(self.advantages_group * self.critic_weights, dim=-1)

    def compute_macro_returns(self, last_values, gamma, lam, normalize_advantage: bool = True):
        """
        last_values: [N, num_critics] (또는 [N, 1])
        gamma: primitive γ 를 넘겨준다고 해도 여기서는 직접 쓰지 않고,
            per-macro γ^{L_i} (self.macro_discount)를 사용함.
        """

        T = self.step  # 실제 macro step 개수만 사용

        if self.critic_keys is None:
            advantage = torch.zeros_like(last_values)  # [N, 1]
            for t in reversed(range(T)):
                if t == T - 1:
                    next_values = last_values          # [N, 1]
                else:
                    next_values = self.values[t + 1]   # [N, 1]

                # per-macro discount: γ^{L_t}, shape [N,1]
                gamma_t = self.macro_discount[t]

                non_terminal = 1.0 - self.dones[t].float()  # [N,1]

                # δ_t = R_t + γ^{L_t} V_{t+1} - V_t
                delta = self.rewards[t] + non_terminal * gamma_t * next_values - self.values[t]

                # A_t = δ_t + γ^{L_t} λ A_{t+1}
                advantage = delta + non_terminal * gamma_t * lam * advantage
                self.returns[t] = advantage + self.values[t]

            self.advantages = self.returns - self.values

            if normalize_advantage:
                adv = self.advantages[:T]
                mean = adv.mean()
                std = adv.std() + 1e-8
                self.advantages[:T] = (adv - mean) / std
            return

        else:
            # multi-critic version (vectorized)
            advantage = torch.zeros_like(last_values)  # [N, num_critics]
            for t in reversed(range(T)):
                if t == T - 1:
                    next_values = last_values          # [N, num_critics]
                else:
                    next_values = self.values[t + 1]   # [N, num_critics]

                gamma_t = self.macro_discount[t]       # [N,1], broadcast along critics
                non_terminal = 1.0 - self.dones[t].float()  # [N,1]

                delta = self.rewards[t] + non_terminal * gamma_t * next_values - self.values[t]
                advantage = delta + non_terminal * gamma_t * lam * advantage
                self.returns[t] = advantage + self.values[t]

            # critic별 advantage 정규화 & weight 합성
            for critic_idx in range(self.num_critics):
                adv_i = self.returns[:T, :, critic_idx] - self.values[:T, :, critic_idx]
                mean_i = adv_i.mean()
                std_i = adv_i.std() + 1e-8
                self.advantages_group[:T, :, critic_idx] = (adv_i - mean_i) / std_i

            self.advantages = torch.sum(self.advantages_group * self.critic_weights, dim=-1, keepdim=True)
            
    @staticmethod
    def _slice_step(x, i):
        """Return the i-th timestep slice from x.
        - If x is a Mapping (dict / TensorDict-like), slice each leaf: {k: v[i]}
        - Else assume Tensor/TensorDict supports x[i] directly.
        """
        if isinstance(x, Mapping):
            return {k: v[i] for k, v in x.items()}
        return x[i]

    def generator(self):
        if self.training_type != "distillation":
            raise ValueError("This function is only available for distillation training.")

        for i in range(self.num_transitions_per_env):
            observations = self._slice_step(self.observations, i)

            if self.privileged_observations is not None:
                privileged_observations = self._slice_step(self.privileged_observations, i)
            else:
                privileged_observations = observations

            yield observations, privileged_observations, self.actions[i], self.privileged_actions[i], self.dones[i]

    @staticmethod
    def _get_batch(data, batch_idx):
        return TensorDict({k: v[batch_idx] for k, v in data.items()}) if isinstance(data, dict) else data[batch_idx]

    # for reinforcement learning with feedforward networks
    def mini_batch_generator(self, num_mini_batches, num_epochs=8):
        if self.training_type != "rl":
            raise ValueError("This function is only available for reinforcement learning training.")
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        indices = torch.randperm(num_mini_batches * mini_batch_size, requires_grad=False, device=self.device)

        # Observations (flatten T,N -> TN)
        if isinstance(self.observations, dict):
            observations = {k: v.flatten(0, 1) for k, v in self.observations.items()}
        else:
            observations = self.observations.flatten(0, 1)

        # Privileged obs
        if self.privileged_observations is not None:
            if isinstance(self.privileged_observations, dict):
                privileged_observations = {k: v.flatten(0, 1) for k, v in self.privileged_observations.items()}
            else:
                privileged_observations = self.privileged_observations.flatten(0, 1)
        else:
            privileged_observations = observations

        actions = self.actions.flatten(0, 1)

        # Values/returns/advantages (scalar or dict)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)

        advantages = self.advantages.flatten(0, 1)

        # PPO
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        if self.discrete_action:
            old_mu = None
            old_sigma = None
            old_logits = self.action_logits.flatten(0, 1)
        else:
            old_mu = self.mu.flatten(0, 1)
            old_sigma = self.sigma.flatten(0, 1)
            old_logits = None

        # RND
        if self.rnd_state_shape is not None:
            rnd_state = self.rnd_state.flatten(0, 1)

        for epoch in range(num_epochs):
            for i in range(num_mini_batches):
                start = i * mini_batch_size
                end = (i + 1) * mini_batch_size
                batch_idx = indices[start:end]

                # Create the mini-batch
                # -- Core
                obs_batch = self._get_batch(observations, batch_idx)
                priv_obs_batch = self._get_batch(privileged_observations, batch_idx)

                actions_batch = actions[batch_idx]
                # -- For PPO
                target_values_batch = values[batch_idx]
                returns_batch = returns[batch_idx]

                advantages_batch = advantages[batch_idx]
                old_actions_log_prob_batch = old_actions_log_prob[batch_idx]
                if self.discrete_action:
                    old_logits_batch = old_logits[batch_idx]
                    old_mu_batch = None
                    old_sigma_batch = None
                else:
                    old_mu_batch = old_mu[batch_idx]
                    old_sigma_batch = old_sigma[batch_idx]
                    old_logits_batch = None

                # -- For RND
                if self.rnd_state_shape is not None:
                    rnd_state_batch = rnd_state[batch_idx]
                else:
                    rnd_state_batch = None
                    
                yield (
                    obs_batch,
                    priv_obs_batch,
                    actions_batch,
                    target_values_batch,  # Tensor or dict[str, Tensor]
                    advantages_batch,
                    returns_batch,        # Tensor or dict[str, Tensor]
                    old_actions_log_prob_batch,
                    old_mu_batch,
                    old_sigma_batch,
                    old_logits_batch,
                    (None, None),
                    None,
                    rnd_state_batch,
                )

    def mini_batch_generator_with_teacher(self, num_mini_batches, num_epochs=8):
        # distillation(teacher) 정보가 없으면 에러
        if not hasattr(self, "privileged_actions") or self.privileged_actions is None:
            raise ValueError(
                "privileged_actions buffer is not initialized. "
                "Make sure 'distillation' is included in training_type when creating CustomRolloutStorage."
            )

        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        indices = torch.randperm(num_mini_batches * mini_batch_size, requires_grad=False, device=self.device)

        # Observations (flatten T,N -> TN)
        if isinstance(self.observations, dict):
            observations = {k: v.flatten(0, 1) for k, v in self.observations.items()}
        else:
            observations = self.observations.flatten(0, 1)

        if isinstance(self.prior_observations, dict):
            prior_observations = {k: v.flatten(0, 1) for k, v in self.prior_observations.items()}
        else:
            prior_observations = self.prior_observations.flatten(0, 1)

        # Privileged obs
        if self.privileged_observations is not None:
            if isinstance(self.privileged_observations, dict):
                privileged_observations = {k: v.flatten(0, 1) for k, v in self.privileged_observations.items()}
            else:
                privileged_observations = self.privileged_observations.flatten(0, 1)
        else:
            privileged_observations = observations

        # Student actions
        actions = self.actions.flatten(0, 1)
        # Teacher(teacher policy) actions
        teacher_actions = self.privileged_actions.flatten(0, 1)

        # Values/returns/advantages (scalar or dict)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)

        # PPO
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        if self.discrete_action:
            old_mu = None
            old_sigma = None
            old_logits = self.action_logits.flatten(0, 1)
        else:
            old_mu = self.mu.flatten(0, 1)
            old_sigma = self.sigma.flatten(0, 1)
            old_logits = None

        # RND
        if self.rnd_state_shape is not None:
            rnd_state = self.rnd_state.flatten(0, 1)
        else:
            rnd_state = None
            
        if self.teacher_valid is not None:
            teacher_valid = self.teacher_valid.flatten(0, 1)
        else:
            teacher_valid = None

        for epoch in range(num_epochs):
            for i in range(num_mini_batches):
                start = i * mini_batch_size
                end = (i + 1) * mini_batch_size
                batch_idx = indices[start:end]

                # Create the mini-batch
                obs_batch = self._get_batch(observations, batch_idx)
                priv_obs_batch = self._get_batch(privileged_observations, batch_idx)
                prior_obs_batch = self._get_batch(prior_observations, batch_idx)

                # student / teacher actions
                actions_batch = actions[batch_idx]
                teacher_actions_batch = teacher_actions[batch_idx]

                # -- For PPO
                target_values_batch = values[batch_idx]
                returns_batch = returns[batch_idx]

                advantages_batch = advantages[batch_idx]
                old_actions_log_prob_batch = old_actions_log_prob[batch_idx]
                if self.discrete_action:
                    old_logits_batch = old_logits[batch_idx]
                    old_mu_batch = None
                    old_sigma_batch = None
                else:
                    old_mu_batch = old_mu[batch_idx]
                    old_sigma_batch = old_sigma[batch_idx]
                    old_logits_batch = None

                # -- For RND
                if self.rnd_state_shape is not None:
                    rnd_state_batch = rnd_state[batch_idx]
                else:
                    rnd_state_batch = None

                if self.teacher_valid is not None:
                    teacher_valid_batch = teacher_valid[batch_idx]
                else:
                    teacher_valid_batch = None

                yield (
                    obs_batch,
                    priv_obs_batch,
                    actions_batch,          # student actions
                    prior_obs_batch,
                    teacher_actions_batch,  # teacher / privileged actions
                    target_values_batch,    # Tensor or dict[str, Tensor]
                    advantages_batch,
                    returns_batch,          # Tensor or dict[str, Tensor]
                    old_actions_log_prob_batch,
                    old_mu_batch,
                    old_sigma_batch,
                    old_logits_batch,
                    (None, None),
                    None,
                    rnd_state_batch,
                    teacher_valid_batch,
                )

    def action_chunk_mini_batch_generator(self, num_mini_batches: int, num_epochs: int = 8):
        if self.training_type != "rl":
            raise ValueError("This function is only available for reinforcement learning training.")

        if not self.chunked_action:
            raise ValueError("action_chunk_mini_batch_generator requires chunked_action=True")

        # [T, N, 1] -> [T, N] bool
        valid_mask = self.macro_valid.squeeze(-1) if self.macro_valid is not None \
                     else self.chunk_start.squeeze(-1).bool()
        valid_flat = valid_mask.view(-1)                   # [T*N]
        valid_indices = torch.nonzero(valid_flat, as_tuple=False).squeeze(-1)  # [M]

        # 유효 sample 이 너무 적으면 에러
        batch_size = valid_indices.numel()
        if batch_size == 0:
            raise RuntimeError("No valid macro transitions found (chunk_start/macro_valid are all zero).")

        mini_batch_size = batch_size // num_mini_batches
        if mini_batch_size == 0:
            raise RuntimeError(
                f"Not enough valid macro transitions ({batch_size}) for {num_mini_batches} mini batches."
            )

        # shuffle only valid indices
        perm = torch.randperm(batch_size, device=self.device)
        shuffled_valid_indices = valid_indices[perm[: mini_batch_size * num_mini_batches]]

        # ---- Flatten all buffers over [T, N] ----
        # Observations
        if isinstance(self.observations, dict):
            observations = {k: v.flatten(0, 1) for k, v in self.observations.items()}
        else:
            observations = self.observations.flatten(0, 1)

        # Privileged obs
        if self.privileged_observations is not None:
            if isinstance(self.privileged_observations, dict):
                privileged_observations = {
                    k: v.flatten(0, 1) for k, v in self.privileged_observations.items()
                }
            else:
                privileged_observations = self.privileged_observations.flatten(0, 1)
        else:
            privileged_observations = observations

        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)

        if self.discrete_action:
            old_mu = None
            old_sigma = None
            old_logits = self.action_logits.flatten(0, 1)
        else:
            old_mu = self.mu.flatten(0, 1)
            old_sigma = self.sigma.flatten(0, 1)
            old_logits = None

        if self.rnd_state_shape is not None:
            rnd_state = self.rnd_state.flatten(0, 1)
        else:
            rnd_state = None

        # ---- Yield mini-batches ----
        for _ in range(num_epochs):
            for i in range(num_mini_batches):
                start = i * mini_batch_size
                end = (i + 1) * mini_batch_size
                batch_idx = shuffled_valid_indices[start:end]

                obs_batch = self._get_batch(observations, batch_idx)
                priv_obs_batch = self._get_batch(privileged_observations, batch_idx)

                actions_batch = actions[batch_idx]

                target_values_batch = values[batch_idx]
                returns_batch = returns[batch_idx]
                advantages_batch = advantages[batch_idx]
                old_actions_log_prob_batch = old_actions_log_prob[batch_idx]

                if self.discrete_action:
                    old_logits_batch = old_logits[batch_idx]
                    old_mu_batch = None
                    old_sigma_batch = None
                else:
                    old_mu_batch = old_mu[batch_idx]
                    old_sigma_batch = old_sigma[batch_idx]
                    old_logits_batch = None

                if rnd_state is not None:
                    rnd_state_batch = rnd_state[batch_idx]
                else:
                    rnd_state_batch = None

                # feedforward policy: hidden_states=None, masks=None
                yield (
                    obs_batch,
                    priv_obs_batch,
                    actions_batch,
                    target_values_batch,
                    advantages_batch,
                    returns_batch,
                    old_actions_log_prob_batch,
                    old_mu_batch,
                    old_sigma_batch,
                    old_logits_batch,
                    (None, None),
                    None,
                    rnd_state_batch,
                )


    # for reinforcement learning with recurrent networks
    def recurrent_mini_batch_generator(self, num_mini_batches, num_epochs=8):
        # Discrete actions are not supported yet.
        if self.training_type != "rl":
            raise ValueError("This function is only available for reinforcement learning training.")

        # Build padded trajectories and masks
        padded_obs_trajectories, trajectory_masks = _split_and_pad_obs(self.observations, self.dones)

        if self.privileged_observations is not None:
            padded_privileged_obs_trajectories, _ = _split_and_pad_obs(self.privileged_observations, self.dones)
        else:
            padded_privileged_obs_trajectories = padded_obs_trajectories

        if self.rnd_state_shape is not None:
            padded_rnd_state_trajectories, _ = split_and_pad_trajectories(self.rnd_state, self.dones)
        else:
            padded_rnd_state_trajectories = None

        mini_batch_size = self.num_envs // num_mini_batches

        for ep in range(num_epochs):
            first_traj = 0
            for i in range(num_mini_batches):
                start = i * mini_batch_size
                stop = (i + 1) * mini_batch_size

                # dones: [T, N]
                dones = self.dones.squeeze(-1)
                last_was_done = torch.zeros_like(dones, dtype=torch.bool)
                last_was_done[1:] = dones[:-1]
                last_was_done[0] = True  # episode starts count as "after done"

                # how many trajectories in this env-slice
                trajectories_batch_size = torch.sum(last_was_done[:, start:stop])
                last_traj = first_traj + trajectories_batch_size

                # masks
                masks_batch = trajectory_masks[:, first_traj:last_traj]

                # obs
                if isinstance(padded_obs_trajectories, Mapping):
                    obs_batch = {k: v[:, first_traj:last_traj] for k, v in padded_obs_trajectories.items()}
                else:
                    obs_batch = padded_obs_trajectories[:, first_traj:last_traj]

                # priv obs
                if isinstance(padded_privileged_obs_trajectories, Mapping):
                    privileged_obs_batch = {k: v[:, first_traj:last_traj] for k, v in padded_privileged_obs_trajectories.items()}
                else:
                    privileged_obs_batch = padded_privileged_obs_trajectories[:, first_traj:last_traj]

                # RND
                rnd_state_batch = (
                    padded_rnd_state_trajectories[:, first_traj:last_traj] if padded_rnd_state_trajectories is not None else None
                )

                # flat slices over envs in [start:stop], keeping time dimension
                actions_batch = self.actions[:, start:stop]
                if self.discrete_action:
                    old_mu_batch = None
                    old_sigma_batch = None
                    old_logits_batch = self.action_logits[:, start:stop]
                else:
                    old_mu_batch = self.mu[:, start:stop]
                    old_sigma_batch = self.sigma[:, start:stop]
                    old_logits_batch = None

                returns_batch = self.returns[:, start:stop]
                values_batch = self.values[:, start:stop]

                advantages_batch = self.advantages[:, start:stop]
                old_actions_log_prob_batch = self.actions_log_prob[:, start:stop]

                # reshape saved hidden states to [num_layers, batch, hidden_dim]
                last_was_done_env_first = last_was_done.permute(1, 0)  # [N, T]

                if self.saved_hidden_states_a is not None:
                    assert self.saved_hidden_states_c is not None
                    hid_a_batch = [
                        self.saved_hidden_states_a[l].permute(2, 0, 1, 3)[last_was_done_env_first][first_traj:last_traj]
                        .transpose(1, 0)
                        .contiguous()
                        for l in range(len(self.saved_hidden_states_a))
                    ]
                    hid_c_batch = [
                        self.saved_hidden_states_c[l].permute(2, 0, 1, 3)[last_was_done_env_first][first_traj:last_traj]
                        .transpose(1, 0)
                        .contiguous()
                        for l in range(len(self.saved_hidden_states_c))
                    ]

                    # remove tuple for GRU (single-tuple convention used elsewhere)
                    hid_a_batch = hid_a_batch[0] if len(hid_a_batch) == 1 else hid_a_batch
                    hid_c_batch = hid_c_batch[0] if len(hid_c_batch) == 1 else hid_c_batch
                
                else:
                    hid_a_batch = None
                    hid_c_batch = None

                # Wrap dicts into TensorDict for symmetry with feedforward path
                obs_batch_td = TensorDict(obs_batch) if isinstance(obs_batch, Mapping) else obs_batch
                priv_obs_batch_td = TensorDict(privileged_obs_batch) if isinstance(privileged_obs_batch, Mapping) else privileged_obs_batch
                yield (
                    obs_batch_td,
                    priv_obs_batch_td,
                    actions_batch,
                    values_batch,        # Tensor or dict[str, Tensor]
                    advantages_batch,    # Tensor or dict[str, Tensor]
                    returns_batch,       # Tensor or dict[str, Tensor]
                    old_actions_log_prob_batch,
                    old_mu_batch,
                    old_sigma_batch,
                    old_logits_batch,
                    (hid_a_batch, hid_c_batch),
                    masks_batch,
                    rnd_state_batch,
                )

                first_traj = last_traj

    def distillation_mini_batch_generator(self, num_mini_batches: int, num_epochs: int = 1):
        if self.training_type != "distillation":
            raise ValueError("This function is only available for distillation training.")

        # Build padded trajectories and masks
        dones = self.dones.squeeze(-1) if self.dones.dim() == 3 else self.dones  # [T, N]
        padded_obs_trajectories, trajectory_masks = _split_and_pad_obs(self.observations, dones)

        if self.privileged_observations is not None:
            padded_privileged_obs_trajectories, _ = _split_and_pad_obs(self.privileged_observations, dones)
        else:
            padded_privileged_obs_trajectories = padded_obs_trajectories

        # Actions / privileged actions: [T, N, ...]
        # padded_actions_trajectories, _ = split_and_pad_trajectories(self.actions, dones)
        # if getattr(self, "privileged_actions", None) is not None:
        #     padded_privileged_actions_trajectories, _ = split_and_pad_trajectories(self.privileged_actions, dones)
        # else:
        #     padded_privileged_actions_trajectories = padded_actions_trajectories

        mini_batch_size = self.num_envs // num_mini_batches

        for _ in range(num_epochs):
            first_traj = 0
            for i in range(num_mini_batches):
                start = i * mini_batch_size
                stop = (i + 1) * mini_batch_size

                # dones: [T, N]
                last_was_done = torch.zeros_like(dones, dtype=torch.bool)
                last_was_done[1:] = dones[:-1]
                last_was_done[0] = True  # episode starts count as "after done"

                # how many trajectories in this env-slice
                trajectories_batch_size = torch.sum(last_was_done[:, start:stop])
                last_traj = first_traj + trajectories_batch_size

                # slice masks and padded trajectories over [traj_idx]
                masks_batch = trajectory_masks[:, first_traj:last_traj]

                # obs_batch / privileged_obs_batch: keep dict structure if needed
                if isinstance(padded_obs_trajectories, Mapping):
                    obs_batch = {k: v[:, first_traj:last_traj] for k, v in padded_obs_trajectories.items()}
                else:
                    obs_batch = padded_obs_trajectories[:, first_traj:last_traj]

                if isinstance(padded_privileged_obs_trajectories, Mapping):
                    privileged_obs_batch = {k: v[:, first_traj:last_traj] for k, v in padded_privileged_obs_trajectories.items()}
                else:
                    privileged_obs_batch = padded_privileged_obs_trajectories[:, first_traj:last_traj]

                # actions / privileged_actions
                actions_batch = self.actions[:, start:stop]
                privileged_actions_batch = self.privileged_actions[:, start:stop]

                # Wrap dicts into TensorDict for symmetry with feedforward path
                obs_batch_td = TensorDict(obs_batch) if isinstance(obs_batch, Mapping) else obs_batch
                priv_obs_batch_td = TensorDict(privileged_obs_batch) if isinstance(privileged_obs_batch, Mapping) else privileged_obs_batch

                yield (
                    obs_batch_td,
                    priv_obs_batch_td,
                    actions_batch,
                    privileged_actions_batch,
                    masks_batch,
                )

                first_traj = last_traj

    # def distillation_action_chunk_mini_batch_generator(self, num_mini_batches: int, num_epochs: int = 1):
    #     """
    #     Chunked-action distillation mini-batch generator.

    #     각 (t, env) 에서 chunk_start[t, env] == 1 인 지점을 하나의 샘플로 보고,
    #     - obs_batch_td: s_t (chunk 시작 시점 상태, 시간축 없음)
    #     - actions_batch: a_t:t+h (패딩된 action 시퀀스, shape [L_max, B, ...])
    #     - privileged_actions_batch: teacher action 시퀀스, 같은 shape
    #     - masks_batch: 해당 위치가 유효한 step 인지 표시하는 mask, shape [L_max, B]
    #     를 반환합니다.
    #     """
    #     if self.training_type != "distillation":
    #         raise ValueError("This function is only available for distillation training.")
    #     if not self.chunked_action or self.chunk_start is None:
    #         raise ValueError("chunked_action=True 및 chunk_start 버퍼가 필요합니다.")

    #     # [T, N]
    #     T = self.num_transitions_per_env
    #     N = self.num_envs
    #     chunk_start = self.chunk_start.squeeze(-1).bool()  # [T, N]

    #     # --- 1) chunk 메타데이터 계산: (start_t, env, length) 리스트 ---
    #     chunk_starts: list[int] = []
    #     chunk_envs: list[int] = []
    #     chunk_lengths: list[int] = []

    #     for env in range(N):
    #         starts_env = torch.nonzero(chunk_start[:, env], as_tuple=False).flatten()
    #         if starts_env.numel() == 0:
    #             continue

    #         for idx, s in enumerate(starts_env):
    #             s = s.item()
    #             if idx + 1 < starts_env.numel():
    #                 e = starts_env[idx + 1].item()  # 다음 chunk 시작 전까지만
    #             else:
    #                 e = T  # 마지막 chunk는 rollout 끝까지
    #             length = e - s
    #             if length <= 0:
    #                 continue
    #             chunk_starts.append(s)
    #             chunk_envs.append(env)
    #             chunk_lengths.append(length)

    #     num_chunks = len(chunk_starts)
    #     if num_chunks == 0:
    #         return  # 생성할 chunk가 없음

    #     max_len = max(chunk_lengths)

    #     device = self.device

    #     # --- 2) chunk별 시작 상태(obs) 모으기 ---
    #     # obs_chunks: [num_chunks, *obs_shape]
    #     if isinstance(self.observations, Mapping):
    #         # dict-of-tensor 관찰
    #         obs_chunks = {
    #             k: torch.zeros(num_chunks, *v.shape[2:], device=device)
    #             for k, v in self.observations.items()
    #         }
    #         for i in range(num_chunks):
    #             t = chunk_starts[i]
    #             env = chunk_envs[i]
    #             for k in obs_chunks.keys():
    #                 obs_chunks[k][i].copy_(self.observations[k][t, env])
    #     else:
    #         obs_chunks = torch.zeros(num_chunks, *self.observations.shape[2:], device=device)
    #         for i in range(num_chunks):
    #             t = chunk_starts[i]
    #             env = chunk_envs[i]
    #             obs_chunks[i].copy_(self.observations[t, env])

    #     # privileged_obs도 있으면 같은 방식으로, 없으면 obs 재사용
    #     if self.privileged_observations is not None:
    #         if isinstance(self.privileged_observations, Mapping):
    #             priv_obs_chunks = {
    #                 k: torch.zeros(num_chunks, *v.shape[2:], device=device)
    #                 for k, v in self.privileged_observations.items()
    #             }
    #             for i in range(num_chunks):
    #                 t = chunk_starts[i]
    #                 env = chunk_envs[i]
    #                 for k in priv_obs_chunks.keys():
    #                     priv_obs_chunks[k][i].copy_(self.privileged_observations[k][t, env])
    #         else:
    #             priv_obs_chunks = torch.zeros(num_chunks, *self.privileged_observations.shape[2:], device=device)
    #             for i in range(num_chunks):
    #                 t = chunk_starts[i]
    #                 env = chunk_envs[i]
    #                 priv_obs_chunks[i].copy_(self.privileged_observations[t, env])
    #     else:
    #         priv_obs_chunks = obs_chunks

    #     # --- 3) action / privileged_action 시퀀스 패딩해서 모으기 ---
    #     # actions: [T, N, *A]
    #     act_shape = self.actions.shape[2:]

    #     # time-first로 만들어두면 나중에 인덱싱이 편함: [L_max, num_chunks, *A]
    #     actions_chunks = torch.zeros(max_len, num_chunks, *act_shape, device=device)
    #     privileged_actions_chunks = torch.zeros(max_len, num_chunks, *act_shape, device=device)
    #     masks = torch.zeros(max_len, num_chunks, device=device, dtype=torch.bool)

    #     for i in range(num_chunks):
    #         t0 = chunk_starts[i]
    #         env = chunk_envs[i]
    #         length = chunk_lengths[i]

    #         actions_seq = self.actions[t0 : t0 + length, env]  # [length, *A]
    #         priv_actions_seq = self.privileged_actions[t0 : t0 + length, env]

    #         actions_chunks[:length, i].copy_(actions_seq)
    #         privileged_actions_chunks[:length, i].copy_(priv_actions_seq)
    #         masks[:length, i] = True

    #     # --- 4) mini-batch 쪼개기 (chunk 단위) ---
    #     batch_size = num_chunks
    #     mini_batch_size = batch_size // num_mini_batches
    #     if mini_batch_size == 0:
    #         raise ValueError(f"num_mini_batches={num_mini_batches} 가 너무 커서 "
    #                          f"chunk 개수({batch_size})보다 많습니다.")

    #     indices = torch.randperm(num_mini_batches * mini_batch_size, device=device)

    #     for _ in range(num_epochs):
    #         for i in range(num_mini_batches):
    #             start = i * mini_batch_size
    #             end = (i + 1) * mini_batch_size
    #             batch_idx = indices[start:end]

    #             # 시작 상태 batch: [B, *obs_shape]
    #             if isinstance(obs_chunks, Mapping):
    #                 obs_batch = {k: v[batch_idx] for k, v in obs_chunks.items()}
    #                 obs_batch_td = TensorDict(obs_batch)
    #             else:
    #                 obs_batch = obs_chunks[batch_idx]
    #                 obs_batch_td = obs_batch

    #             if isinstance(priv_obs_chunks, Mapping):
    #                 priv_obs_batch = {k: v[batch_idx] for k, v in priv_obs_chunks.items()}
    #                 priv_obs_batch_td = TensorDict(priv_obs_batch)
    #             else:
    #                 priv_obs_batch = priv_obs_chunks[batch_idx]
    #                 priv_obs_batch_td = priv_obs_batch

    #             # action 시퀀스: [L_max, B, *A]
    #             actions_batch = actions_chunks[:, batch_idx]
    #             privileged_actions_batch = privileged_actions_chunks[:, batch_idx]
    #             masks_batch = masks[:, batch_idx]
                
    #             yield (
    #                 obs_batch_td,             # s_t, [B, *obs]
    #                 priv_obs_batch_td,        # privileged s_t, [B, *obs] (또는 obs와 동일)
    #                 actions_batch,            # a_t:t+h, [L_max, B, *A]
    #                 privileged_actions_batch, # privileged a_t:t+h, [L_max, B, *A]
    #                 masks_batch,              # [L_max, B]
    #             )
    
    # def distillation_action_chunk_mini_batch_generator(self, num_mini_batches: int, num_epochs: int = 1):
    #     """
    #     Chunked-action distillation mini-batch generator.

    #     각 (t, env) 에서 chunk_start[t, env] == 1 인 지점을 하나의 샘플로 보고,
    #     - obs_batch_td: s_t (chunk 시작 시점 상태, 시간축 없음)
    #     - actions_batch: a_t:t+h (패딩된 action 시퀀스, shape [L_max, B, ...])
    #     - privileged_actions_batch: teacher action 시퀀스, 같은 shape
    #     - masks_batch: 해당 위치가 유효한 step 인지 표시하는 mask, shape [L_max, B]
    #     를 반환합니다.
    #     """
    #     if self.training_type != "distillation":
    #         raise ValueError("This function is only available for distillation training.")
    #     if not self.chunked_action or self.chunk_start is None:
    #         raise ValueError("chunked_action=True 및 chunk_start 버퍼가 필요합니다.")

    #     device = self.device

    #     # [T, N]
    #     T = self.num_transitions_per_env
    #     N = self.num_envs
    #     chunk_start = self.chunk_start.squeeze(-1).bool()  # [T, N]

    #     # --- 1) chunk 메타데이터 계산: (start_t, env, length) 리스트 ---
    #     chunk_starts: list[int] = []
    #     chunk_envs: list[int] = []
    #     chunk_lengths: list[int] = []

    #     for env in range(N):
    #         starts_env = torch.nonzero(chunk_start[:, env], as_tuple=False).flatten()
    #         if starts_env.numel() == 0:
    #             continue

    #         for idx, s in enumerate(starts_env):
    #             s = s.item()
    #             if idx + 1 < starts_env.numel():
    #                 e = starts_env[idx + 1].item()  # 다음 chunk 시작 전까지만
    #             else:
    #                 e = T  # 마지막 chunk는 rollout 끝까지
    #             length = e - s
    #             if length <= 0:
    #                 continue
    #             chunk_starts.append(s)
    #             chunk_envs.append(env)
    #             chunk_lengths.append(length)

    #     num_chunks = len(chunk_starts)
    #     if num_chunks == 0:
    #         return  # 생성할 chunk가 없음

    #     # 텐서로 변환
    #     starts = torch.tensor(chunk_starts, device=device, dtype=torch.long)   # [B]
    #     envs   = torch.tensor(chunk_envs,   device=device, dtype=torch.long)   # [B]
    #     lens   = torch.tensor(chunk_lengths, device=device, dtype=torch.long)  # [B]
    #     max_len = int(lens.max().item())
    #     B = num_chunks

    #     # --- 2) chunk별 시작 상태(obs) 모으기 (벡터화) ---
    #     # observations: [T, N, ...]
    #     if isinstance(self.observations, Mapping):
    #         # dict-of-tensor
    #         obs_chunks = {
    #             k: v[starts, envs]  # advanced indexing → [B, *obs]
    #             for k, v in self.observations.items()
    #         }
    #     else:
    #         obs_chunks = self.observations[starts, envs]  # [B, *obs]

    #     # privileged_obs도 있으면 같은 방식으로, 없으면 obs 재사용
    #     if self.privileged_observations is not None:
    #         if isinstance(self.privileged_observations, Mapping):
    #             priv_obs_chunks = {
    #                 k: v[starts, envs]
    #                 for k, v in self.privileged_observations.items()
    #             }
    #         else:
    #             priv_obs_chunks = self.privileged_observations[starts, envs]
    #     else:
    #         priv_obs_chunks = obs_chunks

    #     # --- 3) action / privileged_action 시퀀스 패딩해서 모으기 (벡터화) ---
    #     # actions: [T, N, *A]
    #     act_shape = self.actions.shape[2:]

    #     # time offsets: [L_max, 1]
    #     time_offsets = torch.arange(max_len, device=device).unsqueeze(1)          # [L, 1]
    #     # 각 chunk의 시작시점에 offset 더해서 실제 time index: [L, B]
    #     time_idx = starts.unsqueeze(0) + time_offsets                             # [L, B]
    #     # 유효 위치 mask: offset < length
    #     valid = time_offsets < lens.unsqueeze(0)                                  # [L, B] bool

    #     # out-of-range는 임시로 0으로 클램프 (어차피 mask로 가릴 거라 값은 안 씀)
    #     time_idx = time_idx.clamp_(0, T - 1)

    #     # env 인덱스: [L, B]
    #     env_idx = envs.unsqueeze(0).expand_as(time_idx)                           # [L, B]

    #     # 평탄화해서 한 번에 gather: [L*B, ...]
    #     flat_time = time_idx.reshape(-1)
    #     flat_env  = env_idx.reshape(-1)

    #     actions_flat = self.actions[flat_time, flat_env]                          # [L*B, *A]
    #     priv_actions_flat = self.privileged_actions[flat_time, flat_env]         # [L*B, *A]

    #     # 다시 [L, B, *A]로 reshape
    #     actions_chunks = actions_flat.view(max_len, B, *act_shape)               # [L, B, *A]
    #     privileged_actions_chunks = priv_actions_flat.view(max_len, B, *act_shape)
    #     masks = valid                                                             # [L, B] bool

    #     # --- 4) mini-batch 쪼개기 (chunk 단위) ---
    #     batch_size = num_chunks
    #     mini_batch_size = batch_size // num_mini_batches
    #     if mini_batch_size == 0:
    #         raise ValueError(
    #             f"num_mini_batches={num_mini_batches} 가 너무 커서 "
    #             f"chunk 개수({batch_size})보다 많습니다."
    #         )

    #     indices = torch.randperm(num_mini_batches * mini_batch_size, device=device)

    #     for _ in range(num_epochs):
    #         for i in range(num_mini_batches):
    #             start = i * mini_batch_size
    #             end = (i + 1) * mini_batch_size
    #             batch_idx = indices[start:end]  # [B']

    #             # 시작 상태 batch: [B', *obs_shape]
    #             if isinstance(obs_chunks, Mapping):
    #                 obs_batch = {k: v[batch_idx] for k, v in obs_chunks.items()}
    #                 obs_batch_td = TensorDict(obs_batch)
    #             else:
    #                 obs_batch_td = obs_chunks[batch_idx]

    #             if isinstance(priv_obs_chunks, Mapping):
    #                 priv_obs_batch = {k: v[batch_idx] for k, v in priv_obs_chunks.items()}
    #                 priv_obs_batch_td = TensorDict(priv_obs_batch)
    #             else:
    #                 priv_obs_batch_td = priv_obs_chunks[batch_idx]

    #             # action 시퀀스: [L_max, B', *A]
    #             actions_batch = actions_chunks[:, batch_idx]
    #             privileged_actions_batch = privileged_actions_chunks[:, batch_idx]
    #             masks_batch = masks[:, batch_idx]

    #             yield (
    #                 obs_batch_td,             # s_t, [B', *obs]
    #                 priv_obs_batch_td,        # privileged s_t, [B', *obs] (또는 obs와 동일)
    #                 actions_batch,            # a_t:t+h, [L_max, B', *A]
    #                 privileged_actions_batch, # privileged a_t:t+h, [L_max, B', *A]
    #                 masks_batch,              # [L_max, B']
    #             )