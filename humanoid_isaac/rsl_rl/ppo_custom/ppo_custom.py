# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations
import torch
import torch.nn as nn
from torch.distributions import Categorical, kl_divergence

from rsl_rl.algorithms import PPO
from humanoid_isaac.rsl_rl.custom_rollout_storage import CustomRolloutStorage
from humanoid_isaac.rsl_rl.pulse import VQPolicy
from .discrete_actor_critic import DiscreteActorCritic
from rsl_rl.modules import ActorCritic, ActorCriticRecurrent


class PPOCustom(PPO):
    """Extended PPO that supports discrete / multi-discrete action spaces.
    - If policy.is_discrete is True, uses categorical KL for adaptive LR.
    - Otherwise falls back to Gaussian KL (default).
    """

    def __init__(self, *args, **kwargs):
        if kwargs.get("action_horizon", None):
            self.action_horizon = kwargs.pop("action_horizon")

        if "min_learning_rate" in kwargs:
            self.min_learning_rate = kwargs.pop("min_learning_rate")
        else:
            self.min_learning_rate = 1e-5
            
        if "max_learning_rate" in kwargs:
            self.max_learning_rate = kwargs.pop("max_learning_rate")
        else:
            self.max_learning_rate = 1e-2
        
        # self.min_learning_rate = 1e-5
        # self.max_learning_rate = 1e-2
        
        super().__init__(*args, **kwargs)
        self.policy: ActorCritic | DiscreteActorCritic | ActorCriticRecurrent
        self.discrete_action = getattr(self.policy, "discrete_action", False)
        self.use_gsde = getattr(self.policy, "use_gsde", False)
        if self.use_gsde:
            self.sde_sample_freq = getattr(self.policy, "sde_sample_freq", False)

    # --------------------------------------------------------------------- #
    #  Init storage + macro buffers
    # --------------------------------------------------------------------- #
    def init_storage(
        self, training_type, num_envs, num_transitions_per_env,
        actor_obs_shape, critic_obs_shape, actions_shape
    ):
        # create memory for RND as well :)
        if self.rnd:
            rnd_state_shape = [self.rnd.num_states]
        else:
            rnd_state_shape = None
        # create rollout storage

        self.storage: CustomRolloutStorage = CustomRolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            actions_shape,
            rnd_state_shape,
            self.device,
            discrete_action=self.discrete_action,
            chunked_action=hasattr(self, "action_horizon"),
            # use_gsde=self.use_gsde
        )
        self.transition = CustomRolloutStorage.Transition()
        self.num_envs = num_envs
        self.actions_shape = actions_shape
        if hasattr(self, "action_horizon"):
            self._init_macro_buffers(num_envs)

    def _init_macro_buffers(self, num_envs: int):
        device = self.device

        # [N] bool, 처음엔 전부 inactive
        self.macro_active = torch.zeros(num_envs, dtype=torch.bool, device=device)
        # [N, 1] 누적 보상
        self.macro_return = torch.zeros(num_envs, 1, device=device)

        # 시작 시점 정보 (lazy allocate)
        self.macro_start_obs = None
        self.macro_start_critic_obs = None
        self.macro_start_value = None
        self.macro_start_logprob = None

        # 실제 high-level action (샘플된 action)
        self.macro_start_actions = None

        # 분포 파라미터
        self.macro_start_mu = None
        self.macro_start_sigma = None
        self.macro_start_logits = None

        # RNN hidden state 필요하면 여기에
        self.macro_start_hidden = None
        self.macro_discount = torch.ones(num_envs, 1, device=device)

    # --------------------------------------------------------------------- #
    #  act: primitive step forward + macro 시작/종료 관리
    # --------------------------------------------------------------------- #
    def act(self, obs, critic_obs, chunk_start=None):
        """
        obs: [N, ...]
        critic_obs: [N, ...]
        chunk_start: None 이거나 [N] / [N,1] (1이면 macro 시작)
        """

        # recurrent면 hidden state 백업
        if self.policy.is_recurrent:
            hidden_states = self.policy.get_hidden_states()
        else:
            hidden_states = None

        # 1) policy forward
        if self.use_gsde and (not self.discrete_action):
            if not hasattr(self, "_sde_eps"):
                self.reset_noise()
 
        actions = self.policy.act(obs)
        values = self.policy.evaluate(critic_obs)              # [N, 1] (가정)
        actions_log_prob = self.policy.get_actions_log_prob(actions)  # [N, 1]

        # 2) 분포 파라미터
        if self.discrete_action:
            action_logits = self.policy.action_logits_flat     # [N, K]
            action_mean = None
            action_sigma = None
        else:
            action_mean = self.policy.action_mean              # [N, A]
            action_sigma = self.policy.action_std              # [N, A]
            action_logits = None

        # 3) primitive transition에만 기록 (rollout에 바로 넣지는 않음)
        self.transition.actions = actions.detach()
        self.transition.values = values.detach()
        self.transition.actions_log_prob = actions_log_prob.detach()
        self.transition.observations = obs
        self.transition.privileged_observations = critic_obs

        if self.discrete_action:
            self.transition.action_logits = action_logits.detach()
        else:
            self.transition.action_mean = action_mean.detach()
            self.transition.action_sigma = action_sigma.detach()

        if hidden_states is not None:
            self.transition.hidden_states = hidden_states

        # 4) chunk_start 기반으로 macro 종료 + 새 macro 시작 (macro 모드일 때만)
        if chunk_start is not None and hasattr(self, "action_horizon"):
            chunk_start_mask = chunk_start.view(-1) > 0  # [N] bool

            # (1) 끝난 macro flush (이전에 active였고, 지금 새 chunk_start가 온 env들)
            end_mask = chunk_start_mask & self.macro_active
            if end_mask.any():
                # terminal 아님 (다음 state가 있으므로 next_values=현재 values)
                terminal_mask = torch.zeros_like(end_mask, dtype=torch.bool, device=self.device)
                self._flush_macro(
                    end_mask,
                    next_values=values.detach(),
                    terminal_mask=terminal_mask,
                )

            # (2) 새 macro 시작 → 이 시점의 action/value/logprob/분포 저장
            if chunk_start_mask.any():
                self.macro_active[chunk_start_mask] = True
                self.macro_return[chunk_start_mask] = 0.0
                self.macro_discount[chunk_start_mask] = 1.0

                if self.macro_start_obs is None:
                    # 처음 한 번은 통째로 allocate
                    self.macro_start_obs = obs.clone()
                    self.macro_start_critic_obs = critic_obs.clone()
                    self.macro_start_value = values.detach().clone()
                    self.macro_start_logprob = actions_log_prob.detach().clone()
                    self.macro_start_actions = actions.detach().clone()
                    if self.discrete_action:
                        self.macro_start_logits = action_logits.detach().clone()
                    else:
                        self.macro_start_mu = action_mean.detach().clone()
                        self.macro_start_sigma = action_sigma.detach().clone()
                    if hidden_states is not None:
                        self.macro_start_hidden = hidden_states
                else:
                    # 이후부터는 mask로 필요한 env만 덮어쓰기
                    self.macro_start_obs[chunk_start_mask] = obs[chunk_start_mask]
                    self.macro_start_critic_obs[chunk_start_mask] = critic_obs[chunk_start_mask]
                    self.macro_start_value[chunk_start_mask] = values.detach()[chunk_start_mask]
                    self.macro_start_logprob[chunk_start_mask] = actions_log_prob.detach()[chunk_start_mask]
                    self.macro_start_actions[chunk_start_mask] = actions.detach()[chunk_start_mask]
                    if self.discrete_action:
                        self.macro_start_logits[chunk_start_mask] = action_logits.detach()[chunk_start_mask]
                    else:
                        self.macro_start_mu[chunk_start_mask] = action_mean.detach()[chunk_start_mask]
                        self.macro_start_sigma[chunk_start_mask] = action_sigma.detach()[chunk_start_mask]
                    if hidden_states is not None and self.macro_start_hidden is not None:
                        self.macro_start_hidden[chunk_start_mask] = hidden_states[chunk_start_mask]

            # transition에도 chunk_start 저장 (storage가 쓸 일 있으면)
            self.transition.chunk_start = chunk_start

        return actions.detach()

    # --------------------------------------------------------------------- #
    #  process_env_step: reward 누적 + done으로 macro 종료
    # --------------------------------------------------------------------- #
    def process_env_step(self, rewards, dones, infos):
        """
        rewards: [N] or [N,1]
        dones: [N] or [N,1]
        infos: dict
        """

        # shape 정리
        rewards = rewards.clone()          # [N] or [N,1]
        dones = dones.view(-1)            # [N]
        self.transition.dones = dones

        # --- RND + time_outs 기존 로직 유지 ---
        if self.rnd:
            rnd_state = infos["observations"]["rnd_state"]
            self.intrinsic_rewards, rnd_state = self.rnd.get_intrinsic_reward(rnd_state)
            rewards = rewards + self.intrinsic_rewards
            self.transition.rnd_state = rnd_state.clone()

        if "time_outs" in infos:
            time_outs = infos["time_outs"].to(self.device)  # [N]
            v = self.transition.values.view(-1)             # [N] 로 가정
            rewards = rewards + self.gamma * v * time_outs

        self.transition.rewards = rewards

        if hasattr(self, "action_horizon"):
            # --- 1) macro active인 env에 reward 누적 (벡터화) ---
            active_mask = self.macro_active  # [N] bool
            if active_mask.any():
                r = rewards.view(-1, 1)  # [N,1]
                self.macro_return[active_mask] += self.macro_discount[active_mask] * r[active_mask]
                self.macro_discount[active_mask] *= self.gamma

            # --- 2) done으로 끝난 macro flush (벡터화) ---
            end_mask = active_mask & dones.bool()  # [N] bool
            if end_mask.any():
                # done이면 다음 state value는 0
                next_values = torch.zeros_like(self.macro_start_value)
                terminal_mask = end_mask  # 끝난 env만 terminal=True
                self._flush_macro(end_mask, next_values, terminal_mask)

            # primitive transition은 macro 모드에선 storage에 안 넣고 바로 버림
            self.transition.clear()
            self.policy.reset(dones.view(-1, 1))
        else:
            # 일반 PPO path
            self.storage.add_transitions(self.transition)
            self.transition.clear()
            self.policy.reset(dones.view(-1, 1))

    # --------------------------------------------------------------------- #
    #  flush: macro 하나를 rollout storage에 한 step으로 기록
    # --------------------------------------------------------------------- #
    def _flush_macro(self, end_mask: torch.Tensor,
                     next_values: torch.Tensor,
                     terminal_mask: torch.Tensor):
        """
        end_mask: [N] bool, 이번 step에서 macro가 끝난 env들
        next_values: [N, 1], V(s_next)
        terminal_mask: [N] bool, terminal macro (done)
        """
        if not end_mask.any():
            return

        # 새 Transition 하나 생성
        macro_tr = CustomRolloutStorage.Transition()

        # macro 시작 시점 정보들 그대로 복사
        macro_tr.observations = self.macro_start_obs
        macro_tr.privileged_observations = self.macro_start_critic_obs

        # high-level action: 시작 시점에서 샘플된 action
        macro_tr.actions = self.macro_start_actions

        if self.discrete_action:
            macro_tr.action_logits = self.macro_start_logits
        else:
            macro_tr.action_mean = self.macro_start_mu
            macro_tr.action_sigma = self.macro_start_sigma

        macro_tr.actions_log_prob = self.macro_start_logprob
        macro_tr.values = self.macro_start_value

        # reward는 누적값 (모든 env에 대해 들고 있지만,
        # 실제로 유효하게 쓸 env는 end_mask (또는 storage.macro_valid)로 필터링한다고 가정)
        macro_tr.rewards = self.macro_return

        # done 표시
        macro_tr.dones = terminal_mask.view(-1, 1).float()

        # chunk_start: macro 단위 step → 이번에 끝난 env들만 1
        macro_tr.chunk_start = end_mask.view(-1, 1).float()
        macro_tr.macro_discount = self.macro_discount

        # (선택) macro_valid를 Transition에 심어두고,
        # RolloutStorage.add_transitions에서 self.macro_valid[self.step]에 복사하도록 구현했다는 가정.
        # macro_tr.macro_valid = end_mask.view(-1, 1)

        # storage에 기록
        self.storage.add_transitions(macro_tr)

        # macro 버퍼 정리
        self.macro_active[end_mask] = False
        self.macro_return[end_mask] = 0.0
        self.macro_discount[end_mask] = 1.0
        # 시작 정보는 남겨둬도 다음 macro 시작 시 덮어쓰기되므로 굳이 zero-out 안 해도 됨

    # --------------------------------------------------------------------- #
    #  update / compute_returns (기존 PPO + 기존 macro generator 활용)
    # --------------------------------------------------------------------- #
    def update(self):
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        mean_aux_loss_dict = {}
        mean_rnd_loss = 0 if self.rnd else None
        mean_symmetry_loss = 0 if self.symmetry else None

        if self.policy.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )
        elif hasattr(self, "action_horizon"):
            generator = self.storage.action_chunk_mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )
        else:
            generator = self.storage.mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )

        for (
            obs_batch,
            critic_obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            old_logits_batch,
            hid_states_batch,
            masks_batch,
            rnd_state_batch,
        ) in generator:

            original_batch_size = actions_batch.shape[0]
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (
                        advantages_batch.std() + 1e-8
                    )

            # recompute new dist/value
            self.policy.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            value_batch = self.policy.evaluate(
                critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1]
            )

            if self.discrete_action:
                logits_batch = self.policy.action_logits_flat[:original_batch_size]
            else:
                mu_batch = self.policy.action_mean[:original_batch_size]
                sigma_batch = self.policy.action_std[:original_batch_size]
            entropy_batch = self.policy.entropy[:original_batch_size]

            # --- KL computation (modified) ---
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    if self.discrete_action:
                        old_chunks = torch.split(
                            old_logits_batch, self.policy.logits_split, dim=-1
                        )
                        new_chunks = torch.split(
                            logits_batch, self.policy.logits_split, dim=-1
                        )
                        kls = []
                        for o, n in zip(old_chunks, new_chunks):
                            p_old = Categorical(logits=o)
                            p_new = Categorical(logits=n)
                            kls.append(kl_divergence(p_old, p_new))
                        kl = torch.stack(kls, dim=-1).sum(dim=-1)
                        kl_mean = kl.mean()
                    else:
                        kl = torch.sum(
                            torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                            + (torch.square(old_sigma_batch)
                               + torch.square(old_mu_batch - mu_batch))
                            / (2.0 * torch.square(sigma_batch))
                            - 0.5,
                            axis=-1,
                        )
                        kl_mean = torch.mean(kl)

                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(
                            kl_mean, op=torch.distributed.ReduceOp.SUM
                        )
                        kl_mean /= self.gpu_world_size

                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(self.min_learning_rate, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(self.max_learning_rate, self.learning_rate * 1.5)

                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    for pg in self.optimizer.param_groups:
                        pg["lr"] = self.learning_rate

            ratio = torch.exp(
                actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch)
            )

            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy_batch.mean()
            )

            if hasattr(self.policy, "loss"):
                aux_loss_dict = self.policy.loss()
                for key, aux_loss in aux_loss_dict.items():
                    loss += aux_loss
                    if key not in mean_aux_loss_dict:
                        mean_aux_loss_dict[key] = 0.0
                    mean_aux_loss_dict[key] += aux_loss.item()

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()

        self.storage.clear()
        num_updates = self.num_learning_epochs * self.num_mini_batches
        loss_dict = {
            "value_function": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
        }
        loss_dict.update({k: v / num_updates for k, v in mean_aux_loss_dict.items()})
        return loss_dict

    def compute_returns(self, last_critic_obs):
        last_values = self.policy.evaluate(last_critic_obs).detach()

        if not hasattr(self, "action_horizon"):
            # primitive 모드: 평소처럼
            self.storage.compute_returns(
                last_values,
                self.gamma,  # primitive γ
                self.lam,
                normalize_advantage=not self.normalize_advantage_per_mini_batch,
            )
        else:
            # macro 모드: compute_macro_returns 안에서 self.macro_discount(=γ^{L_i}) 사용
            self.storage.compute_macro_returns(
                last_values,
                self.gamma,  # primitive γ를 넘기지만, 실제로는 macro_discount만 사용해도 됨 unused
                self.lam,
                normalize_advantage=not self.normalize_advantage_per_mini_batch,
            )