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
from humanoid_isaac.rsl_rl.ppo_custom.discrete_actor_critic import DiscreteActorCritic
from rsl_rl.modules import ActorCritic, ActorCriticRecurrent
import torch.nn.functional as F

class DAggerPPO(PPO):
    """
    Algorithm for DMP (Decoupled Motion Prior)
    1. Stage 1 : DAgger on seen data.
    2. Stage 2 : Transition to RL loss via interpolation
    3. Stage 3 : Pure RL on with unseen data. (No changes in algorithm.)
    
    Require : 
    - Priors (Assume to be discrete)
    - Signal that transitions
    
    """

    def __init__(self,
                 policy,
                 num_learning_epochs=1,
                 num_mini_batches=1,
                 clip_param=0.2,
                 gamma=0.998,
                 lam=0.95,
                 value_loss_coef=1.0,
                 entropy_coef=0.0,
                 learning_rate=1e-3,
                 max_grad_norm=1.0,
                 use_clipped_value_loss=True,
                 schedule="fixed",
                 desired_kl=0.01,
                 device="cpu",
                 normalize_advantage_per_mini_batch=False,
                 # RND parameters
                 rnd_cfg: dict | None = None,
                 # Symmetry parameters
                 symmetry_cfg: dict | None = None,
                 # Distributed training parameters
                 multi_gpu_cfg: dict | None = None,
                 use_teacher: bool = False,
                 residual_decay_weight: float = 0.9,):
        super().__init__(
            policy, num_learning_epochs, num_mini_batches, clip_param, gamma, lam,
            value_loss_coef, entropy_coef, learning_rate, max_grad_norm, use_clipped_value_loss,
            schedule, desired_kl, device, normalize_advantage_per_mini_batch,
            rnd_cfg, symmetry_cfg, multi_gpu_cfg
        )
        self.policy: ActorCritic | DiscreteActorCritic | ActorCriticRecurrent
        self.discrete_action = getattr(self.policy, "discrete_action", False)
        self.distillation_coef = 1.
        self.recon_type = "rmse"
        self.use_teacher = use_teacher
        self.residual_decay_weight = residual_decay_weight

    # --------------------------------------------------------------------- #
    #  Init storage + macro buffers
    # --------------------------------------------------------------------- #
    def init_storage(
        self, training_type, num_envs, num_transitions_per_env, actor_obs_shape, 
        critic_obs_shape, actions_shape, privileged_actions_shape, prior_obs_shape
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
            # actions_shape, # privileged_actions_shape,
            rnd_state_shape,
            self.device,
            discrete_action=self.discrete_action,
            prior_obs_shape=[{key.replace('base_',''): val for key, val in prior_obs_shape[0].items()}],
            use_teacher_mask=self.use_extra
        )
        self.transition = CustomRolloutStorage.Transition()

    def act(self, obs, critic_obs, base_obs):
        # recurrent면 hidden state 백업
        if self.policy.is_recurrent:
            hidden_states = self.policy.get_hidden_states()
        else:
            hidden_states = None

        # 1) policy forward
        actions = self.policy.act(obs)                         # [N, A] or [N, num_discrete]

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

        if self.distillation_coef > 0.:
            if hasattr(self, 'teacher'):
                # teacher가 로드된 경우: dmp_runner에서 teacher_obs_normalizer를 적용한
                # normalized base_obs (dict)를 그대로 받아 사용
                with torch.no_grad():
                    privileged_actions = self.teacher(base_obs).detach()
            else:
                # teacher 없으면 기존대로 VQ encoder 사용
                # base_obs는 raw (dmp_runner에서 정규화 없이 전달), infer_encoder 내부에서 정규화
                privileged_actions = self.get_latent_actions(base_obs).detach()
            self.transition.privileged_actions = privileged_actions.reshape(privileged_actions.shape[0], -1)

        self.transition.prior_obs = base_obs

        if self.use_teacher:
            print("DEBUGG!! USING EXPERT ACTIONS")
            actions = self.transition.privileged_actions

        if self.discrete_action:
            self.transition.action_logits = action_logits.detach()
        else:
            self.transition.action_mean = action_mean.detach()
            self.transition.action_sigma = action_sigma.detach()

        if hidden_states is not None:
            self.transition.hidden_states = hidden_states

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

        if "teacher_valid" in infos:
            self.transition.teacher_valid = infos["teacher_valid"]

        self.transition.rewards = rewards
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones.view(-1, 1))

    # --------------------------------------------------------------------- #
    #  update / compute_returns (기존 PPO + 기존 macro generator 활용)
    # --------------------------------------------------------------------- #
    def update(self):
        mean_value_loss = 0
        mean_actor_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        mean_aux_loss_dict = {}
        mean_recon_loss = 0
        mean_rnd_loss = 0 if self.rnd else None
        mean_symmetry_loss = 0 if self.symmetry else None

        # if self.policy.is_recurrent:
        #     generator = self.storage.recurrent_mini_batch_generator(
        #         self.num_mini_batches, self.num_learning_epochs
        #     )
        # else:
        generator = self.storage.mini_batch_generator_with_teacher(
            self.num_mini_batches, self.num_learning_epochs
        )

        for (
            obs_batch,
            critic_obs_batch,
            actions_batch,
            prior_obs_batch,
            teacher_actions_batch,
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
            teacher_valid_batch
        ) in generator:

            original_batch_size = actions_batch.shape[0]
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (
                        advantages_batch.std() + 1e-8
                    )

            # if self.symmetry and self.symmetry["use_data_augmentation"]:
            #     # augmentation using symmetry
            #     data_augmentation_func = self.symmetry["data_augmentation_func"]
            #     # returned shape: [batch_size * num_aug, ...]
            #     obs_batch, actions_batch = data_augmentation_func(
            #         obs=obs_batch, actions=actions_batch, env=self.symmetry["_env"], obs_type="policy"
            #     )
            #     critic_obs_batch, _ = data_augmentation_func(
            #         obs=critic_obs_batch, actions=None, env=self.symmetry["_env"], obs_type="critic"
            #     )
            #     # compute number of augmentations per sample
            #     num_aug = int(obs_batch.shape[0] / original_batch_size)
            #     # repeat the rest of the batch
            #     # -- actor
            #     old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(num_aug, 1)
            #     # -- critic
            #     target_values_batch = target_values_batch.repeat(num_aug, 1)
            #     advantages_batch = advantages_batch.repeat(num_aug, 1)
            #     returns_batch = returns_batch.repeat(num_aug, 1)


            # recompute new dist/value
            self.policy.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
            value_batch = self.policy.evaluate(
                critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1]
            )
            entropy_batch = self.policy.entropy[:original_batch_size]
            surrogate_loss = torch.tensor(0.0, device=self.device)
            recon_loss = torch.tensor(0.0, device=self.device)

            actor_loss = 0.
            # if self.distillation_coef < 1.0:
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)


            if self.discrete_action:
                logits_batch = self.policy.action_logits_flat[:original_batch_size]
            else:
                mu_batch = self.policy.action_mean[:original_batch_size]
                sigma_batch = self.policy.action_std[:original_batch_size]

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
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    for pg in self.optimizer.param_groups:
                        pg["lr"] = self.learning_rate

            ratio = torch.exp(
                actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch)
            )

            if not self.disable_rl:
                surrogate = -torch.squeeze(advantages_batch) * ratio
                surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                    ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
                )
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
                # actor_loss += surrogate_loss * (1-self.distillation_coef)
                actor_loss += surrogate_loss
            else:
                print("SKIP RL")

            if self.distillation_coef > 0.:
                teacher_latent = teacher_actions_batch[:original_batch_size]

                # valid mask 만들기: None이면 전부 True
                if teacher_valid_batch is None:
                    valid = torch.ones(original_batch_size, dtype=torch.bool, device=self.device)
                else:
                    valid = teacher_valid_batch[:original_batch_size]
                    if valid.dim() > 1:
                        valid = valid.squeeze(-1)
                    valid = valid.to(dtype=torch.bool, device=self.device)

                # valid가 없으면 distill loss = 0
                if valid.any():
                    if self.discrete_action:
                        teacher_idx = teacher_latent.long()  # (B, Q)

                        # --- sanity checks (중요) ---
                        assert teacher_idx.dim() == 2, f"teacher_idx must be (B, Q), got {teacher_idx.shape}"
                        assert isinstance(self.policy.logits, (list, tuple)), "self.policy.logits must be list/tuple of per-stage logits"
                        num_student_stages = len(self.policy.logits)
                        num_teacher_stages = teacher_idx.shape[1]
                        assert num_teacher_stages >= num_student_stages, (
                            f"teacher provides fewer stages than student: teacher Q={num_teacher_stages}, student Q={num_student_stages}"
                        )

                        # --- stage weights: w_q = alpha^q ---
                        alpha = float(getattr(self, "residual_decay_weight", 0.0))

                        K = num_student_stages
                        w = torch.empty(K, device=self.device, dtype=torch.float32)

                        if alpha == 0.0:
                            # fallback: uniform average
                            w.fill_(1.0 / K)
                        else:
                            assert 0.0 < alpha < 1.0, f"residual_decay_weight(alpha) must be in [0,1), got {alpha}"

                            if K == 1:
                                w[0] = 1.0
                            else:
                                # w_q = alpha * (1-alpha)^q  for q = 0 .. K-2
                                for q in range(K - 1):
                                    w[q] = alpha * ((1.0 - alpha) ** q)
                                # tail mass so that sum(w) = 1 exactly
                                w[K - 1] = (1.0 - alpha) ** (K - 1)

                        recon_loss = torch.tensor(0.0, device=self.device)
                        for q, logit_q in enumerate(self.policy.logits):
                            ce = F.cross_entropy(
                                logit_q[:original_batch_size],   # (B, K)
                                teacher_idx[:, q],               # (B,)
                                reduction="none"
                            )
                            recon_loss = recon_loss + w[q] * ce[valid].mean()
                    else:
                        student_mean = self.policy.distribution.mean[:original_batch_size]  # (B, A)
                        teacher_mean = teacher_latent                                      # (B, A)

                        # _recon_loss가 scalar만 리턴한다면, per-sample로 직접 계산하는 게 안전합니다.
                        per_sample = ((student_mean - teacher_mean) ** 2).mean(dim=-1)     # (B,)
                        recon_loss = per_sample[valid].mean()
                else:
                    recon_loss = torch.tensor(0.0, device=self.device)

                actor_loss = actor_loss + recon_loss * self.distillation_coef
                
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
                actor_loss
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
            mean_recon_loss += recon_loss.item()

        self.storage.clear()
        num_updates = self.num_learning_epochs * self.num_mini_batches
        loss_dict = {
            "value_function": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
            "distill_recon": mean_recon_loss / num_updates,
        }
        loss_dict.update({k: v / num_updates for k, v in mean_aux_loss_dict.items()})
        return loss_dict

    def _recon_loss(self, student_mean, teacher_actions):
        """Compute reconstruction loss (RMSE or MSE) with optional mask."""
        diff = student_mean - teacher_actions  # [T, B, A]
        if self.recon_type == "rmse":
            # L2 norm across action dims → [T, B]
            loss = torch.norm(diff, dim=-1)
        elif self.recon_type == "mse":
            # Mean of squared error across action dims → [T, B]
            loss = diff.pow(2).mean(dim=-1)
        else:
            raise ValueError(f"Unknown recon_type: {self.recon_type}")

        # if masks is not None:
        #     loss = loss[masks]  # select only valid steps

        return loss.mean() if loss.numel() > 0 else student_mean.new_tensor(0.0)

    def compute_returns(self, last_critic_obs):
        last_values = self.policy.evaluate(last_critic_obs).detach()

        self.storage.compute_returns(
            last_values,
            self.gamma,  # primitive γ
            self.lam,
            normalize_advantage=not self.normalize_advantage_per_mini_batch,
        )