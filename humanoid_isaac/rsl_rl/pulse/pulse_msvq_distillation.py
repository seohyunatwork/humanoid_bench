# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections.abc import Mapping
# from rsl_rl.storage import RolloutStorage
# from neural_wbc.isaac_lab_wrapper.custom_rollout_storage import CustomRolloutStorage
from humanoid_isaac.rsl_rl.custom_rollout_storage import CustomRolloutStorage
from rsl_rl.modules import EmpiricalNormalization

def kl_qp(mu_q, logvar_q, mu_p, logvar_p):
    """KL[ N(mu_q, var_q) || N(mu_p, var_p) ] summed over latent dims."""
    var_q = torch.exp(logvar_q)
    var_p = torch.exp(logvar_p)
    term = (logvar_p - logvar_q) + (var_q + (mu_q - mu_p) ** 2) / var_p - 1.0
    return 0.5 * term.sum(dim=-1)


def kl_to_standard_normal(mu, logvar):
    """KL[ N(mu, var) || N(0, I) ] summed over latent dims."""
    var = torch.exp(logvar)
    term = -logvar - 1.0 + var + mu**2
    return 0.5 * term.sum(dim=-1)


def ar1_penalty(enc_mu, dones, phi=0.99):
    """
    AR(1) penalty on consecutive time steps in the minibatch.
    Assumes that samples in the minibatch are ordered by time within envs.
    Break sequences where done=1.
    """
    if enc_mu.shape[0] < 2:
        return enc_mu.new_tensor(0.0)
    mu_t = enc_mu[1:]
    mu_tm1 = enc_mu[:-1]
    err = mu_t - phi * mu_tm1
    # mask where a new episode starts
    mask = (dones[:-1] == 0).float().unsqueeze(-1)
    err = err * mask
    # L2 over dim, mean over time
    return torch.norm(err, dim=-1).mean()


class PulseMSVQDistillation:
    """
    Distillation with CVAE losses:
      kin_loss = recon + kld_w * KL + ar1_w * AR1 + prior_regu_w * prior_regu
    """

    def __init__(
        self,
        policy,                               # CVAEStudentTeacher
        num_learning_epochs=1,
        gradient_length=4,
        mini_batch_size=16384,
        learning_rate=1e-3,
        max_grad_norm=None,
        device="cuda",
        # recon loss
        recon_type="rmse",                    # "mse" or "rmse"
        # KL weighting and annealing
        kld_coef=1e-2,
        kld_anneal=True,
        kld_coef_min=1e-3,
        kld_anneal_start=2500,
        kld_anneal_end=5000,
        # AR(1)
        use_ar1=True,
        ar1_coef=0.0,                       # set >0 to enable
        ar1_phi=0.99,
        # prior regularization
        use_prior_regu=False,
        prior_regu_scale=1e-3,                # inside regu
        prior_regu_weight=5e-3,               # outer weight
        # distributed
        multi_gpu_cfg: dict | None = None,
    ):
        self.device = device
        self.rnd = None  # TODO: remove when runner has a proper base class
        self.is_multi_gpu = multi_gpu_cfg is not None
        if multi_gpu_cfg:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1
        
        self.policy = policy.to(self.device)
        self.storage = None
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)
        self.last_hidden_states = None

        self.num_learning_epochs = num_learning_epochs
        self.gradient_length = gradient_length
        self.mini_batch_size = mini_batch_size
        self.learning_rate = learning_rate
        self.max_grad_norm = max_grad_norm

        self.recon_type = recon_type

        self.kld_coef = float(kld_coef)
        self.kld_anneal = bool(kld_anneal)
        self.kld_coef_min = float(kld_coef_min)
        self.kld_anneal_start = int(kld_anneal_start)
        self.kld_anneal_end = int(kld_anneal_end)

        self.use_ar1 = bool(use_ar1)
        self.ar1_coef = float(ar1_coef)
        self.ar1_phi = float(ar1_phi)

        self.use_prior_regu = bool(use_prior_regu)
        self.prior_regu_scale = float(prior_regu_scale)
        self.prior_regu_weight = float(prior_regu_weight)

        self.num_updates = 0
        self.transition = CustomRolloutStorage.Transition()

    def init_storage(
        self, training_type, num_envs, num_transitions_per_env, student_obs_shape, teacher_obs_shape, actions_shape
    ):
        self.storage = CustomRolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            student_obs_shape,
            teacher_obs_shape,
            actions_shape,
            None,
            self.device,
            chunked_action=True
        )
        self.num_mini_batches = max((num_transitions_per_env*num_envs) // self.mini_batch_size, 1)
        self.num_envs = num_envs
        
        self.action_normalizer = EmpiricalNormalization(shape=actions_shape, until=1e8).to(self.device)
        self._chunk_actions = None
        self._chunk_step = torch.zeros(
            num_envs, dtype=torch.long, device=self.device
        )
        self._prev_dones = torch.zeros(
            num_envs, dtype=torch.bool, device=self.device
        )
        
    def act(self, obs, teacher_obs):
        obs = obs.to(self.device)
        teacher_obs = teacher_obs.to(self.device)
        num_envs = self.num_envs

        # chunking 안 쓰는 경우
        if self.policy.action_horizon <= 1:
            raise ValueError()
            actions = self.policy.act(obs).detach()
            self.transition.actions = actions
            self.transition.observations = obs
            self.transition.privileged_observations = teacher_obs

            # chunked_action=False 인 케이스면 storage는 chunk_start 안쓴다.
            # 그래도 안전하게 1로 채워주고 싶다면 아래 줄을 추가해도 됨:
            # self.transition.chunk_start = torch.ones(num_envs, dtype=torch.uint8, device=self.device)
            return actions

        # --- chunking 사용하는 경우 ---
        if self._chunk_actions is None:
            need_new_chunk = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        else:
            need_new_chunk = (self._chunk_step == 0) | self._prev_dones

        # ★ 여기서 chunk_start 마스크 생성
        chunk_start = need_new_chunk.to(torch.uint8)  # 또는 .to(torch.bool)
        
        if need_new_chunk.any():
            idx = need_new_chunk.nonzero(as_tuple=False).squeeze(-1)

            if isinstance(obs, Mapping):
                obs_idx = {k: v[need_new_chunk] for k, v in obs.items()}
            else:
                obs_idx = obs[need_new_chunk]

            raw = self.policy.act(obs_idx).detach()

            assert raw.shape[-1] % self.policy.action_horizon == 0, \
                "policy.act output dim must be divisible by action_horizon"
            act_dim = raw.shape[-1] // self.policy.action_horizon

            if self._chunk_actions is None:
                self._chunk_actions = torch.zeros(
                    num_envs,
                    self.policy.action_horizon,
                    act_dim,
                    device=self.device,
                    dtype=raw.dtype,
                )

            chunk = raw.view(len(idx), self.policy.action_horizon, act_dim)
            self._chunk_actions[idx] = chunk

        step_idx = torch.clamp(self._chunk_step, max=self.policy.action_horizon - 1)
        env_ids = torch.arange(num_envs, device=self.device)
        actions = self._chunk_actions[env_ids, step_idx]

        # Transition 채우기
        self.transition.actions = actions
        self.transition.privileged_actions = self.action_normalizer(
            self.policy.evaluate(teacher_obs).detach()
        )
        self.transition.observations = obs
        self.transition.privileged_observations = teacher_obs
        self.transition.chunk_start = chunk_start   # ★ 여기서 반드시 넣어준다

        return actions

    def process_env_step(self, rewards, dones, infos):
        """
        Runner가 env.step 이후 매 스텝 호출.
        - 여기서는 step별 transition을 storage에 추가
        - chunk step index 및 prev_dones 업데이트
        """
        rewards = rewards.to(self.device)
        dones = dones.to(self.device)

        # RolloutStorage에 transition 추가
        self.transition.rewards = rewards
        self.transition.dones = dones
        self.storage.add_transitions(self.transition)
        self.transition.clear()

        # RNN / latent state reset (episode 경계)
        self.policy.reset(dones)

        # chunk state 업데이트
        if self.policy.action_horizon > 1:
            # dones shape: [num_envs] or [num_envs, 1]
            if dones.ndim > 1:
                dones_bool = dones.squeeze(-1).bool()
            else:
                dones_bool = dones.bool()

            self._prev_dones = dones_bool
            self._chunk_step = (self._chunk_step + 1) % self.policy.action_horizon

            # ★ done 된 env는 다음 step부터 새 chunk의 첫 step이니까 여기서 0으로 리셋
            self._chunk_step[dones_bool] = 0
            
    def _current_kld_coef(self):
        if not self.kld_anneal:
            return self.kld_coef
        u = self.num_updates
        s, e = self.kld_anneal_start, self.kld_anneal_end
        if u <= s:
            return self.kld_coef
        if u >= e:
            return self.kld_coef_min
        t = (e - u) / (e - s)
        return (self.kld_coef - self.kld_coef_min) * t + self.kld_coef_min
    
    def _recon_loss(self, student_mean, teacher_actions, masks=None):
        """Compute reconstruction loss (RMSE or MSE) with optional mask.

        student_mean      : [T, B, A]
        teacher_actions   : [T, B, A]
        masks             : [T, B] (bool)  - True인 위치만 loss에 반영
        """
        diff = student_mean - teacher_actions  # [T, B, A]

        if self.recon_type == "rmse":
            # L2 norm across action dims → [T, B]
            loss = torch.norm(diff, dim=-1)
        elif self.recon_type == "mse":
            # Mean of squared error across action dims → [T, B]
            loss = diff.pow(2).mean(dim=-1)
        else:
            raise ValueError(f"Unknown recon_type: {self.recon_type}")

        if masks is not None:
            # bool → float
            mask_f = masks.float()
            # 마스크된 위치만의 평균으로 만들고 싶으면:
            masked_loss = loss * mask_f
            denom = mask_f.sum().clamp_min(1.0)  # 0 나눗셈 방지
            return masked_loss.sum() / denom

            # (혹은 전체 mean에 가중치만 주고 싶다면 .mean() 방식으로 바꿀 수도 있음)

        return loss.mean() if loss.numel() else student_mean.new_tensor(0.0)

    def update(self):
        """
        Distillation update aligned with the original optimize_kin:
        - Uses sequence mini-batches that preserve temporal continuity.
        - Matches loss composition and scaling: action recon + kld*w + ar1*coef + prior_regu*weight.
        - Applies KLD annealing behavior to mirror the original training loop.
        - Supports gradient accumulation and gradient clipping.
        """
        if self.storage.training_type != "distillation":
            raise ValueError("This function is only available for distillation training.")
        self.num_updates += 1

        device = self.device
        info_dict = {}

        # === running means over mini-batches ===
        mean_action = 0.0
        mean_kld = 0.0
        mean_ar1 = 0.0
        mean_vq = 0.0
        total_mb = 0
        mean_kin = 0.0
        teacher_action_mean = 0.0
        student_action_mean = 0.0

        for obs_td, _, _, priv_actions_batch, masks_batch in \
                self.storage.distillation_action_chunk_mini_batch_generator(self.num_mini_batches,
                                                            num_epochs=self.num_learning_epochs):
            # forward pass: inference with z = mean (stable reconstruction, like original)
            # Expect policy to accept time-first batched tensors or TensorDict
            # Returned student_mean should be [T, B, A] aligned with priv_actions_batch
            student_mean_flat = self.policy.act_inference(obs_td)   # [B, H*A]

            B = student_mean_flat.shape[0]
            H = self.policy.action_horizon
            A = student_mean_flat.shape[-1] // H
            assert H * A == student_mean_flat.shape[-1], \
                f"student_mean dim {student_mean_flat.shape[-1]} not divisible by horizon {H}"

            # [B, H*A] -> [B, H, A] -> [H, B, A] = [T, B, A]
            student_mean = student_mean_flat.view(B, H, A).permute(1, 0, 2)

            # 디버그용으로 한 번 체크해보면:
            # print("student_mean", student_mean.shape,
            #       "priv_actions_batch", priv_actions_batch.shape,
            #       "masks_batch", masks_batch.shape)

            teacher_action_mean += priv_actions_batch.mean().item()
            student_action_mean += student_mean.mean().item()

            action_loss = self._recon_loss(student_mean, priv_actions_batch, masks_batch)

            policy_loss_dict = self.policy.loss()

            if self.policy.use_prior:
                kld = policy_loss_dict["kl"]
                # # this doesn't have gradient on the encoder side.
                # enc_indices = self.policy.enc_indices[:,:,:self.policy.prior_layers]
                # # print(enc_indices[0])
                # prior_prob = self.policy.prior_logits
                # logq  = F.log_softmax(prior_prob, dim=-1)
                # valid = (enc_indices  >= 0)
                # idx   = enc_indices.clamp_min(0).unsqueeze(-1)     # [B,T,Q,1]
                # picked_logq = logq.gather(-1, idx).squeeze(-1)          # [B,T,Q]
                # kld = (-picked_logq[valid]).mean() if valid.any() else logq.new_tensor(0.0)

            else:
                kld = 0.0
            
            vq_loss = policy_loss_dict["vq"]
            
            enc_mu = self.policy._enc_mu          # [L, B, E] 라고 가정
            masks  = masks_batch                  # [L, B]

            phi = float(getattr(self, "ar1_phi", 0.99))
            mu_t   = enc_mu[1:]                   # [L-1, B, E]
            mu_tm1 = enc_mu[:-1]                  # [L-1, B, E]
            err = mu_t - phi * mu_tm1             # [L-1, B, E]

            valid_t   = masks[1:]                 # [L-1, B]
            valid_tm1 = masks[:-1]                # [L-1, B]
            valid_pairs = valid_t & valid_tm1     # [L-1, B]

            if valid_pairs.any():
                err_flat = err[valid_pairs]       # [#pairs, E]
                ar1 = torch.norm(err_flat, dim=-1).mean()
            else:
                ar1 = enc_mu.new_tensor(0.0)

            # --- final loss (match original composition & scaling) ---
            kld_w = self._current_kld_coef()
            loss = action_loss + kld_w * kld + self.ar1_coef * ar1 + vq_loss
            
            # === stats (mini-batch means) ===
            mean_action += float(action_loss.item())
            mean_kld    += float(kld.item())
            mean_ar1    += float(ar1.item())
            mean_kin    += float(loss.item())
            mean_vq += float(vq_loss.item())
            total_mb    += 1

            # === step optimizer when accumulation window is full ===
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.is_multi_gpu:
                self._reduce_parameters()
            if self.max_grad_norm:
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

        # normalize running means
        if total_mb > 0:
            mean_action /= total_mb
            mean_kld    /= total_mb
            mean_ar1    /= total_mb
            mean_kin    /= total_mb
            mean_vq /= total_mb

        # clear storage after update (as in your original loop)
        self.storage.clear()

        # info dict compatible with original optimize_kin keys
        info_dict.update({
            "kin_action_loss": mean_action,
            "kin_KLD":         mean_kld,
            "kin_ar1":         mean_ar1,
            "kin_vq" : mean_vq, 
            "kin_kld_w":       self._current_kld_coef(),
            "kin_loss":        mean_kin,
            "total_mb":        total_mb,
            ##debug
            'student_action':  student_action_mean,
            'teacher_action':  teacher_action_mean
        })
        info_dict.update(self.policy.codebook_stats)
        
        return info_dict



    # --- distributed helpers ---
    def broadcast_parameters(self):
        if not self.is_multi_gpu:
            return
        model_params = [self.policy.state_dict()]
        torch.distributed.broadcast_object_list(model_params, src=0)
        self.policy.load_state_dict(model_params[0])

    def _reduce_parameters(self):
        grads = [p.grad.view(-1) for p in self.policy.parameters() if p.grad is not None]
        if not grads:
            return
        all_grads = torch.cat(grads)
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size
        offset = 0
        for p in self.policy.parameters():
            if p.grad is not None:
                n = p.numel()
                p.grad.data.copy_(all_grads[offset : offset + n].view_as(p.grad.data))
                offset += n
