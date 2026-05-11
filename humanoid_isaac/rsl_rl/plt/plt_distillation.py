# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.optim as optim

# from rsl_rl.storage import RolloutStorage
from .plt_policy import PLTStudentTeacher
from humanoid_isaac.rsl_rl.custom_rollout_storage import CustomRolloutStorage

def _masked_mean(x: torch.Tensor, mask: torch.Tensor | None):
    if mask is None:
        return x.mean()
    if mask.dtype != torch.bool:
        mask = mask.bool()
    if not mask.any():
        return x.new_tensor(0.0)
    return x[mask].mean()

class PLTDistillation:
    """
    PLT 학습 루프:
      loss = recon
           + reg_coef * reg_loss      # (AR1/latent smoothness)
           + commit_coef * commit_loss
           + refine_coef * refine_loss
    """

    def __init__(
        self,
        policy,                           # PLTStudentTeacher (part-wise VQ-VAE policy)
        learning_rate=3e-4,
        num_learning_epochs=1,
        mini_batch_size=16384,
        max_grad_norm=None,
        device="cuda",
        # losses & coeffs
        recon_type="rmse",                # "mse" or "rmse"
        reg_coef=0.05,                    # 요청 기본값
        commit_coef=1.0,                  # 요청 기본값
        refine_coef=0.1,                  # 요청 기본값
        use_latent_regularize=True,
        # distributed (옵션)
        multi_gpu_cfg: dict | None = None,
        use_teacher = False
    ):
        self.device = device
        self.policy : PLTStudentTeacher = policy.to(device)
        self.rnd = None
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)
        self.max_grad_norm = max_grad_norm

        self.learning_rate = learning_rate
        self.num_learning_epochs = int(num_learning_epochs)
        self.mini_batch_size = int(mini_batch_size)

        self.recon_type = recon_type
        self.reg_coef = float(reg_coef)
        self.commit_coef = float(commit_coef)
        self.refine_coef = float(refine_coef)
        self.use_latent_regularize = bool(use_latent_regularize)

        # DDP 호환(옵션)
        self.is_multi_gpu = multi_gpu_cfg is not None
        if multi_gpu_cfg:
            self.gpu_global_rank = multi_gpu_cfg.get("global_rank", 0)
            self.gpu_world_size = multi_gpu_cfg.get("world_size", 1)
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        self.storage = None
        self.transition = CustomRolloutStorage.Transition()
        
        self.use_teacher = use_teacher
        
    # -------------------------------------------------------------------------
    # Storage / acting
    # -------------------------------------------------------------------------
    def init_storage(
        self,
        training_type,                    # "distillation" 권장
        num_envs,
        num_transitions_per_env,
        student_obs_shape,                # dict spec은 CustomRolloutStorage 쪽 정의대로
        teacher_obs_shape,
        actions_shape,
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
        )
        total_TB = num_envs * num_transitions_per_env
        self.num_mini_batches = max(total_TB // self.mini_batch_size, 1)

    def act(self, obs, teacher_obs):
        # compute the actions
        if not self.use_teacher:
            self.transition.actions = self.policy.act(obs).detach()
        else:
        ## DEBUG!!
            print("DEBUG!!")
            self.transition.actions = self.policy.evaluate(teacher_obs).detach()
        self.transition.privileged_actions = self.policy.evaluate(teacher_obs).detach()
        # record the observations
        self.transition.observations = obs
        self.transition.privileged_observations = teacher_obs if type(teacher_obs) != list else teacher_obs[0]
        return self.transition.actions

    def process_env_step(self, rewards, dones, infos):
        # attach rewards/dones to the last added transition
        self.transition.rewards = rewards
        self.transition.dones = dones
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    # -------------------------------------------------------------------------
    # Losses
    # -------------------------------------------------------------------------
    def _recon_loss(self, student_mean: torch.Tensor, teacher_actions: torch.Tensor):
        """
        student_mean, teacher_actions: [T, B, A] 정렬 가정
        masks: [T, B] 유효 스텝
        """
        diff = student_mean - teacher_actions
        if self.recon_type == "rmse":
            per = torch.norm(diff, dim=-1)       # [T,B]
        elif self.recon_type == "mse":
            per = diff.pow(2).mean(dim=-1)       # [T,B]
        else:
            raise ValueError(f"Unknown recon_type: {self.recon_type}")
        return per.mean()

    def _latent_reg_loss(self, post_mu: torch.Tensor, masks: torch.Tensor | None):
        """
        연속 시간(같은 traj)에서의 mu_t - mu_{t-1} 스무딩.
        post_mu: [T, B, E]
        masks:   [T, B] (유효 스텝)
        """
        if post_mu.shape[0] < 2:
            return post_mu.new_tensor(0.0)

        mu_t = post_mu[1:]              # [T-1, B, E]
        mu_tm1 = post_mu[:-1]           # [T-1, B, E]
        err = mu_t - mu_tm1             # [T-1, B, E]
        per = torch.norm(err, dim=-1)   # [T-1, B]

        if masks is None:
            return per.mean()

        valid = masks[1:] & masks[:-1]  # 둘 다 유효한 구간만
        if not valid.any():
            return post_mu.new_tensor(0.0)
        return per[valid].mean()

    # -------------------------------------------------------------------------
    # Update
    # -------------------------------------------------------------------------
    def update(self):
        """
        Storage에서 시퀀스 미니배치를 뽑아 학습.
        - 학생 mean 액션: policy.act_inference(obs_td)
        - 보조 텐서(커밋/리파인/포스트뮤)는 policy 내부에 캐시되어 있다고 가정:
            self.policy._commit_loss  # [T,B] 또는 scalar
            self.policy._refine_loss  # [T,B] 또는 scalar
            self.policy._post_mu      # [T,B,E]
          (없으면 0으로 대체)
        """
        assert self.storage is not None, "Call init_storage() first."

        info = dict(
            recon=0.0,
            reg=0.0,
            commit=0.0,
            refine=0.0,
            total=0.0,
            mb=0,
            codebook_utility = 0.0
        )

        for obs_td, _, _, teacher_actions, masks in self.storage.distillation_mini_batch_generator(
            self.num_mini_batches, num_epochs=self.num_learning_epochs
        ):
            student_mean = self.policy.act_inference(obs_td, masks)  # [T,B,A]

            recon = self._recon_loss(student_mean, teacher_actions)
            commit_loss = self.policy.commitment_loss
            refine_loss = self.policy.refine_loss
            enc_z = self.policy.enc_z

            if self.use_latent_regularize:
                reg = self._latent_reg_loss(enc_z, masks)
            loss = recon + self.reg_coef * reg + self.commit_coef * commit_loss + self.refine_coef * refine_loss

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.is_multi_gpu:
                self._reduce_grads()
            if self.max_grad_norm:
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

            # 7) 통계
            info["recon"]  += float(recon.item())
            info["reg"]    += float(reg.item())
            info["commit"] += float(commit_loss.item())
            info["refine"] += float(refine_loss.item())
            info["total"]  += float(loss.item())
            info["mb"]     += 1
            info["codebook_utility"] += self.policy.mean_codebook_utility

        # 평균화
        if info["mb"] > 0:
            for k in ("recon", "reg", "commit", "refine", "total", "codebook_utility"):
                info[k] /= info["mb"]

        # 한 epoch 끝나면 스토리지 클리어(필요 시)
        self.storage.clear()

        return {
            "plt_recon":  info["recon"],
            "plt_reg":    info["reg"],
            "plt_commit": info["commit"],
            "plt_refine": info["refine"],
            "plt_total":  info["total"],
            "plt_mb":     info["mb"],
            "plt_codebook_utility": info["codebook_utility"]
        }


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
