# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.optim as optim

# from rsl_rl.storage import RolloutStorage
# from neural_wbc.isaac_lab_wrapper.custom_rollout_storage import CustomRolloutStorage
from humanoid_isaac.rsl_rl.custom_rollout_storage import CustomRolloutStorage
from rsl_rl.modules import EmpiricalNormalization

torch.set_printoptions(sci_mode=False, precision=4)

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


class PulseDistillation:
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
        # prior_only
        prior_only=False,
        use_teacher=False,
    ):
        self.device = device
        self.rnd = None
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
        self.use_teacher=use_teacher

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

        if prior_only:
            self.policy.freeze_except_prior()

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
        )
        self.num_mini_batches = max((num_transitions_per_env*num_envs) // self.mini_batch_size, 1)
        self.action_normalizer = EmpiricalNormalization(shape=actions_shape, until=1e8).to(self.device)

    def act(self, obs, teacher_obs):
        # compute the actions
        # self.transition.actions = self.policy.act(obs).detach()
        if not self.use_teacher:
            self.transition.actions = self.policy.act(obs).detach()
        else:
        ## DEBUG!!
            print("DEBUG!")
            self.transition.actions = self.action_normalizer(self.policy.evaluate(teacher_obs).detach())
        self.transition.privileged_actions = self.action_normalizer(self.policy.evaluate(teacher_obs).detach())
        # print(self.transition.actions, self.transition.privileged_actions)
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

    # def update(self):
    #     num_envs = self.storage.num_envs
    #     self.num_updates += 1
    #     mean_recon = mean_kld = mean_ar1 = mean_regu = 0.0
    #     total_mb = 0
    #     loss_accum = 0.0
    #     acc_steps = 0  # how many mini-batches have been accumulated toward one step

    #     # AR(1) state across time for each env
    #     # prev_mu[e] stores enc_mu at previous time for env e (None at start)
    #     E = self.policy.E

    #     loss_accum = None
    #     acc_steps = 0
    #     total_mb = 0
    #     mean_recon = mean_kld = mean_ar1 = mean_regu = 0.0

    #     for _ in range(self.num_learning_epochs):
    #         prev_mu = torch.zeros(num_envs, E, device=self.device)
    #         has_prev = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
    #         for obs_t, _, _, pa_t, dones_t in self.storage.generator():
    #             obs = obs_t                                # dict of tensors [num_envs, ...]
    #             pa  = pa_t                                 # [num_envs, ...]
    #             dn  = dones_t.view(-1).to(torch.bool)      # [num_envs]

    #             # forward with z = mu (stable recon like inference)
    #             student_mean = self.policy.act_inference(obs)

    #             # recon
    #             recon = self._recon_loss(student_mean, pa)

    #             # KL
    #             enc_mu = self.policy._enc_mu          # [num_envs, E]
    #             enc_logvar = self.policy._enc_logvar  # [num_envs, E]
    #             if self.policy.use_prior:
    #                 assert self.policy._prior_mu is not None
    #                 kld = kl_qp(enc_mu, enc_logvar, self.policy._prior_mu, self.policy._prior_logvar).mean()
    #             else:
    #                 # raise NotImplementedError
    #                 kld = kl_to_standard_normal(enc_mu, enc_logvar).mean()

    #             # AR(1) penalty across time (same env index)
    #             if self.use_ar1 and self.ar1_coef > 0.0:
    #                 err = enc_mu - self.ar1_phi * prev_mu               # [num_envs, E]
    #                 valid = has_prev & (~dn)                             # [num_envs]
    #                 if valid.any():
    #                     ar1 = torch.norm(err[valid], dim=-1).mean()
    #                 else:
    #                     ar1 = pa.new_tensor(0.0)

    #                 # update AR(1) state
    #                 prev_mu[:] = enc_mu.detach()
    #                 has_prev[:] = ~dn
    #             else:
    #                 ar1 = pa.new_tensor(0.0)

    #             # prior regularizers
    #             if self.use_prior_regu and self.policy.use_prior and (self.policy._prior_mu is not None):
    #                 pm, pv = self.policy._prior_mu, self.policy._prior_logvar
    #                 reg_mean = (pm**2).mean() + (enc_mu**2).mean()
    #                 reg_var  = (pv**2).mean() + (enc_logvar**2).mean()
    #                 regu = self.prior_regu_scale * (reg_mean + reg_var)
    #             else:
    #                 regu = pa.new_tensor(0.0)

    #             kld_w = self._current_kld_coef()
    #             loss = recon + kld_w * kld + self.ar1_coef * ar1 + self.prior_regu_weight * regu

    #             # === Gradient Accumulation (평균 누적 권장) ===
    #             if loss_accum is None:
    #                 loss_accum = torch.zeros((), device=loss.device, dtype=loss.dtype)
    #             loss_accum = loss_accum + loss / self.gradient_length
    #             acc_steps += 1
    #             total_mb += 1
    #             mean_recon += recon.item()
    #             mean_kld   += kld.item()
    #             mean_ar1   += ar1.item()
    #             mean_regu  += regu.item()

    #             if acc_steps == self.gradient_length:
    #                 self.optimizer.zero_grad()
    #                 loss_accum.backward()
    #                 if self.is_multi_gpu:
    #                     self._reduce_parameters()
    #                 if self.max_grad_norm:
    #                     nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
    #                 self.optimizer.step()
    #                 loss_accum = None
    #                 acc_steps = 0  # reset accumulation window

    #     if acc_steps > 0 and (loss_accum is not None):
    #         self.optimizer.zero_grad()
    #         loss_accum.backward()
    #         if self.is_multi_gpu:
    #             self._reduce_parameters()
    #         if self.max_grad_norm:
    #             nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
    #         self.optimizer.step()
    #         loss_accum = None

    #     if total_mb > 0:
    #         mean_recon /= total_mb
    #         mean_kld   /= total_mb
    #         mean_ar1   /= total_mb
    #         mean_regu  /= total_mb

    #     self.storage.clear()

    #     return {
    #         "recon": mean_recon,
    #         "kld": mean_kld,
    #         "ar1": mean_ar1,
    #         "prior_regu": mean_regu,
    #         "kld_w": self._current_kld_coef(),
    #     }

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

        return loss.mean() if loss.numel() > 0 else student_mean.new_tensor(0.0)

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
        mean_regu = 0.0
        total_mb = 0
        mean_kin = 0.0
        teacher_action_mean = 0.0
        student_action_mean = 0.0

        for obs_td, _, _, priv_actions_batch, masks_batch in \
                self.storage.distillation_mini_batch_generator(self.num_mini_batches,
                                                            num_epochs=self.num_learning_epochs):

            # forward pass: inference with z = mean (stable reconstruction, like original)
            # Expect policy to accept time-first batched tensors or TensorDict
            # Returned student_mean should be [T, B, A] aligned with priv_actions_batch
            student_mean = self.policy.act_inference(obs_td, masks=masks_batch)        # [T, B, A]
            teacher_action_mean += priv_actions_batch.mean().item()
            student_action_mean += student_mean.mean().item()
            
            gt_action = priv_actions_batch                          # teacher / privileged action: [T, B, A]
            masks = masks_batch                                     # [T, B] boolean

            action_loss = self._recon_loss(student_mean, gt_action)
            # --- KLD term (with prior if enabled; else standard normal) ---
            # enc_mu/logvar and (optional) prior_mu/logvar are expected to be set during act_inference
            enc_mu = self.policy._enc_mu          # [T, B, E]
            enc_lv = self.policy._enc_logvar      # [T, B, E]
            
            if self.policy.use_prior:
                pm, plv = self.policy._prior_mu, self.policy._prior_logvar  # [T, B, E]
                kld_per = kl_qp(enc_mu, enc_lv, pm, plv)                    # [T, B]
            else:
                kld_per = kl_to_standard_normal(enc_mu, enc_lv)             # [T, B]
                
            kld = kld_per[masks].mean() if masks.any() else kld_per.new_tensor(0.0)

            # --- AR(1) penalty across time within each trajectory (masked) --- 
            # err_t = mu_t - phi * mu_{t-1}; only valid when both t and t-1 are valid.
            if self.use_ar1 and self.ar1_coef > 0.0:
                phi = float(getattr(self, "ar1_phi", 0.99))
                mu_t = enc_mu[1:]                                   # [T-1, B, E]
                mu_tm1 = enc_mu[:-1]                                # [T-1, B, E]
                err = mu_t - phi * mu_tm1                           # [T-1, B, E]

                valid_t = masks[1:]                                 # [T-1, B]
                valid_tm1 = masks[:-1]                              # [T-1, B]
                valid_pairs = valid_t & valid_tm1                   # [T-1, B]

                if valid_pairs.any():
                    err_flat = err[valid_pairs]                     # [#pairs, E]
                    ar1 = torch.norm(err_flat, dim=-1).mean()
                else:
                    ar1 = enc_mu.new_tensor(0.0)
            else:
                ar1 = enc_mu.new_tensor(0.0)

            # --- prior regularizers ---
            if self.use_prior_regu and self.policy.use_prior and (self.policy._prior_mu is not None):
                pm, plv = self.policy._prior_mu, self.policy._prior_logvar  # [T, B, E]
                mean_reg = ((pm ** 2).mean() + (enc_mu ** 2).mean())
                var_reg  = ((plv ** 2).mean() + (enc_lv ** 2).mean())
                regu = 0.001 * (mean_reg + var_reg)
            else:
                regu = enc_mu.new_tensor(0.0)

            # --- final loss (match original composition & scaling) ---
            kld_w = self._current_kld_coef()
            loss = action_loss + kld_w * kld + self.ar1_coef * ar1 + self.prior_regu_weight * regu

            # === stats (mini-batch means) ===
            mean_action += float(action_loss.item())
            mean_kld    += float(kld.item())
            mean_ar1    += float(ar1.item())
            mean_regu   += float(regu.item())
            mean_kin    += float(loss.item())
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
            mean_regu   /= total_mb
            mean_kin    /= total_mb

        # clear storage after update (as in your original loop)
        self.storage.clear()

        # info dict compatible with original optimize_kin keys
        info_dict.update({
            "kin_action_loss": mean_action,
            "kin_KLD":         mean_kld,
            "kin_ar1":         mean_ar1,
            "kin_prior_regu":  mean_regu,
            "kin_kld_w":       self._current_kld_coef(),
            "kin_loss":        mean_kin,
            "total_mb":        total_mb,
            ##debug
            'student_action':  student_action_mean,
            'teacher_action':  teacher_action_mean
        })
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