import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from humanoid_isaac.rsl_rl.custom_rollout_storage import CustomRolloutStorage


def kl_qp(mu_q, logvar_q, mu_p, logvar_p):
    var_q = torch.exp(logvar_q)
    var_p = torch.exp(logvar_p)
    term = (logvar_p - logvar_q) + (var_q + (mu_q - mu_p) ** 2) / var_p - 1.0
    return 0.5 * term.sum(dim=-1)


def kl_to_standard_normal(mu, logvar):
    var = torch.exp(logvar)
    term = -logvar - 1.0 + var + mu**2
    return 0.5 * term.sum(dim=-1)


class DmpCvaeDistillation:
    """
    Distillation for DmpCvaePolicy (or any DMP-style CVAE policy that exposes):
      - policy.act(obs) / policy.act_inference(obs, masks=...)
      - policy.loss(masks=...) -> {"kl": ...}  (recommended)
      - policy._enc_mu : list[T,B,E]  (group) OR [T,B,E] (wholebody)
      - policy._enc_logvar
      - policy._prior_mu, policy._prior_logvar (if use_prior=True)
    """

    def __init__(
        self,
        policy,
        num_learning_epochs=1,
        gradient_length=4,          # (kept for compatibility; below we step every minibatch like your code)
        mini_batch_size=16384,
        learning_rate=1e-3,
        max_grad_norm=None,
        device="cuda",
        # recon
        recon_type="rmse",          # "mse" or "rmse"
        # KL anneal
        kld_coef=1e-2,
        kld_anneal=True,
        kld_coef_min=1e-3,
        kld_anneal_start=2500,
        kld_anneal_end=5000,
        # AR(1)
        use_ar1=True,
        ar1_coef=0.0,
        ar1_phi=0.99,
        # prior regularization (optional)
        use_prior_regu=False,
        prior_regu_scale=1e-3,
        prior_regu_weight=5e-3,
        # distributed
        multi_gpu_cfg: dict | None = None,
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
        self.use_teacher = use_teacher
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
            device=self.device,
        )
        self.num_mini_batches = max((num_transitions_per_env * num_envs) // self.mini_batch_size, 1)

    def act(self, obs, teacher_obs):
        # privileged actions are teacher outputs (your API: evaluate(teacher_obs, data_type_idx))
        self.transition.privileged_actions = self.policy.evaluate(teacher_obs, obs["data_type_idx"]).detach()

        if self.use_teacher:
            print("USE EXPERT!!")
            self.transition.actions = self.transition.privileged_actions.clone()
        else:
            self.transition.actions = self.policy.act(obs).detach()

        self.transition.observations = obs
        self.transition.privileged_observations = teacher_obs if type(teacher_obs) != list else teacher_obs[0]
        return self.transition.actions

    def process_env_step(self, rewards, dones, infos):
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

    def _recon_loss(self, student_mean, teacher_actions):
        diff = student_mean - teacher_actions  # [T,B,A]
        if self.recon_type == "rmse":
            loss = torch.norm(diff, dim=-1)    # [T,B]
        elif self.recon_type == "mse":
            loss = diff.pow(2).mean(dim=-1)    # [T,B]
        else:
            raise ValueError(f"Unknown recon_type: {self.recon_type}")
        return loss.mean() if loss.numel() > 0 else student_mean.new_tensor(0.0)

    def _ar1_from_group_mu(self, enc_mu_group, masks):
        """
        enc_mu_group:
          - wholebody: Tensor [T,B,E]
          - group: list[Tensor [T,B,E]]
        masks: [T,B] bool
        """
        if (not self.use_ar1) or (self.ar1_coef <= 0.0):
            return masks.new_tensor(0.0)

        phi = float(self.ar1_phi)
        valid_pairs = masks[1:] & masks[:-1]  # [T-1,B]
        if not valid_pairs.any():
            return masks.new_tensor(0.0)

        # normalize to list
        if torch.is_tensor(enc_mu_group):
            enc_mu_list = [enc_mu_group]
        else:
            enc_mu_list = [m for m in enc_mu_group if m is not None]

        ar1_sum = masks.new_tensor(0.0)
        cnt = 0

        for enc_mu in enc_mu_list:
            mu_t = enc_mu[1:]     # [T-1,B,E]
            mu_tm1 = enc_mu[:-1]  # [T-1,B,E]
            err = mu_t - phi * mu_tm1
            err_flat = err[valid_pairs]  # [#,E]
            ar1_sum = ar1_sum + torch.norm(err_flat, dim=-1).mean()
            cnt += 1

        return ar1_sum / max(cnt, 1)

    def _prior_regu(self, masks):
        """
        Optional prior regularizer:
          scale * (E[mu^2] + E[logvar^2]) for both posterior and prior stats
        Works for both wholebody and group lists.
        """
        if (not self.use_prior_regu) or (not getattr(self.policy, "use_prior", False)):
            return masks.new_tensor(0.0)

        if getattr(self.policy, "_prior_mu", None) is None:
            return masks.new_tensor(0.0)

        enc_mu = self.policy._enc_mu
        enc_lv = self.policy._enc_logvar
        pm = self.policy._prior_mu
        plv = self.policy._prior_logvar

        # make list-unified
        def to_list(x):
            if torch.is_tensor(x):
                return [x]
            return [t for t in x if t is not None]

        enc_mu_l = to_list(enc_mu)
        enc_lv_l = to_list(enc_lv)
        pm_l = to_list(pm)
        plv_l = to_list(plv)

        reg_sum = masks.new_tensor(0.0)
        cnt = 0

        for a, b, c, d in zip(enc_mu_l, enc_lv_l, pm_l, plv_l):
            # masked mean over valid steps
            # a,b,c,d: [T,B,E]
            if masks.any():
                a_sel = a[masks]
                b_sel = b[masks]
                c_sel = c[masks]
                d_sel = d[masks]
            else:
                return masks.new_tensor(0.0)

            reg_mean = (a_sel ** 2).mean() + (c_sel ** 2).mean()
            reg_var  = (b_sel ** 2).mean() + (d_sel ** 2).mean()
            reg_sum = reg_sum + self.prior_regu_scale * (reg_mean + reg_var)
            cnt += 1

        return reg_sum / max(cnt, 1)

    def update(self):
        if self.storage.training_type != "distillation":
            raise ValueError("This function is only available for distillation training.")
        self.num_updates += 1

        mean_action = 0.0
        mean_kld = 0.0
        mean_ar1 = 0.0
        mean_regu = 0.0
        mean_kin = 0.0
        total_mb = 0

        teacher_action_mean = 0.0
        student_action_mean = 0.0

        for obs_td, _, _, priv_actions_batch, masks_batch in \
            self.storage.distillation_mini_batch_generator(
                self.num_mini_batches, num_epochs=self.num_learning_epochs
            ):

            # forward: stable recon (mean action)
            student_mean = self.policy.act_inference(obs_td, masks=masks_batch)  # [T,B,A]

            teacher_action_mean += priv_actions_batch.mean().item()
            student_action_mean += student_mean.mean().item()

            gt_action = priv_actions_batch
            masks = masks_batch  # [T,B] bool

            # recon
            action_loss = self._recon_loss(student_mean, gt_action)

            # KL: prefer policy.loss(masks=...) if implemented; fallback to explicit stats
            kld_w = self._current_kld_coef()

            kld = None
            if hasattr(self.policy, "loss"):
                try:
                    # recommended path: policy computes proper masking & summations
                    ld = self.policy.loss(masks=masks)
                    if isinstance(ld, dict) and ("kl" in ld):
                        kld = ld["kl"]
                except TypeError:
                    # policy.loss() has no masks parameter (older implementation)
                    ld = self.policy.loss()
                    if isinstance(ld, dict) and ("kl" in ld):
                        kld = ld["kl"]

            if kld is None:
                raise NotImplementedError()
                # fallback: compute from stored stats
                enc_mu = self.policy._enc_mu
                enc_lv = self.policy._enc_logvar

                # wholebody
                if torch.is_tensor(enc_mu):
                    if getattr(self.policy, "use_prior", False) and (self.policy._prior_mu is not None):
                        kld_per = kl_qp(enc_mu, enc_lv, self.policy._prior_mu, self.policy._prior_logvar)  # [T,B]
                    else:
                        kld_per = kl_to_standard_normal(enc_mu, enc_lv)
                    kld = kld_per[masks].mean() if masks.any() else kld_per.new_tensor(0.0)
                else:
                    # group list
                    kld_sum = masks.new_tensor(0.0)
                    cnt = 0
                    for gid, mu_g in enumerate(enc_mu):
                        if mu_g is None:
                            continue
                        lv_g = enc_lv[gid]
                        if getattr(self.policy, "use_prior", False) and (self.policy._prior_mu is not None):
                            pm_g = self.policy._prior_mu[gid]
                            plv_g = self.policy._prior_logvar[gid]
                            kld_g = kl_qp(mu_g, lv_g, pm_g, plv_g)
                        else:
                            kld_g = kl_to_standard_normal(mu_g, lv_g)

                        kld_sum = kld_sum + (kld_g[masks].mean() if masks.any() else kld_g.new_tensor(0.0))
                        cnt += 1
                    kld = kld_sum / max(cnt, 1)

            # AR(1)
            ar1 = self._ar1_from_group_mu(self.policy._enc_mu, masks)

            # # prior regularizer (optional)
            # regu = self._prior_regu(masks)

            # final loss
            loss = action_loss + (kld_w * kld) + (self.ar1_coef * ar1) #+ (self.prior_regu_weight * regu)

            # stats
            mean_action += float(action_loss.item())
            mean_kld    += float(kld.item()) if torch.is_tensor(kld) else float(kld)
            mean_ar1    += float(ar1.item())
            # mean_regu   += float(regu.item())
            mean_kin    += float(loss.item())
            total_mb    += 1

            # step
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.is_multi_gpu:
                self._reduce_parameters()
            if self.max_grad_norm:
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

        if total_mb > 0:
            mean_action /= total_mb
            mean_kld    /= total_mb
            mean_ar1    /= total_mb
            mean_regu   /= total_mb
            mean_kin    /= total_mb

        self.storage.clear()

        info_dict = {
            "kin_action_loss": mean_action,
            "kin_KLD":         mean_kld,
            "kin_ar1":         mean_ar1,
            "kin_prior_regu":  mean_regu,
            "kin_kld_w":       self._current_kld_coef(),
            "kin_loss":        mean_kin,
            "total_mb":        total_mb,
            "student_action":  student_action_mean,
            "teacher_action":  teacher_action_mean,
        }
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
                p.grad.data.copy_(all_grads[offset: offset + n].view_as(p.grad.data))
                offset += n
