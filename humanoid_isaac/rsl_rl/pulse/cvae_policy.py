import torch
import torch.nn as nn
from torch.distributions import Normal
from rsl_rl.utils import resolve_nn_activation, unpad_trajectories

class CVAEStudentTeacher(nn.Module):
    is_recurrent = False


    def __init__(
        self,
        num_student_obs,
        num_teacher_obs, # dummy 
        num_actions,
        student_encoder_hidden_dims=[1536, 1024, 512, 160],
        student_embedding_dim=32,
        student_decoder_hidden_dims=[3096, 2048, 1024],
        student_activation="silu",
        init_log_var=-2.9,
        use_prior=True,
        prior_hidden_dims=[1536, 1024, 512],
        prior_fixed_logvar=None,     # float or None (if not None, use fixed logvar)
        clamp_logvar=True,
        clamp_logvar_min=-5.0,
        clamp_logvar_max=2.0, # float or None (e.g., 0.0 to clamp)
        inference_dist = "posterior",  # {"posterior", "prior"}
        default_inference_type = "mean",       # {"mean", "sample"}
        **kwargs,
    ):
        super().__init__()
        self.S_p = num_student_obs['proprio'][0]
        self.task_keys = [key for key in num_student_obs.keys() if key != 'proprio']
        self.S_t = sum([obs_dim[0] for key, obs_dim in num_student_obs.items() if key in self.task_keys])
        # self.S_t = num_student_obs['task'][0]

        self.A = num_actions
        self.E = student_embedding_dim

        self.use_prior = use_prior
        self.prior_fixed_logvar = prior_fixed_logvar
        
        self.inference_dist = inference_dist
        self.default_inference_type = default_inference_type
        
        self.clamp_logvar = clamp_logvar
        self.clamp_logvar_min = clamp_logvar_min
        self.clamp_logvar_max = clamp_logvar_max

        s_act = resolve_nn_activation(student_activation)
        # encoder q(z|x)
        self.encoder = self._build_mlp(self.S_p + self.S_t, student_encoder_hidden_dims, 5 * self.E, s_act)
        self.z_mu = nn.Linear(5 * self.E, self.E)
        self.z_logvar = nn.Linear(5 * self.E, self.E)
        
        # prior p(z|x_self)  (AMPZBuilder: self_obs only)
        if self.use_prior:
            self.prior_net = self._build_mlp(self.S_p, prior_hidden_dims, 5 * self.E, s_act)
            self.prior_mu = nn.Linear(5 * self.E, self.E)
            if self.prior_fixed_logvar is None:
                self.prior_logvar = nn.Linear(5 * self.E, self.E)  # learnable
            else:
                self.prior_logvar = None  # fixed scalar logvar

        # decoder π(a|x,z)
        self.decoder = self._build_mlp(self.S_p + self.E, student_decoder_hidden_dims, self.A, s_act)

        # Pulse uses fixed decoder std. Actually they do not use this at all.
        self.log_var = nn.Parameter(init_log_var * torch.ones(self.A), requires_grad=False)
        self.distribution = None
        Normal.set_default_validate_args(False)

        # buffers for losses
        self._enc_mu = None
        self._enc_logvar = None
        self._prior_mu = None
        self._prior_logvar = None
        self.loaded_teacher = False

    def freeze_except_prior(self):
        self.encoder.eval()
        self.z_mu.eval()
        self.z_logvar.eval()
        self.decoder.eval()

    def evaluate(self, privileged_obs: torch.Tensor, residual_mask : torch.Tensor | None = None, **kwargs):
        if not hasattr(self, 'teacher_residual'):
            with torch.no_grad():
                return self.teacher(privileged_obs)
        else:
            assert type(privileged_obs) == list, "Residual needs list of observations"
            if residual_mask is None:
                with torch.no_grad():
                    return self.teacher(privileged_obs[0]) + self.teacher_residual(privileged_obs[1])
            
            else:
                with torch.no_grad():
                    return self.teacher(privileged_obs[0]) + residual_mask.unsqueeze(1) * self.teacher_residual(privileged_obs[1])
    

    @staticmethod
    def _build_mlp(in_dim: int, hidden_dims: list[int], out_dim: int, activation: nn.Module) -> nn.Sequential:
        layers, last = [], in_dim
        for h in hidden_dims:
            layers += [nn.Linear(last, h), activation]
            last = h
        layers.append(nn.Linear(last, out_dim))
        return nn.Sequential(*layers)

    @staticmethod
    def _rsample(mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def get_task_obs(self, obs_dict):
        return torch.cat([obs_dict[key] for key in self.task_keys], dim=-1)

    # --- CVAE parts ---
    def encode(self, x: torch.Tensor):
        # x_cat = torch.cat([x['proprio'], x['task']], dim=-1)
        x_cat = torch.cat([x['proprio'], self.get_task_obs(x)], dim=-1)
        h = self.encoder(x_cat)
        mu = self.z_mu(h)
        logvar = self.z_logvar(h)
        if self.clamp_logvar:
            logvar = torch.clamp(logvar, min=self.clamp_logvar_min, max=self.clamp_logvar_max)
        z = self._rsample(mu, logvar)
        return mu, logvar, z

    def compute_prior(self, x_self: torch.Tensor):
        assert self.use_prior, "use_prior=False"
        h = self.prior_net(x_self)
        mu = self.prior_mu(h)
        if self.prior_fixed_logvar is None:
            logvar = self.prior_logvar(h)
            if self.clamp_logvar:
                logvar = torch.clamp(logvar, min=self.clamp_logvar_min, max=self.clamp_logvar_max)
        else:
            logvar = torch.full_like(mu, float(self.prior_fixed_logvar))
        return mu, logvar

    def decode(self, x: torch.Tensor, z: torch.Tensor):
        return self.decoder(torch.cat([x, z], dim=-1))

    # --- RL API ---

    def update_distribution(
        self,
        student_obs: dict[str, torch.Tensor],
        inference_dist: str | None = None,   # {"posterior", "prior"}
        inference_type: str | None = None,   # {"mean", "sample"}
        masks: str | None = None,
    ):
        dist_sel = (inference_dist or self.inference_dist).lower()
        type_sel = (inference_type or self.default_inference_type).lower()
        if dist_sel not in {"posterior", "prior"}:
            raise ValueError(f"Unknown inference_dist: {dist_sel}")
        if type_sel not in {"mean", "sample"}:
            raise ValueError(f"Unknown inference_type: {type_sel}")

        enc_mu, enc_logvar, z_q = self.encode(student_obs)
        self._enc_mu, self._enc_logvar = enc_mu, enc_logvar

        # prior p(z|x_self) = p(z | prop)
        if self.use_prior:
            p_mu, p_logvar = self.compute_prior(student_obs['proprio'])
            self._prior_mu, self._prior_logvar = p_mu, p_logvar
        else:
            p_mu = p_logvar = None
            self._prior_mu = self._prior_logvar = None
            if dist_sel == "prior":
                raise AssertionError("use_prior=False: prior path unavailable")

        # choose z
        if dist_sel == "posterior":
            if type_sel == "sample":
                z = z_q
            else:
                raise AssertionError
        else:  # "prior"
            if type_sel == "sample":
                z = self._rsample(p_mu, p_logvar)
            else:  # mean
                z = p_mu
        
        mean = self.decode(student_obs['proprio'], z)
        # print(mean.shape)
        if masks is not None:
            mean = unpad_trajectories(mean, masks)
        
        log_var = self.log_var.expand_as(mean)
        self.distribution = Normal(mean, torch.exp(0.5 * log_var))
        
    def act(
        self,
        obs: dict[str, torch.Tensor],
        inference_dist: str | None = None,
        inference_type: str | None = "sample",
        masks: torch.Tensor | None = None
    ):
        # Pulse uses mean action for online rollout.
        return self.act_inference(obs, inference_dist, inference_type, masks=masks)

    def act_inference(
        self,
        obs: dict[str, torch.Tensor],
        inference_dist: str | None = None,
        inference_type: str | None = "sample",
        masks: torch.Tensor | None = None
    ):
        self.update_distribution(obs, inference_dist, inference_type=inference_type, masks=masks)
        return self.distribution.mean

    # --- loading logic ---
    def load_state_dict(self, state_dict, strict=False):
        return super().load_state_dict(state_dict, strict)
    
    # def load_state_dict(self, state_dict, strict=True):
        # if any("actor" in k for k in state_dict):
        #     t_dict = {k.replace("actor.", ""): v for k, v in state_dict.items() if "actor." in k}
        #     self.teacher.load_state_dict(t_dict, strict=strict)
        #     self.loaded_teacher = True
        #     self.teacher.eval()
        #     return False
        # elif any("encoder" in k for k in state_dict):
        # super().load_state_dict(state_dict, strict=strict)
        #     self.loaded_teacher = True
        #     self.teacher.eval()
        #     return True
        # else:
        #     raise ValueError("state_dict does not contain student or teacher parameters")
    
    def load_prior(self, prior_path, map_location="cpu"):
        ckpt = torch.load(prior_path, map_location=map_location)
        sd = ckpt.get("model_state_dict", ckpt)

        def pick(prefix: str):
            sub = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
            if not sub:
                raise KeyError(f"Missing keys for prefix '{prefix}' in checkpoint.")
            return sub

        for prefix, module in [
            ("prior_net.",   self.prior_net),
            ("prior_mu.",    self.prior_mu),
            ("prior_logvar.",self.prior_logvar),
            ("decoder.",     self.decoder),
        ]:
            sub = pick(prefix)
            ik = module.load_state_dict(sub, strict=True)
            if getattr(ik, "missing_keys", None) or getattr(ik, "unexpected_keys", None):
                raise RuntimeError(f"Incompatible keys while loading '{prefix}': {ik}")
        self.eval()
        print(f"Loaded prior network from {prior_path}")
    
    # --- properties ---
    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def reset(self, dones=None, hidden_states=None):
        pass

    def forward(self):
        raise NotImplementedError