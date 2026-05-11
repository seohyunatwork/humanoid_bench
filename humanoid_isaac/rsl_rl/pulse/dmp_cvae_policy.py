import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from rsl_rl.utils import resolve_nn_activation, unpad_trajectories


class DmpCvaePolicy(nn.Module):
    """
    CVAE version of DmpPolicy:
    - data_type별 encoder: h = enc([shared proprio + task_keys_of_dt])
    - (data_type, group)별 posterior head: (mu, logvar)
    - group별 prior net: (mu, logvar) from (group proprio)
    - group별 decoder: action_group_dim from [group proprio, z]
    - mirror group routing + mirror-action back 지원
    """

    is_recurrent = False

    def __init__(
        self,
        num_student_obs,     # dict: key -> (dim, ...)
        num_teacher_obs,     # unused (kept for API compatibility)
        num_actions,
        proprio_group_keys,  # list[str] (len == num_groups unless wholebody=True)
        action_group_cfg,    # list[list[int]] (group -> action indices)
        task_keys_per_data,  # list[list[str]]  (data_type -> task keys)
        training_type="distillation",
        # encoder/posterior
        student_encoder_hidden_dims=[1536,1024,512,160],
        student_embedding_dim=32,
        student_activation="silu",
        # decoder
        student_decoder_hidden_dims=[3096,2048,1024],
        # prior
        use_prior=True,
        prior_hidden_dims=[1536, 1024, 512],
        prior_fixed_logvar=None,     # float or None
        clamp_logvar=True,
        clamp_logvar_min=-5.0,
        clamp_logvar_max=2.0,
        # inference
        inference_dist="posterior",        # {"posterior","prior"}
        default_inference_type="mean",     # {"mean","sample"}
        # losses
        kl_loss_coef=1.0,
        # action noise
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",    # {"scalar","log"}
        # group options
        wholebody=False,
        mirror_suffix="_mirror",
        mirror_action_func=None,           # str name or callable name (eval)
        mirror_group_idx=None,             # list[tuple[int,int]]: [(base_gid, mir_gid), ...]
        prior_prop_mirror_func=None,       # str name (eval) or dict[name->func]
        active_group_mask_per_data=None,
        prior_per_dataset: bool = True,
        encoder_per_group: bool = False,
        **kwargs,
    ):
        super().__init__()

        self.A = num_actions
        self.E = student_embedding_dim
        self.H = student_encoder_hidden_dims[-1]
        self.training_type = training_type

        self.action_group = action_group_cfg
        self.num_groups = len(self.action_group)

        self.proprio_group_keys = list(proprio_group_keys)
        self.task_keys_per_data = list(task_keys_per_data)
        self.num_data_types = len(self.task_keys_per_data)

        self.wholebody = wholebody
        self.mirror_suffix = mirror_suffix

        # inference config
        self.use_prior = use_prior
        self.prior_fixed_logvar = prior_fixed_logvar
        self.prior_per_dataset = prior_per_dataset
        self.encoder_per_group = encoder_per_group and (not wholebody)

        self.inference_dist = inference_dist
        self.default_inference_type = default_inference_type

        # logvar clamp
        self.clamp_logvar = clamp_logvar
        self.clamp_logvar_min = clamp_logvar_min
        self.clamp_logvar_max = clamp_logvar_max

        # loss coef
        self.kl_loss_coef = kl_loss_coef

        # mirror funcs
        self.mirror_group_idx = mirror_group_idx
        if self.mirror_group_idx is not None:
            assert mirror_action_func is not None, "mirror_group_idx provided but mirror_action_func is None"
            self.mirror_action_func = eval(mirror_action_func) if isinstance(mirror_action_func, str) else mirror_action_func
        else:
            self.mirror_action_func = None

        if prior_prop_mirror_func is not None:
            self.prior_prop_mirror_func = eval(prior_prop_mirror_func) if isinstance(prior_prop_mirror_func, str) else prior_prop_mirror_func
        else:
            self.prior_prop_mirror_func = None

        s_act = resolve_nn_activation(student_activation)

        # -------- validate keys --------
        for pk in self.proprio_group_keys:
            assert pk in num_student_obs, f"[DmpCvaePolicy] missing proprio key: {pk}"

        for did, tks in enumerate(self.task_keys_per_data):
            for tk in tks:
                assert tk in num_student_obs, f"[DmpCvaePolicy] missing task key: {tk} (data_type={did})"

        # -------- encoders --------
        # encoder_per_group=False:
        #   data_type별 1개 encoder: enc([all proprio + task_keys])
        # encoder_per_group=True (wholebody=False에서만 의미):
        #   (data_type, group)별 encoder: enc_g([group proprio + task_keys])

        self.encoder_per_group = encoder_per_group and (not self.wholebody)

        self.data_encoders = nn.ModuleList()
        self.data_in_dims = []
        self.data_in_keys_base = []
        self.data_in_keys_mirror = []

        for did, task_keys in enumerate(self.task_keys_per_data):
            task_keys = list(task_keys)

            if not self.encoder_per_group:
                base_keys = self.proprio_group_keys + task_keys
                in_dim = sum(num_student_obs[k][0] for k in base_keys)

                self.data_in_dims.append(in_dim)
                self.data_encoders.append(self._build_mlp(in_dim, student_encoder_hidden_dims[:-1], self.H, s_act))
                self.data_in_keys_base.append(base_keys)

                if self.mirror_group_idx is not None:
                    self.data_in_keys_mirror.append([k + self.mirror_suffix for k in base_keys])
                else:
                    self.data_in_keys_mirror.append(None)

            else:
                # (did, gid)별 encoder
                encs_d = nn.ModuleList()
                keys_base_d = []
                keys_mirror_d = []

                for gid in range(self.num_groups):
                    base_keys_g = [self.proprio_group_keys[gid]] + task_keys
                    in_dim_g = sum(num_student_obs[k][0] for k in base_keys_g)

                    encs_d.append(self._build_mlp(in_dim_g, student_encoder_hidden_dims[:-1], self.H, s_act))
                    keys_base_d.append(base_keys_g)

                    if self.mirror_group_idx is not None:
                        keys_mirror_d.append([k + self.mirror_suffix for k in base_keys_g])
                    else:
                        keys_mirror_d.append(None)

                self.data_encoders.append(encs_d)
                self.data_in_dims.append(None)  # group별로 다르므로 단일 in_dim 의미 없음
                self.data_in_keys_base.append(keys_base_d)
                self.data_in_keys_mirror.append(keys_mirror_d)

        # -------- wholebody mode --------
        if self.wholebody:
            # decoder uses concat(all proprio) + z
            self.whole_proprio_keys = list(self.proprio_group_keys)
            self.whole_proprio_dim = sum(num_student_obs[k][0] for k in self.whole_proprio_keys)

            # posterior heads: per data_type (mu/logvar)
            self.post_mu_heads = nn.ModuleList([nn.Linear(self.H, self.E) for _ in range(self.num_data_types)])
            self.post_logvar_heads = nn.ModuleList([nn.Linear(self.H, self.E) for _ in range(self.num_data_types)])

            # prior: one net for wholebody
            if self.use_prior:
                if self.prior_per_dataset:
                    self.prior_net = nn.ModuleList([
                        self._build_mlp(self.whole_proprio_dim, prior_hidden_dims, self.H, s_act)
                        for _ in range(self.num_data_types)
                    ])
                    self.prior_mu = nn.ModuleList([nn.Linear(self.H, self.E) for _ in range(self.num_data_types)])
                    if self.prior_fixed_logvar is None:
                        self.prior_logvar = nn.ModuleList([nn.Linear(self.H, self.E) for _ in range(self.num_data_types)])
                    else:
                        self.prior_logvar = None
                else:
                    self.prior_net = self._build_mlp(self.whole_proprio_dim, prior_hidden_dims, self.H, s_act)
                    self.prior_mu = nn.Linear(self.H, self.E)
                    self.prior_logvar = None if (self.prior_fixed_logvar is not None) else nn.Linear(self.H, self.E)

            # decoder: one
            self.whole_decoder = self._build_mlp(self.whole_proprio_dim + self.E, student_decoder_hidden_dims, self.A, s_act)

        # -------- group-decoupled mode --------
        else:
            if active_group_mask_per_data is None:
                # default: 모든 dt에서 모든 group 활성
                self.active_group_mask_per_data = [
                    [True]*self.num_groups for _ in range(self.num_data_types)
                ]
            else:
                assert len(active_group_mask_per_data) == self.num_data_types
                for did in range(self.num_data_types):
                    assert len(active_group_mask_per_data[did]) == self.num_groups
                self.active_group_mask_per_data = active_group_mask_per_data
            
            mask = torch.tensor(self.active_group_mask_per_data, dtype=torch.bool)  # (D,G)
            self.register_buffer("active_group_mask_per_data_tensor", mask, persistent=False)

            # group routing for mirrored groups -> share modules by base group
            self.gid_to_ugid = list(range(self.num_groups))
            self.gid_is_mirrored = [False] * self.num_groups

            if self.mirror_group_idx is not None:
                self.mirror_group_pairs = list(self.mirror_group_idx)
                for base_gid, mir_gid in self.mirror_group_pairs:
                    self.gid_to_ugid[mir_gid] = base_gid
                    self.gid_is_mirrored[mir_gid] = True
                self.unique_gids = sorted(set(self.gid_to_ugid))
            else:
                self.mirror_group_pairs = []
                self.unique_gids = list(range(self.num_groups))

            self.ugids = self.unique_gids
            self.U = len(self.ugids)
            self.ugid_to_uid = {ugid: i for i, ugid in enumerate(self.ugids)}
            self.gid_to_uid = [self.ugid_to_uid[self.gid_to_ugid[gid]] for gid in range(self.num_groups)]

            # mirror-key existence check (training-time suffix path)
            if self.mirror_group_idx is not None:
                for did in range(self.num_data_types):
                    for kb, km in zip(self.data_in_keys_base[did], self.data_in_keys_mirror[did]):
                        assert km in num_student_obs, f"[DmpCvaePolicy] missing mirror obs key: {km}"
                        assert num_student_obs[kb][0] == num_student_obs[km][0], f"[DmpCvaePolicy] dim mismatch: {kb} vs {km}"

            # posterior heads: per (data_type, unique_group) -> mu/logvar
            self.post_mu_heads = nn.ModuleList()
            self.post_logvar_heads = nn.ModuleList()
            for _ in range(self.num_data_types):
                self.post_mu_heads.append(nn.ModuleList([nn.Linear(self.H, self.E) for _ in range(self.U)]))
                self.post_logvar_heads.append(nn.ModuleList([nn.Linear(self.H, self.E) for _ in range(self.U)]))

            # priors & decoders per unique group
            self.group_proprio_dims = []

            if self.use_prior:
                if self.prior_per_dataset:
                    self.group_prior_nets = nn.ModuleList([nn.ModuleList() for _ in range(self.num_data_types)])
                    self.group_prior_mu = nn.ModuleList([nn.ModuleList() for _ in range(self.num_data_types)])
                    if self.prior_fixed_logvar is None:
                        self.group_prior_logvar = nn.ModuleList([nn.ModuleList() for _ in range(self.num_data_types)])
                    else:
                        self.group_prior_logvar = None
                else:
                    self.group_prior_nets = nn.ModuleList()
                    self.group_prior_mu = nn.ModuleList()
                    self.group_prior_logvar = nn.ModuleList() if (self.prior_fixed_logvar is None) else None
            else:
                self.group_prior_nets = None
                self.group_prior_mu = None
                self.group_prior_logvar = None

            self.group_decoders = nn.ModuleList()

            for ugid in self.ugids:
                pk = self.proprio_group_keys[ugid]
                p_dim = num_student_obs[pk][0]
                self.group_proprio_dims.append(p_dim)

                if self.use_prior:
                    if self.prior_per_dataset:
                        for did in range(self.num_data_types):
                            self.group_prior_nets[did].append(self._build_mlp(p_dim, prior_hidden_dims, self.H, s_act))
                            self.group_prior_mu[did].append(nn.Linear(self.H, self.E))
                            if self.prior_fixed_logvar is None:
                                self.group_prior_logvar[did].append(nn.Linear(self.H, self.E))
                    else:
                        self.group_prior_nets.append(self._build_mlp(p_dim, prior_hidden_dims, self.H, s_act))
                        self.group_prior_mu.append(nn.Linear(self.H, self.E))
                        if self.prior_fixed_logvar is None:
                            self.group_prior_logvar.append(nn.Linear(self.H, self.E))

                out_dim = len(self.action_group[ugid])
                self.group_decoders.append(self._build_mlp(p_dim + self.E, student_decoder_hidden_dims, out_dim, s_act))

            # base/mirror dimension compatibility
            for base_gid, mir_gid in self.mirror_group_pairs:
                assert num_student_obs[self.proprio_group_keys[base_gid]][0] == num_student_obs[self.proprio_group_keys[mir_gid]][0]
                assert len(self.action_group[base_gid]) == len(self.action_group[mir_gid])

        # -------- action noise --------
        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(self.A))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(self.A)))
        else:
            raise ValueError(f"Unknown noise_std_type: {self.noise_std_type}")

        self.distribution = None
        Normal.set_default_validate_args(False)

        # buffers for losses
        self._enc_mu = None
        self._enc_logvar = None
        self._prior_mu = None
        self._prior_logvar = None

    # -------------------- helpers --------------------
    @staticmethod
    def _build_mlp(in_dim: int, hidden_dims: list[int], out_dim: int, activation: nn.Module) -> nn.Sequential:
        layers, last = [], in_dim
        for h in hidden_dims:
            layers += [nn.Linear(last, h), activation]
            last = h
        layers.append(nn.Linear(last, out_dim))
        return nn.Sequential(*layers)

    @staticmethod
    def _rsample(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def _clamp_logvar(self, logvar: torch.Tensor) -> torch.Tensor:
        if self.clamp_logvar:
            return torch.clamp(logvar, min=self.clamp_logvar_min, max=self.clamp_logvar_max)
        return logvar

    def _get_mirrored_proprio(self, student_obs: dict[str, torch.Tensor], pk: str) -> torch.Tensor:
        """
        1) training-time suffix key (pk + mirror_suffix) exists -> use it
        2) else synthesize via prior_prop_mirror_func[pk](student_obs[pk]) (inference-time)
        """
        pk_m = pk + self.mirror_suffix
        if pk_m in student_obs:
            return student_obs[pk_m]
        assert self.prior_prop_mirror_func is not None, "Missing prior_prop_mirror_func for mirrored proprio synthesis"
        assert pk in self.prior_prop_mirror_func, f"prior_prop_mirror_func missing key: {pk}"
        return self.prior_prop_mirror_func[pk](student_obs[pk])

    # -------------------- posterior/prior --------------------
    def encode(
        self,
        x: dict[str, torch.Tensor],
        masks: torch.Tensor | None = None,
        data_type_idx: torch.Tensor | None = None,
    ):
        """
        Returns:
          - wholebody: (mu, logvar, z) each (B,E) or (T,B,E)
          - group: list of (mu_g, logvar_g, z_g) each (B,E)/(T,B,E), length=num_groups
        Stores:
          self._enc_mu, self._enc_logvar
        """
        if "data_type_idx" in x:
            x = {k: v for k, v in x.items() if k != "data_type_idx"}
        assert data_type_idx is not None
        any_key = next(iter(x.keys()))
        x0 = x[any_key]
        is_seq = (x0.dim() == 3)

        dt = self._normalize_data_type_idx(data_type_idx)
        assert dt is not None
        assert dt.min().item() >= 0 and dt.max().item() < self.num_data_types, \
            f"encode: data_type_idx out of range: min={dt.min().item()}, max={dt.max().item()}, num_data_types={self.num_data_types}"

        m = masks
        if m is not None and m.dim() > 0 and m.size(-1) == 1:
            m = m.squeeze(-1)

        if is_seq:
            T, B = x0.shape[0], x0.shape[1]
            N = T * B
            x_flat = {k: v.reshape(N, v.shape[-1]) for k, v in x.items()}
            dt_flat = dt.reshape(N)
            m_flat = m.reshape(N) if m is not None else None
        else:
            N = x0.shape[0]
            x_flat = x
            dt_flat = dt.reshape(N)
            m_flat = m

        device, dtype = x0.device, x0.dtype

        if self.wholebody:
            mu_flat = torch.zeros((N, self.E), device=device, dtype=dtype)
            lv_flat = torch.zeros((N, self.E), device=device, dtype=dtype)
            z_flat  = torch.zeros((N, self.E), device=device, dtype=dtype)

            for did, task_keys in enumerate(self.task_keys_per_data):
                sel = (dt_flat == did)
                if m_flat is not None:
                    sel = sel & m_flat.bool()
                if not torch.any(sel):
                    continue

                base_keys = self.proprio_group_keys + list(task_keys)
                obs_in = torch.cat([x_flat[k][sel] for k in base_keys], dim=-1)
                h = self.data_encoders[did](obs_in)

                mu = self.post_mu_heads[did](h)
                lv = self._clamp_logvar(self.post_logvar_heads[did](h))
                z  = self._rsample(mu, lv)

                mu_flat[sel] = mu
                lv_flat[sel] = lv
                z_flat[sel]  = z

            if is_seq:
                self._enc_mu = mu_flat.reshape(T, B, self.E)
                self._enc_logvar = lv_flat.reshape(T, B, self.E)
                return (
                    self._enc_mu,
                    self._enc_logvar,
                    z_flat.reshape(T, B, self.E),
                )

            self._enc_mu = mu_flat
            self._enc_logvar = lv_flat
            return mu_flat, lv_flat, z_flat

        # group-decoupled
        mu_flat_g = [torch.zeros((N, self.E), device=device, dtype=dtype) for _ in range(self.num_groups)]
        lv_flat_g = [torch.zeros((N, self.E), device=device, dtype=dtype) for _ in range(self.num_groups)]
        z_flat_g  = [torch.zeros((N, self.E), device=device, dtype=dtype) for _ in range(self.num_groups)]

        for did, task_keys in enumerate(self.task_keys_per_data):
            sel = (dt_flat == did)
            if m_flat is not None:
                sel = sel & m_flat.bool()
            if not torch.any(sel):
                continue

            for gid in range(self.num_groups):
                if not self.active_group_mask_per_data[did][gid]:
                    continue

                uid = self.gid_to_uid[gid]

                if not self.encoder_per_group:
                    # 기존: did별 encoder 1개
                    if gid == 0:
                        base_keys = self.data_in_keys_base[did]
                        obs_in_base = torch.cat([x_flat[k][sel] for k in base_keys], dim=-1)
                        h_base = self.data_encoders[did](obs_in_base)

                        need_mirror = (self.mirror_group_idx is not None) and any(self.gid_is_mirrored)
                        h_mirror = None
                        if need_mirror:
                            mirror_keys = self.data_in_keys_mirror[did]
                            obs_in_m = torch.cat([x_flat[k][sel] for k in mirror_keys], dim=-1)
                            h_mirror = self.data_encoders[did](obs_in_m)

                    h_used = h_mirror if self.gid_is_mirrored[gid] else h_base

                else:
                    # 신규: (did, gid)별 encoder
                    if self.gid_is_mirrored[gid]:
                        keys = self.data_in_keys_mirror[did][gid]
                    else:
                        keys = self.data_in_keys_base[did][gid]

                    obs_in = torch.cat([x_flat[k][sel] for k in keys], dim=-1)
                    h_used = self.data_encoders[did][gid](obs_in)

                mu = self.post_mu_heads[did][uid](h_used)
                lv = self._clamp_logvar(self.post_logvar_heads[did][uid](h_used))
                z  = self._rsample(mu, lv)

                mu_flat_g[gid][sel] = mu
                lv_flat_g[gid][sel] = lv
                z_flat_g[gid][sel]  = z

        if is_seq:
            self._enc_mu = [t.reshape(T, B, self.E) for t in mu_flat_g]
            self._enc_logvar = [t.reshape(T, B, self.E) for t in lv_flat_g]
            z_out = [t.reshape(T, B, self.E) for t in z_flat_g]
            return self._enc_mu, self._enc_logvar, z_out

        self._enc_mu = mu_flat_g
        self._enc_logvar = lv_flat_g
        return mu_flat_g, lv_flat_g, z_flat_g

    def compute_prior(
        self,
        student_obs: dict[str, torch.Tensor],
        data_type_idx: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
    ):
        """
        Returns:
        - wholebody: (mu, logvar)
        - group: list of (mu_g, logvar_g) length=num_groups
        Stores:
        self._prior_mu, self._prior_logvar
        """
        assert self.use_prior, "use_prior=False"

        any_key = next(iter(student_obs.keys()))
        x0 = student_obs[any_key]
        is_seq = (x0.dim() == 3)

        m = masks
        if m is not None and m.dim() > 0 and m.size(-1) == 1:
            m = m.squeeze(-1)

        dt = self._normalize_data_type_idx(data_type_idx) if self.prior_per_dataset else None
        if self.prior_per_dataset:
            assert dt is not None

        if is_seq:
            T, B = x0.shape[0], x0.shape[1]
            N = T * B
            obs_flat = {k: v.reshape(N, v.shape[-1]) for k, v in student_obs.items()}
            dt_flat = dt.reshape(N) if dt is not None else None
            m_flat = m.reshape(N) if m is not None else None
        else:
            N = x0.shape[0]
            obs_flat = student_obs
            dt_flat = dt.reshape(N) if dt is not None else None
            m_flat = m

        device, dtype = x0.device, x0.dtype

        # -------- wholebody --------
        if self.wholebody:
            prop_all = torch.cat([obs_flat[k] for k in self.whole_proprio_keys], dim=-1)

            if not self.prior_per_dataset:
                h = self.prior_net(prop_all)
                mu = self.prior_mu(h)
                if self.prior_fixed_logvar is None:
                    lv = self._clamp_logvar(self.prior_logvar(h))
                else:
                    lv = torch.full_like(mu, float(self.prior_fixed_logvar))

                if is_seq:
                    mu = mu.reshape(T, B, self.E)
                    lv = lv.reshape(T, B, self.E)

                self._prior_mu, self._prior_logvar = mu, lv
                return mu, lv

            mu_flat = torch.zeros((N, self.E), device=device, dtype=dtype)
            lv_flat = torch.zeros((N, self.E), device=device, dtype=dtype)

            for did in range(self.num_data_types):
                sel = (dt_flat == did)
                if m_flat is not None:
                    sel = sel & m_flat.bool()
                if not torch.any(sel):
                    continue

                h = self.prior_net[did](prop_all[sel])
                mu = self.prior_mu[did](h)
                if self.prior_fixed_logvar is None:
                    lv = self._clamp_logvar(self.prior_logvar[did](h))
                else:
                    lv = torch.full_like(mu, float(self.prior_fixed_logvar))

                mu_flat[sel] = mu
                lv_flat[sel] = lv

            if is_seq:
                self._prior_mu = mu_flat.reshape(T, B, self.E)
                self._prior_logvar = lv_flat.reshape(T, B, self.E)
            else:
                self._prior_mu, self._prior_logvar = mu_flat, lv_flat

            return self._prior_mu, self._prior_logvar

        # -------- group-decoupled --------
        mu_list = [torch.zeros((N, self.E), device=device, dtype=dtype) for _ in range(self.num_groups)]
        lv_list = [torch.zeros((N, self.E), device=device, dtype=dtype) for _ in range(self.num_groups)]

        if not self.prior_per_dataset:
            for gid in range(self.num_groups):
                uid = self.gid_to_uid[gid]
                pk = self.proprio_group_keys[gid]

                if self.gid_is_mirrored[gid]:
                    raise NotImplementedError

                prop = obs_flat[pk]
                h = self.group_prior_nets[uid](prop)
                mu = self.group_prior_mu[uid](h)
                if self.prior_fixed_logvar is None:
                    lv = self._clamp_logvar(self.group_prior_logvar[uid](h))
                else:
                    lv = torch.full_like(mu, float(self.prior_fixed_logvar))

                mu_list[gid] = mu
                lv_list[gid] = lv

            if is_seq:
                self._prior_mu = [t.reshape(T, B, self.E) for t in mu_list]
                self._prior_logvar = [t.reshape(T, B, self.E) for t in lv_list]
            else:
                self._prior_mu, self._prior_logvar = mu_list, lv_list

            return self._prior_mu, self._prior_logvar

        # prior_per_dataset=True
        for did in range(self.num_data_types):
            sel = (dt_flat == did)
            if m_flat is not None:
                sel = sel & m_flat.bool()
            if not torch.any(sel):
                continue

            for gid in range(self.num_groups):
                if not self.active_group_mask_per_data[did][gid]:
                    continue

                uid = self.gid_to_uid[gid]
                pk = self.proprio_group_keys[gid]

                if self.gid_is_mirrored[gid]:
                    raise NotImplementedError

                prop = obs_flat[pk]
                h = self.group_prior_nets[did][uid](prop[sel])
                mu = self.group_prior_mu[did][uid](h)
                if self.prior_fixed_logvar is None:
                    lv = self._clamp_logvar(self.group_prior_logvar[did][uid](h))
                else:
                    lv = torch.full_like(mu, float(self.prior_fixed_logvar))

                mu_list[gid][sel] = mu
                lv_list[gid][sel] = lv

        if is_seq:
            self._prior_mu = [t.reshape(T, B, self.E) for t in mu_list]
            self._prior_logvar = [t.reshape(T, B, self.E) for t in lv_list]
        else:
            self._prior_mu, self._prior_logvar = mu_list, lv_list

        return self._prior_mu, self._prior_logvar
    
    # -------------------- decode --------------------
    def decode(self, student_obs: dict[str, torch.Tensor], z, data_type_idx=None):
        if self.wholebody:
            prop_all = torch.cat([student_obs[k] for k in self.whole_proprio_keys], dim=-1)
            x = torch.cat([prop_all, z], dim=-1)
            return self.whole_decoder(x)

        is_seq = (z[0].dim() == 3)
        if is_seq:
            T, B, _ = z[0].shape
            actions = torch.zeros((T, B, self.A), device=z[0].device, dtype=z[0].dtype)
        else:
            B, _ = z[0].shape
            actions = torch.zeros((B, self.A), device=z[0].device, dtype=z[0].dtype)

        for gid in range(self.num_groups):
            uid = self.gid_to_uid[gid]
            pk = self.proprio_group_keys[gid]
            idxs = torch.as_tensor(self.action_group[gid], device=actions.device, dtype=torch.long)

            z_g = z[gid]

            dt = self._normalize_data_type_idx(data_type_idx)
            if dt is not None:
                # dt shape check
                if is_seq:
                    assert dt.shape == (T, B), f"decode: expected dt shape (T,B)={T,B}, got {tuple(dt.shape)}"
                else:
                    assert dt.shape == (B,), f"decode: expected dt shape (B,)={B}, got {tuple(dt.shape)}"

                # (D,G)[dt, gid] -> dt shape 유지 (B,) or (T,B)
                active_mask = self.active_group_mask_per_data_tensor[:, gid][dt]
                if not active_mask.any():
                    continue
            else:
                active_mask = None

            if self.gid_is_mirrored[gid]:
                prop_m = self._get_mirrored_proprio(student_obs, pk)
                act_m = self.group_decoders[uid](torch.cat([prop_m, z_g], dim=-1))
                act = self.mirror_action_func(gid, act_m)
            else:
                prop = student_obs[pk]
                act = self.group_decoders[uid](torch.cat([prop, z_g], dim=-1))

            if active_mask is None:
                actions[..., idxs] = act
            else:
                actions[..., idxs] = torch.where(
                    active_mask.unsqueeze(-1),
                    act,
                    actions[..., idxs],
                )
        return actions

    # -------------------- RL API --------------------
    def update_distribution(
        self,
        student_obs: dict[str, torch.Tensor],
        masks: torch.Tensor | None = None,
        inference_dist: str | None = None,   # {"posterior","prior"}
        inference_type: str | None = None,   # {"mean","sample"}
    ):
        dist_sel = (inference_dist or self.inference_dist).lower()
        type_sel = (inference_type or self.default_inference_type).lower()
        assert dist_sel in {"posterior", "prior"}, f"Unknown inference_dist: {dist_sel}"
        assert type_sel in {"mean", "sample"}, f"Unknown inference_type: {type_sel}"

        data_type_idx = self._normalize_data_type_idx(student_obs["data_type_idx"])
        obs_feat = {k: v for k, v in student_obs.items() if k != "data_type_idx"}

        # posterior
        enc_mu, enc_lv, enc_z = self.encode(obs_feat, masks=masks, data_type_idx=data_type_idx)

        # prior
        if self.use_prior:
            p_mu, p_lv = self.compute_prior(obs_feat, data_type_idx=data_type_idx, masks=masks)
        else:
            p_mu = p_lv = None
            self._prior_mu = self._prior_logvar = None
            assert dist_sel != "prior", "use_prior=False: prior path unavailable"

        # choose z
        if self.wholebody:
            if dist_sel == "posterior":
                z = enc_z if (type_sel == "sample") else enc_mu
            else:
                z = self._rsample(p_mu, p_lv) if (type_sel == "sample") else p_mu

            mean = self.decode(obs_feat, z)

        else:
            z_list = []
            for gid in range(self.num_groups):
                if dist_sel == "posterior":
                    z_g = enc_z[gid] if (type_sel == "sample") else enc_mu[gid]
                else:
                    mu_g, lv_g = p_mu[gid], p_lv[gid]
                    z_g = self._rsample(mu_g, lv_g) if (type_sel == "sample") else mu_g
                z_list.append(z_g)

            # mean = self.decode(obs_feat, z_list)
            mean = self.decode(obs_feat, z_list, data_type_idx=data_type_idx)

        if masks is not None:
            mean = unpad_trajectories(mean, masks)

        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        else:
            std = self.log_std.exp().expand_as(mean)

        self.distribution = Normal(mean, std)

    def act(self, obs: dict[str, torch.Tensor], masks: torch.Tensor | None = None, **kwargs):
        self.update_distribution(obs, masks=masks, inference_type="sample")
        if self.default_inference_type == "sample":
            return self.distribution.sample()
        return self.distribution.mean

    def act_inference(self, obs: dict[str, torch.Tensor], masks: torch.Tensor | None = None, **kwargs):
        print("ENCODER / PRIOR MEAN INFERENCE")
        self.update_distribution(obs, masks=masks, inference_type="mean")
        return self.distribution.mean

    def get_actions_log_prob(self, actions: torch.Tensor):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def _normalize_data_type_idx(self, dt: torch.Tensor | None) -> torch.Tensor | None:
        if dt is None:
            return None
        if dt.dim() > 0 and dt.size(-1) == 1:
            dt = dt.squeeze(-1)
        dt = dt.long()
        # dt==2 -> dt==1 로 collapse (evaluate는 이 함수 쓰지 않으면 됨)
        dt = torch.where(dt == 2, torch.ones_like(dt), dt)
        return dt
    # -------------------- losses --------------------
    @staticmethod
    def _kl_diag_gaussians(mu_q, logvar_q, mu_p, logvar_p):
        # KL(q||p) for diagonal Gaussians
        # 0.5 * [ log|Σp|/|Σq| - k + tr(Σp^-1 Σq) + (μp-μq)^T Σp^-1 (μp-μq) ]
        var_q = torch.exp(logvar_q)
        var_p = torch.exp(logvar_p)
        return 0.5 * (
            (logvar_p - logvar_q)
            + (var_q / var_p)
            + ((mu_p - mu_q) ** 2) / var_p
            - 1.0
        ).sum(dim=-1)

    def loss(self, masks: torch.Tensor | None = None):
        """
        Returns dict of loss terms.
        - "kl": KL(q||p) summed (then mean over valid)
        """
        if not self.use_prior:
            return {"kl": torch.zeros((), device=self.std.device)}

        # masks: (T,B) or (B,)
        m = masks
        if m is not None and m.dim() > 0 and m.size(-1) == 1:
            m = m.squeeze(-1)

        if self.wholebody:
            assert self._enc_mu is not None and self._prior_mu is not None
            kl = self._kl_diag_gaussians(self._enc_mu, self._enc_logvar, self._prior_mu, self._prior_logvar)

            if m is not None:
                kl = kl[m.bool()]
            kl = kl.mean() if kl.numel() > 0 else torch.zeros((), device=self.std.device)
            return {"kl": self.kl_loss_coef * kl}

        # group-decoupled
        assert isinstance(self._enc_mu, list) and isinstance(self._prior_mu, list)
        kl_terms = []
        for gid in range(self.num_groups):
            kl_g = self._kl_diag_gaussians(
                self._enc_mu[gid], self._enc_logvar[gid],
                self._prior_mu[gid], self._prior_logvar[gid],
            )
            if m is not None:
                kl_g = kl_g[m.bool()]
            if kl_g.numel() > 0:
                kl_terms.append(kl_g.mean())
            else:
                kl_terms.append(torch.zeros((), device=self.std.device))

        kl = torch.stack(kl_terms).sum()
        return {"kl": self.kl_loss_coef * kl}

    # -------------------- misc --------------------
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

    def evaluate(self, privileged_obs, data_type_idx: torch.Tensor | None = None, **kwargs):
        with torch.no_grad():
            # base only
            if not hasattr(self, 'teacher_residual'):
                with torch.no_grad():
                    return self.teacher(privileged_obs)
            else:
                base_obs, residual_obs = privileged_obs
                base_action = self.teacher(base_obs)

                if data_type_idx is None:
                    assert len(self.teacher_residual) == 1
                    return base_action + self.teacher_residual[0](residual_obs)

                if data_type_idx.ndim == 2:
                    data_type_idx = data_type_idx[:, 0]
                dt = data_type_idx.long()

                K = len(self.teacher_residual)
                assert dt.min().item() >= 0 and dt.max().item() <= K

                residual_action = torch.zeros_like(base_action)

                # 1 -> residual[0], 2 -> residual[1], ...
                for i in range(1, K + 1):
                    mask = (dt == i)
                    if mask.any():
                        residual_action[mask] = self.teacher_residual[i - 1](residual_obs[mask])

                return base_action + residual_action

                
    @property
    def latent_dims(self) -> list[int]:
        # wrapper가 split 기준으로 사용
        if self.wholebody:
            return [self.E]
        return [self.E] * self.num_groups
    
    def load_prior(self, prior_path, map_location="cpu", strict: bool = False):
        ckpt = torch.load(prior_path, map_location=map_location)
        sd = ckpt.get("model_state_dict", ckpt)

        # 1) 가장 깔끔한 경우: 전체 모델 state_dict를 그대로 로드
        # (strict=False 기본 권장: 체크포인트에 불필요 키가 섞여 있어도 로드되도록)
        incompatible = self.load_state_dict(sd, strict=strict)
        # torch returns IncompatibleKeys with missing_keys/unexpected_keys
        mk = getattr(incompatible, "missing_keys", [])
        uk = getattr(incompatible, "unexpected_keys", [])

        # 2) 만약 아무것도 안 들어간다면(예: prefix가 붙어있는 체크포인트),
        #    prefix 기반으로 부분 로드를 시도
        def pick(prefix: str):
            sub = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
            return sub

        loaded_any = False
        for prefix, module in [
            ("data_encoders.", self.data_encoders),
            ("latent_heads.", self.latent_heads),
            ("group_quantizers.", self.group_quantizers),
            ("group_decoders.", self.group_decoders),
        ]:
            sub = pick(prefix)
            if sub:
                module.load_state_dict(sub, strict=strict)
                loaded_any = True
                
        self.eval()
        print(f"[DmpPolicy] Loaded checkpoint from {prior_path}")
        if mk:
            print(f"[DmpPolicy] Missing keys (count={len(mk)}): first10={mk[:10]}")
        if uk:
            print(f"[DmpPolicy] Unexpected keys (count={len(uk)}): first10={uk[:10]}")

    def load_state_dict(self, state_dict, strict = True, assign = False):
        return super().load_state_dict(state_dict, False, assign)