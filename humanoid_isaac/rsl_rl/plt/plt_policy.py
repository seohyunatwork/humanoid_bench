import torch
import torch.nn as nn
from torch.distributions import Normal
from rsl_rl.utils import resolve_nn_activation
from vector_quantize_pytorch import ResidualVQ
from rsl_rl.utils import split_and_pad_trajectories, unpad_trajectories

class PLTStudentTeacher(nn.Module):
    '''
    PLT's partwise vq-vae policy.
    
    1. PLT first get's all concatenated state as an input.
    2. The shared encoder processes it as a latent, with dimension of n_g * z, and split into n_g parts.
    3. The splitted latents goes to the encoder, and quantized.
    4. Refinement network gets proprio state + whole quantized vectors and output residual token.
    5. The quantized z + refine z and the proprio state are concatenated, and fed into the decoder and produce part-wise action.

    Hyperparameters:
    - Body group info : {group_name : {"action_ids": [action_ids_0, action_ids_1, ...]}}    
    - Student embedding dim 
    - shared encoder dims
    - quantization encoder dims
    - refinement network dims
    - number of codebooks
    
    Default network dimensions
    - Encoder
        - shared encoder : [ proprio + task, 1024, 1024, 512, 64]  -> shared_latent
        - splitter : Divide proportional to dimension of responsible actions 
                    if self.num_groups > 0:
                    latent_dim_group = []
                    _actions_num_remained = actions_num
                    _latent_dim_remained = latent_shape[-1]
                    for num in actions_num_group:
                        if sum(actions_num_group) > actions_num: # if some dofs are shared among parts
                            num = round(num * actions_num / sum(actions_num_group))
                        _latent_dim = round(_latent_dim_remained * (num / _actions_num_remained))
                        _actions_num_remained -= num
                        _latent_dim_remained -= _latent_dim
                        latent_dim_group.append(_latent_dim) | shared_latent -> partwise_latents
        - quantizer : each for each group.
            - rvq / code_num : 1024 / num_quants: 8
            - quantizer = ResidualVQ(
                dim=dim -> input that has been splitted,
                codebook_size=code_num,
                decay=0.99,
                threshold_ema_dead_code=2,
                commitment_weight=1.0,
                kmeans_init=True,
                # rvq
                num_quantizers=num_quants,
                quantize_dropout=True,
                ) | splitted_latents -> partwise_token (same dim with input)
            - also returns commitment loss
        - refinement network : 
            -  [proprio + concat(partwise_token, total 64), 1024, 1024, 512, 64]
            - also returns refinement loss
        - return : [partwise_token + refinement_residual] <- per groups, refinement loss, commitment loss,
        
    - Decoder
        - input: latent from encoder + proprio. use_residual: bool = True
        - Network : for each groups : 
            - [proprio + partwise latent, 1024] 
            - [1024 + partwise latent (if use residual), 1024]
            - [1024 + partwise latent (if use residual), 512]
    - mu:
        - input : [512: part action latent from decoder, corresponding action] -> make it to single action with group info
        
    - Optional
        - they used fixed sigma of -2.9. 
        
    PLT's partwise vq-vae policy (posterior-only, no prior, no clamp).

    Pipeline
    1) Shared encoder: concat([proprio, task]) -> shared latent (sum(latent_dim_group))
    2) Split shared latent into n_g parts (비례 분할 규칙)
    3) Per-group RVQ quantization -> tokens (same dims)
    4) Refinement MLP: input=[proprio, concat(tokens)] -> residual (same total latent dim)
       refined_z = tokens + residual
    5) Per-group residual decoder: for each group layer마다 [feat, latent_g] concat
    6) Per-group heads -> action μ; 겹치는 DOF는 평균

    Expose:
    - encode(): posterior-only. (mu = pre-quant latent; logvar=zeros; z=mu)
    - decode(): full decoder pass given proprio + latent (refined outside)
    - update_distribution()/act(): Normal(mean, std) with fixed or learnable logvar
    - commitment / refinement loss buffer
    '''
    is_recurrent = False

    def __init__(
        self,
        num_student_obs: dict,            # {'proprio': int, 'task': int}
        num_teacher_obs: int,
        num_actions: int,
        action_group_cfg: list,               # list[list[int]]; 각 그룹이 담당하는 action indices
        student_encoder_hidden_dims=[1024, 1024, 512, 64],
        student_decoder_hidden_dims=[1024, 1024, 512],
        teacher_hidden_dims=[512, 256, 128],
        student_activation="silu",
        teacher_activation="elu",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        fixed_log_std: float | None = None,
        code_num: int = 1024,             # codebook size
        num_quants: int = 8,              # RVQ depth
        quantize_dropout: bool = True,
        random_sampling: bool = False,    # Similar to random prior sampling in PULSE
        **kwargs,
    ):
        super().__init__()
        # ---- basic sizes ----
        self.S_p = num_student_obs['proprio'][0]
        self.task_keys = [key for key in num_student_obs.keys() if key != 'proprio']
        self.S_t = sum([obs_dim[0] for key, obs_dim in num_student_obs.items() if key in self.task_keys])
        self.T = num_teacher_obs
        self.A = num_actions

        # action grouping
        self.action_group = action_group_cfg               # list[list[int]]
        self.num_groups = len(self.action_group)
        actions_num_group = [len(g) for g in self.action_group]

        # This should be done more intelligiently
        latent_total = student_encoder_hidden_dims[-1]                      # shared encoder out dim
        if self.num_groups > 0:
            latent_dim_group = []
            _actions_num_remained = self.A
            _latent_dim_remained = latent_total
            s_actions = sum(actions_num_group)
            for num in actions_num_group:
                share = num
                if s_actions > self.A:
                    share = round(num * self.A / s_actions)
                ld = round(_latent_dim_remained * (share / _actions_num_remained))
                _actions_num_remained -= share
                _latent_dim_remained -= ld
                latent_dim_group.append(max(1, ld))
        else:
            latent_dim_group = [latent_total]
        self.latent_dim_group = latent_dim_group
        self.latent_total = sum(latent_dim_group)

        # 겹치는 dof 평균용 카운터
        num_reps = torch.zeros(self.A)
        for ids in self.action_group:
            num_reps[ids] += 1.0
        self.register_buffer("num_repetitions", num_reps)

        # ---- activations ----
        s_act = resolve_nn_activation(student_activation)
        t_act = resolve_nn_activation(teacher_activation)

        # ---- teacher ----
        self.teacher = self._build_mlp(self.T, teacher_hidden_dims, self.A, t_act)
        self.teacher.eval()
        self.loaded_teacher = False

        # ---- shared encoder q(z|x) (posterior-only) ----
        enc_in = self.S_p + self.S_t
        self.encoder = self._build_mlp(enc_in, student_encoder_hidden_dims[:-1], self.latent_total, s_act)
        
        # ---- per-group quantizers (ResidualVQ) ----
        self.quantizers = nn.ModuleList([
            ResidualVQ(
                dim=d, codebook_size=code_num, num_quantizers=num_quants,
                commitment_weight=1.0, decay=0.99, kmeans_init=True,
                quantize_dropout=quantize_dropout
            ) for d in self.latent_dim_group
        ])

        # ---- refinement network (proprio + concat(tokens) -> residual same dim) ----
        ref_in = self.S_p + self.latent_total
        self.refine_mlp = self._build_mlp(ref_in, student_encoder_hidden_dims[:-1], self.latent_total, s_act)

        # ---- per-group residual decoder ----
        self.dec_units = student_decoder_hidden_dims
        self.decoders = nn.ModuleList([])
        self.dec_acts = nn.ModuleList([])
        for d in self.latent_dim_group:
            layers = nn.ModuleList()
            in_dim = self.S_p
            for out_dim in self.dec_units:
                layers.append(nn.Linear(in_dim + d, out_dim))
                in_dim = out_dim
            self.decoders.append(layers)
            self.dec_acts.append(s_act)

        # ---- per-group action heads (mu) ----
        self.mu_heads = nn.ModuleList([
            nn.Linear(self.dec_units[-1], len(ids)) for ids in self.action_group
        ])
        self.mu_act = nn.Identity()

        # ---- σ (logvar) ----
        # Action noise
        if fixed_log_std is not None:
            std_fixed = torch.exp(torch.full((self.A,), float(fixed_log_std)))
            self.register_buffer("std", std_fixed)
            self.noise_std_type = "scalar"   # override
        else:
            self.noise_std_type = noise_std_type
            if self.noise_std_type == "scalar":
                self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
            elif self.noise_std_type == "log":
                self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
            else:
                raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        Normal.set_default_validate_args(False)
        self.distribution = None
        # ---- init ----
        self._init_all_linear()
        
        self.random_sampling = random_sampling
        if random_sampling:
            print("============================")
            print(" Using random code sampling ")
            print("============================")
        
        # self.streams = [torch.cuda.Stream() for _ in range(self.num_groups)]

    # ----------------- small utils -----------------
    @staticmethod
    def _build_mlp(in_dim: int, hidden_dims: list[int], out_dim: int, activation: nn.Module) -> nn.Sequential:
        layers, last = [], in_dim
        for h in hidden_dims:
            layers += [nn.Linear(last, h), activation]
            last = h
        layers.append(nn.Linear(last, out_dim))
        return nn.Sequential(*layers)

    def _init_all_linear(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=5**0.5)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
                    
    def get_task_obs(self, obs_dict):
        return torch.cat([obs_dict[key] for key in self.task_keys], dim=-1)

    # ----------------- CVAE-like API (posterior only) -----------------
    def encode(self, x: dict):
        # concat([proprio, task]) -> shared latent
        x_cat = torch.cat([x['proprio'], self.get_task_obs(x)], dim=-1)
        return self.encoder(x_cat)                   # (B, latent_total)

    # def decode(self, x_proprio: torch.Tensor, z: torch.Tensor):
    #     # z는 refined_z(= tokens + residual) 전체
    #     outs = []
    #     z_splits = torch.split(z, self.latent_dim_group, dim=-1)
    #     for gid, latent_g in enumerate(z_splits):
    #         with torch.cuda.stream(self.streams[gid]):
    #             feat = x_proprio
    #             layers = self.decoders[gid]
    #             act = self.dec_acts[gid]
    #             for lin in layers:
    #                 feat = torch.cat([feat, latent_g], dim=-1)
    #                 feat = act(lin(feat))
    #             outs.append(feat)                     # (B, dec_last)
    #     return outs

    def decode(self, x_proprio: torch.Tensor, z: torch.Tensor):
        z_splits = torch.split(z, self.latent_dim_group, dim=-1)
        outs = [None] * len(z_splits)
        
        for gid, latent_g in enumerate(z_splits):
            feat = x_proprio
            layers = self.decoders[gid]
            act = self.dec_acts[gid]
            for lin in layers:
                feat = torch.cat([feat, latent_g], dim=-1)
                feat = act(lin(feat))
            outs[gid] = feat
        
        return outs  # list 그대로 반환

    # ----------------- Quantize + Refine + Decode -----------------
    def _quantize_partwise(self, z_cont: torch.Tensor, masks: torch.Tensor | None = None):
        # masks is T * num_envs 
        # split and quantize with RVQ
        z_splits = torch.split(z_cont, self.latent_dim_group, dim=-1)
        toks = []
        # indices_all = []
        commit_loss = 0
        if masks is not None:
            masks = masks.transpose(1,0)
        codebook_utility = []
        for gid, split in enumerate(z_splits):
            # ResidualVQ returns: z_q (B, d), indices(list of tensors), commit_loss(scalar or tensor)
            if split.ndim==2:
                squeezed = True
                split = split.unsqueeze(1).contiguous()
            else:
                squeezed = False
            z_q, indices, c_loss = self.quantizers[gid](split.transpose(1,0), masks)

            z_q = z_q.transpose(1, 0)
            toks.append(z_q.squeeze(1) if squeezed else z_q)

            codebook_sizes = self.quantizers[gid].codebook_sizes  # e.g. [K1, K2, ..., KQ]
            Q = indices.shape[-1]
            util_levels = []

            for q in range(Q):
                inds_q = indices[..., q]           # (B, N)
                inds_q = inds_q[inds_q >= 0]
                if inds_q.numel() == 0:
                    util_levels.append(0.0)
                else:
                    used = inds_q.unique().numel()
                    Kq = codebook_sizes[q] if q < len(codebook_sizes) else float('nan')
                    util_levels.append(float(used) / float(Kq))

            # 그룹별 평균 utilization
            codebook_utility.append(sum(util_levels) / max(1, len(util_levels)))


            commit_loss += c_loss.mean()
        tokens = torch.cat(toks, dim=-1)
        
        self.commitment_loss = commit_loss / len(self.latent_dim_group)
        self.mean_codebook_utility = sum(codebook_utility)/len(codebook_utility)
        return tokens

    # def _quantize_partwise(self, z_cont: torch.Tensor, masks: torch.Tensor | None = None):
    #     if masks is not None:
    #         masks = masks.transpose(1, 0)
        
    #     z_splits = torch.split(z_cont, self.latent_dim_group, dim=-1)
    #     num_groups = len(z_splits)

    #     results = [None] * num_groups
        
    #     # 각 quantizer를 독립적인 스트림에서 실행
    #     for gid, split in enumerate(z_splits):
    #         with torch.cuda.stream(self.streams[gid]):
    #             needs_squeeze = split.ndim == 2
    #             if needs_squeeze:
    #                 split = split.unsqueeze(1).contiguous()
                
    #             z_q, indices, c_loss = self.quantizers[gid](split.transpose(1, 0), masks)
    #             z_q = z_q.transpose(1, 0)
                
    #             # utility 계산
    #             codebook_sizes = self.quantizers[gid].codebook_sizes
    #             Q = indices.shape[-1]
                
    #             util_sum = 0.0
    #             for q in range(Q):
    #                 inds_q = indices[..., q]
    #                 valid_inds = inds_q[inds_q >= 0]
    #                 if valid_inds.numel() > 0:
    #                     used = len(torch.unique(valid_inds))
    #                     Kq = codebook_sizes[q] if q < len(codebook_sizes) else 1
    #                     util_sum += used / Kq
                
    #             utility = util_sum / max(1, Q)
                
    #             results[gid] = {
    #                 'z_q': z_q.squeeze(1) if needs_squeeze else z_q,
    #                 'c_loss': c_loss.mean(),
    #                 'utility': utility
    #             }
        
    #     # 모든 스트림 동기화
    #     cur = torch.cuda.current_stream()
    #     for s in self.streams:
    #         cur.wait_stream(s)

        
    #     # 결과 합치기
    #     toks = [r['z_q'] for r in results]
    #     tokens = torch.cat(toks, dim=-1)
        
    #     self.commitment_loss = sum(r['c_loss'] for r in results) / num_groups
    #     self.mean_codebook_utility = sum(r['utility'] for r in results) / num_groups
        
    #     # print(f"Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    #     # print(f"Reserved: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
        
    #     return tokens

    def _refine(self, proprio: torch.Tensor, tokens: torch.Tensor, masks: torch.Tensor | None = None):
        # return tokens
        # # residual prediction over tokens
        r_in = torch.cat([proprio, tokens], dim=-1)
        residual = self.refine_mlp(r_in)
        # print("t", (tokens[masks]**2).mean().item(), "r", (residual[masks] ** 2).mean().item())
        refined = tokens + residual
        # 간단한 L2 refine loss
        if masks is not None:
            # on training
            self.refine_loss = (residual[masks] ** 2).mean()
        return refined

    def _random_sample_partwise(self, student_obs):
        """
        For each group g:
        1) sample a random index from the FIRST RVQ codebook (level=0)
        2) lookup the embedding e_{g, idx}  (shape: ..., d_g)
        Then concat all group embeddings along the last dim -> tokens (..., sum d_g)
        """
        x = student_obs["proprio"]
        lead_shape = x.shape[:-1]                      # e.g., (B,) or (T, B)
        device = x.device

        toks = []
        for gid, d_g in enumerate(self.latent_dim_group):
            K1 = self.quantizers[gid].codebook_sizes[0]
            indices = torch.randint(low=0, high=K1, size=lead_shape, device=device).reshape(*lead_shape, -1)
            z_g = self.quantizers[gid].get_codes_from_indices(indices).sum(dim=0)
            toks.append(z_g)

        tokens = torch.cat(toks, dim=-1)               # (..., sum d_g)
        return tokens

    def _get_action_from_tokens(self, tokens, prop_obs, masks: torch.Tensor | None = None):
        # 3) refine
        refined_z = self._refine(prop_obs, tokens, masks)       # (..., latent_total)
        
        self.enc_z = refined_z

        # 4) decode per-group
        group_feats = self.decode(prop_obs, refined_z)           # list of (..., dec_last)

        # 5) heads -> μ, 겹치는 DOF는 평균
        lead_shape = refined_z.shape[:-1]                                      # e.g. (B,) or (B, T)
        mu = torch.zeros(*lead_shape, self.A, device=refined_z.device, dtype=refined_z.dtype)

        for gid, gfeat in enumerate(group_feats):
            _mu = self.mu_act(self.mu_heads[gid](gfeat))                       # (..., |group|)
            mu[..., self.action_group[gid]] = _mu

        # repetitions 브로드캐스트: (..., A)에 맞게 reshape
        reps = self.num_repetitions.view(*([1] * (mu.dim() - 1)), self.A)
        mu = torch.where(reps == 0, mu * reps, mu / reps)
        return mu

    # ----------------- RL API -----------------
    def update_distribution(self, 
                            student_obs: dict[str, torch.Tensor], 
                            masks: torch.Tensor | None = None, 
                            inference_dist: str | None = None, 
                            inference_type: str | None = "sample"):
        
        if self.random_sampling:
            tokens = self._random_sample_partwise(student_obs)
        
        else:
            # 1) encode posterior-only
            shared_latent = self.encode(student_obs)                # (..., latent_total)

            # 2) quantize per-group
            tokens = self._quantize_partwise(shared_latent, masks)   # (..., latent_total)

        mu = self._get_action_from_tokens(tokens, student_obs['proprio'], masks)

        if masks is not None:
            mu = unpad_trajectories(mu, masks) 

        # σ
        if self.noise_std_type == "scalar":
            std = self.std.view(*([1] * (mu.dim() - 1)), self.A).expand_as(mu)
        elif self.noise_std_type == "log":
            log_std_clamped = self.log_std.clamp(-20., 2.)
            std = log_std_clamped.exp().view(*([1] * (mu.dim() - 1)), self.A).expand_as(mu)
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")


        self.distribution = Normal(mu, std)
        return

    def act(
        self,
        obs: dict[str, torch.Tensor],
        inference_dist: str | None = None,
        inference_type: str | None = "sample"
    ):
        # mean action로 사용 (Pulse 스타일)
        return self.act_inference(obs, inference_dist, inference_type)

    def act_inference(
        self,
        obs: dict[str, torch.Tensor],
        masks: torch.Tensor | None = None,
        inference_dist: str | None = None,
        inference_type: str | None = "sample"
    ):
        self.update_distribution(obs, masks, inference_dist, inference_type=inference_type,)
        return self.distribution.mean

    def act_inference_with_token_indices(
        self,
        obs: dict[str, torch.Tensor],
        indices: torch.Tensor,
    ):
        indices_splits = torch.chunk(indices, len(self.latent_dim_group), -1)

        toks = []
        for gid, d_g in enumerate(self.latent_dim_group):
            K1 = self.quantizers[gid].codebook_sizes[0]
            z_g = self.quantizers[gid].get_codes_from_indices(indices_splits[gid]).sum(dim=0)
            toks.append(z_g)

        tokens = torch.cat(toks, dim=-1)               # (..., sum d_g)
        return self._get_action_from_tokens(tokens, obs)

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
    
    # --- loading logic (원형 유지) ---
    def load_state_dict(self, state_dict, strict=True):
        if any("actor" in k for k in state_dict):
            t_dict = {k.replace("actor.", ""): v for k, v in state_dict.items() if "actor." in k}
            self.teacher.load_state_dict(t_dict, strict=strict)
            self.loaded_teacher = True
            self.teacher.eval()
            return False
        elif any("encoder" in k for k in state_dict):
            super().load_state_dict(state_dict, strict=strict)
            self.loaded_teacher = True
            self.teacher.eval()
            return True
        else:
            raise ValueError("state_dict does not contain student or teacher parameters")

    def load_prior(self, prior_path, map_location="cpu"):
        ckpt = torch.load(prior_path, map_location=map_location)
        sd = ckpt.get("model_state_dict", ckpt)

        def pick(prefix: str):
            sub = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
            if not sub:
                raise KeyError(f"Missing keys for prefix '{prefix}' in checkpoint.")
            return sub

        for prefix, module in [
            ("quantizers.",  self.quantizers),   # ModuleList[ResidualVQ]
            ("refine_mlp.",  self.refine_mlp),   # refinement MLP
            ("decoders.",    self.decoders),     # ModuleList[ModuleList[Linear]]
            ("mu_heads.",    self.mu_heads),     # ModuleList[Linear]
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
