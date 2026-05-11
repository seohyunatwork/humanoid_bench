import torch
import torch.nn as nn
from torch.distributions import Normal
from rsl_rl.utils import resolve_nn_activation
from vector_quantize_pytorch import ResidualVQ, ResidualFSQ, FSQ, VectorQuantize
import torch.nn.functional as F
from rsl_rl.utils import unpad_trajectories
from .mirror_action_functions import mirror_g1_rhand_action, mirror_proprio
# modify name
class DmpPolicy(nn.Module):
    ''' 
    
    DMP's decoupled vq-vae policy. 
    Each vq-vae get's separated observations and outputs actions by decoding decoupled latents. 
    For example, if the cfg comes like 
    action_group_cfg = 
    [ 
    # === Body === 
    [12, 13, 14, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 18, 19, 20, 21, 29, 30, 31, 32, 33, 34, 35], 
    # === Hands === 
    # [22, 23, 24, 25, 26, 27, 28, 36, 37, 38, 39, 40, 41, 42], 
    ] 
    
    while there are two types of data. for example, 
    
    task_keys_per_data=
    
    [["task_body", "command_body"]), 
    ["proprio_body", "proprio_hand"], ["task", "command"]] 
    
    describes the observations that each data outputs. All data type share same proprioception, which is given as proprio_group_keys (e.g., ["proprio_body", "proprio_hand"])
    
    The first part of the tuple is the proprioception part, which have one-to-one correspondance to action group. 
    Then two encoders first process the input observation. 
    Each encoder is dedicated to a single type of observation, and output the latent of the same size. 
    After obtaining the latent, two linear heads outputs the latent to make an input for decoupled quantizer / decoders. 
    Each output latent later quantized, and the decoder outputs its own group's action by concatenating its proprioception. 
    
    So we need, len(task_keys_per_data) encoders that inputs sum of all observation 
    (e.g.,["proprio_body", "proprio_hand", "task_body", "command_body"] for the first encoder, 
    ["proprio_body", "proprio_hand", "task", "command"] as a second encoder). 
    let the network size as student_encoder_hidden_dims[:-1] and make len(action_group_cfg) heads that outputs student_encoder_hidden_dims[-1] dim latent. 
    So we need total len(task_keys_per_data) * len(action_group_cfg) heads
    For the quantizers and decoders, we only have len(action_group_cfg), as we share across data types. 
    The quantizer quantizes each latent to student_embedding_dim latents, and decoder inputs ["proprio_$" + "token"], 
    and outputs each action_group_cfg's action and return merged action. 
    
    '''    

    is_recurrent = False

    def __init__(
        self,
        num_student_obs,     # dict: key -> (dim, ...)
        num_teacher_obs,
        num_actions,
        proprio_group_keys, # list[]
        action_group_cfg,
        task_keys_per_data,   # list[tuple[list[str], list[str]]]
        training_type="distillation",
        student_encoder_hidden_dims=[1536, 1024, 512, 160],
        student_embedding_dim=32,
        student_decoder_hidden_dims=[3096, 2048, 1024],
        student_activation="silu",
        use_prior=True,
        prior_hidden_dims=[1536, 1024, 512],
        prior_layers=1,
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        code_num: int = 1024,
        levels: int = [8, 5, 5, 5],
        num_quants: int = 8,
        quantize_dropout: bool = True,
        quantizer_type: str = "ResidualVQ",
        inference_dist="posterior",
        default_inference_type="mean",
        vq_loss_coef=1.0,
        action_horizon=1,
        wholebody=False,
        mirror_suffix="_mirror",
        mirror_action_func=None,
        mirror_group_idx=None,
        prior_prop_mirror_func=None,
        active_group_mask_per_data=None,
        no_decouple=False,
        **kwargs,
    ):
        super().__init__()

        # -----------------------------
        # Basic configs / dimensions
        # -----------------------------
        self.A = num_actions
        self.E = student_embedding_dim
        self.H = student_encoder_hidden_dims[-1]

        self.action_group = action_group_cfg
        self.num_groups = len(self.action_group)

        self.proprio_group_keys = proprio_group_keys
        self.task_keys_per_data = task_keys_per_data
        self.num_data_types = len(self.task_keys_per_data)
        self.no_decouple = no_decouple

        # assert all([key in self.mirror_func for key in num_student_obs.keys()])
        # assert 'action' in self.mirror_func
        self.mirror_suffix = mirror_suffix
        self.use_prior=use_prior
        if prior_prop_mirror_func is not None:
            self.prior_prop_mirror_func = eval(prior_prop_mirror_func)

        # If we have mirrored groups, we need either:
        #  - training-time suffix keys (k + mirror_suffix) available in obs, OR
        #  - inference-time prior_prop_mirror_func to synthesize mirrored proprio on the fly
        # if mirror_group_idx is not None:
        #     # allow None at training time (suffix path), but inference may require it
        #     if self.prior_prop_mirror_func is not None:
        #         assert isinstance(self.prior_prop_mirror_func, dict), "prior_prop_mirror_func must be a dict[name->func]"

        self.mirror_group_idx = mirror_group_idx
        if self.mirror_group_idx is not None:
            assert mirror_action_func is not None
            self.mirror_action_func = eval(mirror_action_func)
        else:
            self.mirror_action_func = None

        s_act = resolve_nn_activation(student_activation)

        # -----------------------------
        # Validate proprio<->group mapping
        # -----------------------------
        if not wholebody and len(self.proprio_group_keys) != self.num_groups:
            raise ValueError(
                f"proprio_group_keys length({len(self.proprio_group_keys)}) "
                f"must match num_groups({self.num_groups})."
            )
        
        for pk in self.proprio_group_keys:
            if pk not in num_student_obs:
                raise KeyError(f"[DmpPolicy] num_student_obs missing proprio key: '{pk}'")

        for did, task_keys in enumerate(self.task_keys_per_data):
            keys_to_remove = []
            for tk in task_keys:
                if tk not in num_student_obs:
                    print(f"[DmpPolicy] WARNING: num_student_obs missing task key: '{tk}' (data_type={did}), removing it.")
                    keys_to_remove.append(tk)
            for tk in keys_to_remove:
                self.task_keys_per_data[did].remove(tk)

        # -----------------------------
        # 1) Encoders: one per data type
        # Inputs: concat(all shared proprio keys + task keys for that data type)
        # Output: H
        # -----------------------------
        self.data_encoders = nn.ModuleList()
        self.data_in_dims = []

        for did, task_keys in enumerate(self.task_keys_per_data):
            all_keys = self.proprio_group_keys + task_keys
            in_dim = sum(num_student_obs[k][0] for k in all_keys)
            self.data_in_dims.append(in_dim)

            encoder = self._build_mlp(
                in_dim,
                student_encoder_hidden_dims[:-1],
                self.H,
                s_act,
            )
            self.data_encoders.append(encoder)

        self.wholebody = wholebody

        # ---- wholebody 모드에서 사용할 proprio 전체 dim ----
        if self.wholebody:
            # 모든 proprio key를 concat해서 decoder에 넣을 것이므로 전체 dim 계산
            self.whole_proprio_keys = list(self.proprio_group_keys)  # 그대로 사용
            self.whole_proprio_dim = sum(num_student_obs[k][0] for k in self.whole_proprio_keys)

            # 1) heads: data_type별 1개 (H -> E)
            self.latent_heads = nn.ModuleList([nn.Linear(self.H, self.E) for _ in range(self.num_data_types)])

            # 2) quantizer: 1개
            if quantizer_type == "ResidualVQ":
                self.whole_quantizer = ResidualVQ(
                    dim=self.E, codebook_size=code_num, num_quantizers=num_quants,
                    commitment_weight=1.0, decay=0.99, kmeans_init=True,
                    quantize_dropout=quantize_dropout
                )
            elif quantizer_type == "ResidualFSQ":
                self.whole_quantizer = ResidualFSQ(
                    dim=self.E, levels=levels, num_quantizers=num_quants,
                    quantize_dropout=quantize_dropout
                )
            elif quantizer_type == "FSQ":
                self.whole_quantizer = FSQ(dim=self.E, levels=levels)
            elif quantizer_type == "VQ":
                self.whole_quantizer = VectorQuantize(
                    dim=self.E,
                    codebook_size=code_num,
                    commitment_weight=1.0,
                    decay=0.99,
                    kmeans_init=True,
                )
            else:
                raise NotImplementedError(f"Unknown quantizer_type: {quantizer_type}")

            # 3) decoder: 1개, 출력은 전체 action(A)
            decoder_in_dim = self.whole_proprio_dim + self.E
            self.whole_decoder = self._build_mlp(decoder_in_dim, student_decoder_hidden_dims, self.A, s_act)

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
            
            if self.no_decouple:
                self.no_decouple_proprio_keys = list(self.proprio_group_keys)
                self.no_decouple_proprio_dim = sum(num_student_obs[k][0] for k in self.no_decouple_proprio_keys)

            mask = torch.tensor(self.active_group_mask_per_data, dtype=torch.bool)  # (D,G)
            self.register_buffer("active_group_mask_per_data_tensor", mask, persistent=False)

            # --- group routing (gid -> unique group id) ---
            self.gid_to_ugid = list(range(self.num_groups))   # default: 자기 자신
            self.gid_is_mirrored = [False] * self.num_groups  # mirror 입/출력 적용 여부
            self.mirror_group_idx = mirror_group_idx 

            # mirror_group_idx는 [(base_gid, mir_gid), ...] 라고 가정
            if self.mirror_group_idx is not None:
                self.mirror_group_pairs = list(self.mirror_group_idx)  # rename for clarity

                for base_gid, mir_gid in self.mirror_group_pairs:
                    self.gid_to_ugid[mir_gid] = base_gid
                    self.gid_is_mirrored[mir_gid] = True

                # unique gid 집합
                self.unique_gids = sorted(set(self.gid_to_ugid))
            else:
                self.mirror_group_pairs = []
                self.unique_gids = list(range(self.num_groups))

            # ugid를 0..U-1로 압축 인덱싱(모듈 리스트 만들 때 편함)
            self.ugids = self.unique_gids
            self.U = len(self.ugids)
            self.ugid_to_uid = {ugid: i for i, ugid in enumerate(self.ugids)}
            self.gid_to_uid = [self.ugid_to_uid[self.gid_to_ugid[gid]] for gid in range(self.num_groups)]
            
            self.data_in_keys_base = []
            self.data_in_keys_mirror = []
            for did, task_keys in enumerate(self.task_keys_per_data):
                base_keys = self.proprio_group_keys + task_keys
                self.data_in_keys_base.append(base_keys)
                if self.mirror_group_idx is not None:
                    mirror_keys = [k + self.mirror_suffix for k in base_keys]
                    self.data_in_keys_mirror.append(mirror_keys)
                else:
                    self.data_in_keys_mirror.append(None)

            # ---- mirror key 존재/차원 검증 ----
            if self.mirror_group_idx is not None:
                for did in range(self.num_data_types):
                    for kb, km in zip(self.data_in_keys_base[did], self.data_in_keys_mirror[did]):
                        assert km in num_student_obs, f"[DmpPolicy] missing mirror obs key: {km}"
                        assert num_student_obs[kb][0] == num_student_obs[km][0], f"[DmpPolicy] dim mismatch: {kb} vs {km}"

            # -----------------------------
            # 2) Heads: per (data type, group) : H -> E
            # -----------------------------
            # ===== 기존 group-decoupled 경로 (당신 코드 그대로) =====
            # latent_heads: per (data, group)
            self.latent_heads = nn.ModuleList()
            for _ in range(self.num_data_types):
                per_data_heads = nn.ModuleList([nn.Linear(self.H, self.E) for _ in range(self.U)])  # unique only
                self.latent_heads.append(per_data_heads)

            # -----------------------------
            # 3) Group quantizers & decoders: shared across data types
            # Decoder input: [group_proprio_dim + E]
            # -----------------------------
            self.group_quantizers = nn.ModuleList()
            self.group_decoders = nn.ModuleList()
            self.group_proprio_dims = []

            for ugid in self.ugids:
                pk = self.proprio_group_keys[ugid]
                group_proprio_dim = num_student_obs[pk][0]
                self.group_proprio_dims.append(group_proprio_dim)

                out_dim = len(self.action_group[ugid])

                if quantizer_type == "ResidualVQ":
                    quantizer = ResidualVQ(
                        dim=self.E, codebook_size=code_num, num_quantizers=num_quants,
                        commitment_weight=1.0, decay=0.99, kmeans_init=True,
                        quantize_dropout=quantize_dropout
                    )
                elif quantizer_type == "ResidualFSQ":
                    quantizer = ResidualFSQ(
                        dim=self.E, levels=levels, num_quantizers=num_quants,
                        quantize_dropout=quantize_dropout
                    )
                elif quantizer_type == "FSQ":
                    quantizer = FSQ(dim=self.E, levels=levels)
                elif quantizer_type == "VQ":
                    quantizer = VectorQuantize(
                        dim=self.E,
                        codebook_size=code_num,
                        commitment_weight=1.0,
                        decay=0.99,
                        kmeans_init=True,
                    )
                else:
                    raise NotImplementedError(f"Unknown quantizer_type: {quantizer_type}")

                if self.no_decouple:
                    decoder_in_dim = self.no_decouple_proprio_dim + self.E
                else:
                    decoder_in_dim = group_proprio_dim + self.E

                decoder = self._build_mlp(decoder_in_dim, student_decoder_hidden_dims, out_dim, s_act)

                self.group_quantizers.append(quantizer)
                self.group_decoders.append(decoder)

            for base_gid, mir_gid in self.mirror_group_pairs:
                assert num_student_obs[self.proprio_group_keys[base_gid]][0] == num_student_obs[self.proprio_group_keys[mir_gid]][0]
                assert len(self.action_group[base_gid]) == len(self.action_group[mir_gid])

        # -----------------------------
        # Training / inference configs
        # -----------------------------
        self.training_type = training_type
        self.default_inference_type = default_inference_type
        self.quantizer_type = quantizer_type
        self.code_num = code_num
        self.num_quants = num_quants
        self.vq_loss_coef = vq_loss_coef

        # -----------------------------
        # Action noise
        # -----------------------------
        self.noise_std_type = noise_std_type

        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(self.A))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(self.A)))
        else:
            raise ValueError(
                f"Unknown standard deviation type: {self.noise_std_type}. "
                "Should be 'scalar' or 'log'"
            )

        self.distribution = None
        Normal.set_default_validate_args(False)

        # -----------------------------
        # Buffers for losses / EMA counts
        # -----------------------------
        self._enc_mu = None
        self._enc_logvar = None
        self._prior_mu = None
        self._prior_logvar = None

        self.cb_ema_decay = 0.99
        self.c_loss = torch.zeros((), dtype=torch.float32)
        self.register_buffer("cb_ema_counts", torch.zeros(self.num_quants, self.code_num))

        if self.wholebody:
            print(
                f"[Wholebody DmpPolicy] num_data_types={self.num_data_types}, "
                f"E={self.E}, H={self.H}, quantizer_type={self.quantizer_type}"
            )
        
        else:
            print(
                f"[DmpPolicy] num_data_types={self.num_data_types}, num_groups={self.num_groups}, "
                f"E={self.E}, H={self.H}, quantizer_type={self.quantizer_type}"
            )
            print(f"[DmpPolicy] group_proprio_dims={self.group_proprio_dims}")

    def get_task_obs(self, obs_dict: dict[str, torch.Tensor]):
        dt = int(obs_dict["data_type_idx"].flatten()[0].item())
        task_keys = self.task_keys_per_data[dt]
        return torch.cat([obs_dict[k] for k in task_keys], dim=-1) if task_keys else None

    def _get_mirrored_proprio_for_decoder(
        self,
        student_obs: dict[str, torch.Tensor],
        pk: str,
    ) -> torch.Tensor:
        """
        decoder-time mirrored proprio getter:
        1) prefer training-time suffix key (pk + mirror_suffix) if present
        2) else synthesize via prior_prop_mirror_func[pk] if provided
        """
        pk_m = pk + self.mirror_suffix
        if pk_m in student_obs:
            return student_obs[pk_m]
        if self.use_prior:
            assert self.prior_prop_mirror_func is not None and pk in self.prior_prop_mirror_func
            
        return self.prior_prop_mirror_func[pk](student_obs[pk])

    def _get_mirrored_proprio_all_for_decoder(self, student_obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """
        no_decouple=True일 때 mirrored group decoder 입력용:
        전체 proprio를 mirror 버전으로 concat해서 반환
        """
        assert self.no_decouple, "This helper should be used only when no_decouple=True"

        props = []
        for pk in self.no_decouple_proprio_keys:
            props.append(self._get_mirrored_proprio_for_decoder(student_obs, pk))
        return torch.cat(props, dim=-1)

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

    @staticmethod
    def _flatten_indices_and_mask(indices: torch.Tensor, masks: torch.Tensor | None):
        """
        indices: (..., Q) where Q = num_quants. Supports (B,Q), (T,B,Q), (B,T,Q)
        masks:   broadcastable to the leading dims of indices without the last Q.
                 True = valid, False = pad (무시)
        returns: flat_idx: (N, Q), flat_m: (N,) or None
        """
        assert indices.dim() >= 2 and indices.size(-1) > 0, "indices must end with num_quants"
        Q = indices.size(-1)
        lead = indices.shape[:-1]        # e.g., (B,) or (T,B) or (B,T)
        flat_idx = indices.reshape(-1, Q)

        if masks is None:
            flat_m = None
        else:
            if masks.shape != lead:
                if masks.dim() == 2 and len(lead) == 2 and masks.shape[::-1] == lead:
                    masks = masks.transpose(0, 1)
                masks = masks.expand(lead) if masks.numel()==1 else masks
                assert masks.shape == lead, f"masks shape {masks.shape} incompatible with indices lead {lead}"
            flat_m = masks.reshape(-1).to(torch.bool)

        return flat_idx, flat_m, Q

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    # --- CVAE parts ---
    def encode(
        self,
        x: dict[str, torch.Tensor],
        masks: torch.Tensor | None = None,
        data_type_idx: torch.Tensor | None = None,
    ):
        if "data_type_idx" in x:
            x = {k: v for k, v in x.items() if k != "data_type_idx"}

        if data_type_idx is None:
            raise ValueError("data_type_idx must be provided (selects which encoder/head to use per sample).")

        any_key = next(iter(x.keys()))
        x0 = x[any_key]
        is_seq = (x0.dim() == 3)

        # ---- normalize dt to 1D ----
        dt = self._normalize_data_type_idx(data_type_idx)
        assert dt is not None
        assert dt.min().item() >= 0 and dt.max().item() < self.num_data_types, \
            f"encode: data_type_idx out of range: min={dt.min().item()}, max={dt.max().item()}, num_data_types={self.num_data_types}"

        # ---- normalize masks to 1D if flattening ----
        m = masks
        if m is not None and m.dim() > 0 and m.size(-1) == 1:
            m = m.squeeze(-1)

        if is_seq:
            T, B = x0.shape[0], x0.shape[1]
            N = T * B
            x_flat = {k: v.reshape(N, v.shape[-1]) for k, v in x.items()}
            masks_flat = m.reshape(N) if m is not None else None
            dt_flat = dt.reshape(N)
        else:
            N = x0.shape[0]
            x_flat = x
            masks_flat = m
            dt_flat = dt.reshape(N)

        device, dtype = x0.device, x0.dtype

        if self.wholebody:
            # ---- wholebody: z_q 하나만 만든다 ----
            z_q_flat = torch.zeros((N, self.E), device=device, dtype=dtype)
            enc_mu_flat = torch.zeros((N, self.E), device=device, dtype=dtype)
            self.c_loss_group = [x0.new_tensor(0.0)]  # 일관성 유지용(길이1)
            self.enc_indices = [None]
            enc_indices_flat = None

            for did, task_keys in enumerate(self.task_keys_per_data):
                sel = (dt_flat == did)

                # ✅ 핵심: 유효 스텝만 선택
                if masks_flat is not None:
                    sel = sel & masks_flat.bool()

                # ✅ 유효 스텝이 0개면 quantizer 호출 금지
                if not torch.any(sel):
                    continue

                all_keys = self.proprio_group_keys + task_keys
                obs_in = torch.cat([x_flat[k][sel] for k in all_keys], dim=-1)
                h = self.data_encoders[did](obs_in)         # (n_sel, H)
                token = self.latent_heads[did](h)           # (n_sel, E)
                enc_mu_flat[sel] = token

                token_q = token.unsqueeze(0)                # (1, n_sel, E)

                if "VQ" in self.quantizer_type:
                    # ✅ sel에서 이미 valid만 남겼으니 masks_q는 None로
                    zq, indices, c_loss = self.whole_quantizer(token_q, mask=None)
                else:
                    zq, indices = self.whole_quantizer(token_q)
                    c_loss = token_q.new_tensor(0.0)

                zq = zq.squeeze(0)  # (n_sel, E)
                z_q_flat[sel] = zq
                self.c_loss_group[0] = self.c_loss_group[0] + c_loss

                if indices is not None:
                    idx_sel = indices.squeeze(0) if (indices.dim() >= 2 and indices.shape[0] == 1) else indices
                    if enc_indices_flat is None:
                        out_shape = (N,) + tuple(idx_sel.shape[1:])
                        enc_indices_flat = torch.zeros(out_shape, device=idx_sel.device, dtype=idx_sel.dtype)
                    enc_indices_flat[sel] = idx_sel

            self.enc_indices = [enc_indices_flat]  # list로 맞춤

            # ---- store enc_mu ----
            if is_seq:
                self._enc_mu = [enc_mu_flat.reshape(T, B, self.E)]
                if self.enc_indices[0] is not None:
                    idx = self.enc_indices[0]
                    self.enc_indices[0] = idx.reshape((T, B) + idx.shape[1:])
                return z_q_flat.reshape(T, B, self.E)

            self._enc_mu = [enc_mu_flat]
            return z_q_flat

        else:
            group_feats_flat = [torch.zeros((N, self.E), device=device, dtype=dtype) for _ in range(self.num_groups)]
            enc_mu_flat     = [torch.zeros((N, self.E), device=device, dtype=dtype) for _ in range(self.num_groups)]  # <-- 추가

            self.c_loss_group = [x0.new_tensor(0.0) for _ in range(self.num_groups)]
            self.enc_indices = [None] * self.num_groups
            enc_indices_flat = [None] * self.num_groups

            for did, task_keys in enumerate(self.task_keys_per_data):
                sel = (dt_flat == did)
                if masks_flat is not None:
                    sel = sel & masks_flat.bool()
                if not torch.any(sel):
                    continue

                base_keys = self.data_in_keys_base[did]
                obs_in_base = torch.cat([x_flat[k][sel] for k in base_keys], dim=-1)
                h_base = self.data_encoders[did](obs_in_base)  # (n_sel, H)
                
                need_mirror = (self.mirror_group_idx is not None) and any(self.gid_is_mirrored)
                h_mirror = None
                if need_mirror:
                    # sel로 걸린 샘플들만 mirror 적용해서 encoder input 생성
                    mirror_keys = self.data_in_keys_mirror[did]
                    obs_in_m = torch.cat([x_flat[k][sel] for k in mirror_keys], dim=-1)
                    h_mirror = self.data_encoders[did](obs_in_m)  # (n_sel, H)

                for gid in range(self.num_groups):
                    if not self.active_group_mask_per_data[did][gid]:
                        continue
                    uid = self.gid_to_uid[gid]

                    h_used = h_mirror if self.gid_is_mirrored[gid] else h_base

                    token = self.latent_heads[did][uid](h_used)         # <-- uid
                    enc_mu_flat[gid][sel] = token                       # enc_mu는 gid별로 저장(원하면 uid별로 저장해도 됨)

                    token_q = token.unsqueeze(0)
                    masks_q = masks_flat[sel].unsqueeze(0) if masks_flat is not None else None

                    if "VQ" in self.quantizer_type:
                        z_q, indices, c_loss = self.group_quantizers[uid](token_q, mask=masks_q)  # <-- uid
                    else:
                        z_q, indices = self.group_quantizers[uid](token_q)                  # <-- uid
                        c_loss = token_q.new_tensor(0.0)

                    z_q = z_q.squeeze(0)
                    group_feats_flat[gid][sel] = z_q   # 출력은 여전히 gid별(환경 group)로 유지
                    self.c_loss_group[gid] = self.c_loss_group[gid] + c_loss

                    if indices is not None:
                        idx_sel = indices.squeeze(0) if (indices.dim() >= 2 and indices.shape[0] == 1) else indices
                        if enc_indices_flat[gid] is None:
                            out_shape = (N,) + tuple(idx_sel.shape[1:])
                            enc_indices_flat[gid] = torch.zeros(out_shape, device=idx_sel.device, dtype=idx_sel.dtype)
                        enc_indices_flat[gid][sel] = idx_sel

            self.enc_indices = enc_indices_flat

            # ---- store enc_mu for AR(1) regularization ----
            if is_seq:
                self._enc_mu = [m.reshape(T, B, self.E) for m in enc_mu_flat]
                group_feats = [gf.reshape(T, B, self.E) for gf in group_feats_flat]
                for gid in range(self.num_groups):
                    if self.enc_indices[gid] is not None:
                        idx = self.enc_indices[gid]
                        self.enc_indices[gid] = idx.reshape((T, B) + idx.shape[1:])
                return group_feats

            self._enc_mu = enc_mu_flat
            return group_feats_flat

    def decode(
        self,
        student_obs: dict[str, torch.Tensor],
        z_q: list[torch.Tensor],
        data_type_idx=None):
        if self.wholebody:
            # z_q: (B,E) or (T,B,E)
            # proprio_all: concat(all proprio keys)
            proprio_all = torch.cat([student_obs[k] for k in self.whole_proprio_keys], dim=-1)
            x = torch.cat([proprio_all, z_q], dim=-1)
            return self.whole_decoder(x)
        
        else:
            is_seq = (z_q[0].dim() == 3)
            if is_seq:
                T, B, _ = z_q[0].shape
                actions = torch.zeros((T, B, self.A), device=z_q[0].device, dtype=z_q[0].dtype)
            else:
                B, _ = z_q[0].shape
                actions = torch.zeros((B, self.A), device=z_q[0].device, dtype=z_q[0].dtype)

            proprio_all = None
            proprio_all_m = None
            if self.no_decouple:
                proprio_all = torch.cat([student_obs[k] for k in self.no_decouple_proprio_keys], dim=-1)
                if self.mirror_group_idx is not None and any(self.gid_is_mirrored):
                    proprio_all_m = self._get_mirrored_proprio_all_for_decoder(student_obs)

            for gid in range(self.num_groups):
                uid = self.gid_to_uid[gid]
                pk = self.proprio_group_keys[gid]
                idxs = torch.as_tensor(self.action_group[gid], device=actions.device, dtype=torch.long)

                token_g = z_q[gid]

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

                if self.no_decouple:
                    # decoder always consumes concatenated proprio
                    proprio_in = proprio_all_m if self.gid_is_mirrored[gid] else proprio_all
                else:
                    # legacy: per-group proprio only
                    if self.gid_is_mirrored[gid]:
                        proprio_in = self._get_mirrored_proprio_for_decoder(student_obs, pk)
                    else:
                        proprio_in = student_obs[pk]

                x = torch.cat([proprio_in, token_g], dim=-1)
                act_all = self.group_decoders[uid](x)

                # mirrored action post-process remains the same
                if self.gid_is_mirrored[gid]:
                    act_all = self.mirror_action_func(gid, act_all)

                if active_mask is None:
                    actions[..., idxs] = act_all
                else:
                    # active_mask: (B,) or (T,B)
                    # actions[..., idxs] and act_all have shape (B,|idxs|) or (T,B,|idxs|)
                    actions[..., idxs] = torch.where(
                        active_mask.unsqueeze(-1),
                        act_all,
                        actions[..., idxs],
                    )
            return actions

    # --- RL API ---
    def update_distribution(self, student_obs: dict[str, torch.Tensor], masks: torch.Tensor | None = None):
        data_type_idx = self._normalize_data_type_idx(student_obs["data_type_idx"])

        # feature dict에서 메타 키 제거
        obs_feat = {k: v for k, v in student_obs.items() if k != "data_type_idx"}

        z_q = self.encode(obs_feat, masks=masks, data_type_idx=data_type_idx)
        mean = self.decode(obs_feat, z_q, data_type_idx=data_type_idx)

        if masks is not None:
            mean = unpad_trajectories(mean, masks)

        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        elif self.noise_std_type == "log":
            std = self.log_std.exp().expand_as(mean)
        else:
            raise ValueError(...)
        self.distribution = Normal(mean, std)

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act(
        self,
        obs: dict[str, torch.Tensor],
        masks: torch.Tensor | None = None,
        **kwargs
    ):
        self.update_distribution(obs, masks)
        # Pulse uses mean action for online rollout.
        if self.default_inference_type == "sample":
            return self.distribution.sample()
        else:
            return self.distribution.mean

    def _normalize_data_type_idx(self, dt: torch.Tensor | None) -> torch.Tensor | None:
        if dt is None:
            return None
        if dt.dim() > 0 and dt.size(-1) == 1:
            dt = dt.squeeze(-1)
        dt = dt.long()
        # dt==2 -> dt==1 로 collapse (evaluate는 이 함수 쓰지 않으면 됨)
        dt = torch.where(dt == 2, torch.ones_like(dt), dt)
        return dt

    def act_inference(
        self,
        obs: dict[str, torch.Tensor],
        masks: torch.Tensor | None = None,
        **kwargs
    ):
        self.update_distribution(obs, masks)
        return self.distribution.mean

    def act_inference_with_token_indices(
        self,
        prop_obs: dict[str, torch.Tensor],
        indices: torch.Tensor,   # (N, G, Qidx) or (T, N, G, Qidx) or (.., G) for FSQ
    ):
        if indices.dtype != torch.long:
            indices = indices.long()

        def _indices_to_z(q, idx: torch.Tensor) -> torch.Tensor:
            """
            q: quantizer module (ResidualVQ / ResidualFSQ / FSQ / VectorQuantize)
            idx: indices tensor for that quantizer
            returns: z_q tensor (..., E)
            """
            # FSQ: indices_to_codes
            if hasattr(q, "indices_to_codes"):
                if idx.dim() > 0 and idx.size(-1) == 1:
                    idx = idx.squeeze(-1)
                return q.indices_to_codes(idx)

            # VectorQuantize: get_codes_from_indices returns (..., E) but idx may be (..., 1)
            if isinstance(q, VectorQuantize):
                if idx.dim() > 0 and idx.size(-1) == 1:
                    idx = idx.squeeze(-1)              # (B,1) -> (B,)
                z = q.get_codes_from_indices(idx)      # (B,E) expected
                # 혹시 구현상 (B,1,E)로 나오면 마지막-1 축만 제거
                if z.dim() >= 3 and z.size(-2) == 1:
                    z = z.squeeze(-2)
                return z

            # ResidualVQ / ResidualFSQ: (Q, ..., E) -> sum over Q
            if hasattr(q, "get_codes_from_indices"):
                codes = q.get_codes_from_indices(idx)
                return codes.sum(dim=0)

            raise AttributeError(f"Quantizer {type(q).__name__} has no indices->codes method")
        
        if self.wholebody:
            q = self.whole_quantizer
            z_q = _indices_to_z(q, indices)
            return self.decode(prop_obs, z_q)

        # -------- group mode --------
        # FSQ의 경우 indices가 (..., G)로 들어올 수도 있어서 두 형태를 모두 허용
        if indices.dim() >= 2 and indices.size(-2) == self.num_groups:
            # (..., G, Q) 형태 (Residual*), 또는 (..., G, 1) 형태(FSQ를 Q=1로 저장한 경우)
            group_axis_at_minus2 = True
        elif indices.size(-1) == self.num_groups:
            # (..., G) 형태 (FSQ)
            group_axis_at_minus2 = False
        else:
            raise ValueError(
                f"indices must contain group dim == num_groups({self.num_groups}). "
                f"got shape {tuple(indices.shape)}"
            )

        z_q_groups: list[torch.Tensor] = []

        for gid in range(self.num_groups):
            uid = self.gid_to_uid[gid]
            q = self.group_quantizers[uid]

            if group_axis_at_minus2:
                idx_g = indices[..., gid, :]  # (..., Q) or (..., 1)
            else:
                idx_g = indices[..., gid]     # (...,)

            z_q = _indices_to_z(q, idx_g)
            z_q_groups.append(z_q)

        return self.decode(prop_obs, z_q_groups)
    
    def load_prior(self, prior_path, map_location="cpu", strict: bool = False):
        ckpt = torch.load(prior_path, map_location=map_location)
        sd = ckpt.get("model_state_dict", ckpt)

        incompatible = self.load_state_dict(sd, strict=strict)
        mk = getattr(incompatible, "missing_keys", [])
        uk = getattr(incompatible, "unexpected_keys", [])

        def pick(prefix: str):
            return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}

        modules = [
            ("data_encoders.", self.data_encoders),
            ("latent_heads.", self.latent_heads),
        ]

        if getattr(self, "wholebody", False):
            if hasattr(self, "whole_quantizer"):
                modules.append(("whole_quantizer.", self.whole_quantizer))
                modules.append(("quantizer.", self.whole_quantizer))   # optional alias
            if hasattr(self, "whole_decoder"):
                modules.append(("whole_decoder.", self.whole_decoder))
                modules.append(("decoder.", self.whole_decoder))       # optional alias
        else:
            modules += [
                ("group_quantizers.", self.group_quantizers),
                ("group_decoders.", self.group_decoders),
            ]

        loaded_any = False

        for prefix, module in modules:
            sub = pick(prefix)
            if sub:
                own = module.state_dict()
                skipped = []
                for k, v in sub.items():
                    if k not in own:
                        skipped.append((k, "not in current model"))
                    elif own[k].shape != v.shape:
                        skipped.append((k, f"shape mismatch: model={own[k].shape} vs ckpt={v.shape}"))
                    else:
                        own[k].copy_(v)
                if skipped:
                    print(f"[DmpPolicy] load_prior '{prefix}': skipped {len(skipped)} keys:")
                    for k, reason in skipped:
                        print(f"  - {k}: {reason}")
                    # decoder keys are mandatory
                    skipped_decoders = [k for k, _ in skipped if "decoder" in prefix or "decoder" in k]
                    if skipped_decoders:
                        raise RuntimeError(
                            f"[DmpPolicy] load_prior: failed to load required decoder keys: {skipped_decoders}"
                        )
                loaded_any = True
                
        self.eval()
        print(f"[DmpPolicy] Loaded checkpoint from {prior_path}")
        if mk:
            print(f"[DmpPolicy] Missing keys (count={len(mk)}): first10={mk[:10]}")
        if uk:
            print(f"[DmpPolicy] Unexpected keys (count={len(uk)}): first10={uk[:10]}")
    # --- properties ---
    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().mean(dim=-1)

    def reset(self, dones=None, hidden_states=None):
        pass

    def forward(self):
        raise NotImplementedError

            
    def loss(self):
        if hasattr(self, "c_loss_group") and self.c_loss_group is not None:
            scalars = []
            for cl in self.c_loss_group:
                if not torch.is_tensor(cl):
                    cl = torch.tensor(0.0, device=self.std.device)
                # 어떤 shape이 와도 스칼라로 만들기
                if cl.dim() > 0:
                    cl = cl.mean()
                scalars.append(cl)
            vq_loss = torch.stack(scalars).sum()
        else:
            vq_loss = torch.zeros((), device=self.std.device)

        return {"vq": self.vq_loss_coef * vq_loss}
            
    @property
    def codebook_stats(self):
        """
        간단 러닝 지표:
        - probs: (Q,K) EMA 정규화 확률
        - entropy: (Q,)
        - perplexity: (Q,)
        - util_rate_ever: (Q,)  # 한 번이라도 등장한 코드 비율
        - util_rate_ema:  (Q,)  # EMA 기준 살아있는 코드 비율(느슨한 임계)
        - dead_frac_ema:  (Q,)
        - gini_simpson:   (Q,)
        - avg_perplexity, avg_util_rate_ema: 스칼라
        """
        with torch.no_grad():
            eps = 1e-12
            counts = self.cb_ema_counts + eps                         # (Q,K)
            probs = counts / counts.sum(dim=1, keepdim=True)

            # entropy = -(probs * (probs + eps).log()).sum(dim=1)       # (Q,)

            # K = probs.size(1)
            alive = probs > 1e-5
            return {
                "alive_onlyfirst":  alive[0].float().mean(),
                "alive_whole": alive.float().mean()
            }

    def load_state_dict(self, state_dict, strict=True, assign=False):
        own_state = self.state_dict()
        loaded, skipped = [], []

        for name, param in state_dict.items():
            if name not in own_state:
                skipped.append((name, "not in current model"))
                continue
            if own_state[name].shape != param.shape:
                skipped.append((name, f"shape mismatch: model={own_state[name].shape} vs ckpt={param.shape}"))
                continue
            # decoder weights are mandatory
            if "decoder" in name:
                own_state[name].copy_(param)
                loaded.append(name)
                continue
            try:
                own_state[name].copy_(param)
                loaded.append(name)
            except Exception as e:
                skipped.append((name, str(e)))

        missing = [k for k in own_state if k not in state_dict]

        # decoder keys must not be missing
        missing_decoders = [k for k in missing if "decoder" in k]
        if missing_decoders:
            raise KeyError(f"[DmpPolicy] load_state_dict: missing required decoder keys: {missing_decoders}")

        if skipped:
            print(f"[DmpPolicy] load_state_dict: skipped {len(skipped)} keys:")
            for name, reason in skipped:
                print(f"  - {name}: {reason}")
        if missing:
            print(f"[DmpPolicy] load_state_dict: {len(missing)} keys in model but not in checkpoint:")
            for name in missing:
                print(f"  - {name}")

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