import torch
import torch.nn as nn
from torch.distributions import Normal
from rsl_rl.utils import resolve_nn_activation
from vector_quantize_pytorch import ResidualVQ, ResidualFSQ, FSQ
import torch.nn.functional as F
from rsl_rl.utils import unpad_trajectories
# modify name
class VQPolicy(nn.Module):
    is_recurrent = False

    def __init__(
        self,
        num_student_obs,
        num_teacher_obs,
        num_actions,
        training_type = "distillation",
        student_encoder_hidden_dims=[1536, 1024, 512, 160],
        student_embedding_dim=32,
        student_decoder_hidden_dims=[3096, 2048, 1024],
        # teacher_hidden_dims=[512, 256, 128],
        student_activation="silu",
        # teacher_activation="elu",
        use_prior=True,
        prior_hidden_dims=[1536, 1024, 512],
        prior_layers=1,
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        code_num: int = 1024,
        levels: int = [8,5,5,5],
        num_quants: int = 8,
        quantize_dropout: bool = True,
        quantizer_type: str="ResidualVQ",
        inference_dist = "posterior",  # {"posterior", "prior"}
        default_inference_type = "mean",       # {"mean", "sample"}
        vq_loss_coef = 1.0,
        action_horizon = 1,
        **kwargs,
    ):
        super().__init__()
        self.S_p = num_student_obs['proprio'][0]
        self.task_keys = [key for key in num_student_obs.keys() if key != 'proprio']
        self.S_t = sum([obs_dim[0] for key, obs_dim in num_student_obs.items() if key in self.task_keys])
        # self.T = num_teacher_obs
        self.A = num_actions * action_horizon
        if action_horizon > 1:
            self.action_horizon = action_horizon
        self.E = student_embedding_dim

        self.use_prior = use_prior
        
        self.inference_dist = inference_dist
        s_act = resolve_nn_activation(student_activation)
        
        self.training_type = training_type
        # if training_type == "distillation":
        #     t_act = resolve_nn_activation(teacher_activation)

        #     # teacher network
        #     self.teacher = self._build_mlp(self.T, teacher_hidden_dims, self.A, t_act)
        #     self.teacher.eval()
        #     self.loaded_teacher = False
        self.default_inference_type = "mean" 
        #     print(f"Teacher MLP: {self.teacher}")
        # else:
        #     self.critic = self._build_mlp(self.T, teacher_hidden_dims, 1, s_act)
        #     self.default_inference_type = "sample" 
        #     print(f"Critic MLP: {self.critic}")

        # encoder q(z|x)
        self.encoder = self._build_mlp(self.S_p + self.S_t, student_encoder_hidden_dims, self.E, s_act)        
        print(f"Encoder MLP: {self.encoder}")
        self.quantizer_type = quantizer_type        
        if quantizer_type == "ResidualVQ":
            self.quantizer = ResidualVQ(
                dim=self.E, codebook_size=code_num, num_quantizers=num_quants,
                commitment_weight=1.0, decay=0.99, kmeans_init=True,
                quantize_dropout=quantize_dropout
            )
            
        elif quantizer_type == "ResidualFSQ":
            self.quantizer = ResidualFSQ(
                dim=self.E, levels=levels, 
                num_quantizers=num_quants, quantize_dropout=quantize_dropout
            )
        elif quantizer_type == "FSQ":
            self.quantizer = FSQ(
                dim=self.E, levels=levels, 
            )
        else:
            raise NotImplementedError
            
        print(f"Quantizer {self.quantizer}")
        self.code_num = code_num
        self.num_quants = num_quants
        
        # prior p(z|x_self)  (AMPZBuilder: self_obs only)
        if self.use_prior:
            self.prior_net = self._build_mlp(self.S_p, prior_hidden_dims, code_num*prior_layers, s_act)
            # self.prior_mu = nn.Linear(5 * self.E, code_num * prior_layers)
            self.prior_layers = prior_layers
            print(f"Prior MLP: {self.prior_net}")

        # decoder π(a|x,z)
        self.decoder = self._build_mlp(self.S_p + self.E, student_decoder_hidden_dims, self.A, s_act)
        print(f"Decoder MLP: {self.decoder}")

        # Action noise
        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(self.A))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(self.A)))
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        # Pulse uses fixed decoder std. Actually they do not use this at all.
        self.distribution = None
        Normal.set_default_validate_args(False)

        # buffers for losses
        self._enc_mu = None
        self._enc_logvar = None
        self._prior_mu = None
        self._prior_logvar = None

        self.cb_ema_decay = 0.99
        self.vq_loss_coef = vq_loss_coef
        self.c_loss = torch.zeros((), dtype=torch.float32)
        self.register_buffer("cb_ema_counts", torch.zeros(self.num_quants, self.code_num))

    def get_task_obs(self, obs_dict):
        return torch.cat([obs_dict[key] for key in self.task_keys], dim=-1)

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

    @torch.no_grad()
    def _update_codebook_stats(self, indices: torch.Tensor):
        """
        indices: (B, Q) with values in [0, K)
        B=batch, Q=num_quants, K=code_num
        """
        if "Residual" in self.quantizer_type:
            assert indices.dim() == 2 and indices.size(1) == self.num_quants, \
                f"indices should be (B, Q) with Q={self.num_quants}, got {tuple(indices.shape)}"
            Q = indices.shape[-1]
        else:
            assert indices.dim() == 1
            Q = 1
        device = self.cb_ema_counts.device
        K = self.code_num


        for q in range(Q):
            inds_q = indices[..., q]
            valid = (inds_q >= 0) & (inds_q < K)
            inds_q = inds_q[valid]
            if inds_q.numel() == 0:
                continue
            counts = torch.bincount(inds_q, minlength=K).to(device=device, dtype=self.cb_ema_counts.dtype)
            self.cb_ema_counts[q].mul_(self.cb_ema_decay).add_(counts * (1.0 - self.cb_ema_decay))

    def quantize(self, z: torch.Tensor, masks: torch.Tensor | None = None):
        if masks is not None:
            # on training / input is batch
            masks = masks.transpose(1,0)
        else:
            z = z.unsqueeze(1).contiguous()

        if "VQ" in self.quantizer_type:
            z_q, indices, self.c_loss = self.quantizer(z.transpose(1,0), masks)
        else:
            # no masks needed since no commit loss
            z_q, indices = self.quantizer(z.transpose(1,0))
            
        self.enc_indices = indices.transpose(1,0)
        z_q = z_q.transpose(1, 0)
        
        if masks is None:
            z_q = z_q.squeeze(1)
            self._update_codebook_stats(indices.squeeze(0))

        return z_q

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    # --- CVAE parts ---
    def encode(self, x: torch.Tensor, masks: torch.Tensor | None = None):
        x_cat = torch.cat([x['proprio'],self.get_task_obs(x)], dim=-1)
        h = self.encoder(x_cat)
        # mu = self.z_mu(h)
        self._enc_mu = h
        z_q = self.quantize(h, masks)
        return z_q

    def compute_prior(self, x_self: torch.Tensor):
        assert self.use_prior, "use_prior=False"
        h = self.prior_net(x_self)

        if "Residual" in self.quantizer_type:
            # [..., Q*K] -> [..., Q, K]
            logits = h.reshape(*x_self.shape[:-1], self.prior_layers, self.code_num)
            logprob = F.log_softmax(logits, dim=-1)     # [..., Q, K]
            prob    = logprob.exp()

            if self.training:
                idx = torch.multinomial(prob.reshape(-1, prob.size(-1)), 1).view(*prob.shape[:-1])
            else:
                idx = prob.argmax(dim=-1)  # [..., Q]

            if self.quantizer_type == "ResidualVQ":
                # (Q, B, ..., D) -> (B, ..., D)
                z_q = self.quantizer.get_codes_from_indices(idx).sum(dim=0)
            else:  # ResidualFSQ
                z_q = self.quantizer.get_output_from_indices(idx)

            self.prior_logits = logits

        elif self.quantizer_type == "FSQ":
            logits = h.reshape(*x_self.shape[:-1], self.code_num)   # [..., K]
            logprob = F.log_softmax(logits, dim=-1)
            prob    = logprob.exp()

            if self.training:
                idx = torch.multinomial(prob.reshape(-1, prob.size(-1)), 1).view(*prob.shape[:-1])  # [...]
            else:
                idx = prob.argmax(dim=-1)  # [...]

            # FSQ: indices_to_codes(idx) -> same shape as x_self (마지막 dim = E)
            z_q = self.quantizer.indices_to_codes(idx)  # shape: [..., E]
            self.prior_logits = logits
        else:
            raise NotImplementedError

        return z_q

    def decode(self, x: torch.Tensor, z: torch.Tensor):
        return self.decoder(torch.cat([x, z], dim=-1))

    # --- RL API ---

    def update_distribution(
        self,
        student_obs: dict[str, torch.Tensor],
        masks: torch.Tensor | None = None
    ):
        dist_sel = self.inference_dist
        if dist_sel not in {"posterior", "prior"}:
            raise ValueError(f"Unknown inference_dist: {dist_sel}")

        # posterior q(z|x) = q(z | prop, task)
        z_q = self.encode(student_obs, masks)

        # prior p(z|x_self) = p(z | prop)
        if self.use_prior:
            p_z_q = self.compute_prior(student_obs['proprio'])
        else:
            if dist_sel == "prior":
                raise AssertionError("use_prior=False: prior path unavailable")

        # choose z
        if dist_sel == "posterior":
            z = z_q
        else:  # "prior"
            z = p_z_q
        
        mean = self.decode(student_obs['proprio'], z)
        if masks is not None:
            mean = unpad_trajectories(mean, masks)
        
        # compute standard deviation
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        elif self.noise_std_type == "log":
            std = self.log_std.exp().expand_as(mean)
            # log_std_clamped = self.log_std.clamp(-20., 2.)
            # std = log_std_clamped.exp().expand_as(mean)
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")
        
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
        indices: torch.Tensor,
    ):
        # for now let's go with only single layer version # TODO
        z_q = self.quantizer.get_codes_from_indices(indices).sum(dim=0)
        mean = self.decode(prop_obs, z_q)
        
        return mean

    # def evaluate(self, privileged_obs: torch.Tensor, **kwargs):
    #     with torch.no_grad():
    #         return self.teacher(privileged_obs)
    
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
    
        # if self.training_type == "distillation":

        # else:
        #     return self.critic(privileged_obs)

    # --- loading logic ---
    # def load_state_dict(self, state_dict, strict=True):
    #     if self.training_type == "rl":
    #         super().load_state_dict(state_dict, strict=strict)
    #         return True
    #     elif any("actor" in k for k in state_dict) and self.training_type == "distillation":
    #         t_dict = {k.replace("actor.", ""): v for k, v in state_dict.items() if "actor." in k}
    #         self.teacher.load_state_dict(t_dict, strict=strict)
    #         self.loaded_teacher = True
    #         self.teacher.eval()
    #         return False
    #     elif any("encoder" in k for k in state_dict) and self.training_type == "distillation":
    #         super().load_state_dict(state_dict, strict=strict)
    #         self.loaded_teacher = True
    #         self.teacher.eval()
    #         return True
    #     else:
    #         raise ValueError("state_dict does not contain student or teacher parameters")
    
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
            ("quantizer.",    self.quantizer),
            ("decoder.",     self.decoder),
        ]:
            sub = pick(prefix)
            ik = module.load_state_dict(sub, strict=True)
            if getattr(ik, "missing_keys", None) or getattr(ik, "unexpected_keys", None):
                raise RuntimeError(f"Incompatible keys while loading '{prefix}': {ik}")
            
        try:
            self.encoder.load_state_dict(pick("encoder."), strict=True)
        except:
            print("Encoder not loaded")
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

    def prior_kl_loss(self):
        # this doesn't have gradient on the encoder side.
        if "Residual" in self.quantizer_type:
            enc_indices = self.enc_indices[:,:,:self.prior_layers]
        else:
            enc_indices = self.enc_indices
        # print(enc_indices[0])
        prior_prob = self.prior_logits
        logq  = F.log_softmax(prior_prob, dim=-1)
        valid = (enc_indices  >= 0)
        idx   = enc_indices.clamp_min(0).reshape(*logq.shape[:-1], 1)
        picked_logq = logq.gather(-1, idx).reshape(*valid.shape)
        
        return (-picked_logq[valid]).mean() if valid.any() else logq.new_tensor(0.0)
    
    def loss(self):
        return {"vq": self.vq_loss_coef * self.c_loss.sum(), "kl": self.prior_kl_loss()}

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

    def load_state_dict(self, state_dict, strict = True, assign = False):
        return super().load_state_dict(state_dict, False, assign)

# # ---- Monkeypatch v3: sort by PRIOR; overlay encoder-picked indices on PRIOR curve ----
# import os, io
# import torch
# import numpy as np
# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# from PIL import Image

# try:
#     import imageio.v2 as imageio
# except Exception:
#     import imageio

# # keep original
# # if not hasattr(VQPolicy, "_orig_compute_prior"):
# #     VQPolicy._orig_compute_prior = VQPolicy.compute_prior

# def _ensure_viz_state(self):
#     if not hasattr(self, "_prior_viz"):
#         out_dir = os.environ.get("PRIOR_VIZ_DIR", "prior_viz")
#         os.makedirs(out_dir, exist_ok=True)
#         self._prior_viz = {
#             "dir": out_dir,
#             "frame_paths": [],
#             "count": 0,
#             "interval": int(os.environ.get("PRIOR_VIZ_INTERVAL", "1")),
#             "last_gif_idx": 0,
#             "dpi": int(os.environ.get("PRIOR_VIZ_DPI", "120")),
#             "fps": int(os.environ.get("PRIOR_VIZ_FPS", "10")),
#             "marker_base": float(os.environ.get("PRIOR_VIZ_MARKER_BASE", "12")),  # 마커 기본 크기
#         }

# def _counts_from_enc_indices(enc_indices, Q, K):
#     """
#     enc_indices: (..., Q) in [0,K). return counts_qk: (Q,K) float
#     """
#     flat = enc_indices.reshape(-1, Q)  # (N, Q)
#     device = flat.device
#     counts = torch.zeros(Q, K, device=device, dtype=torch.float32)
#     for q in range(Q):
#         inds = flat[:, q]
#         valid = (inds >= 0) & (inds < K)
#         if valid.any():
#             binc = torch.bincount(inds[valid], minlength=K).to(counts.dtype)
#             counts[q, :binc.numel()] += binc
#     return counts

# def _plot_prior_with_overlay(prior_qk: torch.Tensor,
#                              enc_counts_qk: torch.Tensor | None,
#                              dpi: int = 120,
#                              marker_base: float = 12.0):
#     """
#     prior_qk: (Q,K) prior probs per layer (이미 배치평균)
#     enc_counts_qk: (Q,K) encoder가 뽑은 코드의 빈도(없으면 None)
#     Rule:
#       1) 각 layer q별로 prior probs를 내림차순 정렬한 곡선을 그림.
#       2) encoder가 고른 code k들의 '정렬된 순위 x'에 마커를 찍고, y는 prior_sorted(rank).
#          마커 크기는 빈도에 비례.
#     """
#     Q, K = prior_qk.shape
#     fig = plt.figure(figsize=(12, 6), dpi=dpi)
#     ax = fig.add_subplot(111)

#     x = np.arange(K)
#     prior_np = prior_qk.detach().cpu().numpy()

#     # 선 그리기(레이어별 prior curve)
#     for q in range(Q):
#         p = prior_np[q]
#         order = np.argsort(p)[::-1]          # prior 기준 정렬(내림차순)
#         p_sorted = p[order]
#         ax.plot(x, p_sorted, linewidth=1.2, label=f"prior L{q}")

#         # 오버레이: encoder 선택 인덱스 → 정렬 후 순위 좌표에 scatter
#         if enc_counts_qk is not None:
#             counts_q = enc_counts_qk[q].detach().cpu().numpy()  # (K,)
#             nz = np.nonzero(counts_q > 0)[0]
#             if nz.size > 0:
#                 # 코드 k의 '정렬된 순위'를 구하기 위한 inverse permutation
#                 inv_order = np.empty_like(order)
#                 inv_order[order] = np.arange(K)

#                 ranks = inv_order[nz]          # 각 코드의 x좌표(순위)
#                 ys = p_sorted[ranks]           # prior 값(정렬축에서의 y)
#                 sizes = marker_base * (1.0 + counts_q[nz] / counts_q[nz].max())  # 빈도 기반 사이즈
#                 ax.scatter(ranks, ys, s=sizes, marker='o', alpha=0.65, edgecolor='none', color='red')

#     ax.set_xlabel("Rank (sorted by prior probability)")
#     ax.set_ylabel("Probability")
#     ax.set_title("Prior distributions per layer (sorted) with encoder-picked codes overlaid")
#     ax.grid(True, alpha=0.3)
#     ax.legend(loc="upper right", fontsize=8, ncol=min(Q, 4))

#     buf = io.BytesIO()
#     plt.tight_layout()
#     fig.savefig(buf, format="png")
#     plt.close(fig)
#     buf.seek(0)
#     return Image.open(buf).convert("RGB")

# def _save_frame(img: Image.Image, path: str):
#     img.save(path)

# def _write_gif(frame_paths, out_path, fps=10):
#     frames = [imageio.imread(p) for p in frame_paths]
#     imageio.mimsave(out_path, frames, fps=fps)

# def _compute_prior_viz_wrapper(self, x_self: torch.Tensor):
#     _ensure_viz_state(self)
#     st = self._prior_viz

#     # 원본 실행 (self.prior_logits 세팅 및 z_q 반환)
#     z_q = VQPolicy._orig_compute_prior(self, x_self)

#     if (st["count"] % st["interval"]) == 0:
#         # prior 확률 평균: [..., Q, K] -> (Q,K)
#         logits = self.prior_logits
#         probs_prior = torch.softmax(logits, dim=-1)  # [...,Q,K]
#         Q = probs_prior.size(-2)
#         K = probs_prior.size(-1)
#         prior_qk = probs_prior.reshape(-1, Q, K).mean(dim=0)  # (Q,K)

#         # enc overlay: 인덱스 빈도 집계 후 prior 순위로 매핑해 scatter
#         enc_counts_qk = None
#         if hasattr(self, "enc_indices") and self.enc_indices is not None:
#             enc_idx = self.enc_indices[..., :Q]  # prior 레이어 수에 맞춰 자르기
#             enc_counts_qk = _counts_from_enc_indices(enc_idx, Q, K)  # (Q,K)

#         img = _plot_prior_with_overlay(prior_qk, enc_counts_qk,
#                                        dpi=st["dpi"], marker_base=st["marker_base"])

#         frame_idx = st["count"]
#         frame_name = f"prior_overlay_frame_{frame_idx:06d}.png"
#         frame_path = os.path.join(st["dir"], frame_name)
#         _save_frame(img, frame_path)
#         st["frame_paths"].append(frame_path)

#         # 100프레임마다 GIF
#         if len(st["frame_paths"]) >= 100:
#             start_idx = frame_idx - (len(st["frame_paths"]) - 1)
#             end_idx = frame_idx
#             gif_name = f"prior_overlay_{start_idx:06d}_{end_idx:06d}.gif"
#             gif_path = os.path.join(st["dir"], gif_name)
#             try:
#                 _write_gif(st["frame_paths"], gif_path, fps=st["fps"])
#                 st["frame_paths"].clear()
#                 st["last_gif_idx"] += 1
#                 print(f"[prior-viz] wrote GIF: {gif_path}")
#             except Exception as e:
#                 print(f"[prior-viz] GIF write failed: {e}")

#     st["count"] += 1
#     return z_q

# # apply patch
# # VQPolicy.compute_prior = _compute_prior_viz_wrapper
# # print("[prior-viz v3] PRIOR 정렬 + 엔코더 선택만 오버레이. PNG per interval, GIF per 100.")
# # ---------------------------------------------------------------------------
