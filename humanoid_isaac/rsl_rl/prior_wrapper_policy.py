from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch.distributions import Categorical
import os
import yaml
from rsl_rl.modules import EmpiricalNormalization
import torch.nn.functional as F
# -----------------------------
# ONNX exporter compatibility helpers
# -----------------------------
class FlatDictEmpiricalNormalizer(nn.Module):
    """
    DictEmpiricalNormalizer(state_dict)를 받아서,
    flat obs [B,D]에서 slice별로 원래 shape로 복원해서 normalize한 뒤 다시 flat으로 합친다.
    """
    def __init__(
        self,
        slice_cfg: MergeSliceCfg,
        key_order: Sequence[str],
        normalizer_state_dict: Mapping[str, torch.Tensor],
        until: int = 0,
    ):
        super().__init__()
        self.slice_cfg = slice_cfg
        self.key_order = tuple(key_order)

        # DictEmpiricalNormalizer state_dict format:
        #   normalizer.<key>._mean, normalizer.<key>._var, normalizer.<key>._count ...
        shapes: Dict[str, Tuple[int, ...]] = {}
        for k, v in normalizer_state_dict.items():
            parts = k.split(".")
            # expect: ["normalizer", "<obs_key>", "_mean"]
            if len(parts) >= 3 and parts[-1] == "_mean":
                obs_key = parts[-2]
                shapes[obs_key] = tuple(v.shape[1:])  # drop batch dim

        # 반드시 key_order에 있는 key shape가 존재해야 함 (fallback 없음)
        for key in self.key_order:
            assert key in shapes, f"Normalizer state_dict missing key='{key}'. got keys={sorted(shapes.keys())}"

        self.normalizer = nn.ModuleDict()
        for key in self.key_order:
            self.normalizer[key] = EmpiricalNormalization(shape=shapes[key], until=until)

        self.load_state_dict(normalizer_state_dict, strict=False)
        self.eval()

    def forward(self, obs_flat: torch.Tensor) -> torch.Tensor:
        assert obs_flat.ndim == 2, f"Expected [B,D], got {tuple(obs_flat.shape)}"
        B = int(obs_flat.shape[0])

        outs: List[torch.Tensor] = []

        N = int(self.slice_cfg.points_num)
        C = int(self.slice_cfg.points_ch)
        pcd_keys = {self.slice_cfg.points_key, self.slice_cfg.command_points_key}

        for key in self.key_order:
            s, e = self.slice_cfg.get(key)
            x = obs_flat[:, s:e]

            if key in pcd_keys:
                # flat [B, N*C] -> [B, N, C]
                assert x.shape[1] == N * C, f"{key} slice dim mismatch: got {x.shape[1]}, expected {N*C}"
                x3 = x.reshape(B, N, C)
                y3 = self.normalizer[key](x3)
                y = y3.reshape(B, N * C)
            else:
                # 2D key: [B,Dk]
                y = self.normalizer[key](x)

            outs.append(y)

        out = torch.cat(outs, dim=-1)
        assert out.shape == obs_flat.shape, f"Normalized shape mismatch: {tuple(out.shape)} vs {tuple(obs_flat.shape)}"
        return out

class IdentityWithInFeatures(nn.Module):
    """Identity module that exposes `in_features` for _OnnxPolicyExporter."""
    def __init__(self, in_features: int):
        super().__init__()
        self.in_features = int(in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


# -----------------------------
# Simple utilities
# -----------------------------

def resolve_nn_activation(name: str) -> nn.Module:
    n = (name or "elu").lower()
    if n == "elu":
        return nn.ELU()
    if n == "relu":
        return nn.ReLU()
    if n in ("silu", "swish"):
        return nn.SiLU()
    if n == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {name}")


class FeatureNorm(nn.Module):
    """Normalization for [B,D] and [B,N,D]."""
    def __init__(self, dim: int, normalization_type: str):
        super().__init__()
        nt = (normalization_type or "none").lower()
        self.nt = nt
        if nt in ("none", "null", ""):
            self.norm = None
        elif nt in ("layernorm", "ln"):
            self.norm = nn.LayerNorm(dim)
        elif nt in ("batchnorm", "bn", "batchnorm1d"):
            self.norm = nn.BatchNorm1d(dim)
        else:
            raise ValueError(f"Unsupported normalization_type: {normalization_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.norm is None:
            return x
        if self.nt in ("layernorm", "ln"):
            return self.norm(x)
        if x.ndim == 2:
            return self.norm(x)
        if x.ndim == 3:
            b, n, d = x.shape
            x2 = x.reshape(b * n, d)
            x2 = self.norm(x2)
            return x2.reshape(b, n, d)
        raise RuntimeError(f"BatchNorm path expects 2D/3D tensor, got {tuple(x.shape)}")


def mlp_block(in_dim: int, out_dim: int, activation: nn.Module, normalization_type: str) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        FeatureNorm(out_dim, normalization_type),
        activation,
    )


# -----------------------------
# DP3 encoder
# -----------------------------

class DP3Encoder(nn.Module):
    """Point cloud encoder: x [B, N, C] -> emb [B, E]."""
    def __init__(
        self,
        channels: int = 3,
        hidden_dims: Sequence[int] = (64, 128, 256),
        emb_dim: int = 64,
        normalization_type: str = "layernorm",
        activation: nn.Module = nn.ReLU(),
    ):
        super().__init__()
        assert len(hidden_dims) > 0

        layers: List[nn.Module] = []
        in_dim = int(channels)
        for h in hidden_dims:
            h = int(h)
            layers.append(nn.Linear(in_dim, h))
            layers.append(FeatureNorm(h, normalization_type))
            layers.append(activation)
            in_dim = h

        self.mlp = nn.Sequential(*layers)
        self.projection = nn.Sequential(
            nn.Linear(int(hidden_dims[-1]), int(emb_dim)),
            FeatureNorm(int(emb_dim), normalization_type),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # assert x.ndim == 3, f"DP3Encoder expects [B,N,C], got {tuple(x.shape)}"
        x = self.mlp(x)              # [B,N,H]
        x = torch.max(x, dim=1)[0]   # [B,H]
        x = self.projection(x)       # [B,E]
        return x


# -----------------------------
# Slice config + flatten helpers
# -----------------------------

@dataclass
class MergeSliceCfg:
    """
    Slice ranges are for the flattened obs tensor: obs_flat [B, D].
    All indices are python-style half-open: [start, end).
    """
    # flat layout bookkeeping
    key_slices: Dict[str, Tuple[int, int]]

    # pcd slices (flattened) + reshape metadata
    points_key: str = "points"
    command_points_key: str = "command_points"
    points_num: int = 1024
    points_ch: int = 3

    # actor-feat slice range inside obs_flat
    # (we keep it as a list of slices so you can reorder/extend easily)
    actor_feat_keys: Tuple[str, ...] = ("task", "proprio_hand", "proprio_body", "command")

    # proprio slices for DMP groups (order must match DMP group order)
    # For your case: group0=proprio_body, group1=proprio_hand
    dmp_proprio_keys: Tuple[str, ...] = ("proprio_body", "proprio_hand")

    def get(self, key: str) -> Tuple[int, int]:
        assert key in self.key_slices, f"Missing slice for key='{key}'"
        return self.key_slices[key]

    def actor_feat_slices(self) -> List[Tuple[int, int]]:
        return [self.get(k) for k in self.actor_feat_keys]

    def dmp_group_proprio_slices(self) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        for k in self.dmp_proprio_keys:
            out.append(self.get(k))
        return out


def _ensure_tensor_dict_like(obs: object) -> Mapping[str, torch.Tensor]:
    # TensorDict는 Mapping처럼 동작하므로 그대로 받는다.
    assert hasattr(obs, "keys") and hasattr(obs, "__getitem__"), "obs must be TensorDict or Mapping[str,Tensor]"
    # sample key tensor
    k0 = next(iter(obs.keys()))
    v0 = obs[k0]
    assert torch.is_tensor(v0), f"obs[{k0}] must be a Tensor"
    return obs  # type: ignore


def flatten_obs_and_build_slices(
    obs: object,
    key_order: Optional[Sequence[str]] = None,
) -> Tuple[torch.Tensor, MergeSliceCfg]:
    """
    Input:
      obs: TensorDict (or Mapping[str, Tensor]) with batch dim B first
    Output:
      obs_flat: [B, D]
      slice_cfg: MergeSliceCfg containing [start,end) for each key in the flatten layout

    Notes:
      - We keep B (env batch) dimension. Only feature dims are flattened.
      - 3D tensors like [B,N,C] are flattened to [B, N*C] in obs_flat,
        but slice_cfg retains enough info to reshape back.
    """
    obs_m = _ensure_tensor_dict_like(obs)

    if key_order is None:
        # Default order designed for your pipeline:
        # actor features first (command, task), then pcd, then proprio.
        # This guarantees actor_feat slice is contiguous.
        key_order = ("command", "task", "points", "command_points", "proprio_body", "proprio_hand")

    # Validate existence
    for k in key_order:
        assert k in obs_m, f"Key '{k}' not found in obs. Available: {list(obs_m.keys())}"

    # Determine B
    first = obs_m[key_order[0]]
    assert first.ndim >= 2, f"Expected obs tensor with batch dim, got shape={tuple(first.shape)}"
    B = int(first.shape[0])

    parts: List[torch.Tensor] = []
    key_slices: Dict[str, Tuple[int, int]] = {}
    cursor = 0

    for k in key_order:
        x = obs_m[k]
        assert torch.is_tensor(x)
        assert int(x.shape[0]) == B, f"Batch mismatch for key '{k}': {x.shape[0]} vs {B}"

        # flatten feature dims (keep batch)
        if x.ndim == 2:
            flat = x
        else:
            flat = x.reshape(B, -1)

        start = cursor
        end = cursor + int(flat.shape[1])
        key_slices[k] = (start, end)
        cursor = end
        parts.append(flat)

    obs_flat = torch.cat(parts, dim=-1)
    assert obs_flat.shape == (B, cursor)

    # Build slice cfg (points meta derived from original tensors)
    points = obs_m["points"]
    assert points.ndim == 3 and points.shape[-1] == 3, f"points must be [B,N,3], got {tuple(points.shape)}"
    N = int(points.shape[1])
    C = int(points.shape[2])

    cfg = MergeSliceCfg(
        key_slices=key_slices,
        points_key="points",
        command_points_key="command_points",
        points_num=N,
        points_ch=C,
        actor_feat_keys=("task", "proprio_hand", "proprio_body", "command"),
        dmp_proprio_keys=("proprio_body", "proprio_hand"),
    )
    return obs_flat, cfg


# -----------------------------
# DMP (export/inference subset): indices->codes->decode (no dict inputs)
# -----------------------------

class DmpPolicy(nn.Module):
    """
    Export/inference-only subset:
      - group_quantizers + group_decoders must be loadable from prior checkpoint
      - inputs are tensor-only:
          proprio_per_group: list of [B, prop_dim_g]
          indices: [B,G,Q] (Residual*) or [B,G] (FSQ)
    """
    is_recurrent = False

    def __init__(
        self,
        num_actions: int,                  # A
        student_embedding_dim: int,         # E
        proprio_group_dims: Sequence[int],  # len=G
        action_group_cfg: Sequence[Sequence[int]],  # len=G
        student_decoder_hidden_dims: Sequence[int] = (3096, 2048, 1024),
        student_activation: str = "silu",
        quantizer_type: str = "ResidualVQ",
        code_num: int = 1024,
        levels: Sequence[int] = (8, 5, 5, 5),
        num_quants: int = 8,
        quantize_dropout: bool = True,
        **kwargs,
    ):
        super().__init__()
        if kwargs:
            _ = kwargs

        self.A = int(num_actions)
        self.E = int(student_embedding_dim)
        self.quantizer_type = str(quantizer_type)
        self.code_num = int(code_num)
        self.num_quants = int(num_quants)

        self.action_group = [list(map(int, g)) for g in action_group_cfg]
        self._action_group_indices = nn.ParameterList()
        for g in self.action_group:
            idx = torch.tensor(g, dtype=torch.long)
            self._action_group_indices.append(nn.Parameter(idx, requires_grad=False))

        self.num_groups = len(self.action_group)
        assert len(proprio_group_dims) == self.num_groups, "proprio_group_dims must match num_groups"

        act = resolve_nn_activation(student_activation)

        self.group_quantizers = nn.ModuleList()
        self.group_decoders = nn.ModuleList()

        for gid in range(self.num_groups):
            prop_dim = int(proprio_group_dims[gid])
            out_dim = len(self.action_group[gid])

            if self.quantizer_type == "ResidualVQ":
                from vector_quantize_pytorch import ResidualVQ
                q = ResidualVQ(
                    dim=self.E,
                    codebook_size=self.code_num,
                    num_quantizers=self.num_quants,
                    commitment_weight=1.0,
                    decay=0.99,
                    kmeans_init=True,
                    quantize_dropout=bool(quantize_dropout),
                )
            elif self.quantizer_type == "ResidualFSQ":
                from vector_quantize_pytorch import ResidualFSQ
                q = ResidualFSQ(
                    dim=self.E,
                    levels=list(levels),
                    num_quantizers=self.num_quants,
                    quantize_dropout=bool(quantize_dropout),
                )
            elif self.quantizer_type == "FSQ":
                from vector_quantize_pytorch import FSQ
                q = FSQ(dim=self.E, levels=list(levels))
            else:
                raise NotImplementedError(f"Unknown quantizer_type: {self.quantizer_type}")

            self.group_quantizers.append(q)

            decoder_in = prop_dim + self.E
            self.group_decoders.append(self._build_mlp(decoder_in, list(student_decoder_hidden_dims), out_dim, act))

    @staticmethod
    def _build_mlp(in_dim: int, hidden_dims: List[int], out_dim: int, activation: nn.Module) -> nn.Sequential:
        layers: List[nn.Module] = []
        last = int(in_dim)
        for h in hidden_dims:
            h = int(h)
            layers += [nn.Linear(last, h), activation]
            last = h
        layers.append(nn.Linear(last, int(out_dim)))
        return nn.Sequential(*layers)

    def load_prior(self, prior_path: str, map_location: str = "cpu", strict: bool = False):
        ckpt = torch.load(prior_path, map_location=map_location)
        sd = ckpt.get("model_state_dict", ckpt)
        _ = strict

        def pick(prefix: str):
            return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}

        sub_q = pick("group_quantizers.")
        sub_d = pick("group_decoders.")
        assert sub_q and sub_d, "missing group_quantizers./group_decoders. in checkpoint"

        self.group_quantizers.load_state_dict(sub_q, strict=False)
        self.group_decoders.load_state_dict(sub_d, strict=False)

        self.eval()
        print(f"[DmpPolicy(export)] Loaded checkpoint from {prior_path}")

    @staticmethod
    def _indices_to_z(q: nn.Module, idx: torch.Tensor) -> torch.Tensor:
        # FSQ
        if hasattr(q, "implicit_codebook") and hasattr(q, "project_out"):
            if idx.ndim == 2 and idx.size(-1) == 1:
                idx = idx.squeeze(-1)
            idx = idx.to(torch.long)  # Gather/Embedding 표준

            codebook = q.implicit_codebook
            # implicit_codebook은 project_out=False 기준일 수 있음 (FSQ 구현 참고) :contentReference[oaicite:3]{index=3}
            if getattr(q, "has_projections", False):
                codebook = q.project_out(codebook)

            # codebook: [K, E]  / idx: [B]  -> z: [B, E]
            z = F.embedding(idx, codebook)
            assert z.ndim == 2, f"FSQ embedding must return [B,E], got {tuple(z.shape)}"
            return z

        # (fallback) 기존 경로
        if hasattr(q, "indices_to_codes"):
            if idx.ndim == 2 and idx.size(-1) == 1:
                idx = idx.squeeze(-1)
            z = q.indices_to_codes(idx)
            assert z.ndim == 2, f"FSQ indices_to_codes must return [B,E], got {tuple(z.shape)}"
            return z

        # Residual*
        if hasattr(q, "get_codes_from_indices"):
            codes = q.get_codes_from_indices(idx)  # expect (Q,B,E) like
            z = codes.sum(dim=0)
            assert z.ndim == 2, f"Expected [B,E] after sum, got {tuple(z.shape)}"
            return z

        raise AttributeError(f"Quantizer {type(q).__name__} has no indices->codes method")

    # @staticmethod
    # def _indices_to_z(q: nn.Module, idx: torch.Tensor) -> torch.Tensor:
    #     # FSQ
    #     if hasattr(q, "indices_to_codes"):
    #         if idx.ndim == 2 and idx.size(-1) == 1:
    #             idx = idx.squeeze(-1)
    #         z = q.indices_to_codes(idx)
    #         assert z.ndim == 2, f"FSQ indices_to_codes must return [B,E], got {tuple(z.shape)}"
    #         return z

    #     # Residual*
    #     if hasattr(q, "get_codes_from_indices"):
    #         codes = q.get_codes_from_indices(idx)  # expect (Q,B,E) like
    #         z = codes.sum(dim=0)
    #         assert z.ndim == 2, f"Expected [B,E] after sum, got {tuple(z.shape)}"
    #         return z

    #     raise AttributeError(f"Quantizer {type(q).__name__} has no indices->codes method")

    @torch.inference_mode()
    def act_inference_with_token_indices_no_dict(
        self,
        proprio_per_group: List[torch.Tensor],  # len=G, each [B, prop_dim_g]
        indices: torch.Tensor,                  # [B,G,Q] or [B,G]
    ) -> torch.Tensor:
        assert isinstance(proprio_per_group, list) and len(proprio_per_group) == self.num_groups
        assert indices.dtype == torch.long
        B = int(proprio_per_group[0].shape[0])

        if self.quantizer_type == "FSQ":
            assert indices.ndim == 2 and indices.shape == (B, self.num_groups), f"FSQ expects [B,G], got {tuple(indices.shape)}"
        else:
            assert indices.ndim == 3 and indices.shape[0] == B and indices.shape[1] == self.num_groups, \
                f"Residual* expects [B,G,Q], got {tuple(indices.shape)}"

        actions = torch.zeros((B, self.A), device=indices.device, dtype=proprio_per_group[0].dtype)

        for gid in range(self.num_groups):
            q = self.group_quantizers[gid]
            idx_g = indices[:, gid] if indices.ndim == 2 else indices[:, gid, :]  # [B] or [B,Q]
            z_g = self._indices_to_z(q, idx_g)  # [B,E]

            prop_g = proprio_per_group[gid]
            x = torch.cat([prop_g, z_g], dim=-1)
            act_g = self.group_decoders[gid](x)
            # idxs = torch.as_tensor(self.action_group[gid], device=actions.device, dtype=torch.long)
            idxs = self._action_group_indices[gid].to(device=actions.device)  # [out_dim]
            idxs2 = idxs.unsqueeze(0).expand(B, -1)                           # [B, out_dim]
            actions = actions.scatter(1, idxs2, act_g)

        return actions


# -----------------------------
# PriorWrapperPolicy core actor (flatten obs -> action)
# -----------------------------

class PriorWrapperPolicyActor(nn.Module):
    """
    Tensor-only, ONNX-friendly actor:
      input: obs_flat [B, D]
      output: continuous action [B, action_dim]
    """
    is_recurrent = False

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        slice_cfg: MergeSliceCfg,

        # discrete stage (multi-branch)
        n_action_tokens: int=1,
        actor_hidden_dims: Sequence[int] = (256, 256, 256),
        activation: str = "elu",
        normalization_type: str = "none",

        # DP3 encoder config
        pcd_encoder_dims: Sequence[int] = (64, 128, 256),
        pcd_embedding_dim: int = 64,

        # prior decode
        prior_path: str = "",
        prior_cfg: dict | None = None,
        greedy_discrete: bool = True,

        # normalizer
        ppo_flat_normalizer: nn.Module | None = None,
        prior_obs_normalizer: nn.Module | None = None,
        prior_action_normalizer: nn.Module | None = None,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.slice_cfg = slice_cfg
        self.greedy_discrete = bool(greedy_discrete)

        pol_cfg = self._load_prior_policy_cfg(prior_path, prior_cfg)

        
        act_fn = resolve_nn_activation(activation)

        # 2x DP3 encoders: points + command_points
        self.dp3_points = DP3Encoder(
            channels=int(slice_cfg.points_ch),
            hidden_dims=pcd_encoder_dims,
            emb_dim=int(pcd_embedding_dim),
            normalization_type=normalization_type,
            activation=act_fn,
        )
        self.dp3_command_points = DP3Encoder(
            channels=int(slice_cfg.points_ch),
            hidden_dims=pcd_encoder_dims,
            emb_dim=int(pcd_embedding_dim),
            normalization_type=normalization_type,
            activation=act_fn,
        )

        # actor_feat dim (command + task contiguous by our flatten order)
        actor_feat_dim = 0
        for (s, e) in slice_cfg.actor_feat_slices():
            actor_feat_dim += int(e - s)
        assert actor_feat_dim > 0, "actor_feat_dim must be > 0; flatten order must place command+task."

        actor_in_dim = int(pcd_embedding_dim) * 2 + actor_feat_dim

        torso: List[nn.Module] = []
        torso.append(mlp_block(actor_in_dim, int(actor_hidden_dims[0]), act_fn, normalization_type))
        for i in range(len(actor_hidden_dims) - 1):
            torso.append(mlp_block(int(actor_hidden_dims[i]), int(actor_hidden_dims[i + 1]), act_fn, normalization_type))

        self.actor_torso = nn.Sequential(*torso)
        # ---- DMP config auto-load from prior_path ----
        assert prior_path, "prior_path must be provided"

        
        # class_name must be present and should be DmpPolicy (as in your wrapper)
        assert "class_name" in pol_cfg, "policy cfg must contain 'class_name'"
        assert pol_cfg["class_name"] in ("DmpPolicy",), f"Expected DmpPolicy prior, got {pol_cfg['class_name']}"

        # action_group_cfg is REQUIRED to reconstruct group->action mapping
        assert "action_group_cfg" in pol_cfg, "agent.yaml policy must include 'action_group_cfg'"
        dmp_action_group_cfg = pol_cfg["action_group_cfg"]
        assert isinstance(dmp_action_group_cfg, list) and len(dmp_action_group_cfg) > 0

        # infer proprio group dims from slice_cfg (you already have proprio_body/hand slices)
        proprio_slices = slice_cfg.dmp_group_proprio_slices()
        dmp_proprio_group_dims = [int((e - s) // 5) for (s, e) in proprio_slices]
        assert len(dmp_proprio_group_dims) == len(dmp_action_group_cfg), (
            f"Mismatch: proprio groups={len(dmp_proprio_group_dims)} vs action groups={len(dmp_action_group_cfg)}"
        )

        # read other needed knobs (with sane defaults if missing)
        # NOTE: these keys should match what your DmpPolicy expects in YAML.
        dmp_student_embedding_dim = int(pol_cfg.get("student_embedding_dim", 32))
        dmp_decoder_hidden_dims = pol_cfg.get("student_decoder_hidden_dims", [3096, 2048, 1024])
        assert isinstance(dmp_decoder_hidden_dims, (list, tuple)) and len(dmp_decoder_hidden_dims) > 0

        dmp_quantizer_type = str(pol_cfg.get("quantizer_type", "ResidualVQ"))
        dmp_code_num = int(pol_cfg.get("code_num", 1024))
        dmp_levels = pol_cfg.get("levels", [8, 5, 5, 5])
        dmp_num_quants = int(pol_cfg.get("num_quants", 8))
        student_act_name = str(pol_cfg.get("student_activation", "silu"))
        # Build export-time DMP module and load weights from checkpoint
        self.dmp = DmpPolicy(
            num_actions=self.action_dim,
            student_embedding_dim=dmp_student_embedding_dim,
            proprio_group_dims=dmp_proprio_group_dims,
            action_group_cfg=dmp_action_group_cfg,
            student_decoder_hidden_dims=list(map(int, dmp_decoder_hidden_dims)),
            student_activation=student_act_name, 
            quantizer_type=dmp_quantizer_type,
            code_num=dmp_code_num,
            levels=list(map(int, dmp_levels)),
            num_quants=dmp_num_quants,
        )
        self.dmp.load_prior(prior_path, map_location="cpu", strict=False)

        # --- infer branch sizes from loaded prior (like PriorWrapper does) ---
        self.branch_sizes = self._infer_branch_sizes_from_dmp(self.dmp, n_action_tokens)
        assert len(self.branch_sizes) > 0, "branch_sizes must be non-empty"
        self.actor_heads = nn.ModuleList([nn.Linear(int(actor_hidden_dims[-1]), int(n)) for n in self.branch_sizes])

        # cache proprio slices per group
        self._proprio_slices = proprio_slices
        self._proprio_keys = tuple(slice_cfg.dmp_proprio_keys)
        assert len(self._proprio_keys) == len(self._proprio_slices)

        self.ppo_flat_normalizer = ppo_flat_normalizer if ppo_flat_normalizer is not None else nn.Identity()

        if prior_obs_normalizer is None or prior_action_normalizer is None:
            ckpt_obs_norm, ckpt_act_norm = self._load_prior_normalizers_from_checkpoint(prior_path)
        else:
            ckpt_obs_norm, ckpt_act_norm = None, None

        self.prior_obs_normalizer = prior_obs_normalizer if prior_obs_normalizer is not None else ckpt_obs_norm
        self.prior_action_normalizer = prior_action_normalizer if prior_action_normalizer is not None else ckpt_act_norm

    # ---- slicing (NO dict) ----

    def _slice_2d(self, obs: torch.Tensor, key: str) -> torch.Tensor:
        s, e = self.slice_cfg.get(key)
        return obs[:, s:e]

    def _slice_points_3d(self, obs: torch.Tensor, key: str) -> torch.Tensor:
        s, e = self.slice_cfg.get(key)
        B = int(obs.shape[0])
        N = int(self.slice_cfg.points_num)
        C = int(self.slice_cfg.points_ch)
        flat = obs[:, s:e]
        assert flat.shape[1] == N * C, f"{key} slice dim mismatch: got {flat.shape[1]}, expected {N*C}"
        return flat.reshape(B, N, C)

    def _slice_actor_feat(self, obs: torch.Tensor) -> torch.Tensor:
        parts = []
        for (s, e) in self.slice_cfg.actor_feat_slices():
            parts.append(obs[:, s:e])
        return torch.cat(parts, dim=-1)
    
    def _slice_proprio_per_group(self, obs: torch.Tensor) -> List[torch.Tensor]:
        props: List[torch.Tensor] = []
        HISTORY = 5
        B = int(obs.shape[0])

        for (key, (s, e)) in zip(self._proprio_keys, self._proprio_slices):
            x = obs[:, s:e]  # raw history-packed tensor
            assert x.ndim == 2 and x.shape[0] == B, f"{key}: expected [B,D], got {tuple(x.shape)}"
            D = int(x.shape[1])

            if key == "proprio":
                # expected 475 (215+215+15+15+15)
                assert D == (215 + 215 + 15 + 15 + 15), f"{key}: unexpected dim {D}"

                jp = x[:, 0:215]
                jv = x[:, 215:430]
                bl = x[:, 430:445]
                ba = x[:, 445:460]
                pg = x[:, 460:475]

                jp_latest = jp[:, -43:]
                jv_latest = jv[:, -43:]
                bl_latest = bl[:, -3:]
                ba_latest = ba[:, -3:]
                pg_latest = pg[:, -3:]

                reduced = torch.cat([jp_latest, jv_latest, bl_latest, ba_latest, pg_latest], dim=1)
                assert reduced.shape[1] == 95  # 43+43+3+3+3

            elif key == "proprio_body":
                # expected 335 (145+145+15+15+15)
                assert D == (145 + 145 + 15 + 15 + 15), f"{key}: unexpected dim {D}"

                jp = x[:, 0:145]
                jv = x[:, 145:290]
                bl = x[:, 290:305]
                ba = x[:, 305:320]
                pg = x[:, 320:335]

                assert jp.shape[1] % HISTORY == 0 and jp.shape[1] // HISTORY == 29
                assert jv.shape[1] % HISTORY == 0 and jv.shape[1] // HISTORY == 29
                assert bl.shape[1] % HISTORY == 0 and bl.shape[1] // HISTORY == 3
                assert ba.shape[1] % HISTORY == 0 and ba.shape[1] // HISTORY == 3
                assert pg.shape[1] % HISTORY == 0 and pg.shape[1] // HISTORY == 3

                jp_latest = jp[:, -29:]
                jv_latest = jv[:, -29:]
                bl_latest = bl[:, -3:]
                ba_latest = ba[:, -3:]
                pg_latest = pg[:, -3:]

                reduced = torch.cat([jp_latest, jv_latest, bl_latest, ba_latest, pg_latest], dim=1)
                assert reduced.shape[1] == 67  # 29+29+3+3+3

            elif key == "proprio_hand":
                # expected 140 (70+70)
                assert D == (70 + 70), f"{key}: unexpected dim {D}"

                jp = x[:, 0:70]
                jv = x[:, 70:140]

                assert jp.shape[1] % HISTORY == 0 and jp.shape[1] // HISTORY == 14
                assert jv.shape[1] % HISTORY == 0 and jv.shape[1] // HISTORY == 14

                reduced = torch.cat([jp[:, -14:], jv[:, -14:]], dim=1)
                assert reduced.shape[1] == 28

            elif key in ("proprio_lhand", "proprio_rhand"):
                # expected 70 (35+35)
                assert D == (35 + 35), f"{key}: unexpected dim {D}"

                jp = x[:, 0:35]
                jv = x[:, 35:70]

                assert jp.shape[1] % HISTORY == 0 and jp.shape[1] // HISTORY == 7
                assert jv.shape[1] % HISTORY == 0 and jv.shape[1] // HISTORY == 7

                reduced = torch.cat([jp[:, -7:], jv[:, -7:]], dim=1)
                assert reduced.shape[1] == 14

            else:
                raise KeyError(f"Unknown proprio key: {key}")

            props.append(reduced)

        return props

    # ---- discrete -> dmp indices mapping placeholder ----
    def _map_discrete_to_dmp_indices(self, discrete_actions: torch.Tensor) -> torch.Tensor:
        B = int(discrete_actions.shape[0])
        G = int(self.dmp.num_groups)

        if self.dmp.quantizer_type == "FSQ":
            assert discrete_actions.shape[1] == G, f"FSQ expects num_branches==G, got {discrete_actions.shape[1]}"
            return discrete_actions.long()

        Q = int(self.dmp.num_quants)
        n_tok = 1
        assert 1 <= n_tok <= Q
        assert discrete_actions.shape[1] == G * n_tok, (
            f"Residual expects num_branches==G*n_action_tokens, got {discrete_actions.shape[1]} vs {G*n_tok}"
        )

        # 학습 convention: g0_l0, g1_l0, ..., g(G-1)_l0, g0_l1, ...
        toks = discrete_actions.view(B, n_tok, G).permute(0, 2, 1).contiguous()  # [B,G,n_tok]

        idx = torch.zeros((B, G, Q), device=toks.device, dtype=torch.long)
        idx[:, :, :n_tok] = toks
        return idx
    
    @staticmethod
    def _load_prior_policy_cfg(prior_path: str, prior_cfg: dict | None) -> dict:
        if prior_cfg is not None:
            assert isinstance(prior_cfg, dict)
            return prior_cfg

        prior_dir = os.path.dirname(prior_path)
        cfg_path = os.path.join(prior_dir, "params", "agent.yaml")
        assert os.path.isfile(cfg_path), f"agent.yaml not found at: {cfg_path}"

        cfg_all = yaml.load(open(cfg_path, "r"), Loader=yaml.FullLoader)
        assert "policy" in cfg_all, f"'policy' missing in {cfg_path}"
        pol = cfg_all["policy"]
        assert isinstance(pol, dict), f"policy cfg must be dict, got {type(pol)}"
        return pol

    @torch.inference_mode()
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        assert obs.ndim == 2 and obs.shape[1] == self.obs_dim

        # 1) PPO용 입력만 따로 정규화해서 discrete stage에 사용
        obs_ppo = self.ppo_flat_normalizer(obs)

        pts = self._slice_points_3d(obs_ppo, self.slice_cfg.points_key)
        cmd_pts = self._slice_points_3d(obs_ppo, self.slice_cfg.command_points_key)

        emb_pts = self.dp3_points(pts)
        emb_cmd_pts = self.dp3_command_points(cmd_pts)

        feat = self._slice_actor_feat(obs_ppo)
        actor_in = torch.cat([emb_pts, emb_cmd_pts, feat], dim=-1)

        h = self.actor_torso(actor_in)

        branch_actions = []
        for head in self.actor_heads:
            logits = head(h)
            a = torch.argmax(logits, dim=-1) if self.greedy_discrete else Categorical(logits=logits).sample()
            branch_actions.append(a)
        discrete_actions = torch.stack(branch_actions, dim=-1).long()

        dmp_indices = self._map_discrete_to_dmp_indices(discrete_actions)

        # 2) prior는 RAW obs에서 proprio slice/reduce 후 prior_obs_normalizer 적용
        proprio_per_group = self._slice_proprio_per_group(obs)  # raw 기반

        if self.prior_obs_normalizer is not None:
            assert hasattr(self.prior_obs_normalizer, "normalizer"), "prior_obs_normalizer must have .normalizer"
            normed = []
            for k, x in zip(self._proprio_keys, proprio_per_group):
                assert k in self.prior_obs_normalizer.normalizer, f"prior_obs_normalizer missing key '{k}'"
                normed.append(self.prior_obs_normalizer.normalizer[k](x))
            proprio_per_group = normed

        cont_action = self.dmp.act_inference_with_token_indices_no_dict(
            proprio_per_group=proprio_per_group,
            indices=dmp_indices,
        )

        # 3) prior action denorm도 원래 경로대로 맞춰준다
        if self.prior_action_normalizer is not None:
            cont_action = self.prior_action_normalizer.inverse(cont_action)

        assert cont_action.shape == (obs.shape[0], self.action_dim)
        return cont_action

    @staticmethod
    def _infer_branch_sizes_from_dmp(dmp: DmpPolicy, n_action_tokens: int) -> List[int]:
        assert n_action_tokens >= 1

        # wholebody prior (single quantizer)
        if hasattr(dmp, "whole_quantizer"):
            q = dmp.whole_quantizer
            K = int(getattr(q, "codebook_size", getattr(q, "codebook_sizes", [None])[0]))
            assert K is not None

            if "Residual" in dmp.quantizer_type:
                return [K] * int(n_action_tokens)
            return [K]  # FSQ etc.

        # group-mode
        G = int(dmp.num_groups)
        out: List[int] = []
        for gid in range(G):
            q = dmp.group_quantizers[gid]
            K = int(getattr(q, "codebook_size", getattr(q, "codebook_sizes", [None])[0]))
            assert K is not None
            if "Residual" in dmp.quantizer_type:
                out.extend([K] * int(n_action_tokens))
            else:
                out.append(K)
        return out

    @staticmethod
    def _build_dict_empirical_normalizer_from_state_dict(state_dict: Mapping[str, torch.Tensor]) -> nn.Module:
        # Build module with .normalizer[key] = EmpiricalNormalization(...)
        shapes: Dict[str, Tuple[int, ...]] = {}
        for k, v in state_dict.items():
            parts = k.split(".")
            assert len(parts) >= 3, f"Unexpected normalizer key format: {k}"
            obs_key, state_type = parts[-2], parts[-1]
            if state_type == "_mean":
                shapes[obs_key] = tuple(v.shape[1:])

        assert len(shapes) > 0, f"Could not infer dict-normalizer shapes from keys={list(state_dict.keys())[:10]}"

        class _DictEmpiricalNormalizer(nn.Module):
            def __init__(self, shape: Dict[str, Tuple[int, ...]], until: int = 0):
                super().__init__()
                self.normalizer = nn.ModuleDict({k: EmpiricalNormalization(shape=shape[k], until=until) for k in shape})

            def forward(self, obs_dict: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
                out = {}
                for k, v in obs_dict.items():
                    out[k] = self.normalizer[k](v) if k in self.normalizer else v
                return out

        norm = _DictEmpiricalNormalizer(shape=shapes, until=0)
        norm.load_state_dict(state_dict, strict=False)
        norm.eval()
        return norm

    @staticmethod
    def _load_prior_normalizers_from_checkpoint(prior_path: str) -> Tuple[nn.Module | None, nn.Module | None]:
        ckpt = torch.load(prior_path, map_location="cpu")

        prior_obs_norm = None
        if "obs_norm_state_dict" in ckpt:
            s = ckpt["obs_norm_state_dict"]
            # scalar obs normalizer case: {'_mean', '_var', ...}
            if "_mean" in s:
                prior_obs_norm = EmpiricalNormalization(shape=tuple(s["_mean"].shape[1:]), until=0)
                prior_obs_norm.load_state_dict(s)
                prior_obs_norm.eval()
            else:
                prior_obs_norm = PriorWrapperPolicyActor._build_dict_empirical_normalizer_from_state_dict(s)

        prior_act_norm = None
        if "action_norm_state_dict" in ckpt:
            s = ckpt["action_norm_state_dict"]
            assert "_mean" in s, "action_norm_state_dict is expected to be scalar EmpiricalNormalization-style"
            prior_act_norm = EmpiricalNormalization(shape=tuple(s["_mean"].shape[1:]), until=0)
            prior_act_norm.load_state_dict(s)
            prior_act_norm.eval()
            assert hasattr(prior_act_norm, "inverse"), "prior_action_normalizer must implement inverse(x)"

        return prior_obs_norm, prior_act_norm


    def load_discrete_from_ppo(self, ppo_policy: nn.Module) -> None:
        # ppo_policy is DiscreteActorCriticWithDP3Enc
        assert hasattr(ppo_policy, "actor_torso"), "ppo_policy must have .actor_torso"
        assert hasattr(ppo_policy, "actor_heads"), "ppo_policy must have .actor_heads"
        assert hasattr(ppo_policy, "actor_pcd_encoders"), "ppo_policy must have .actor_pcd_encoders"

        # ---- DP3 encoders ----
        assert "points" in ppo_policy.actor_pcd_encoders, "ppo missing actor_pcd_encoders['points']"
        assert "command_points" in ppo_policy.actor_pcd_encoders, "ppo missing actor_pcd_encoders['command_points']"

        self.dp3_points.load_state_dict(ppo_policy.actor_pcd_encoders["points"].state_dict(), strict=True)
        self.dp3_command_points.load_state_dict(
            ppo_policy.actor_pcd_encoders["command_points"].state_dict(), strict=True
        )

        # ---- torso ----
        self.actor_torso.load_state_dict(ppo_policy.actor_torso.state_dict(), strict=True)

        # ---- heads ----
        assert len(self.actor_heads) == len(ppo_policy.actor_heads), \
            f"head count mismatch: export={len(self.actor_heads)} ppo={len(ppo_policy.actor_heads)}"

        for i in range(len(self.actor_heads)):
            assert self.actor_heads[i].out_features == ppo_policy.actor_heads[i].out_features, \
                f"head[{i}] out_features mismatch: export={self.actor_heads[i].out_features} ppo={ppo_policy.actor_heads[i].out_features}"
            self.actor_heads[i].load_state_dict(ppo_policy.actor_heads[i].state_dict(), strict=True)

class PriorWrapperPolicy(nn.Module):
    """
    Wrapper that exposes `.actor` as nn.Sequential so _OnnxPolicyExporter can do:
        obs = torch.zeros(1, self.actor[0].in_features)
        actions = self.actor(obs)
    """
    is_recurrent = False

    def __init__(
        self,
        obs_dim: int,
        actor_core: nn.Module,
    ):
        super().__init__()
        self.actor = nn.Sequential(
            IdentityWithInFeatures(int(obs_dim)),
            actor_core,
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)
