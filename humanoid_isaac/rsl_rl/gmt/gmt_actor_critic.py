import torch
import torch.nn as nn
import math
from torch.distributions import Normal
from rsl_rl.utils import resolve_nn_activation

# ---- 유틸: MLP 그대로 사용 ----
def mlp(in_dim: int, hidden_dims: list[int], out_dim: int, activation: nn.Module) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = in_dim
    for h in hidden_dims:
        layers += [nn.Linear(last, h), activation]
        last = h
    layers += [nn.Linear(last, out_dim)]
    return nn.Sequential(*layers)

class SoftRouter(nn.Module):
    def __init__(self, in_dim: int, num_experts: int, activation: nn.Module, router_hidden_dims: list[int] | None = None):
        super().__init__()
        self.num_experts = num_experts
        self.net = nn.Linear(in_dim, num_experts) if not router_hidden_dims else mlp(in_dim, router_hidden_dims, num_experts, activation)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(x), dim=-1)

class BigSoftMoE(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: list[int], out_dim: int, num_experts: int,
                 activation: nn.Module, router_hidden_dims: list[int] | None = None, bias: bool = True):
        super().__init__()
        assert len(hidden_dims) >= 1
        self.E = num_experts
        self.act = activation
        self.router = SoftRouter(in_dim, num_experts, activation, router_hidden_dims)
        layer_dims = [in_dim] + hidden_dims + [out_dim]
        self.W = nn.ParameterList()
        self.b = nn.ParameterList() if bias else None
        for li in range(len(layer_dims) - 1):
            din, dout = layer_dims[li], layer_dims[li + 1]
            W_li = nn.Parameter(torch.empty(self.E, dout, din))
            nn.init.kaiming_uniform_(W_li, a=math.sqrt(5))
            self.W.append(W_li)
            if bias:
                self.b.append(nn.Parameter(torch.zeros(self.E, dout)))

    def _layer_forward(self, h: torch.Tensor, W: torch.Tensor, b: torch.Tensor | None) -> torch.Tensor:
        """
        W: (E, D_out, D_in)
        h: (B, D_in)   -> y: (E, B, D_out)   # 첫 레이어
           (E, B, D_in)-> y: (E, B, D_out)   # 그 다음 레이어들
        """
        if h.dim() == 2:
            # 첫 레이어: 입력 복제 없이 브로드캐스트로 처리
            y = torch.einsum('edi,bi->ebd', W, h)
        elif h.dim() == 3:
            # 이후 레이어: 이미 (E, B, D_in)
            y = torch.einsum('edi,ebi->ebd', W, h)
        else:
            raise ValueError(f"Unexpected input ndim {h.dim()} for MoE layer")
        if b is not None:
            y = y + b[:, None, :]
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, Din = x.shape
        w_be = self.router(x)  # (B, E)

        h = x  # (B, Din)
        L = len(self.W)
        for li in range(L):
            h = self._layer_forward(h, self.W[li], (self.b[li] if self.b is not None else None))
            if li < L - 1:
                h = self.act(h)   # h: (E, B, D)

        # h: (E, B, D_out) -> (B, E, D_out)
        y_e_b_d = h.transpose(0, 1)
        y = torch.sum(w_be.unsqueeze(-1) * y_e_b_d, dim=1)  # (B, D_out)
        return y

class AttentionPool1D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.q = nn.Linear(ch, 1, bias=False)
    def forward(self, h: torch.Tensor):        # h: (B, C, T)
        t = h.transpose(1, 2)                  # (B, T, C)
        w = self.q(t).squeeze(-1).softmax(-1)  # (B, T)
        z = (t * w.unsqueeze(-1)).sum(dim=1)   # (B, C)
        return z

class ChannelLayerNorm1d(nn.Module):
    def __init__(self, ch: int, eps: float = 1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(ch, eps=eps)
    def forward(self, x):                      # x: (B, C, T)
        return self.ln(x.transpose(1, 2)).transpose(1, 2)

class TemporalEncoder(nn.Module):
    def __init__(self, in_channels: int, latent_dim: int = 128, k: int = 7):
        super().__init__()
        assert k % 2 == 1
        self.in_ch = in_channels
        self.conv = nn.Conv1d(in_channels, 128, kernel_size=k, stride=1, padding=k//2, bias=False)
        self.act  = nn.ReLU(inplace=True)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(128, latent_dim)

        nn.init.kaiming_normal_(self.conv.weight, nonlinearity="relu")

    def _to_bht(self, x):
        # x: (B,T,H) or (B,H,T) -> (B,H,T)
        return x if x.dim()==3 and x.shape[1]==self.in_ch else x.transpose(1,2)

    def forward(self, x, mask=None):
        x = self._to_bht(x)            # (B,H,T)
        h = self.act(self.conv(x))     # (B,128,T)
        if (mask is not None) and (mask.dim()==2):
            # mask: (B,T) -> 가중 평균 풀링 (선택)
            m = mask[:, None, :].float()
            z = (h * m).sum(-1) / (m.sum(-1).clamp_min(1.0))
        else:
            z = self.pool(h).squeeze(-1)  # (B,128)
        return self.head(z)              # (B,latent_dim)
    
# ---- Actor-Critic with GMT-style command latent ----
class ActorCriticGMT(nn.Module):
    is_recurrent = False

    def __init__(
        self,
        num_actor_obs,                  # int or dict(proprio:int, task:int, command:(T,H))
        num_critic_obs,                 # int or dict(proprio:int, task:int, command:(T,H))  ← critic도 동일 처리
        num_actions: int,
        actor_hidden_dims: list[int] = [256, 256, 256],
        critic_hidden_dims: list[int] = [256, 256, 256],
        command_latent_dim: int = 128,
        activation: str = "elu",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",  # "scalar" or "log"
        # MoE params
        num_experts: int = 4,
        use_moe_actor: bool = True,
        use_moe_critic: bool = False,
        router_hidden_dims: list[int] = [],
        actor_router_hidden_dims: list[int] | None = None,
        critic_router_hidden_dims: list[int] | None = None,
        **kwargs,
    ):
        if kwargs:
            print("ActorCriticGMT.__init__ got unexpected arguments (ignored): " + str([k for k in kwargs.keys()]))
        super().__init__()

        act = resolve_nn_activation(activation)
        actor_rhd = tuple(router_hidden_dims if actor_router_hidden_dims is None else actor_router_hidden_dims)
        critic_rhd = tuple(router_hidden_dims if critic_router_hidden_dims is None else critic_router_hidden_dims)

        # ---- 입력 차원/인코더 구성: actor ----
        self.actor_uses_command = isinstance(num_actor_obs, dict) and ("command" in num_actor_obs)
        if self.actor_uses_command:
            a_prop = int(num_actor_obs["proprio"][0])
            a_task = int(num_actor_obs["task"][0])
            a_T, a_H = tuple(num_actor_obs["command"])
            if command_latent_dim > 0:
                self.cmd_enc_actor = TemporalEncoder(in_channels=a_H, latent_dim=command_latent_dim)
            else:
                self.actor_uses_command = False
            actor_in_dim = a_prop + a_task + command_latent_dim
        else:
            actor_in_dim = int(num_actor_obs)

        # ---- 입력 차원/인코더 구성: critic ----
        self.critic_uses_command = isinstance(num_critic_obs, dict) and ("command" in num_critic_obs)
        if self.critic_uses_command:
            c_prop = int(num_critic_obs["proprio"][0])
            c_task = int(num_critic_obs["task"][0])
            c_T, c_H = tuple(num_critic_obs["command"])
            if command_latent_dim > 0:
                self.cmd_enc_critic = TemporalEncoder(in_channels=c_H, latent_dim=command_latent_dim)
            else:
                self.critic_uses_command = False
            critic_in_dim = c_prop + c_task + command_latent_dim
        else:
            critic_in_dim = int(num_critic_obs)

        # === Actor ===
        if use_moe_actor:
            self.actor = BigSoftMoE(
                in_dim=actor_in_dim,
                hidden_dims=list(actor_hidden_dims),
                out_dim=num_actions,
                num_experts=num_experts,
                activation=act,
                router_hidden_dims=list(actor_rhd),
            )
        else:
            self.actor = mlp(actor_in_dim, actor_hidden_dims, num_actions, act)

        # === Critic ===
        if use_moe_critic:
            self.critic = BigSoftMoE(
                in_dim=critic_in_dim,
                hidden_dims=list(critic_hidden_dims),
                out_dim=1,
                num_experts=num_experts,
                activation=act,
                router_hidden_dims=list(critic_rhd),
            )
        else:
            self.critic = mlp(critic_in_dim, critic_hidden_dims, 1, act)

        print(f"Actor: {'BigSoftMoE' if use_moe_actor else 'MLP'} (in_dim={actor_in_dim})")
        print(f"Critic: {'BigSoftMoE' if use_moe_critic else 'MLP'} (in_dim={critic_in_dim})")

        # === Action noise ===
        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown std type: {self.noise_std_type}")

        self.distribution = None
        Normal.set_default_validate_args(False)

        # 전체 파라미터 수
        total_params = sum(p.numel() for p in self.parameters())
        print(f"Total parameters: {total_params:,}")

        # 학습 가능한 파라미터 수만
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Trainable parameters: {trainable_params:,}")

        # 레이어별 요약
        for name, p in self.named_parameters():
            print(f"{name:60s} {tuple(p.shape)} {p.numel():,}")

    # ---- helpers: concat actor/critic inputs ----
    def _concat_actor(self, obs):
        if torch.is_tensor(obs):
            return obs
        # dict expected: {'proprio': (B, P), 'task': (B, T), 'command': (B, t_len, H) or (B, H, t_len)}
        x_list = [obs["proprio"], obs["task"]]
        if self.actor_uses_command:
            z = self.cmd_enc_actor(obs["command"])  # (B, latent)
            x_list.append(z)
        return torch.cat(x_list, dim=-1)

    def _concat_critic(self, obs):
        if torch.is_tensor(obs):
            return obs
        x_list = [obs["proprio"], obs["task"]]
        if self.critic_uses_command:
            z = self.cmd_enc_critic(obs["command"])
            x_list.append(z)
        return torch.cat(x_list, dim=-1)

    # ---- API ----
    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observations):
        x = self._concat_actor(observations)  # (B, Din)
        mean = self.actor(x)
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        else:
            log_std_clamped = self.log_std.clamp(-20., 2.)
            std = log_std_clamped.exp().expand_as(mean)
        self.distribution = Normal(mean, std)

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions: torch.Tensor):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        x = self._concat_actor(observations)
        return self.actor(x)

    def evaluate(self, critic_observations, **kwargs):
        x = self._concat_critic(critic_observations)
        return self.critic(x)

    def load_state_dict(self, state_dict, strict=True):
        super().load_state_dict(state_dict, strict=strict)
        return True
