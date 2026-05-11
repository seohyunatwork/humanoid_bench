import gymnasium as gym
import os
from rsl_rl.modules import ActorCritic
from humanoid_isaac.rsl_rl.pulse import CVAEStudentTeacher, VQPolicy, DmpPolicy, DmpCvaePolicy
from humanoid_isaac.rsl_rl.plt import PLTStudentTeacher
from humanoid_isaac.rsl_rl.moe import ActorCriticMoE
import torch
import torch.nn as nn
from isaaclab.envs.utils.spaces import spec_to_gym_space
from collections import OrderedDict
from humanoid_isaac.rsl_rl.custom_runner import DictEmpiricalNormalizer
from rsl_rl.modules import EmpiricalNormalization
from tensordict import TensorDict
from easydict import EasyDict

def load_normalizer_dict(normalizer_state_dict):
    if '_mean' in normalizer_state_dict:
        normalizer = EmpiricalNormalization(shape=tuple(normalizer_state_dict['_mean'].shape[1:]), until=0)
    else:
        # dict obs
        shape = {}
        for key, state_dict in normalizer_state_dict.items():
            obs_key, state_type = key.split('.')[-2:]
            if state_type == '_mean':
                shape[obs_key] = tuple(state_dict.shape[1:])
        normalizer = DictEmpiricalNormalizer(shape=shape, until=0)
        
    normalizer.load_state_dict(normalizer_state_dict)
    normalizer.eval()
    return normalizer

class PriorWrapper(gym.Wrapper):
    def __init__(self, 
                 env, 
                 prior_path: str, 
                 prior_cfg: str | None = None,
                 n_action_tokens: int = 1, # number of action tokens to use among pretrained RVQ layers.
                 use_teacher: bool=False,
                 skip_prior: bool=False,
                 ):
        super().__init__(env)
        self.cfg = self.env.unwrapped.cfg
        self.num_envs = self.env.num_envs
        
        self.num_obs = {}
        self.num_base_obs = {}
        self.device = self.env.unwrapped.device
        self.use_teacher = use_teacher
        self.skip_prior = skip_prior

        if hasattr(self.env.unwrapped, "observation_manager"):
            obs_space = self.env.unwrapped.observation_manager.group_obs_dim
        else:
            obs_space = self.env.unwrapped.single_observation_space
            
        self.obs_keys = [key for key in obs_space.keys() if "base" not in key]
        self.base_obs_keys = [key for key in obs_space.keys() if "base" in key]
        
        for obs_key in self.obs_keys:
            self.num_obs[obs_key] = tuple(obs_space[obs_key])

        for base_obs_key in self.base_obs_keys:
            # for residual
            self.num_base_obs[base_obs_key] = tuple(obs_space[base_obs_key])
            
        action_dim = self.env.action_space.shape[-1]

        if prior_cfg is None:
            import yaml
            prior_cfg_path = os.path.join(os.path.dirname(prior_path), 'params', 'agent.yaml')
            prior_cfg = yaml.load(open(prior_cfg_path, "r"), Loader=yaml.FullLoader)['policy']
            print(f"Loaded prior cfg from {prior_cfg_path}")

        prior_cls = prior_cfg.pop('class_name')
        self.prior_cls = prior_cls

        self.n_action_tokens = n_action_tokens
        self.proprio_key = 'proprio'
        for base_key in self.base_obs_keys:
            if 'base_proprio' == base_key:
                self.proprio_key = 'base_proprio'
            elif 'base_proprio' in base_key:
                if type(self.proprio_key) != list:
                    self.proprio_key = [base_key]
                else:
                    self.proprio_key.append(base_key)
        
        # self.proprio_key = 'proprio' if 'base_proprio' not in self.base_obs_keys else 'base_proprio'
        self.flatten_obs = self.env.unwrapped.cfg.flatten_obs
        if prior_cls == "CVAEStudentTeacher":
            self.num_prior_obs = self.num_obs[self.proprio_key] if len(self.base_obs_keys)==0 else self.num_base_obs[self.proprio_key]
            # for downstream, use same proprio
            if len(self.base_obs_keys) == 0:
                if (type(self.num_prior_obs)==tuple and self.num_prior_obs[0]==475):
                    prior_actor_obs_shape = {'proprio': (self.num_prior_obs[0]//5,), 'task': (0,)}
                else:
                    prior_actor_obs_shape = {'proprio': self.num_prior_obs, 'task': (0,)}
            else:
                prior_actor_obs_shape = {base_key.replace('base_', ''): shape for base_key, shape in self.num_base_obs.items()}
                
            self.prior_actor : CVAEStudentTeacher = eval(prior_cls)(
                # {'proprio': self.num_base_obs['proprio'], 'task': 0},
                # {'proprio': self.num_prior_obs, 'task': (0,)},
                prior_actor_obs_shape,
                0,
                action_dim,
                **prior_cfg
            )
            self.num_actions = self.prior_actor.E
            self._action_space= spec_to_gym_space(self.num_actions)
            
        elif prior_cls == "PLTStudentTeacher":
            self.num_prior_obs = self.num_obs[self.proprio_key] if len(self.base_obs_keys)==0 else self.num_base_obs[self.proprio_key]
            if len(self.base_obs_keys) == 0:
                if (type(self.num_prior_obs)==tuple and self.num_prior_obs[0]==475):
                    prior_actor_obs_shape = {'proprio': (self.num_prior_obs[0]//5,), 'task': (0,)}
                else:
                    prior_actor_obs_shape = {'proprio': self.num_prior_obs, 'task': (0,)}
            else:
                prior_actor_obs_shape = {base_key.replace('base_', ''): shape for base_key, shape in self.num_base_obs.items()}

            self.prior_actor : PLTStudentTeacher = eval(prior_cls)(
                prior_actor_obs_shape,
                0,
                action_dim,
                **prior_cfg
            )
            self.num_actions = [{q.codebook_sizes[0]} for q in self.prior_actor.quantizers] * n_action_tokens
            self._action_space= spec_to_gym_space(self.num_actions)
            
        elif prior_cls == "VQPolicy":
            self.num_prior_obs = self.num_obs[self.proprio_key] if len(self.base_obs_keys)==0 else self.num_base_obs[self.proprio_key]
            if len(self.base_obs_keys) == 0:
                prior_actor_obs_shape = {'proprio': self.num_prior_obs, 'task': (0,)}
            else:
                prior_actor_obs_shape = {base_key.replace('base_', ''): shape for base_key, shape in self.num_base_obs.items()}
            self.prior_actor: VQPolicy = eval(prior_cls)(
                # {'proprio': self.num_base_obs['proprio'], 'task': 0},
                prior_actor_obs_shape,
                0,
                action_dim,
                **prior_cfg
            )
            self.num_actions = [{self.prior_actor.quantizer.codebook_sizes[:self.prior_actor.prior_layers][0]}] * n_action_tokens
            self._action_space= spec_to_gym_space(self.num_actions)     
            
            if hasattr(self.prior_actor, 'action_horizon'):
                self.action_horizon = self.prior_actor.action_horizon
                self.chunk_step = torch.zeros(self.num_envs, dtype=torch.int, device=self.device)
                self.chunk_start = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
                self.current_chunk_actions = torch.zeros(
                    self.num_envs, self.action_horizon, action_dim, device=self.device
                )
            
        elif prior_cls in ["ActorCritic", "ActorCriticMoE"]:
            try:
                prior_env_cfg_path = os.path.join(os.path.dirname(prior_path), 'params', 'env.yaml')
                prior_env_cfg = EasyDict(yaml.load(open(prior_env_cfg_path, "r"), Loader=yaml.UnsafeLoader))
                prior_action_joint_names = prior_env_cfg.actions.joint_pos.joint_names
                model_action_joint_names = self.env.unwrapped.action_manager.get_term('joint_pos')._joint_names
                self.prior_action_ids = list(range(len(prior_action_joint_names)))
            except:
                print('Prior dimension not found. Using all action dimensions.')
                self.prior_action_ids = list(range(action_dim))

            if hasattr(self.env.unwrapped, "action_manager"):
                self.num_actions = self.env.unwrapped.action_manager.total_action_dim
            else:
                self.num_actions = gym.spaces.flatdim(self.env.unwrapped.single_action_space)
            self.num_prior_obs = sum(list(val[0] for val in self.num_base_obs.values()))
            self.prior_actor: ActorCritic | ActorCriticMoE = eval(prior_cls)(
                self.num_prior_obs,
                0,
                len(self.prior_action_ids),
                **prior_cfg
            )
            self.proprio_key = 'base_proprio'
        elif prior_cls in ["DmpPolicy"]:
            if 'base_proprio_body' in self.base_obs_keys:
                assert type(self.proprio_key) == list
                self.num_prior_obs = {proprio_key : self.num_base_obs[proprio_key] for proprio_key in self.base_obs_keys}
                prior_actor_obs_shape = {base_key.replace('base_', ''): shape for base_key, shape in self.num_base_obs.items()}
            else:

                self.proprio_key = [key for key in self.obs_keys if key.startswith('proprio')]
                get_hist_length = lambda key: ( 1 if (v := getattr(getattr(self.unwrapped.observation_manager.cfg, key), "history_length")) is None else v )
                self.num_prior_obs = {proprio_key : (self.num_obs[proprio_key][0]//get_hist_length(proprio_key),) for proprio_key in self.proprio_key}
                prior_actor_obs_shape = self.num_prior_obs.copy()
                
                for base_key, shape in self.num_base_obs.items():
                    prior_actor_obs_shape[base_key.replace('base_', '')] = shape

            self.prior_actor: DmpPolicy = eval(prior_cls)(
                prior_actor_obs_shape,
                0,
                action_dim,
                **prior_cfg
            )

            self.is_wholebody = bool(getattr(self.prior_actor, "wholebody", False))

            if self.is_wholebody:
                # wholebody는 "단일 quantizer"의 codebook size 하나로 MultiDiscrete를 구성해야 함
                quant = self.prior_actor.whole_quantizer

                if 'Residual' in self.prior_actor.quantizer_type:
                    self.num_actions = [{quant.codebook_size}] * n_action_tokens
                else:
                    self.num_actions = [{quant.codebook_size}]
                self.default_data_idx = torch.ones(self.num_envs, dtype=torch.long, device=self.device) # This means using encoder based on manipulation data type.
                self._action_space = spec_to_gym_space(self.num_actions)

            else:
                G = self.prior_actor.num_groups
                self.num_actions = []
                for gid in range(G):
                    uid = self.prior_actor.gid_to_uid[gid]
                    K = self.prior_actor.group_quantizers[uid].codebook_size
                    self.num_actions.extend([{K}] * n_action_tokens)   # 필요하면 *Q까지 포함

                # self.num_actions = [{quantizer.codebook_size} for quantizer in self.prior_actor.group_quantizers] * n_action_tokens
                self.default_data_idx = torch.ones(self.num_envs, dtype=torch.long, device=self.device) # This means using encoder based on manipulation data type.
                # convention : group1 layer1 / group2 layer 1/ group1 layer 2 ...
                self._action_space= spec_to_gym_space(self.num_actions)     

        elif prior_cls in ["DmpCvaePolicy"]:
            assert type(self.proprio_key) == list, "DmpCvaePolicy expects part-wise proprio keys (list)."

            # part-wise proprio obs shapes: base_obs_keys 기반으로 구성
            prior_actor_obs_shape = {base_key.replace('base_', ''): shape
                                     for base_key, shape in self.num_base_obs.items()}

            self.prior_actor: DmpCvaePolicy = eval(prior_cls)(
                prior_actor_obs_shape,
                0,
                action_dim,
                **prior_cfg
            )

            # === action space 설정(연속 latent residual) ===
            # DmpCvaePolicy가 각 파트 latent dim을 제공해야 함.
            # 아래 중 하나는 반드시 존재하도록 정책 클래스를 맞추는 걸 권장:
            #  - self.prior_actor.latent_dims: List[int] (len = num_groups or num_parts)
            #  - self.prior_actor.group_latent_dims: List[int]
            latent_dims = None
            latent_dims = list(self.prior_actor.latent_dims)

            self.part_latent_dims = latent_dims
            self.total_latent_dim = int(sum(self.part_latent_dims))

            self.num_actions = self.total_latent_dim
            self._action_space = spec_to_gym_space(self.num_actions)

            self.default_data_idx = torch.ones(self.num_envs, dtype=torch.long, device=self.device)

        else:
            raise NotImplementedError
        
        if 'action_group_cfg' in prior_cfg:
            self.action_group_cfg = prior_cfg['action_group_cfg']
        
        prior_state_dict = torch.load(prior_path)
        
        if hasattr(self.prior_actor, 'load_prior'):
            self.prior_actor.load_prior(prior_path)
        else:
            assert "ActorCritic" in prior_cls
            prior_state_dict = torch.load(prior_path)
            self.prior_actor.load_state_dict(OrderedDict({
                k: v for k, v in prior_state_dict['model_state_dict'].items()
                if 'actor' in k
            }), strict=False)

        self.prior_actor.to(self.device)
        
        # freeze prior actor
        self.prior_actor.eval()
        for p in self.prior_actor.parameters():
            p.requires_grad = False

        if 'obs_norm_state_dict' in prior_state_dict:
            self.prior_obs_normalizer = load_normalizer_dict(
                prior_state_dict['obs_norm_state_dict']
            ).to(self.device)
        else:
            self.prior_obs_normalizer = None
        
        if 'action_norm_state_dict' in prior_state_dict:
            self.prior_action_normalizer = load_normalizer_dict(
                prior_state_dict['action_norm_state_dict']
            ).to(self.device)
        else:
            self.prior_action_normalizer = None

    def infer_encoder(self, encoder_obs_dict):
        if self.prior_obs_normalizer is not None:
            encoder_obs_dict = self.prior_obs_normalizer(encoder_obs_dict)
        
        if self.prior_cls == "CVAEStudentTeacher":
            with torch.no_grad():
                mean_action, log_var, sampled_action = self.prior_actor.encode(encoder_obs_dict)
            return mean_action
        
        elif self.prior_cls in ["PLTStudentTeacher", "VQPolicy"]:
            with torch.no_grad():
                _ = self.prior_actor.encode(encoder_obs_dict)
            if self.n_action_tokens>1:
                raise NotImplementedError
            return self.prior_actor.enc_indices[:, 0 ]
        
        elif self.prior_cls == "DmpPolicy":
            with torch.no_grad():
                _ = self.prior_actor.encode(encoder_obs_dict, data_type_idx=self.default_data_idx)

            if getattr(self.prior_actor, "wholebody", False):
                # enc_indices: [ (N,Q) ] 형태
                idx = self.prior_actor.enc_indices[0]
                assert torch.is_tensor(idx), "wholebody enc_indices[0] must be a Tensor"
                return idx  # (N, Q)

            # ---- 기존 group-decoupled 로직 유지 ----
            if 'Residual' in self.prior_actor.quantizer_type:
                return torch.stack(self.prior_actor.enc_indices, dim=1)[:, :, :self.n_action_tokens]
            return torch.stack(self.prior_actor.enc_indices, dim=1)

        elif self.prior_cls == "DmpCvaePolicy":
            with torch.no_grad():
                # encode는 (mu, logvar, z)를 반환
                mu, _, _ = self.prior_actor.encode(
                    encoder_obs_dict,
                    masks=None,
                    data_type_idx=self.default_data_idx,
                )

            # wholebody: mu is Tensor (N,E)
            if torch.is_tensor(mu):
                assert mu.dim() == 2, f"Expected mu (N,E), got {tuple(mu.shape)}"
                return mu

            # group-decoupled: mu is list/tuple of (N,E), length=num_groups
            assert isinstance(mu, (list, tuple)) and len(mu) > 0, f"Unexpected mu type: {type(mu)}"
            assert all(torch.is_tensor(t) and t.dim() == 2 for t in mu), "All group mus must be (N,E)"
            return torch.cat(list(mu), dim=-1)

        else:
            raise NotImplementedError
    
    def act_inference_from_encoder(self, encoder_obs_dict):
        latent_action = self.infer_encoder(encoder_obs_dict)
        prior_obs = encoder_obs_dict[self.proprio_key]
        
        if self.prior_obs_normalizer is not None:
            # assert type(self.prior_obs_normalizer) == DictEmpiricalNormalizer
            prior_obs = self.prior_obs_normalizer.normalizer[self.proprio_key](prior_obs)
        
        if self.prior_cls == "CVAEStudentTeacher":
            with torch.no_grad():
                out_action = self.prior_actor.decode(prior_obs, latent_action)
        
        elif self.prior_cls in ["VQPolicy", "PLTStudentTeacher"]:
            with torch.no_grad():
                out_action = self.prior_actor.act_inference_with_token_indices(prior_obs, latent_action)
    
        else:
            raise NotImplementedError
        
        if self.prior_action_normalizer is not None:
            out_action = self.prior_action_normalizer.inverse(out_action)

        return out_action
    
    def replace_flatten_obs(self, obs):
        obs_out = dict(obs)  # shallow copy: 키 추가로 원본 오염 방지
        if self.flatten_obs:
            obs_flatten = torch.cat([v for k, v in obs.items() if k != 'policy'], dim=-1)
            obs_out['policy'] = obs_flatten
        return obs_out
    
    def get_observations(self):
        if hasattr(self.env.unwrapped, "observation_manager"):
            obs_dict = self.env.unwrapped.observation_manager.compute()
        else:
            obs_dict = self.env.unwrapped._get_observations()
            
        return self.replace_flatten_obs(obs_dict)
    
    def convert_action(self, prior_obs, action):
        info = {}
        if self.prior_cls == "CVAEStudentTeacher":
            # info["prior_obs"] = prior_obs.clone()
            if len(self.base_obs_keys)>0:
                proprio_key = self.proprio_key.replace('base_', '')
            else:
                proprio_key = self.proprio_key
            prior_obs = self.prior_obs_normalizer.normalizer[proprio_key](prior_obs)
            
            z_mu, z_logvar = self.prior_actor.compute_prior(prior_obs)
            # action = z_mu
            # print("No RL!")
            latent_action = z_mu + action
            # latent_action = z_mu
            # latent_action = z_mu
            # action_z = z_mu + action_z
            
            # print ("no prior!")
            # print("zmu", abs(z_mu).float().mean().item())
            out_action = self.prior_actor.decode(prior_obs, latent_action)
            if self.prior_action_normalizer is not None:
                out_action = self.prior_action_normalizer.inverse(out_action)
            
            
        elif self.prior_cls in ["PLTStudentTeacher", "VQPolicy"]:
            # info["prior_obs"] = prior_obs.clone()
            if hasattr(self, 'action_horizon'):
                if self.chunk_start.any():
                    if len(self.base_obs_keys)>0:
                        proprio_key = self.proprio_key.replace('base_', '')
                    else:
                        proprio_key = self.proprio_key
                    prior_obs = self.prior_obs_normalizer.normalizer[proprio_key](prior_obs)
                        
                    obs_sub = prior_obs[self.chunk_start]
                    act_sub = action[self.chunk_start]  
                    
                    chunk_flat = self.prior_actor.act_inference_with_token_indices(
                        obs_sub, act_sub.clone()
                    )
                    
                    # (B, H, action_dim)로 reshape
                    B = chunk_flat.shape[0]
                    chunk_sub = chunk_flat.view(B, self.action_horizon, -1)

                    if self.prior_action_normalizer is not None:
                        chunk_sub = chunk_sub.reshape(-1, chunk_sub.shape[-1])
                        chunk_sub = self.prior_action_normalizer.inverse(chunk_sub)
                        chunk_sub = chunk_sub.view(B, self.action_horizon, -1)

                    # env별 current_chunk_actions에 저장
                    self.current_chunk_actions[self.chunk_start] = chunk_sub
                    # 새 chunk 시작이므로 step index 0에서 시작
                    self.chunk_step[self.chunk_start] = 0

                idx = self.chunk_step.clamp(max=self.action_horizon - 1)
                batch_idx = torch.arange(self.num_envs, device=self.device)
                out_action = self.current_chunk_actions[batch_idx, idx, :]
                info["chunk_start"]=self.chunk_start.clone()
            
            else:
                if self.prior_obs_normalizer is not None:
                    # assert type(self.prior_obs_normalizer) == DictEmpiricalNormalizer
                    if len(self.base_obs_keys)>0:
                        proprio_key = self.proprio_key.replace('base_', '')
                    else:
                        proprio_key = self.proprio_key
                    prior_obs = self.prior_obs_normalizer.normalizer[proprio_key](prior_obs)
                # if self.prior_cls == "PLTStudentTeacher":
                #     action = action.reshape(self.num_envs, -1, self.n_action_tokens).clone()
                out_action = self.prior_actor.act_inference_with_token_indices(prior_obs, action.clone())
                if self.prior_action_normalizer is not None:
                    out_action = self.prior_action_normalizer.inverse(out_action)

        elif self.prior_cls == "DmpPolicy":
            if self.prior_obs_normalizer is not None:
                normalized_prior_obs = {}
                for base_key in self.proprio_key:
                    proprio_key = base_key.replace('base_','')
                    normalized_prior_obs[proprio_key] = self.prior_obs_normalizer.normalizer[proprio_key](prior_obs[base_key])
                prior_obs = normalized_prior_obs

            if getattr(self.prior_actor, "wholebody", False):
                # action: (N, Q) indices
                out_action = self.prior_actor.act_inference_with_token_indices(prior_obs, action.clone())
            else:
                # action: (N, G*L) 형태로 들어오면 (N,G,L)로 reshape해서 전달
                out_action = self.prior_actor.act_inference_with_token_indices(
                    prior_obs,
                    action.clone().reshape(self.num_envs, -1, self.n_action_tokens)
                )

            if self.prior_action_normalizer is not None:
                out_action = self.prior_action_normalizer.inverse(out_action)

        elif self.prior_cls in ["ActorCritic", "ActorCriticMoE"]:
            if self.prior_obs_normalizer is not None:
                prior_obs = self.prior_obs_normalizer(prior_obs)

            # (N, len(prior_action_ids))  prior가 예측한 부분 action
            base_action_sub = self.prior_actor.act_inference(prior_obs)

            # (N, action_dim) full action으로 확장
            action_dim = self.env.action_space.shape[-1]
            base_action_full = torch.zeros(self.num_envs, action_dim, device=self.device, dtype=base_action_sub.dtype)
            base_action_full[:, self.prior_action_ids] = base_action_sub

            # residual 합성
            out_action = action + base_action_full

            if self.use_teacher:
                print("Using teacher action!")
                out_action = base_action_full
            
            # action = base_actio[n

        elif self.prior_cls == "DmpCvaePolicy":
            assert isinstance(prior_obs, dict), "DmpCvaePolicy expects dict prior_obs."

            # 1) base_ 제거 + (선택) normalizer 적용
            if self.prior_obs_normalizer is not None:
                part_obs = {}
                for base_key in self.proprio_key:
                    part_key = base_key.replace("base_", "")
                    part_obs[part_key] = self.prior_obs_normalizer.normalizer[part_key](prior_obs[base_key])
            else:
                part_obs = {bk.replace("base_", ""): prior_obs[bk] for bk in self.proprio_key}

            # 2) prior mean 얻기
            mu, _ = self.prior_actor.compute_prior(part_obs)

            # 3) mu shape/type에 따라 residual 합성
            if torch.is_tensor(mu):
                # wholebody: mu (N,E), action residual도 (N,E) 이어야 함
                assert mu.dim() == 2, f"Expected mu (N,E), got {tuple(mu.shape)}"
                assert action.shape == mu.shape, f"Residual shape {tuple(action.shape)} must match mu {tuple(mu.shape)}"
                z = mu + action
                out_action = self.prior_actor.decode(part_obs, z)

            else:
                # group-decoupled: mu list[(N,E)] * G, action residual (N, G*E)
                assert isinstance(mu, (list, tuple)) and len(mu) > 0, f"Unexpected mu type: {type(mu)}"
                assert all(torch.is_tensor(t) and t.dim() == 2 for t in mu), "All group mus must be (N,E)"

                splits = self.prior_actor.latent_dims  # e.g. [E]*G
                assert len(splits) == len(mu), f"latent_dims len {len(splits)} != mu groups {len(mu)}"
                total = int(sum(splits))
                assert action.shape[-1] == total, f"Expected residual dim {total}, got {action.shape[-1]}"

                residual_list = list(torch.split(action, splits, dim=-1))
                assert len(residual_list) == len(mu)
                z_list = [m + r for m, r in zip(mu, residual_list)]
                out_action = self.prior_actor.decode(part_obs, z_list)

            # 4) action denorm
            if self.prior_action_normalizer is not None:
                out_action = self.prior_action_normalizer.inverse(out_action)

        else:
            raise NotImplementedError
        
        return out_action, info
    
    def get_base_observations(self):
        if (self.prior_cls != 'DmpPolicy' or 'base_proprio_body' in self.base_obs_keys) or (type(self.num_prior_obs)==tuple and self.num_prior_obs[0]==475):
            if hasattr(self.env.unwrapped, "observation_manager"):
                obs_dict = self.env.unwrapped.observation_manager.compute()
            else:
                obs_dict = self.env.unwrapped._get_observations()
            
            return TensorDict({key.replace('base_',''): obs.clone() for key, obs in obs_dict.items() if key in self.base_obs_keys})

        else:
            obs_dict = self.env.unwrapped.observation_manager.compute()
            base_dict = TensorDict({key.replace('base_',''): obs.clone() for key, obs in obs_dict.items() if key in self.base_obs_keys})
            extracted_proprio = self.extract_proprio(obs_dict)
            base_dict.update(extracted_proprio)
            return base_dict
        
    def step(self, action):
        if self.skip_prior:
            out_action = action
            info = {}
        else:
            if hasattr(self.env.unwrapped, "observation_manager"):
                obs_dict = self.env.unwrapped.observation_manager.compute()
            else:
                obs_dict = self.env.unwrapped._get_observations()

            if self.prior_cls in ["PLTStudentTeacher", "VQPolicy", "CVAEStudentTeacher"]:
                if (type(self.num_prior_obs)==tuple and self.num_prior_obs[0]==475):
                    prior_obs = self.extract_proprio(obs_dict)['proprio']
                else:
                    prior_obs = obs_dict[self.proprio_key]
                
            elif self.prior_cls in ["ActorCritic", "ActorCriticMoE"]:
                prior_obs = torch.cat([obs for key, obs in obs_dict.items() if 'base' in key], dim=-1)
            elif self.prior_cls in ["DmpPolicy", "DmpCvaePolicy"]:
                if 'base_proprio_body' in self.base_obs_keys:
                    prior_obs = {key : obs_dict[key]  for key in self.proprio_key}
                else:
                    prior_obs = self.extract_proprio(obs_dict)
                
            else:
                raise KeyError(f"{prior_obs} not defined")

            with torch.no_grad():
                out_action, info = self.convert_action(prior_obs, action)

        obs, reward, terminated, truncated, extras =  self.env.step(out_action)
        info.update(extras)

        if hasattr(self, 'action_horizon'):
            self.chunk_step += 1
            finished_chunk = self.chunk_step >= self.action_horizon
            need_new_chunk = finished_chunk | terminated | truncated

            self.chunk_start = need_new_chunk
            self.chunk_step[need_new_chunk] = 0
        
        return self.replace_flatten_obs(obs), reward, terminated, truncated, info
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        if hasattr(self, "action_horizon"):
            self.chunk_step.zero_()
            self.chunk_start[:] = True
            self.current_chunk_actions.zero_()
            info["chunk_start"] = self.chunk_start.clone()
            
        return self.replace_flatten_obs(obs), info
    
    def extract_proprio(self, obs_dict):
        base_dict = {}
        get_hist_length = lambda key: (
            1 if (v := getattr(getattr(self.unwrapped.observation_manager.cfg, key), "history_length")) is None
            else v
        )
        prorio_keys = self.proprio_key if type(self.proprio_key)==list else [self.proprio_key]
        for proprio_key in prorio_keys:
            x = obs_dict[proprio_key]  # (N, D) where each sub-block may contain history
            assert x.dim() == 2, f"{proprio_key}: expected 2D tensor, got shape={tuple(x.shape)}"

            N, D = x.shape
            hist_length = get_hist_length(proprio_key)

            if hist_length == 1:
                base_dict[proprio_key] = x
                continue

            if proprio_key == 'proprio':
                # per-step dims: joint_pos 43, joint_vel 43, lin_vel 3, ang_vel 3, gravity 3
                jp_dim, jv_dim, bl_dim, ba_dim, pg_dim = 43, 43, 3, 3, 3
                end_jp = jp_dim * hist_length
                end_jv = end_jp + jv_dim * hist_length
                end_bl = end_jv + bl_dim * hist_length
                end_ba = end_bl + ba_dim * hist_length

                jp = x[:, 0:end_jp]
                jv = x[:, end_jp:end_jv]
                bl = x[:, end_jv:end_bl]
                ba = x[:, end_bl:end_ba]
                pg = x[:, end_ba:]

                base_dict[proprio_key] = torch.cat(
                    [jp[:, -jp_dim:], jv[:, -jv_dim:], bl[:, -bl_dim:], ba[:, -ba_dim:], pg[:, -pg_dim:]], dim=1
                )

            elif proprio_key == 'proprio_body':
                # per-step dims: joint_pos 29, joint_vel 29, lin_vel 3, ang_vel 3, gravity 3
                jp_dim, jv_dim, bl_dim, ba_dim, pg_dim = 29, 29, 3, 3, 3
                assert D == (jp_dim + jv_dim + bl_dim + ba_dim + pg_dim) * hist_length, \
                    f"{proprio_key}: unexpected dim {D}"

                end_jp = jp_dim * hist_length
                end_jv = end_jp + jv_dim * hist_length
                end_bl = end_jv + bl_dim * hist_length
                end_ba = end_bl + ba_dim * hist_length

                jp = x[:, 0:end_jp]
                jv = x[:, end_jp:end_jv]
                bl = x[:, end_jv:end_bl]
                ba = x[:, end_bl:end_ba]
                pg = x[:, end_ba:]

                base_dict[proprio_key] = torch.cat(
                    [jp[:, -jp_dim:], jv[:, -jv_dim:], bl[:, -bl_dim:], ba[:, -ba_dim:], pg[:, -pg_dim:]], dim=1
                )

            elif proprio_key == 'proprio_hand':
                # per-step dims: joint_pos 14, joint_vel 14
                jp_dim = jv_dim = 14
                assert D == (jp_dim + jv_dim) * hist_length, f"{proprio_key}: unexpected dim {D}"

                jp = x[:, 0:jp_dim * hist_length]
                jv = x[:, jp_dim * hist_length:]

                base_dict[proprio_key] = torch.cat([jp[:, -jp_dim:], jv[:, -jv_dim:]], dim=1)

            elif proprio_key in ['proprio_lhand', 'proprio_rhand']:
                # per-step dims: joint_pos 7, joint_vel 7
                jp_dim = jv_dim = 7
                assert D == (jp_dim + jv_dim) * hist_length, f"{proprio_key}: unexpected dim {D}"

                jp = x[:, 0:jp_dim * hist_length]
                jv = x[:, jp_dim * hist_length:]

                base_dict[proprio_key] = torch.cat([jp[:, -jp_dim:], jv[:, -jv_dim:]], dim=1)

            else:
                raise KeyError(f"Unknown proprio_key: {proprio_key}")
        return base_dict