from __future__ import annotations
from collections.abc import Sequence
from typing import TYPE_CHECKING
import torch
from isaaclab.managers.manager_base import ManagerBase, ManagerTermBase
from isaaclab.managers import RewardManager, RewardTermCfg
from prettytable import PrettyTable
from tensordict import TensorDict

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class SeparateRewardManager(ManagerBase):
    """
    Reward manager that aggregates rewards by *groups* (strictly nested config).
    Intended for multi-critic RL where each reward group feeds a separate critic.
    """
    
    _env: ManagerBasedRLEnv
    """The environment instance."""
    
    def __init__(self, cfg: object, env: ManagerBasedRLEnv):
        """Initialize the reward manager.

        Args:
            cfg: The configuration object or dictionary (``dict[str, dict[str, RewardTermCfg]]``)
            env: The environment instance.
        """
        # create buffers to parse and store terms
        self._group_names: list[str] = []
        self._term_names_by_group: dict[str, list[str]] = {}
        self._term_cfgs_by_group: dict[str, list[RewardTermCfg]] = {}
        self._class_term_cfgs_by_group: dict[str, list[RewardTermCfg]] = {}
        self._group_weights: dict[str, float] = {}
        
        # call the base class constructor (this will parse the terms config)
        super().__init__(cfg, env)
        

        # Episode sums per term: episode_sums[group][term] -> (num_envs,)
        self._episode_sums: dict[str, dict[str, torch.Tensor]] = {}
        for g in self._group_names:
            self._episode_sums[g] = {}
            for t in self._term_names_by_group[g]:
                self._episode_sums[g][t] = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        # Per-group reward buffer: reward_bufs[group] -> (num_envs,)
        self._reward_bufs: dict[str, torch.Tensor] = {
            g: torch.zeros(self.num_envs, dtype=torch.float, device=self.device) for g in self._group_names
        }

        # Per-step raw term values (before *dt), shaped (num_envs, n_terms_in_group)
        self._step_reward_by_group: dict[str, torch.Tensor] = {
            g: torch.zeros((self.num_envs, len(self._term_names_by_group[g])), dtype=torch.float, device=self.device)
            for g in self._group_names
        }

    def __str__(self) -> str:
        """"Returns: A string representation for reward manager."""
        lines = [f"<SeparateRewardManager> contains {len(self._group_names)} groups."]
        for g in self._group_names:
            table = PrettyTable()
            gw = self._group_weights.get(g, 1.0)
            table.title = f"Group: {g}  (group_weight={gw})"
            table.field_names = ["Index", "Name", "Weight"]
            table.align["Name"] = "l"
            table.align["Weight"] = "r"
            for idx, (name, cfg) in enumerate(zip(self._term_names_by_group[g], self._term_cfgs_by_group[g])):
                table.add_row([idx, name, cfg.weight])
            lines.append(table.get_string())
        return "\n".join(lines)

    """
    Properties.
    """
    @property
    def group_weights(self) -> dict[str, float]:
        return self._group_weights

    @property
    def active_groups(self) -> list[str]:
        return self._group_names

    def active_terms(self, group: str) -> list[str]:
        """Return active reward term names for a given group."""
        if group not in self._group_names:
            raise ValueError(f"Group '{group}' not found.")
        return self._term_names_by_group[group]

    """
    Operations.
    """
    
    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        """Return episodic averages and reset accumulators, per group/term.

        Returns keys like: "Episode_Reward/<group>/<term>"
        """
        if env_ids is None:
            env_ids = slice(None)

        extras: dict[str, torch.Tensor] = {}
        for g in self._group_names:
            reward_group = 0.0
            for t in self._term_names_by_group[g]:
                episodic_sum_avg = torch.mean(self._episode_sums[g][t][env_ids])
                # Normalize by episode length in seconds (matches RewardManager convention)
                # extras[f"Episode_Reward/{g}/{t}"] = episodic_sum_avg / self._env.max_episode_length_s
                extras[f"Episode_Reward/{t}"] = episodic_sum_avg / self._env.max_episode_length_s # for compatability
                reward_group += extras[f"Episode_Reward/{t}"]
                # Reset accumulator
                self._episode_sums[g][t][env_ids] = 0.0
            extras[f"Episode_Reward/Group_{g}"] = reward_group

        # Reset class-style terms
        for g in self._group_names:
            for term_cfg in self._class_term_cfgs_by_group[g]:
                term_cfg.func.reset(env_ids=env_ids)

        return extras

    def compute(self, dt: float) -> dict[str, torch.Tensor]:
        """Compute group-wise rewards as dict[group] -> (num_envs,)."""
        # Clear group buffers
        for g in self._group_names:
            self._reward_bufs[g][:] = 0.0

        # Per-term computation
        for g in self._group_names:
            term_names = self._term_names_by_group[g]
            term_cfgs = self._term_cfgs_by_group[g]
            step_mat = self._step_reward_by_group[g]

            for idx, (t_name, t_cfg) in enumerate(zip(term_names, term_cfgs)):
                if t_cfg.weight == 0.0:
                    step_mat[:, idx] = 0.0
                    continue

                # value already shaped (num_envs,)
                value = t_cfg.func(self._env, **t_cfg.params) * t_cfg.weight * dt
                self._reward_bufs[g] += value
                self._episode_sums[g][t_name] += value
                # Store raw (per-step, before *dt) for inspection consistency with RewardManager
                step_mat[:, idx] = value / dt

        return TensorDict({g: buf.clone() for g, buf in self._reward_bufs.items()})

    """
    Operations - Term settings.
    """
    
    def set_term_cfg(self, group: str, term_name: str, cfg: RewardTermCfg):
        """Update config for specific (group, term)."""
        if group not in self._group_names:
            raise ValueError(f"Group '{group}' not found.")
        names = self._term_names_by_group[group]
        if term_name not in names:
            raise ValueError(f"Reward term '{term_name}' not found in group '{group}'.")
        idx = names.index(term_name)
        self._term_cfgs_by_group[group][idx] = cfg

    def get_term_cfg(self, group: str, term_name: str) -> RewardTermCfg:
        """Fetch config for specific (group, term)."""
        if group not in self._group_names:
            raise ValueError(f"Group '{group}' not found.")
        names = self._term_names_by_group[group]
        if term_name not in names:
            raise ValueError(f"Reward term '{term_name}' not found in group '{group}'.")
        idx = names.index(term_name)
        return self._term_cfgs_by_group[group][idx]

    def get_active_iterable_terms(self, env_idx: int) -> Sequence[tuple[str, Sequence[float]]]:
        """Flattened list of ("group.term", [raw_value]) for a single env."""
        items: list[tuple[str, Sequence[float]]] = []
        for g in self._group_names:
            step_mat = self._step_reward_by_group[g]
            for idx, t in enumerate(self._term_names_by_group[g]):
                items.append((f"{g}.{t}", [step_mat[env_idx, idx].cpu().item()]))
        return items

    """
    Helper functions.
    """
    def _get_cfg_item(self, cfg):
        if isinstance(cfg, dict):
            return cfg.items()
        else:
            return cfg.__dict__.items()

    def _prepare_terms(self):
        # check if config is dict already
        cfg_items = self._get_cfg_item(self.cfg)
        # iterate over all the terms
        for group_name, group_reward_cfg in cfg_items:
            # check for non config
            if group_reward_cfg is None:
                continue
            
            self._group_names.append(group_name)
            self._term_names_by_group[group_name] = []
            self._term_cfgs_by_group[group_name] = []
            self._class_term_cfgs_by_group[group_name] = []
            self._group_weights[group_name] = 1.0

            # Second-level: terms within a group
            group_reward_cfg_items = self._get_cfg_item(group_reward_cfg)
            
            for term_name, term_cfg in group_reward_cfg_items:
                if term_cfg is None:
                    continue

                if term_name == "group_weight":
                    try:
                        self._group_weights[group_name] = float(term_cfg)
                    except Exception as e:
                        raise TypeError(
                            f"'{group_name}.{term_name}' must be a scalar (int/float); got {type(term_cfg)}"
                        ) from e
                    continue

                if not isinstance(term_cfg, RewardTermCfg):
                    raise TypeError(
                        f"Configuration for term '{group_name}.{term_name}' must be RewardTermCfg, "
                        f"got: {type(term_cfg)}"
                    )
                if not isinstance(term_cfg.weight, (float, int)):
                    raise TypeError(
                        f"Weight for term '{group_name}.{term_name}' must be float or int, "
                        f"got: {type(term_cfg.weight)}"
                    )

                # Resolve common params (same as RewardManager)
                self._resolve_common_term_cfg(f"{group_name}.{term_name}", term_cfg, min_argc=1)

                # Register
                self._term_names_by_group[group_name].append(term_name)
                self._term_cfgs_by_group[group_name].append(term_cfg)

                # Class-style term?
                if isinstance(term_cfg.func, ManagerTermBase):
                    self._class_term_cfgs_by_group[group_name].append(term_cfg)
