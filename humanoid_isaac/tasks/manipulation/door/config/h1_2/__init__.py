import gymnasium as gym

from . import h1_2_door_env_cfg

H12DoorEnvCfg = h1_2_door_env_cfg.H12DoorEnvCfg

gym.register(
    id="Door-H12-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": h1_2_door_env_cfg.H12DoorEnvCfg,
        "rsl_rl_cfg_entry_point": (
            "humanoid_isaac.tasks.manipulation.door.config.g1.agents.rsl_rl_ppo_cfg:PPORunnerCfg"
        ),
    },
)
