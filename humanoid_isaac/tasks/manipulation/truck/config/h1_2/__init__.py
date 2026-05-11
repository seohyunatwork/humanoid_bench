import gymnasium as gym

from . import h1_2_truck_env_cfg

H12TruckEnvCfg = h1_2_truck_env_cfg.H12TruckEnvCfg

gym.register(
    id="Truck-H12-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": h1_2_truck_env_cfg.H12TruckEnvCfg,
        "rsl_rl_cfg_entry_point": (
            "humanoid_isaac.tasks.manipulation.truck.config.g1.agents.rsl_rl_ppo_cfg:PPORunnerCfg"
        ),
    },
)
