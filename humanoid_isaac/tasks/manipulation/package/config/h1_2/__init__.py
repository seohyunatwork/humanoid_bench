import gymnasium as gym

from . import h1_2_package_env_cfg

H12PackageEnvCfg = h1_2_package_env_cfg.H12PackageEnvCfg

gym.register(
    id="Package-H12-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": h1_2_package_env_cfg.H12PackageEnvCfg,
        "rsl_rl_cfg_entry_point": (
            "humanoid_isaac.tasks.manipulation.package.config.g1.agents.rsl_rl_ppo_cfg:PPORunnerCfg"
        ),
    },
)
