import gymnasium as gym

from . import agents, g1_push_env_cfg

##
# Register Gym environments.
##

# TODO more straightforward import
gym.register(
    id="Push-G1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_push_env_cfg.G1PushEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="Push-G1-DMP-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_push_env_cfg.G1PushDMPEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_dmp_cfg:DMPRunnerCfg",
    },
)

gym.register(
    id="Push-G1-Distill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_push_env_cfg.G1PushDistillEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_dmp_cfg:DMPRunnerCfg",
    },
)

gym.register(
    id="Push-G1-DMP-cam-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_push_env_cfg.G1PushDMPCamEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_dmp_cfg:DMPRunnerCfg",
    },
)