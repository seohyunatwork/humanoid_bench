import gymnasium as gym

from . import agents, g1_door_env_cfg

##
# Register Gym environments.
##

# TODO more straightforward import
gym.register(
    id="Door-G1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_door_env_cfg.G1DoorEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)
