import gymnasium as gym

from . import agents, h1_2_push_env_cfg

##
# Register Gym environments.
##

# TODO more straightforward import
gym.register(
    id="Push-H12-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": h1_2_push_env_cfg.H12PushEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)