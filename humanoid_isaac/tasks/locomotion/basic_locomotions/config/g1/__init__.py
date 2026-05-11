import gymnasium as gym

from . import agents, g1_basic_locomotions_env_cfg

##
# Register Gym environments.
##

env_cfgs = {
    "Run": g1_basic_locomotions_env_cfg.G1RunEnvCfg,
    "Walk": g1_basic_locomotions_env_cfg.G1WalkEnvCfg,
    "Stand": g1_basic_locomotions_env_cfg.G1StandEnvCfg,
    "Slide": g1_basic_locomotions_env_cfg.G1SlideEnvCfg,
    "Stair": g1_basic_locomotions_env_cfg.G1StairEnvCfg,
    "Crawl": g1_basic_locomotions_env_cfg.G1CrawlEnvCfg,
    "Hurdle": g1_basic_locomotions_env_cfg.G1HurdleEnvCfg,
    "Jump": g1_basic_locomotions_env_cfg.G1JumpEnvCfg
}

runner_cfgs = {
    "": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
}

for env_name, env_cfg in env_cfgs.items():
    for suffix, runner_entry in runner_cfgs.items():
        gym.register(
            id=f"{env_name}-G1{suffix}-v0",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": env_cfg,
                "rsl_rl_cfg_entry_point": runner_entry,
            },
        )