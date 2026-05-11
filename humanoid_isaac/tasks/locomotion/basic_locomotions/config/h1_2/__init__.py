import gymnasium as gym

from . import agents, h1_2_basic_locomotions_env_cfg

##
# Register Gym environments.
##
# 환경 이름과 대응되는 EnvCfg
env_cfgs = {
    "Run": h1_2_basic_locomotions_env_cfg.H12RunEnvCfg,
    "Walk": h1_2_basic_locomotions_env_cfg.H12WalkEnvCfg,
    "Stand": h1_2_basic_locomotions_env_cfg.H12StandEnvCfg,
    "Slide": h1_2_basic_locomotions_env_cfg.H12SlideEnvCfg,
    "Stair": h1_2_basic_locomotions_env_cfg.H12StairEnvCfg,
    "Crawl": h1_2_basic_locomotions_env_cfg.H12CrawlEnvCfg,
    "Hurdle": h1_2_basic_locomotions_env_cfg.H12HurdleEnvCfg,
    "Jump": h1_2_basic_locomotions_env_cfg.H12JumpEnvCfg
}

# Prior 종류와 대응되는 RunnerCfg entry
runner_cfgs = {
    "": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    "-PulsePrior": f"{agents.__name__}.rsl_rl_pulseprior_cfg:PulsePriorRunnerCfg",
    "-PulseVQPrior": f"{agents.__name__}.rsl_rl_pulsevqprior_cfg:PulseVQPriorRunnerCfg",
    # "-PulseMSVQPrior": f"{agents.__name__}.rsl_rl_pulsevqprior_cfg:PulseMSVQPriorRunnerCfg",
    "-PltPrior": f"{agents.__name__}.rsl_rl_pltprior_cfg:PLTPriorRunnerCfg",
}

for env_name, env_cfg in env_cfgs.items():
    for suffix, runner_entry in runner_cfgs.items():
        gym.register(
            id=f"{env_name}-H12{suffix}-v0",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": env_cfg,
                "rsl_rl_cfg_entry_point": runner_entry,
            },
        )