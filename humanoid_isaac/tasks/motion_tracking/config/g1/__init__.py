import gymnasium as gym

from . import agents, g1_track_env_cfg


gym.register(
    id="Tracking-Obj-G1-DMP-BodyHand-ComPCD-DR-longcommand-final-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_track_env_cfg.G1TrackingWithObjectDMPComPCDLongCommandBodyHandDRFinalEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_dmp_cfg:DMPRunnerCfg",
    },
)

gym.register(
    id="Tracking-Obj-G1-DMP-BodyHand-ComPCD-DR-longcommand-final-cam-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_track_env_cfg.G1TrackingWithObjectDMPComPCDLongCommandBodyHandDRFinalCamEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_dmp_cfg:DMPRunnerCfg",
    },
)

gym.register(
    id="Tracking-Obj-G1-DMP-BodyHand-ComPCD-DR-longcommand-final-distill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_track_env_cfg.G1TrackingWithObjectDMPComPCDLongCommandBodyHandDRFinalDistillEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_dmp_cfg:DMPRunnerCfg",
    },
)
