"""Package containing task implementations for various robotic environments."""

from isaaclab_tasks.utils import import_packages

##
# Register Gym environments.
##


# The blacklist is used to prevent importing configs from sub-packages
_BLACKLIST_PKGS = ["utils"]
# Import all configs in this package
import_packages(__name__, _BLACKLIST_PKGS)


# # # Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# # # All rights reserved.
# # #
# # # SPDX-License-Identifier: BSD-3-Clause

# # """Package containing task implementations for the extension."""

# # ##
# # # Register Gym environments.
# # ##

# # from isaaclab_tasks.utils import import_packages

# # # The blacklist is used to prevent importing configs from sub-packages
# # _BLACKLIST_PKGS = ["utils", ".mdp"]
# # # Import all configs in this package
# # import_packages(__name__, _BLACKLIST_PKGS)

# # Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# # All rights reserved.
# #
# # SPDX-License-Identifier: BSD-3-Clause

# import gymnasium as gym

# from .locomotion import walk
# from .manipulation import truck

# ##
# # Register Gym environments.
# ##

# gym.register(
#     id="h1-hand-walk-v0",
#     entry_point=f"{walk.__name__}.h1_walk_env:H1WalkEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": f"{walk.__name__}.h1_walk_env_cfg:H1WalkEnvCfg",
#         "rl_games_cfg_entry_point": f"{walk.agents.__name__}:rl_games_ppo_cfg.yaml",
#         "rsl_rl_cfg_entry_point": f"{walk.agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
#         "rsl_rl_pulseprior_cfg_entry_point": f"{walk.agents.__name__}.rsl_rl_pulseprior_cfg:PulsePriorRunnerCfg",
#         "skrl_amp_cfg_entry_point": f"{walk.agents.__name__}:skrl_amp_cfg.yaml",
#         "skrl_cfg_entry_point": f"{walk.agents.__name__}:skrl_ppo_cfg.yaml",
#         "sb3_cfg_entry_point": f"{walk.agents.__name__}:sb3_ppo_cfg.yaml",
#     },
# )

# gym.register(
#     id="h1-hand-truck-v0",
#     entry_point=f"{truck.__name__}.h1_truck_env:H1TruckEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": f"{truck.__name__}.h1_truck_env_cfg:H1TruckEnvCfg",
#         "rl_games_cfg_entry_point": f"{truck.agents.__name__}:rl_games_ppo_cfg.yaml",
#         "rsl_rl_cfg_entry_point": f"{truck.agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
#         "rsl_rl_pulseprior_cfg_entry_point": f"{truck.agents.__name__}.rsl_rl_pulseprior_cfg:PulsePriorRunnerCfg",
#         "skrl_amp_cfg_entry_point": f"{truck.agents.__name__}:skrl_amp_cfg.yaml",
#         "skrl_cfg_entry_point": f"{truck.agents.__name__}:skrl_ppo_cfg.yaml",
#         "sb3_cfg_entry_point": f"{truck.agents.__name__}:sb3_ppo_cfg.yaml",
#     },
# )

# gym.register(
#     id="h1-hand-test-v0",
#     entry_point=f"{truck.__name__}.h1_test_env:H1TestEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": f"{truck.__name__}.h1_test_env_cfg:H1TestEnvCfg",
#         "rl_games_cfg_entry_point": f"{truck.agents.__name__}:rl_games_ppo_cfg.yaml",
#         "rsl_rl_cfg_entry_point": f"{truck.agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
#         "skrl_amp_cfg_entry_point": f"{truck.agents.__name__}:skrl_amp_cfg.yaml",
#         "skrl_cfg_entry_point": f"{truck.agents.__name__}:skrl_ppo_cfg.yaml",
#         "sb3_cfg_entry_point": f"{truck.agents.__name__}:sb3_ppo_cfg.yaml",
#     },
# )