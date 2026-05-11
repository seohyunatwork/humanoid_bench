# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg, PhysxCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.actuators import ActuatorNetMLPCfg, DCMotorCfg, ImplicitActuatorCfg
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG  # isort: skip
from isaaclab.sensors import TiledCameraCfg
import os
from typing import Optional
from isaaclab.actuators import IdealPDActuatorCfg, DelayedPDActuatorCfg
from humanoid_isaac.isaac_utils.parsers import _resolve_indices, _add_xml_joints, _parse_pattern

# from neural_wbc.neural_wbc.core import NeuralWBCModes
from isaaclab.envs.common import ViewerCfg
from humanoid_isaac.robots.h1 import H1_HAND_CFG, H1_HAND_SIMPLE_CFG

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
import humanoid_isaac.tasks.base.mdp as mdp
from .base_observations_cfg import ProprioObsCfg, PrivilegedObsCfg, TaskObsCfg

@configclass
class HumanoidSceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.85))
        # visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.85))
        # visual_material=sim_utils.MdlFileCfg(
        # #     mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
        # #     project_uvw=True,
        # # ),
    )
    # terrain = AssetBaseCfg(
    #     prim_path="/World/ground", 
    #     spawn=sim_utils.GroundPlaneCfg(
    #         physics_material=sim_utils.RigidBodyMaterialCfg(
    #             friction_combine_mode="multiply",
    #             restitution_combine_mode="multiply",
    #             static_friction=1.0,
    #             dynamic_friction=1.0,
    #         ),
    #         color=(0.5, 0.5, 0.85),
    #     ),
    # )
    
    # robots
    robot: ArticulationCfg = MISSING
    # lights

    # contact_forces = ContactSensorCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True, force_threshold=10.0, debug_vis=True
    # )

@configclass
class HumanoidDefaultLightsSceneCfg(HumanoidSceneCfg):
    # used when specific light setting is not needed
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(
            intensity=3000.0,
            angle=34.3
        ),
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=1000.0,
            exposure=0.4,
            texture_format="latlong"),
    )


@configclass
class ActionCfg:
    """Action specifications for the MDP."""
    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], use_default_offset=True)

@configclass
class EventCfg:
    ## For computation convenience.
    cache_ids = EventTerm(
        func=mdp.cache_entity_ids,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "joint_names": MISSING,
            "body_names": MISSING,
            "base_name": MISSING
        },
    )
    # calc_heading_inv = EventTerm(
    #     func=mdp.calc_heading_inv,
    #     mode="interval",
    #     interval_range_s=(0.,0.), # every step
    #     is_global_time=True,
    # )

@configclass
class ResetEventCfg(EventCfg):
    ## For computation convenience.
    reset = EventTerm(
        func=mdp.reset_scene_to_default,
        mode="reset"
    )
    
@configclass
class ObservationCfg:
    """Observation specifications for the MDP."""
    # observation groups
    proprio : ProprioObsCfg = ProprioObsCfg()
    task : TaskObsCfg = TaskObsCfg()
    critic: PrivilegedObsCfg = PrivilegedObsCfg()

@configclass
class RewardCfg:
    pass

@configclass
class TerminationCfg:
    """Termination terms for the MDP."""
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""
    pass

@configclass
class CommandCfg:
    """Command terms for the MDP."""
    pass

@configclass
class ZoomInViewerCfg(ViewerCfg):
    # # eye=(-2., -2, 0.6) # base setup
    # eye=(-2, 2, 0.6)
    # eye=(2, -2, 0.6)
    # eye=(2, 2, 0.6)
    eye=(-1.5, -1.5, 0.3) # for stair...
    # eye=(-10, -10, 1.5),
    # lookat=(0.0, 0.0, 0.5)
    lookat=(0.0, 0.0, 0.3)
    origin_type="asset_root"
    env_index=0
    asset_name="robot"
    resolution=(1080, 1080)
    # resolution=(720, 720)

@configclass
class ZoomOutViewerCfg(ViewerCfg):
    eye=(-5, 0, 1.25)
    # eye=(-10, -10, 1.5),
    lookat=(0.0, 0.0, 1.0)
    origin_type="asset_root"
    env_index=0
    asset_name="robot"
    resolution=(720, 720)

@configclass
class LowViewerCfg(ViewerCfg):
    eye=(-2.5, 0.0, 0.2)
    # eye=(-10, -10, 1.5),
    lookat=(0., 0.0, 0.2)
    origin_type="asset_root"
    env_index=0
    asset_name="robot"
    resolution=(720, 720)

@configclass
class SideViewerCfg(ViewerCfg):
    eye=(0, -2.5, 1.0)
    # eye=(-10, -10, 1.5),
    lookat=(0.5, 0.0, 0.2)
    origin_type="asset_root"
    env_index=0
    asset_name="robot"
    resolution=(720, 720)

@configclass
class FixedTopViewerCfg(ViewerCfg):
    # this is for door only
    eye=(-1.3, 0.0, 0.9)
    # eye=(-10, -10, 1.5),
    lookat=(0., 0.0, 0.95)
    origin_type="env"
    env_index=0
    asset_name="robot"
    resolution=(1080, 1080)

@configclass
class FrontViewerCfg(ViewerCfg):
    eye=(0.0, -2., 0.4)
    # eye=(-10, -10, 1.5),
    lookat=(0., 0.0, 0.2)
    origin_type="asset_root"
    env_index=0
    asset_name="robot"
    resolution=(1080, 1080)
    # resolution=(2160, 2160)

@configclass
class FixedSideViewerCfg(ViewerCfg):
    # for tabletop tasks
    eye=(3.0, 0., 2.0)
    # eye=(-10, -10, 1.5),
    lookat=(1.0, 0.0, 0.6)
    origin_type="env"
    env_index=0
    asset_name="robot"
    resolution=(1080, 1080)
    # resolution=(2160, 2160)

@configclass
class TopViewerCfg(ViewerCfg):
    eye=(0.0, -10., 5.0)
    # eye=(-10, -10, 1.5),
    lookat=(0., 0.0, 1.0)
    origin_type="world"
    resolution=(1440, 1440)

@configclass
class FrontObjectViewerCfg(ViewerCfg):
    # eye=(0.0, -1., 0.3)
    eye=(0.0, -2.5, 0.6)
    # eye=(-10, -10, 1.5),
    lookat=(0., 0.0, 0.2)
    origin_type="asset_root"
    env_index=0
    asset_name="object"
    resolution=(720, 720)


@configclass
class BaseEnvCfg(ManagerBasedRLEnvCfg):
    scene: HumanoidSceneCfg = HumanoidDefaultLightsSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationCfg = ObservationCfg()
    actions: ActionCfg = ActionCfg()
    commands: CommandCfg = CommandCfg()
    rewards: RewardCfg = RewardCfg()
    terminations: TerminationCfg = TerminationCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    eval_mode: bool = False
    
    flatten_obs: bool = True
    episode_length_s = 20.0
    decimation = 4
    viewer : ViewerCfg = ZoomOutViewerCfg()
    
    def __post_init__(self):
        self.sim.dt = 0.005
        self.sim.physx.gpu_max_rigid_patch_count = 4096 * 4096
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        # self.sim.physics_material = self.scene.terrain.spawn.physics_material
        # self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.sim.physx.gpu_max_rigid_patch_count = 4096 * 4096