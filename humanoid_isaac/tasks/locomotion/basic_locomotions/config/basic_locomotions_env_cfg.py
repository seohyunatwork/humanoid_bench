from humanoid_isaac.tasks.base import (
    BaseEnvCfg, 
    ResetEventCfg, 
    TerminationCfg, 
    HumanoidDefaultLightsSceneCfg, 
    ObservationCfg,
    TaskObsCfg, 
    PrivilegedObsCfg,
    ZoomInViewerCfg,
    ZoomOutViewerCfg,
    SideViewerCfg,
    LowViewerCfg
)
import humanoid_isaac.tasks.locomotion.basic_locomotions.mdp as mdp
import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
import isaaclab.sim as sim_utils
import os
from isaaclab.terrains import TerrainImporterCfg
from humanoid_isaac.assets import ASSET_DIR

## Rewards

@configclass
class StandMoveReward:
    stand_move = RewTerm(
        func=mdp.stand_move,
        params={"command_name": "fixed_x_vel"},
        weight=1.,
    )
    
@configclass
class StandStillReward:
    stand_still = RewTerm(
        func=mdp.stand_still,
        weight=1.,
    )
    
@configclass
class JumpReward:
    break_height_record = RewTerm(
        func=mdp.break_height_record,
        weight=100.,
    )

@configclass
class StandClimbReward:
    stand_climb = RewTerm(
        func=mdp.stand_climb,
        params={"command_name": "fixed_x_vel"},
        weight=1.,
    )

@configclass
class CrawlReward:
    crawl = RewTerm(
        func=mdp.crawl,
        params={"command_name": "fixed_x_vel"},
        weight=1.,
    )

@configclass
class HurdleReward:
    hurdle = RewTerm(
        func=mdp.hurdle,
        params={"command_name": "fixed_x_vel",
                "sensor_cfg": SceneEntityCfg("barrier_contact_sensors")},
        weight=1.,
    )

## Commands

@configclass
class WalkCommand:
    fixed_x_vel = mdp.UniformWorldVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(1e9, 1e9),
        heading_command=False,
        ranges=mdp.UniformWorldVelocityCommandCfg.Ranges(
            lin_vel_x=(1.0, 1.0),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(0.0, 0.0),
        ),
        # debug_vis=True
    )

@configclass
class RunCommand(WalkCommand):
    def __post_init__(self):
        self.fixed_x_vel.ranges.lin_vel_x=(5., 5.,)


@configclass
class HeightTermination(TerminationCfg):
    fall = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": 0.2}
    )

@configclass
class LeanAngleTermination(TerminationCfg):
    fall = DoneTerm(
        func=mdp.base_leaned,
        params={"angle_threshold": 0.1}
    )

# TODO Fix This!
import torch
def dummyobs(
    env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    return torch.zeros((env.num_envs,1), device=env.device)

@configclass
class DummyTaskObservationCfg(ObservationCfg):
    @configclass
    class DummyTaskObsCfg(TaskObsCfg):
        dummy = ObsTerm(
            func=dummyobs
        )
            

    task = DummyTaskObsCfg()

def max_head_height(
    env, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    head_cfg: dict = {"parent": "torso_link", "offset": [0., 0., 0.5]},
    default_height: float = 1.302# g1 specific
) -> torch.Tensor:
    head_height = mdp.extended_pos(
            env, asset_cfg=asset_cfg, **head_cfg
        )[:,2]
    if not hasattr(env, 'head_height'):
        env.head_height = head_height - default_height
        env.max_head_height = env.head_height.clone()
    # updated in jump reward calculation
    return env.max_head_height.unsqueeze(-1)

@configclass
class JumpObservationCfg(ObservationCfg):
    @configclass
    class JumpTaskObsCfg(TaskObsCfg):
        max_head_height = ObsTerm(
            func=max_head_height
        )
            

    task = JumpTaskObsCfg()

## Scenes

@configclass
class SlideSceneCfg(HumanoidDefaultLightsSceneCfg):
    # TODO make this as rigid body
    slide = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/slide_scene",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[0., 0, 0], rot=[1.0, 0, 0, 0]),
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/scenes/slide.usd",
                                   activate_contact_sensors=False,)
    )

@configclass
class StairSceneCfg(HumanoidDefaultLightsSceneCfg):
    stair = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/stair_scene",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[0., 0, 0], rot=[1.0, 0, 0, 0]),
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/scenes/stair.usd",
                                   activate_contact_sensors=False,)
    )

@configclass
class CrawlSceneCfg(HumanoidDefaultLightsSceneCfg):
    tunnel = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/tunnel",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[0., 0, 0], rot=[1.0, 0, 0, 0]),
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/scenes/crawl_low.usd",
                                   activate_contact_sensors=False,)
    )
    
@configclass
class HurdleSceneCfg(HumanoidDefaultLightsSceneCfg):
    hurdle = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/hurdle",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[0., 0, 0], rot=[1.0, 0, 0, 0]),
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/scenes/hurdle.usd",
                                   activate_contact_sensors=True,)
    )
    barrier_contact_sensors = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/hurdle/.*", 
        history_length=1, 
        track_air_time=False, 
        force_threshold=1.0, 
        debug_vis=True
    )
# envs

@configclass
class StandEnvCfg(BaseEnvCfg):
    viewer = ZoomInViewerCfg()
    rewards = StandStillReward()
    events = ResetEventCfg()
    terminations = HeightTermination()
    observations = DummyTaskObservationCfg() #FIX THIS!!!

@configclass
class WalkEnvCfg(BaseEnvCfg):
    viewer = ZoomInViewerCfg()
    rewards = StandMoveReward()
    events = ResetEventCfg()
    terminations = HeightTermination()
    commands = WalkCommand()
    observations = DummyTaskObservationCfg() #FIX THIS!!!

VELOCITY_RANGE = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.2, 0.2),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
}

POSE_RANGE = {
    "x": (-0.05, 0.05),
    "y": (-0.05, 0.05),
    "z": (-0.01, 0.01),
    "roll": (-0.1, 0.1),
    "pitch": (-0.1, 0.1),
    "yaw": (-0.2, 0.2),
}


@configclass
class RealLocomotionEvents:
    randomize_root_init = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range" : POSE_RANGE,
            "velocity_range" : VELOCITY_RANGE
        }
    )

    randomize_joint_init = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range" : (-0.1, 0.1),
        }
    )

    add_joint_default_pos = EventTerm(
        func=mdp.randomize_joint_default_pos,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "pos_distribution_params": (-0.01, 0.01),
            "operation": "add",
        },
    )
    
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )
    
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="^(?!.*hand).*"),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
        },
    )
    
    physics_material_hand = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_hand_.*"),
            "static_friction_range": (0.5, 1.5),
            "dynamic_friction_range": (0.5, 1.5),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
        },
    )
    
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(1.0, 3.0),
        params={"velocity_range": VELOCITY_RANGE},
    )

@configclass
class RunEnvCfg(BaseEnvCfg):
    viewer = ZoomInViewerCfg()
    rewards = StandMoveReward()
    events = ResetEventCfg()
    terminations = HeightTermination()
    commands = RunCommand()
    observations = DummyTaskObservationCfg() #FIX THIS!!!

@configclass
class JumpEnvCfg(BaseEnvCfg):
    episode_length_s = 5.0
    viewer = ZoomInViewerCfg()
    rewards = JumpReward()
    events = ResetEventCfg()
    terminations = HeightTermination()
    observations = JumpObservationCfg() #FIX THIS!!!

@configclass
class SlideEnvCfg(BaseEnvCfg):
    scene = SlideSceneCfg(num_envs=4096, env_spacing=100)
    viewer = ZoomInViewerCfg()
    rewards = StandClimbReward()
    events = ResetEventCfg()
    terminations = LeanAngleTermination()
    commands = WalkCommand()
    observations = DummyTaskObservationCfg() #FIX THIS!!!
    
@configclass
class StairEnvCfg(BaseEnvCfg):
    scene = StairSceneCfg(num_envs=4096, env_spacing=100)
    viewer = ZoomInViewerCfg()
    rewards = StandClimbReward()
    events = ResetEventCfg()
    terminations = LeanAngleTermination()
    commands = WalkCommand()
    observations = DummyTaskObservationCfg() #FIX THIS!!!


@configclass
class CrawlEnvCfg(BaseEnvCfg):
    scene = CrawlSceneCfg(num_envs=4096, env_spacing=100)
    viewer = LowViewerCfg()
    rewards = CrawlReward()
    events = ResetEventCfg()
    commands = WalkCommand()
    observations = DummyTaskObservationCfg() #FIX THIS!!!
    
@configclass
class HurdleEnvCfg(BaseEnvCfg):
    scene = HurdleSceneCfg(num_envs=4096, env_spacing=100)
    viewer = SideViewerCfg()
    rewards = HurdleReward()
    events = ResetEventCfg()
    terminations = HeightTermination()
    commands = RunCommand()
    observations = DummyTaskObservationCfg() #FIX THIS!!!
    
