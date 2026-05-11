from humanoid_isaac.tasks.base import BaseEnvCfg, EventCfg, TerminationCfg, HumanoidDefaultLightsSceneCfg, ZoomInViewerCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass
import humanoid_isaac.tasks.motion_tracking.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import SceneEntityCfg
from .track_observations_cfg import TrackObservationCfg, TrackSeqObservationCfg, TrackDexObservationCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.assets import AssetBaseCfg
import isaaclab.sim as sim_utils
from isaaclab.envs.common import ViewerCfg
from humanoid_isaac.isaac_utils.multi_critic import make_grouped_rewards_cfg
from humanoid_isaac.tasks.base.mdp.actions import RandomizedJointPositionActionCfg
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
class TrackSceneCfg(HumanoidDefaultLightsSceneCfg):
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", 
        history_length=3, 
        track_air_time=True, 
        force_threshold=10.0, 
        debug_vis=False
        # debug_vis=True
    )

@configclass
class TrackEventCfg(EventCfg):
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(1.0, 3.0),
        params={"velocity_range": VELOCITY_RANGE},
    )
    
@configclass
class TrackCommandCfg:
    """Command specifications for the MDP."""

    motion = mdp.MotionCommandContinuousCfg(
        asset_name="robot",
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=True,
        ## beyondmimic setting
        pose_range={
          "x": (-0.05, 0.05),
          "y": (-0.05, 0.05),
          "z": (-0.01, 0.01),
          "roll": (-0.1, 0.1),
          "pitch": (-0.1, 0.1),
          "yaw": (-0.2, 0.2),
        },
        velocity_range=VELOCITY_RANGE,
        joint_position_range=(-0.1, 0.1),
    )

@configclass
class TrackRewardCfg:
    """Reward terms for the MDP."""
    motion_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp,
        weight=0.5,
        # params={"command_name": "motion", "std": 1.0},
        params={"command_name": "motion", "std": 0.3},
    )
    motion_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp,
        weight=0.5,
        # weight=0.5,
        params={"command_name": "motion", "std": 0.4},
    )
    motion_global_anchor_lin_vel = RewTerm(
        func=mdp.motion_global_anchor_lin_vel_error_exp,
        # weight=0.5,
        weight=1.0,
        params={"command_name": "motion", "std": 1.0},
    )
    motion_global_anchor_ang_vel = RewTerm(
        func=mdp.motion_global_anchor_ang_vel_error_exp,
        weight=1.0,
        # weight=0.5,
        params={"command_name": "motion", "std": 1.57}, # 1.05?
    )
    

    motion_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.3},
    )
    motion_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.4},
    )
    motion_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 1.0},
    )
    motion_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 3.14},
    )
    
    motion_joint_pos = RewTerm(
        func=mdp.motion_joint_pos_error_exp,
        weight=0.2,
        params={"command_name": "motion", "std": 0.52}
    )
    
    motion_joint_vel = RewTerm(
        func=mdp.motion_joint_vel_error_exp,
        weight=0.2,
        params={"command_name": "motion", "std": 3.14}
    )
    
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.5)
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    feet_slip = RewTerm(func=mdp.feet_slip, weight=-0.1)

@configclass
class TrackTerminationCfg(TerminationCfg):

    # anchor_pos = DoneTerm(
    #     func=mdp.bad_anchor_pos_xy,
    #     params={"command_name": "motion",
    #             "scale": 4. # error threshold scale relative to body_pos error
    #             },
    # )
    motion_complete = DoneTerm(
        func=mdp.motion_time_out,
        params={
            "command_name": "motion",
        },
        time_out=True
    )
    
    # # (GMT style; probably)
    body_pos = DoneTerm(
        func=mdp.bad_motion_body_pos,
        params={
            "command_name": "motion",
            "fixed_threshold": 0.
            # "min_step": 50,
        },
    )

@configclass
class TrackEnvCfg(BaseEnvCfg):
    episode_length_s = 1000
    scene = TrackSceneCfg(num_envs=4096, env_spacing=2.5)
    events = TrackEventCfg()
    commands = TrackCommandCfg()
    observations = TrackObservationCfg()
    rewards = TrackRewardCfg()
    terminations = TrackTerminationCfg()

    viewer : ViewerCfg = ZoomInViewerCfg()
    def __post_init__(self):
        super().__post_init__()