from humanoid_isaac.tasks.base import (
    BaseEnvCfg, 
    ResetEventCfg, 
    TerminationCfg, 
    HumanoidSceneCfg,
    HumanoidDefaultLightsSceneCfg,
    ObservationCfg,
    TaskObsCfg, 
    ProprioObsCfg,
    PrivilegedObsCfg,
    FixedTopViewerCfg,
    FixedSideViewerCfg,
)
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass
import humanoid_isaac.tasks.manipulation.push.mdp as mdp
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import CommandTermCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
import isaaclab.sim as sim_utils
import os
from isaaclab.terrains import TerrainImporterCfg
from humanoid_isaac.assets import ASSET_DIR
import math

@configclass
class PushSceneCfg(HumanoidDefaultLightsSceneCfg):
    push = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/push",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0., 0., 0.], rot=[1.0, 0, 0, 0]),
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/scenes/push.usd",
                                   activate_contact_sensors=False,)
    )
    
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/push/object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[0.7, 0., 1.0], rot=[0., 0., 0., 1.]),
        spawn=None
    )


@configclass
class PushSmallSceneCfg(HumanoidDefaultLightsSceneCfg):
    push = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/push",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0., 0., 0.], rot=[1.0, 0, 0, 0]),
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/scenes/push_small.usd",
                                   activate_contact_sensors=False,)
    )
    
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/push/object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[0.7, 0., 0.84], rot=[0., 0., 0., 1.]),
        spawn=None
    )

@configclass
class PushTaskObsCfg(TaskObsCfg):
    left_hand_pos = ObsTerm(
        func=mdp.link_pos_w,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "body_group_name": "left_hand"
        }
    )

    target = ObsTerm(
        func=mdp.generated_commands,
        params={
            "command_name": "target"
        }
    )
    
    box_pos = ObsTerm(
        func=mdp.root_pos_w,
        params={
            "asset_cfg": SceneEntityCfg("object")
        }
    )
    
    box_rot = ObsTerm(
        func=mdp.root_quat_w,
        params={
            "asset_cfg": SceneEntityCfg("object")
        }
    )
    
    box_lin_vel = ObsTerm(
        func=mdp.root_lin_vel_w,
        params={
            "asset_cfg": SceneEntityCfg("object")
        }
    )
    
    box_ang_vel = ObsTerm(
        func=mdp.root_ang_vel_w,
        params={
            "asset_cfg": SceneEntityCfg("object")
        }
    )
        
@configclass
class PushPrivilegedObsCfg(PrivilegedObsCfg):        
    left_hand_pos = ObsTerm(
        func=mdp.link_pos_w,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "body_group_name": "left_hand"
        }
    )

    target = ObsTerm(
        func=mdp.generated_commands,
        params={
            "command_name": "target"
        }
    )
    
    box_pos = ObsTerm(
        func=mdp.root_pos_w,
        params={
            "asset_cfg": SceneEntityCfg("object")
        }
    )
    
    box_rot = ObsTerm(
        func=mdp.root_quat_w,
        params={
            "asset_cfg": SceneEntityCfg("object")
        }
    )
    
    box_lin_vel = ObsTerm(
        func=mdp.root_lin_vel_w,
        params={
            "asset_cfg": SceneEntityCfg("object")
        }
    )
    
    box_ang_vel = ObsTerm(
        func=mdp.root_ang_vel_w,
        params={
            "asset_cfg": SceneEntityCfg("object")
        }
    )

@configclass
class PushObservationCfg(ObservationCfg):        
    task = PushTaskObsCfg()
    critic = PushPrivilegedObsCfg()


from humanoid_isaac.tasks.motion_tracking.config.track_observations_cfg import *
import humanoid_isaac.tasks.manipulation.push.mdp as mdp  # re-bind after * import overwrites mdp

@configclass
class PushDMPObservationCfg(ObservationCfg):
    proprio_hand = TrackWithObjDMPPriorDistillObservationCfg().proprio_hand
    proprio_body = TrackWithObjDMPPriorDistillObservationCfg().proprio_body
    task = PushTaskObsCfg()
    critic = PushPrivilegedObsCfg()

    def __post_init__(self):
        del self.proprio
        self.task.actions = ProprioObsCfg().actions

@configclass
class TeacherObsCfg(PushTaskObsCfg, ProprioObsCfg):
    pass

@configclass
class VisualObsCfg(ProprioObsCfg):
    camera_image = ObsTerm(func=mdp.image)

@configclass
class PushDistillObservationCfg(ObservationCfg):
    teacher_task = PushTaskObsCfg()
    teacher_proprio_hand = TrackWithObjDMPPriorDistillObservationCfg().proprio_hand
    teacher_proprio_body = TrackWithObjDMPPriorDistillObservationCfg().proprio_body

    proprio_hand = TrackWithObjDMPPriorDistillObservationCfg().proprio_hand
    proprio_body = TrackWithObjDMPPriorDistillObservationCfg().proprio_body
    task = PushTaskObsCfg()

    def __post_init__(self):
        del self.proprio
        # del self.critic
        self.task.actions = ProprioObsCfg().actions
        self.teacher_task.actions = ProprioObsCfg().actions

    # policy = 

# @configclass
# class PushCameraObservationCfg(ObservationCfg):
#     teacher = PushObservationCfg() + 

@configclass
class PushRewardsTermCfg:
    """Reward terms for the MDP. Orders must be kept in this environment"""
    hand_dist = RewTerm(
        func=mdp.hand_dist,
        weight=-0.1
    )
    
    target_dist = RewTerm(
        func=mdp.target_dist,
        weight=-1.0
    )
    
    success = RewTerm(
        func=mdp.target_success,
        weight=100.,
        params={"speed_threshold": None}
    )
    
    # fall = RewTerm(
    #     func=mdp.root_height_below_minimum,
    #     params={"minimum_height": 0.58},
    #     weight=-1000.
    # )

@configclass
class PushCommandCfg:
    target = mdp.ObjectPoseCommandCfg(
        class_type=mdp.ObjectPoseCommand,
        ranges=mdp.ObjectPoseCommandCfg.Ranges(
            pos_x = (0.7, 1.0),
            pos_y = (-0.5, 0.5),
            pos_z = (1.0, 1.0),
            roll = (0.,0.),
            pitch = (0.,0.),
            yaw = (0.,0.)
        ),
        command_dims = ['x', 'y', 'z'],
        resampling_time_range=(1e10, 1e10),
        debug_vis=True,
    )

@configclass
class PushTerminationCfg(TerminationCfg):
    goal_reached = DoneTerm(
        func=mdp.target_success,
        time_out=True,
        params={"return_type": "bool"},
    )
    
    object_out = DoneTerm(
        func=mdp.object_out_of_bounds,
        time_out=True,
        params={"x_bound": 2., "y_bound": 2.},
    )


    # fall = DoneTerm(
    #     func=mdp.root_height_below_minimum,
    #     params={"minimum_height": 0.58}
    # )

@configclass
class PushEnvCfg(BaseEnvCfg):
    episode_length_s = 10.
    scene = PushSceneCfg(num_envs=4096, env_spacing=20.0, replicate_physics=True) # replicate_physics=True makes bugs!!
    events = ResetEventCfg()
    commands = PushCommandCfg()
    observations = PushObservationCfg()
    rewards = PushRewardsTermCfg()
    terminations = PushTerminationCfg()
    viewer = FixedSideViewerCfg()