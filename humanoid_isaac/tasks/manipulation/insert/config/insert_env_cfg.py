from humanoid_isaac.tasks.base import (
    BaseEnvCfg, 
    ResetEventCfg, 
    TerminationCfg, 
    HumanoidSceneCfg,
    HumanoidDefaultLightsSceneCfg,
    ObservationCfg,
    TaskObsCfg, 
    PrivilegedObsCfg,
    FixedTopViewerCfg,
    FixedSideViewerCfg,
)
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass
import humanoid_isaac.tasks.manipulation.insert.mdp as mdp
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
class InsertSceneCfg(HumanoidDefaultLightsSceneCfg):
    insert_scene = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/insert_scene",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0., 0., 0.], rot=[1.0, 0, 0, 0]),
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/scenes/insert_normal.usd",
                                   activate_contact_sensors=False,)
    )
    
    peg_a = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/insert_scene/peg_a",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[0.8, -0.2, 0.95], rot=[1.0, 0, 0, 0]),
        spawn=None
    )
    
    peg_b = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/insert_scene/peg_b",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[0.8, 0.2, 0.95], rot=[1.0, 0, 0, 0]),
        spawn=None
    )
    
    block = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/insert_scene/block_a",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[0.6, 0.0, 0.95], rot=[1.0, 0, 0, 0]),
        spawn=None
    )
    
@configclass
class InsertObservationCfg(ObservationCfg):
    @configclass
    class InsertTaskObsCfg(TaskObsCfg):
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
    class InsertPrivilegedObsCfg(PrivilegedObsCfg):        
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
        
    task = InsertTaskObsCfg()
    critic = InsertPrivilegedObsCfg()
    
@configclass
class InsertRewardsTermCfg:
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
        weight=1000.,
    )

@configclass
class InsertCommandCfg:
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
class InsertTerminationCfg(TerminationCfg):
    goal_reached = DoneTerm(
        func=mdp.target_success,
        params={"return_type": "bool"},
    )

    # fall = DoneTerm(
    #     func=mdp.root_height_below_minimum,
    #     params={"minimum_height": 0.58}
    # )

@configclass
class InsertEnvCfg(BaseEnvCfg):
    episode_length_s = 10.
    scene = InsertSceneCfg(num_envs=4096, env_spacing=20.0, replicate_physics=True) # replicate_physics=True makes bugs!!
    events = ResetEventCfg()
    commands = InsertCommandCfg()
    observations = InsertObservationCfg()
    rewards = InsertRewardsTermCfg()
    terminations = InsertTerminationCfg()
    viewer = FixedSideViewerCfg()