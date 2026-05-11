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
import humanoid_isaac.tasks.manipulation.package.mdp as mdp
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
class PackageSceneCfg(HumanoidDefaultLightsSceneCfg):
    package_scene = AssetBaseCfg( # TODO name as scene for other envs too
        prim_path="{ENV_REGEX_NS}/package_scene",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0., 0., 0.], rot=[1.0, 0, 0, 0]),
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/scenes/package.usd",
                                   activate_contact_sensors=False,)
    )
    
    package = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/package_scene/package_a",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[0.75, 0, 0.35], rot=[1.0, 0, 0, 0]),
        spawn=None
    )

    
@configclass
class PackageObservationCfg(ObservationCfg):
    @configclass
    class PackageTaskObsCfg(TaskObsCfg):
        left_hand_pos = ObsTerm(
            func=mdp.link_pos_w,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "body_group_name": "left_hand"
            }
        )
        
        right_hand_pos = ObsTerm(
            func=mdp.link_pos_w,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "body_group_name": "right_hand"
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
                "asset_cfg": SceneEntityCfg("package")
            }
        )
        
        box_rot = ObsTerm(
            func=mdp.root_quat_w,
            params={
                "asset_cfg": SceneEntityCfg("package")
            }
        )
        
        box_lin_vel = ObsTerm(
            func=mdp.root_lin_vel_w,
            params={
                "asset_cfg": SceneEntityCfg("package")
            }
        )
        
        box_ang_vel = ObsTerm(
            func=mdp.root_ang_vel_w,
            params={
                "asset_cfg": SceneEntityCfg("package")
            }
        )
          
    @configclass
    class PackagePrivilegedObsCfg(PrivilegedObsCfg):        
        left_hand_pos = ObsTerm(
            func=mdp.link_pos_w,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "body_group_name": "left_hand",
            }
        )
        
        right_hand_pos = ObsTerm(
            func=mdp.link_pos_w,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "body_group_name": "right_hand",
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
                "asset_cfg": SceneEntityCfg("package")
            }
        )
        
        box_rot = ObsTerm(
            func=mdp.root_quat_w,
            params={
                "asset_cfg": SceneEntityCfg("package")
            }
        )
        
        box_lin_vel = ObsTerm(
            func=mdp.root_lin_vel_w,
            params={
                "asset_cfg": SceneEntityCfg("package")
            }
        )
        
        box_ang_vel = ObsTerm(
            func=mdp.root_ang_vel_w,
            params={
                "asset_cfg": SceneEntityCfg("package")
            }
        )
        
    task = PackageTaskObsCfg()
    critic = PackagePrivilegedObsCfg()
    
@configclass
class PackageRewardsTermCfg:
    """Reward terms for the MDP. Orders must be kept in this environment"""
    left_hand_dist = RewTerm(
        func=mdp.hand_dist,
        weight=-0.1,
        params={"hand_group_name": "left_hand",
                "object_cfg": SceneEntityCfg("package")} # TODO change to target
    )
    
    right_hand_dist = RewTerm(
        func=mdp.hand_dist,
        weight=-0.1,
        params={"hand_group_name": "right_hand",
                "object_cfg": SceneEntityCfg("package")}
    )
    
    package_height = RewTerm(
        func=mdp.package_height,
        weight=1.0,
        params={"asset_cfg": SceneEntityCfg("package")}
    )
    
    target_dist = RewTerm(
        func=mdp.target_dist,
        weight=-3.0,
        params={"object_cfg": SceneEntityCfg("package")}
    )
    
    success = RewTerm(
        func=mdp.target_success,
        weight=1000.,
        params={"threshold": 0.1,
                "object_cfg": SceneEntityCfg("package")}
    )
    
    stand_with_small_control = RewTerm(
        func=mdp.standing,
        weight=1.0,
        params={
            "upright_bounds": (0.8, float("inf")),
        }
    )
    

@configclass
class PackageCommandCfg:
    target = mdp.ObjectPoseCommandCfg(
        class_type=mdp.ObjectPoseCommand,
        asset_name="package",
        ranges=mdp.ObjectPoseCommandCfg.Ranges(
            pos_x = (-2., 2.0),
            pos_y = (-2., 2.),
            pos_z = (0.35, 0.35),
            roll = (0.,0.),
            pitch = (0.,0.),
            yaw = (0.,0.)
        ),
        command_dims = ['x', 'y', 'z'],
        resampling_time_range=(1e10, 1e10),
        debug_vis=True,
    )

@configclass
class PackageEventsCfg(ResetEventCfg):
    randomize_root = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-2., 2.),
                "y": (-2., 2.),
            },
            "velocity_range": {}
        }
    )
    
@configclass
class PackageTerminationCfg(TerminationCfg):
    goal_reached = DoneTerm(
        func=mdp.target_success,
        params={"return_type": "bool",
                "object_cfg": SceneEntityCfg("package"),},
    )

    # fall = DoneTerm(
    #     func=mdp.root_height_below_minimum,
    #     params={"minimum_height": 0.58}
    # )

@configclass
class PackageEnvCfg(BaseEnvCfg):
    scene = PackageSceneCfg(num_envs=4096, env_spacing=20.0, replicate_physics=True) # replicate_physics=True makes bugs!!
    events = ResetEventCfg()
    commands = PackageCommandCfg()
    observations = PackageObservationCfg()
    rewards = PackageRewardsTermCfg()
    terminations = PackageTerminationCfg()
    viewer = FixedSideViewerCfg()