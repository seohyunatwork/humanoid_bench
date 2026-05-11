from humanoid_isaac.tasks.base import (
    BaseEnvCfg, 
    ResetEventCfg, 
    TerminationCfg, 
    HumanoidSceneCfg,
    HumanoidDefaultLightsSceneCfg,
    ObservationCfg,
    TaskObsCfg, 
    PrivilegedObsCfg,
    FixedTopViewerCfg
)
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass
import humanoid_isaac.tasks.manipulation.door.mdp as mdp
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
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
class DoorSceneCfg(HumanoidDefaultLightsSceneCfg):
    door = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/door",
        init_state=ArticulationCfg.InitialStateCfg(pos=[0., 0., 0.], rot=[1.0, 0, 0, 0]),
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ASSET_DIR}/scenes/door.usd",
            activate_contact_sensors=False,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                fix_root_link=True,
                enabled_self_collisions=True, 
                solver_position_iteration_count=8, 
                solver_velocity_iteration_count=4
            ),
        ),
        actuators={
            "door_hinge_joint": ImplicitActuatorCfg(
                joint_names_expr="door_hinge_joint",
                stiffness=50/180*math.pi,
                damping=0.,
            ),
            "door_hatch_hinge_joint": ImplicitActuatorCfg(
                joint_names_expr="door_hatch_hinge_joint",
                stiffness=2/180*math.pi,
                damping=0.,
            ),
        }
    )
    
@configclass
class DoorObservationCfg(ObservationCfg):
    @configclass
    class DoorTaskObsCfg(TaskObsCfg):
        door_joints_pos = ObsTerm(
            func=mdp.joint_pos,
            params={
                "asset_cfg": SceneEntityCfg("door")
            }
        )
        
        door_joints_vel = ObsTerm(
            func=mdp.joint_vel,
            params={
                "asset_cfg": SceneEntityCfg("door")
            }
        )
        
            
    @configclass
    class DoorPrivilegedObsCfg(PrivilegedObsCfg):
        door_joints_pos = ObsTerm(
            func=mdp.joint_pos,
            params={
                "asset_cfg": SceneEntityCfg("door")
            }
        )
        
        door_joints_vel = ObsTerm(
            func=mdp.joint_vel,
            params={
                "asset_cfg": SceneEntityCfg("door")
            }
        )

    task = DoorTaskObsCfg()
    critic = DoorPrivilegedObsCfg()
    
@configclass
class DoorRewardsTermCfg:
    """Reward terms for the MDP. Orders must be kept in this environment"""
    stand = RewTerm(
        func=mdp.stand,
        weight=0.1
    )
    
    door_open = RewTerm(
        func=mdp.door_open,
        weight=0.45
    )
    
    door_hatch_open = RewTerm(
        func=mdp.door_hatch_open,
        weight=0.05
    )
    
    hand_close = RewTerm(
        func=mdp.hand_close,
        weight=0.05
    )
    
    passage = RewTerm(
        func=mdp.passage,
        weight=0.35
    )

@configclass
class HeightTerminationCfg(TerminationCfg):
    fall = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": 0.58}
    )

@configclass
class DoorEnvCfg(BaseEnvCfg):
    scene = DoorSceneCfg(num_envs=4096, env_spacing=20.0, replicate_physics=True) # replicate_physics=True makes bugs!!
    events = ResetEventCfg()
    observations = DoorObservationCfg()
    rewards = DoorRewardsTermCfg()
    terminations = HeightTerminationCfg()
    viewer = FixedTopViewerCfg()