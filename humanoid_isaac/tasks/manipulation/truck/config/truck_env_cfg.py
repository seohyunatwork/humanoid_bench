from humanoid_isaac.tasks.base import (
    BaseEnvCfg, 
    ResetEventCfg, 
    TerminationCfg, 
    HumanoidSceneCfg,
    HumanoidDefaultLightsSceneCfg,
    ObservationCfg,
    TaskObsCfg, 
    PrivilegedObsCfg
)
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass
import humanoid_isaac.tasks.manipulation.truck.mdp as mdp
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

PACKAGE_LIST = [
    'package_a',
    'package_b',
    'package_c',
    'package_d',
    'package_e',
]

@configclass
class TruckSceneCfg(HumanoidDefaultLightsSceneCfg):
    truck = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/truck_scene",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0., 0., 0.], rot=[1.0, 0, 0, 0]),
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/scenes/truck.usd",
                                   activate_contact_sensors=False,)
    )
    
    package_a = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/truck_scene/package_a",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[5.0, 0, 1.1], rot=[0.7071068, -0.7071068, 0, 0]),
        spawn=None
    )

    package_b = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/truck_scene/package_b",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[5.1, 0, 1.3], rot=[0.7071068, 0, 0, 0.7071068]),
        spawn=None
    )

    package_c = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/truck_scene/package_c",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[5., 0.35, 1.3], rot=[0.7071068, 0.7071068, 0, 0]),
        spawn=None
    )

    package_d = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/truck_scene/package_d",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[5.0, -0.5, 1.1], rot=[1.0, 0, 0, 0]),
        spawn=None
    )

    package_e = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/truck_scene/package_e",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[5.1, -0.6, 1.4], rot=[1.0, 0, 0, 0]),
        spawn=None
    )
    
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/truck_scene/table/table_top",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[0., 0, 0], rot=[1.0, 0, 0, 0]),
    )
    
_TERM_FNS = {
    "root_pos":     mdp.root_pos_w,
    "root_quat":    mdp.root_quat_w,
    "root_lin_vel": mdp.root_lin_vel_w,
    "root_ang_vel": mdp.root_ang_vel_w,
}

def add_package_obs(obj):
    for pkg in PACKAGE_LIST:
        asset = SceneEntityCfg(pkg)
        for suffix, fn in _TERM_FNS.items():
            setattr(
                obj,
                f"{pkg}_{suffix}",
                ObsTerm(func=fn, params={"asset_cfg": asset}),
            )
            
@configclass
class TruckObservationCfg(ObservationCfg):
    @configclass
    class TruckTaskObsCfg(TaskObsCfg):
        def __post_init__(self):
            add_package_obs(self)
            
    @configclass
    class TruckPrivilegedObsCfg(PrivilegedObsCfg):
        def __post_init__(self):
            add_package_obs(self)

    task = TruckTaskObsCfg()
    critic = TruckPrivilegedObsCfg()

@configclass
class TruckEventCfg(ResetEventCfg):
    cache_truck_entities = EventTerm(
        func=mdp.reset_truck_entities,
        mode="startup",
    )

    reset_truck_entities = EventTerm(
        func=mdp.reset_truck_entities,
        mode="reset",
    )

    
@configclass
class TruckRewardsCfg:
    """Reward terms for the MDP. Orders must be kept in this environment"""
    upright= RewTerm(
        func=mdp.upright,
        weight=1.
    )
    
    picked_up_truck = RewTerm(
        func=mdp.picked_up_truck,
        weight=100.
    )
    
    placed_on_table = RewTerm(
        func=mdp.placed_on_table,
        weight=100.
    )
    
    outside_table = RewTerm(
        func=mdp.outside_table,
        weight=-100.
    )
    
    dist_robot_package_truck = RewTerm(
        func=mdp.dist_robot_package_truck,
        weight=1.
    )
    
    dist_robot_package_picked_up = RewTerm(
        func=mdp.dist_robot_package_picked_up,
        weight=1.
    )
    
    dist_package_table = RewTerm(
        func=mdp.dist_package_table,
        weight=1.
    )
    
    success = RewTerm(
        func=mdp.all_package_on_table,
        weight=1000.
    )

@configclass
class TrackTerminationCfg(TerminationCfg):
    success = DoneTerm(
        func=mdp.all_package_on_table
    )
    
    # fall = DoneTerm(
    #     func=mdp.root_height_below_minimum,
    #     params={"minimum_height": 0.5}
        
    # )

@configclass
class TruckEnvCfg(BaseEnvCfg):
    scene = TruckSceneCfg(num_envs=4096, env_spacing=20.0, replicate_physics=True) # replicate_physics=True makes bugs!!
    events = TruckEventCfg()
    observations = TruckObservationCfg()
    rewards = TruckRewardsCfg()
    terminations = TrackTerminationCfg()
        