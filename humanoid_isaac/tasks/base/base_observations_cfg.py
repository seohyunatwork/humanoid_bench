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
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
import humanoid_isaac.tasks.base.mdp as mdp

@configclass
class ProprioObsCfg(ObsGroup):
    """Observations for proprioceptive observation group."""
    # observation terms (order preserved)
    joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5))
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.5, n_max=0.5))
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
    projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
    actions = ObsTerm(func=mdp.last_processed_action, params={"old": False})

@configclass
class ProprioObsCfg_Old(ObsGroup):
    """Observations for proprioceptive observation group."""
    # observation terms (order preserved)
    joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5))
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
    projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
    actions = ObsTerm(func=mdp.last_processed_action)

@configclass
class TaskObsCfg(ObsGroup):
    """
    Observations for task observation group.
    For downstream tasks, we give root pose.
    """
    root_pos_w = ObsTerm(func=mdp.root_pos_w)
    root_quat_w = ObsTerm(func=mdp.root_quat_w)
        
@configclass
class PrivilegedObsCfg(ObsGroup):
    """
    Observations for privileged observation group.
    Designed to be yaw-invariant.
    """
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel)
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
    projected_gravity = ObsTerm(func=mdp.projected_gravity)
    # actions = ObsTerm(func=mdp.last_action)
    actions = ObsTerm(func=mdp.last_processed_action)
    
    root_pos_w = ObsTerm(func=mdp.root_pos_w)
    root_quat_w = ObsTerm(func=mdp.root_quat_w)
    # local pose/twist of robot links regularized by heading
    # dof_pos = ObsTerm(func=mdp.dof_pos_heading)
    # dof_rot = ObsTerm(func=mdp.dof_rot_heading)
    # dof_lin_vel = ObsTerm(func=mdp.dof_lin_vel_heading)
    # dof_ang_vel = ObsTerm(func=mdp.dof_ang_vel_heading)
    # body_pose = ObsTerm(func=mdp.body_pose_w, 
    #                     params={"asset_cfg": SceneEntityCfg("robot")})
    # body_twist = ObsTerm(func=mdp.body_twist_w,
    #                      params={"asset_cfg": SceneEntityCfg("robot")})

@configclass
class VisualPolicyCfg(ObsGroup):
    image = ObsTerm(func=mdp.image)