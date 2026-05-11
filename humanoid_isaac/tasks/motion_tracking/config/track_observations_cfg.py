# TODO remove this file and merge into cfg file.
from humanoid_isaac.tasks.base import ProprioObsCfg, TaskObsCfg, PrivilegedObsCfg, ObservationCfg
from humanoid_isaac.tasks.base import ProprioObsCfg_Old # TODO remove
import humanoid_isaac.tasks.motion_tracking.mdp as mdp
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup

from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab.utils import configclass
from isaaclab.managers import SceneEntityCfg
# TODO command_name : motion as default
EXTRA_PARAMS = {"command_name": "motion","extra": True}

@configclass
class NohandProprioObsCfg(ObsGroup):
    """Observations for proprioceptive observation group."""
    # observation terms (order preserved)
    # TODO re-order 
    joint_pos = ObsTerm(func=mdp.joint_pos_rel_selected, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel = ObsTerm(func=mdp.joint_vel_rel_selected, noise=Unoise(n_min=-0.5, n_max=0.5))
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.5, n_max=0.5))
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
    projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
    actions = ObsTerm(func=mdp.last_processed_action)

@configclass
class TrackTaskObsCfg(ObsGroup):
    # TODO change naming
    # commands
    # motion_body_ori_b_seq = ObsTerm(func=mdp.motion_body_ori_b_seq, params={"command_name": "motion"})
    
    body_pos = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": "motion", "old": False})
    body_ori = ObsTerm(func=mdp.robot_body_ori_b, params={"command_name": "motion", "old": False})
    body_lin_vel = ObsTerm(func=mdp.robot_body_lin_vel_b, params={"command_name": "motion", "old": False})
    body_ang_vel = ObsTerm(func=mdp.robot_body_ang_vel_b, params={"command_name": "motion", "old": False})
    
    # # rich ver
    # motion_anchor_pos_b = ObsTerm(func=mdp.motion_anchor_pos_b, params={"command_name": "motion"})
    # motion_anchor_ori_b = ObsTerm(func=mdp.motion_anchor_ori_b, params={"command_name": "motion"})
    # motion_anchor_lin_vel_b = ObsTerm(func=mdp.motion_anchor_lin_vel_b, params={"command_name": "motion"})
    # motion_anchor_ang_vel_b = ObsTerm(func=mdp.motion_anchor_ang_vel_b, params={"command_name": "motion"})

    # motion_body_pos_b = ObsTerm(func=mdp.motion_body_pos_b, params={"command_name": "motion"})
    # motion_body_ori_b = ObsTerm(func=mdp.motion_body_ori_b, params={"command_name": "motion"})

    # body_pos = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": "motion"})
    # body_ori = ObsTerm(func=mdp.robot_body_ori_b, params={"command_name": "motion"})
    # body_lin_vel = ObsTerm(func=mdp.robot_body_lin_vel_b, params={"command_name": "motion"})
    # body_ang_vel = ObsTerm(func=mdp.robot_body_ang_vel_b, params={"command_name": "motion"})

    # # beyondmimic ver.
    # body_pos = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": "motion"})
    # body_ori = ObsTerm(func=mdp.robot_body_ori_b, params={"command_name": "motion"})

    # feet contact
    # feet_contact_forces = ObsTerm(func=mdp.body_contact_forces)
    feet_contact_forces = ObsTerm(func=mdp.feet_contact_forces, params={"old":False, "new":True})

    # height
    base_height = ObsTerm(func=mdp.base_height)

@configclass
class TrackCommandObsCfg(ObsGroup):
    command = ObsTerm(func=mdp.motion_joint_state, params={"command_name": "motion"})
    # command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})
    
    # seq ver
    motion_anchor_pos_b_seq = ObsTerm(func=mdp.motion_anchor_pos_b_seq, params={"command_name": "motion"})
    motion_anchor_ori_b_seq = ObsTerm(func=mdp.motion_anchor_ori_b_seq, params={"command_name": "motion"})
    # motion_anchor_lin_vel_b_seq = ObsTerm(func=mdp.motion_anchor_lin_vel_b_seq, params={"command_name": "motion"})
    # motion_anchor_ang_vel_b_seq = ObsTerm(func=mdp.motion_anchor_ang_vel_b_seq, params={"command_name": "motion"})

    
    # motion_body_pos_b_seq = ObsTerm(func=mdp.motion_body_pos_b_seq, params={"command_name": "motion", "old": True})
    motion_body_pos_b_seq = ObsTerm(func=mdp.motion_body_pos_b_seq, params={"command_name": "motion", "old": False})

@configclass
class TrackSingleStepCommandObsCfg(ObsGroup):
    command = ObsTerm(func=mdp.motion_joint_state, params={"command_name": "motion"})
    # command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})
    
    # seq ver
    motion_anchor_pos_b_seq = ObsTerm(func=mdp.motion_anchor_pos_b, params={"command_name": "motion"})
    motion_anchor_ori_b_seq = ObsTerm(func=mdp.motion_anchor_ori_b, params={"command_name": "motion"})
    # motion_anchor_lin_vel_b_seq = ObsTerm(func=mdp.motion_anchor_lin_vel_b_seq, params={"command_name": "motion"})
    # motion_anchor_ang_vel_b_seq = ObsTerm(func=mdp.motion_anchor_ang_vel_b_seq, params={"command_name": "motion"})

    # motion_body_pos_b_seq = ObsTerm(func=mdp.motion_body_pos_b, params={"command_name": "motion", "old": True})
    motion_body_pos_b_seq = ObsTerm(func=mdp.motion_body_pos_b, params={"command_name": "motion", "old": False})

# TODO command_name : motion as default
EXTRA_PARAMS = {"command_name": "motion","extra": True}

@configclass
class ObjTrackTaskObsCfg(ObsGroup):
    body_pos_extra = ObsTerm(func=mdp.robot_body_pos_b, params=EXTRA_PARAMS)
    body_ori_extra = ObsTerm(func=mdp.robot_body_ori_b, params=EXTRA_PARAMS)
    body_lin_vel_extra = ObsTerm(func=mdp.robot_body_lin_vel_b, params=EXTRA_PARAMS)
    body_ang_vel_extra = ObsTerm(func=mdp.robot_body_ang_vel_b, params=EXTRA_PARAMS)
    
    obj_pos = ObsTerm(func=mdp.robot_obj_pos_b, params={"command_name": "motion"})
    obj_ori = ObsTerm(func=mdp.robot_obj_ori_b, params={"command_name": "motion"})
    obj_lin_vel = ObsTerm(func=mdp.robot_obj_lin_vel_b, params={"command_name": "motion"})
    obj_ang_vel = ObsTerm(func=mdp.robot_obj_ang_vel_b, params={"command_name": "motion"})

    robot_contact_vec = ObsTerm(func=mdp.robot_contact_vec_b, params={"command_name": "motion"})
    robot_smplx_contact = ObsTerm(func=mdp.robot_smplx_contact, params={"command_name": "motion"})

@configclass
class ObjTrackCommandObsCfg(ObsGroup):
    command_extra = ObsTerm(func=mdp.motion_joint_state, params=EXTRA_PARAMS)
    motion_body_pos_b_extra = ObsTerm(func=mdp.motion_body_pos_b_seq, params={"command_name": "motion", "old": False, "extra": True})
    
    motion_obj_pos = ObsTerm(func=mdp.motion_obj_pos_b_seq, params={"command_name": "motion"})
    motion_obj_ori = ObsTerm(func=mdp.motion_obj_ori_b_seq, params={"command_name": "motion"})
    
    motion_obj_pos_long = ObsTerm(func=mdp.motion_obj_pos_b_seq, params={"command_name": "motion", "long":True})
    motion_obj_ori_long = ObsTerm(func=mdp.motion_obj_ori_b_seq, params={"command_name": "motion", "long":True})
    
    # motion_obj_lin_vel = ObsTerm(func=mdp.motion_obj_lin_vel_b_seq, params={"command_name": "motion"})
    # motion_obj_ang_vel = ObsTerm(func=mdp.motion_obj_ang_vel_b_seq, params={"command_name": "motion"})
    
    motion_smplx_contact = ObsTerm(func=mdp.motion_smplx_contact_seq, params={"command_name": "motion"})
    # motion_body_sdf = ObsTerm(func=mdp.motion_body_sdf_seq, params={"command_name": "motion"})
    # motion_obj_surface_points = ObsTerm(func=mdp.motion_obj_surface_points_pos_seq, params={"command_name": "motion"})
    motion_contact_vec = ObsTerm(func=mdp.motion_contact_vec_diff_b,
                                 params={"command_name": 'motion'})
    # motion_contact_dist = ObsTerm(func=mdp.motion_contact_dist, params={"command_name": 'motion'})
    obj_bps = ObsTerm(func=mdp.bps_code, params={"command_name": "motion"})
    # contact_lost_counter = ObsTerm(func=mdp.contact_lost_counter, params={"command_name": "motion"})

@configclass
class ObjTrackPrivilegedObsCfg(ObsGroup):
    about_to_contact = ObsTerm(func=mdp.about_to_contact, params={"command_name": "motion"})
    virtual_force_ratio = ObsTerm(func=mdp.virtual_force_ratio, params={"command_name": "motion"})
    obj_material_properties = ObsTerm(func=mdp.obj_material_props)
    contact_lost = ObsTerm(func=mdp.contact_lost_counter, params={"command_name": "motion"})

@configclass
class TrackWithObjTaskObsCfg(ObjTrackTaskObsCfg, TrackTaskObsCfg):
    pass
    # def __post_init__(self):
    #     del self.feet_contact_forces

@configclass
class TrackWithObjCommandObsCfg(ObjTrackCommandObsCfg, TrackCommandObsCfg):
    pass

@configclass
class TrackPrivilegedObsCfg(TrackCommandObsCfg, 
                            TrackTaskObsCfg, 
                            NohandProprioObsCfg):
    pass

HIST = 5
@configclass
class HistProprioObsCfg(ObsGroup):
    """Observations for proprioceptive observation group."""
    # observation terms (order preserved)
    # TODO re-order 
    joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01), history_length=HIST)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5), history_length=HIST)
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.5, n_max=0.5), history_length=HIST)
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2), history_length=HIST)
    projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05), history_length=HIST)
    # dof_pos = ObsTerm(func=mdp.dof_pos_heading, noise=Unoise(n_min=-0.05, n_max=0.05))
    # dof_rot = ObsTerm(func=mdp.dof_rot_heading, noise=Unoise(n_min=-0.01, n_max=0.01))
    # actions = ObsTerm(func=mdp.last_action)
    actions = ObsTerm(func=mdp.last_processed_action, history_length=HIST, params={"old": False})

@configclass
class HistObjTaskObsCfg(ObsGroup):
    """Observations for proprioceptive observation group."""
    body_pos = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": "motion", "old": False}, history_length=HIST)
    body_ori = ObsTerm(func=mdp.robot_body_ori_b, params={"command_name": "motion", "old": False}, history_length=HIST)
    body_lin_vel = ObsTerm(func=mdp.robot_body_lin_vel_b, params={"command_name": "motion", "old": False}, history_length=HIST)
    body_ang_vel = ObsTerm(func=mdp.robot_body_ang_vel_b, params={"command_name": "motion", "old": False}, history_length=HIST)
    feet_contact_forces = ObsTerm(func=mdp.feet_contact_forces, history_length=HIST, params={"old":False, "new":True})

    # height
    base_height = ObsTerm(func=mdp.base_height, history_length=HIST)

    body_pos_extra = ObsTerm(func=mdp.robot_body_pos_b, params=EXTRA_PARAMS, history_length=HIST)
    body_ori_extra = ObsTerm(func=mdp.robot_body_ori_b, params=EXTRA_PARAMS,  history_length=HIST)
    body_lin_vel_extra = ObsTerm(func=mdp.robot_body_lin_vel_b, params=EXTRA_PARAMS, history_length=HIST)
    body_ang_vel_extra = ObsTerm(func=mdp.robot_body_ang_vel_b, params=EXTRA_PARAMS,  history_length=HIST)  
    obj_pos = ObsTerm(func=mdp.robot_obj_pos_b, params={"command_name": "motion"}, history_length=HIST)
    obj_ori = ObsTerm(func=mdp.robot_obj_ori_b, params={"command_name": "motion"}, history_length=HIST)
    obj_lin_vel = ObsTerm(func=mdp.robot_obj_lin_vel_b, params={"command_name": "motion"}, history_length=HIST)
    obj_ang_vel = ObsTerm(func=mdp.robot_obj_ang_vel_b, params={"command_name": "motion"}, history_length=HIST)

    # robot_contact_forces = ObsTerm(func=mdp.robot_contact_forces, params={"command_name": "motion"}, history_length=HIST)
    # robot_contact_forces = ObsTerm(func=mdp.robot_contact_forces, params={"sensor_cfg": SceneEntityCfg("contact_forces")}, history_length=HIST)
    robot_contact_vec = ObsTerm(func=mdp.robot_contact_vec_b, params={"command_name": "motion"}, history_length=HIST)
    # robot_body_sdf = ObsTerm(func=mdp.robot_body_sdf, params={"command_name": "motion"}, history_length=HIST)
    robot_smplx_contact = ObsTerm(func=mdp.robot_smplx_contact, params={"command_name": "motion"}, history_length=HIST)
    # robot_obj_surface_points = ObsTerm(func=mdp.robot_obj_surface_points_pos, params={"command_name": "motion"}, history_length=HIST)
    
    
@configclass
class TrackWithObjPrivilegedObsCfg(ObjTrackPrivilegedObsCfg,
                                   HistObjTaskObsCfg,
                                   TrackWithObjCommandObsCfg,
                                   HistProprioObsCfg):
    def __post_init__(self):
        del self.feet_contact_forces

@configclass
class TrackObservationCfg(ObservationCfg):
    task = TrackTaskObsCfg() # ones that are concatenated with props
    command = TrackCommandObsCfg()
    critic = TrackPrivilegedObsCfg()
    # def __post_init__(self):
        # del self.critic # use same obs as the actor

# class TrackCriticCfg(Ob)

      
@configclass
class TrackSimpleObservationCfg(ObservationCfg):
    # task = TrackTaskObsCfg() # ones that are concatenated with props
    command = TrackCommandObsCfg()
    critic = TrackPrivilegedObsCfg()
    
    def __post_init__(self):
        del self.task # no task
        del self.command.motion_anchor_pos_b_seq
        del self.command.motion_anchor_ori_b_seq
        del self.command.motion_body_pos_b_seq
        del self.proprio.base_lin_vel


@configclass
class NohandProprioWithoutLinvelObsCfg(ObsGroup):
    """Observations for proprioceptive observation group."""
    # observation terms (order preserved)
    # TODO re-order 
    joint_pos = ObsTerm(func=mdp.joint_pos_rel_selected, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel = ObsTerm(func=mdp.joint_vel_rel_selected, noise=Unoise(n_min=-0.5, n_max=0.5))
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
    projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
    actions = ObsTerm(func=mdp.last_processed_action)

@configclass
class NohandProprioObsWithLinvelCfg(ObsGroup):
    """Observations for proprioceptive observation group."""
    # observation terms (order preserved)
    # TODO re-order 
    joint_pos = ObsTerm(func=mdp.joint_pos_rel_selected, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel = ObsTerm(func=mdp.joint_vel_rel_selected, noise=Unoise(n_min=-0.5, n_max=0.5))
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.5, n_max=0.5))
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
    projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
    actions = ObsTerm(func=mdp.last_processed_action)

@configclass
class TrackSimpleNohandObservationCfg(ObservationCfg):
    # task = TrackTaskObsCfg() # ones that are concatenated with props
    proprio = NohandProprioObsCfg()
    command = TrackCommandObsCfg()
    critic = TrackPrivilegedObsCfg()
    
    def __post_init__(self):
        del self.task # no task
        del self.proprio.base_lin_vel
        del self.command.motion_anchor_pos_b_seq
        del self.command.motion_anchor_ori_b_seq
        del self.command.motion_body_pos_b_seq

@configclass
class TrackNohandObservationCfg(ObservationCfg):
    # task = TrackTaskObsCfg() # ones that are concatenated with props
    proprio = NohandProprioWithoutLinvelObsCfg()
    command = TrackCommandObsCfg()
    critic = TrackPrivilegedObsCfg()
    task = TrackTaskObsCfg()
    # def __post_init__(self):
    #     del self.task # no task
    #     del self.command.motion_anchor_pos_b_seq
    #     del self.command.motion_anchor_ori_b_seq
    #     del self.command.motion_body_pos_b_seq

@configclass
class TrackNohandWithLinvelObservationCfg(ObservationCfg):
    # task = TrackTaskObsCfg() # ones that are concatenated with props
    proprio = NohandProprioObsCfg()
    command = TrackCommandObsCfg()
    critic = TrackPrivilegedObsCfg()
    task = TrackTaskObsCfg()

@configclass
class TrackNohandTeacherObservationCfg(TrackCommandObsCfg,
                                       TrackTaskObsCfg,
                                       NohandProprioObsCfg):
    pass

@configclass
class TrackNohandnofeetforceTeacherObservationCfg(TrackCommandObsCfg,
                                                  TrackTaskObsCfg,
                                                  NohandProprioObsCfg):
    pass



@configclass
class TrackNohandDistillObservationCfg(ObservationCfg):
    # task = TrackTaskObsCfg() # ones that are concatenated with props
    teacher = TrackNohandTeacherObservationCfg()
    proprio = TrackSimpleNohandObservationCfg().proprio
    command = TrackSimpleNohandObservationCfg().command

    def __post_init__(self):
        super().__post_init__()
        del self.critic
        del self.task
    # def __post_init__(self):
    #     del self.task # no task
    #     del self.command.motion_anchor_pos_b_seq
    #     del self.command.motion_anchor_ori_b_seq
    #     del self.command.motion_body_pos_b_seq


@configclass
class TrackNohandlinvelpatchdistillObservationCfg(ObservationCfg):
    # task = TrackTaskObsCfg() # ones that are concatenated with props
    teacher = TrackNohandTeacherObservationCfg()
    proprio = NohandProprioObsWithLinvelCfg()
    command = TrackCommandObsCfg()
    task = TrackTaskObsCfg()

    def __post_init__(self):
        super().__post_init__()
        del self.task.feet_contact_forces
        del self.critic


@configclass
class TrackNohandnofeet_forcedistillObservationCfg(ObservationCfg):
    # task = TrackTaskObsCfg() # ones that are concatenated with props
    teacher = TrackNohandnofeetforceTeacherObservationCfg()
    proprio = NohandProprioObsWithLinvelCfg()
    command = TrackCommandObsCfg()
    task = TrackTaskObsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.teacher.feet_contact_forces.params["new"] = False
        # del self.task.feet_contact_forces
        del self.critic


############
# Dex

@configclass
class TrackDexTaskObsCfg(TrackTaskObsCfg):
    # TODO change naming
    # commands
    # motion_body_ori_b_seq = ObsTerm(func=mdp.motion_body_ori_b_seq, params={"command_name": "motion"})
    body_pos_extra = ObsTerm(func=mdp.robot_body_pos_b, params=EXTRA_PARAMS)
    body_ori_extra = ObsTerm(func=mdp.robot_body_ori_b, params=EXTRA_PARAMS)
    body_lin_vel_extra = ObsTerm(func=mdp.robot_body_lin_vel_b, params=EXTRA_PARAMS)
    body_ang_vel_extra = ObsTerm(func=mdp.robot_body_ang_vel_b, params=EXTRA_PARAMS)


@configclass
class TrackDexCommandObsCfg(TrackCommandObsCfg):
    # TODO change naming
    # commands
    command_extra = ObsTerm(func=mdp.motion_joint_state, params=EXTRA_PARAMS)
    motion_body_pos_b_extra = ObsTerm(func=mdp.motion_body_pos_b_seq, params={"command_name": "motion", "old": False, "extra": True})

@configclass
class TrackDexObservationCfg(ObservationCfg):
    # base_proprio = ProprioObsCfg()
    base_proprio = NohandProprioObsCfg()
    # base_proprio = ProprioObsCfg_Old()
    base_task = TrackTaskObsCfg()
    base_command = TrackCommandObsCfg()
    
    proprio = ProprioObsCfg()
    task = TrackDexTaskObsCfg() # ones that are concatenated with props
    command = TrackDexCommandObsCfg()
    def __post_init__(self):
        del self.critic # use same obs as the actor

############





def is_generated_traj(env, command_name: str):
    command = env.command_manager.get_term(command_name)
    return command.generated_traj_env_mask.float()

@configclass
class TrackWithObjObservationCfg(ObservationCfg):
    base_proprio = NohandProprioObsCfg()
    base_task = TrackTaskObsCfg()
    base_command = TrackCommandObsCfg()

    proprio = ProprioObsCfg().replace(history_length=HIST)
    command = TrackWithObjCommandObsCfg()
    critic = TrackWithObjPrivilegedObsCfg()
    # extra = ObsTerm(func=is_generated_traj, params={"command_name": "motion"})
    
    def __post_init__(self):
        self.task = TrackWithObjTaskObsCfg()
        self.task.history_length = HIST
        # del self.task.feet_contact_forces
        
        
@configclass
class TrackWithObjOldObservationCfg(ObservationCfg):
    base_proprio = ProprioObsCfg()
    base_task = TrackTaskObsCfg()
    base_command = TrackCommandObsCfg()

    proprio = ProprioObsCfg().replace(history_length=HIST)
    command = TrackWithObjCommandObsCfg()
    critic = TrackWithObjPrivilegedObsCfg()
    # extra = ObsTerm(func=is_generated_traj, params={"command_name": "motion"})
    
    def __post_init__(self):
        super().__post_init__()
        self.task = TrackWithObjTaskObsCfg()
        self.task.history_length = HIST
        del self.command.motion_body_pos_b_extra
        self.command.motion_body_pos_b_seq.params["old"]=True
        del self.critic.motion_body_pos_b_extra
        self.critic.motion_body_pos_b_seq.params["old"]=True
        self.base_command.motion_body_pos_b_seq.params["old"]=True

    # critic_proprio = ProprioObsCfg().replace(history_length=2)
    # critic_task = TrackWithObjTaskObsCfg().replace(history_length=2)
    # critic_command = TrackWithObjCommandObsCfg()
    
    # def __post_init__(self):
    #     del self.critic # use same obs as the actor

@configclass
class ObjOnlyTrackPCDObsCfg(ObsGroup):
    obj_pcd = ObsTerm(func=mdp.robot_mesh_points_b, params={"command_name": "motion", "add_anchor_offset": False})

@configclass
class TrackWithObjPCDObservationCfg(ObservationCfg):
    base_proprio = ProprioObsCfg()
    base_task = TrackTaskObsCfg()
    base_command = TrackCommandObsCfg()

    proprio = ProprioObsCfg().replace(history_length=HIST)

    command = TrackWithObjCommandObsCfg()
    critic : TrackWithObjPrivilegedObsCfg = TrackWithObjPrivilegedObsCfg()
    # extra = ObsTerm(func=is_generated_traj, params={"command_name": "motion"})
    points = ObjOnlyTrackPCDObsCfg()
    critic_points = ObjOnlyTrackPCDObsCfg()
    
    task : TrackWithObjTaskObsCfg = TrackWithObjTaskObsCfg()
    def __post_init__(self):
        super().__post_init__()
        self.task.history_length = HIST
        self.task.obj_pos_diff_b = ObsTerm(func=mdp.robot_obj_pos_diff_b, params={"command_name": "motion", "add_anchor_offset": False, "stoppable": False})
        self.task.obj_ori_diff_b = ObsTerm(func=mdp.robot_obj_rot_diff_b, params={"command_name": "motion", "add_anchor_offset": False, "stoppable": False})
        
        del self.task.obj_pos
        del self.task.obj_ori
        del self.command.obj_bps
        
        del self.critic.obj_pos
        del self.critic.obj_ori
        del self.critic.obj_bps
    

@configclass
class TrackWithObjLongerCommandObsCfg(ObjTrackCommandObsCfg, TrackCommandObsCfg):
    motion_obj_pos_long = ObsTerm(func=mdp.motion_obj_pos_b_seq, params={"command_name": "motion", "long":True}, noise=Unoise(n_min=-0.02, n_max=0.02))
    motion_obj_ori_long = ObsTerm(func=mdp.motion_obj_ori_b_seq, params={"command_name": "motion", "long":True}, noise=Unoise(n_min=-0.05, n_max=0.05))

@configclass
class TrackWithObjLongerCommandObservationCfg(ObservationCfg):
    base_proprio = ProprioObsCfg()
    base_task = TrackTaskObsCfg()
    base_command = TrackCommandObsCfg()

    proprio = ProprioObsCfg().replace(history_length=2)

    command = TrackWithObjCommandObsCfg()
    critic = TrackWithObjPrivilegedObsCfg()
    # extra = ObsTerm(func=is_generated_traj, params={"command_name": "motion"})
    
    def __post_init__(self):
        self.task = TrackWithObjTaskObsCfg()
        self.task.history_length = 2


@configclass
class TrackWithObjTeacherObservationCfg(TrackWithObjCommandObsCfg,
                                        HistObjTaskObsCfg,
                                        HistProprioObsCfg):
    pass

@configclass
class TrackWithObjPriorDistillObservationCfg(ObservationCfg):
    teacher = TrackPrivilegedObsCfg()
    teacher_residual = TrackWithObjTeacherObservationCfg()

    proprio = ProprioObsCfg()
    task = TrackWithObjTaskObsCfg()
    command = TrackWithObjCommandObsCfg()
    
    task_body = TrackTaskObsCfg()
    command_body = TrackCommandObsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.task.obj_bps = TrackWithObjCommandObsCfg().obj_bps
        self.task.actions = ProprioObsCfg().actions
        
        self.task_body.actions = ProprioObsCfg().actions
        
        del self.command.obj_bps
        del self.proprio.actions
        del self.proprio.base_lin_vel
        del self.critic



@configclass
class BodyProprioObsCfg(ObsGroup):
    """Observations for proprioceptive observation group."""
    # observation terms (order preserved)
    # TODO re-order 
    joint_pos = ObsTerm(func=mdp.joint_pos_rel_selected, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel = ObsTerm(func=mdp.joint_vel_rel_selected, noise=Unoise(n_min=-0.5, n_max=0.5))
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.5, n_max=0.5))
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
    projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))

@configclass
class HandProprioObsCfg(ObsGroup):
    """Observations for proprioceptive observation group."""
    # observation terms (order preserved)
    # TODO re-order 
    joint_pos = ObsTerm(func=mdp.joint_pos_rel_selected, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel = ObsTerm(func=mdp.joint_vel_rel_selected, noise=Unoise(n_min=-0.5, n_max=0.5))

@configclass
class DataTypeIdxCfg(ObsGroup):
    is_obj_env = ObsTerm(func=mdp.is_obj_env, params={"command_name":"motion"})

@configclass
class TrackWithObjPriorDistillOnlyManipObservationCfg(ObservationCfg):
    teacher = TrackPrivilegedObsCfg()
    teacher_residual = TrackWithObjTeacherObservationCfg()

    proprio = ProprioObsCfg()
    task = TrackWithObjTaskObsCfg()
    command = TrackWithObjCommandObsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.task.obj_bps = TrackWithObjCommandObsCfg().obj_bps
        self.task.actions = ProprioObsCfg().actions
        
        del self.command.obj_bps
        del self.proprio.actions
        del self.proprio.base_lin_vel
        del self.critic


@configclass
class TrackPriorTeacherObservationCfg(HistObjTaskObsCfg,
                                      TrackWithObjCommandObsCfg,
                                      HistProprioObsCfg):
    pass

@configclass
class ObjOnlyCommandObsCfg(ObsGroup):
    obj_bps = ObsTerm(func=mdp.bps_code, params={"command_name": "motion"}, noise=Unoise(n_min=0.9, n_max=1.1, operation='scale'))
    motion_obj_pos = ObsTerm(func=mdp.motion_obj_pos_b_seq, params={"command_name": "motion"}, noise=Unoise(n_min=-0.02, n_max=0.02))
    motion_obj_ori = ObsTerm(func=mdp.motion_obj_ori_b_seq, params={"command_name": "motion"}, noise=Unoise(n_min=-0.05, n_max=0.05))

@configclass
class ObjOnlyLongCommandObsCfg(ObsGroup):
    obj_bps = ObsTerm(func=mdp.bps_code, params={"command_name": "motion"}, noise=Unoise(n_min=0.9, n_max=1.1, operation='scale'))
    motion_obj_pos = ObsTerm(func=mdp.motion_obj_pos_b_seq, params={"command_name": "motion"}, noise=Unoise(n_min=-0.02, n_max=0.02))
    motion_obj_ori = ObsTerm(func=mdp.motion_obj_ori_b_seq, params={"command_name": "motion"}, noise=Unoise(n_min=-0.05, n_max=0.05))
    motion_obj_pos_long = ObsTerm(func=mdp.motion_obj_pos_b_seq, params={"command_name": "motion", "long":True}, noise=Unoise(n_min=-0.02, n_max=0.02))
    motion_obj_ori_long = ObsTerm(func=mdp.motion_obj_ori_b_seq, params={"command_name": "motion", "long":True}, noise=Unoise(n_min=-0.05, n_max=0.05))


FINAL_HIST_LEN=5

@configclass
class TrackWithObjTrajCriticObsCfg(ObsGroup):
    joint_pos = ObsTerm(func=mdp.joint_pos_rel, history_length=FINAL_HIST_LEN)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel, history_length=FINAL_HIST_LEN)
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel, history_length=FINAL_HIST_LEN)
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, history_length=FINAL_HIST_LEN)
    projected_gravity = ObsTerm(func=mdp.projected_gravity, history_length=FINAL_HIST_LEN)
    # actions = ObsTerm(func=mdp.last_action)
    actions = ObsTerm(func=mdp.last_processed_action, history_length=FINAL_HIST_LEN)
    
    obj_pos = ObsTerm(func=mdp.robot_obj_pos_b, params={"command_name": "motion"}, history_length=FINAL_HIST_LEN)
    obj_ori = ObsTerm(func=mdp.robot_obj_ori_b, params={"command_name": "motion"}, history_length=FINAL_HIST_LEN)
    
    # root_pos_w = ObsTerm(func=mdp.root_pos_w, history_length=FINAL_HIST_LEN)
    # root_quat_w = ObsTerm(func=mdp.root_quat_w, history_length=FINAL_HIST_LEN)
    # body_pose = ObsTerm(func=mdp.body_pose_w, 
    #                     params={"asset_cfg": SceneEntityCfg("robot")}, history_length=FINAL_HIST_LEN)
    # body_twist = ObsTerm(func=mdp.body_twist_w,
    #                      params={"asset_cfg": SceneEntityCfg("robot")}, history_length=FINAL_HIST_LEN)
    
    body_pos = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": "motion", "old": False}, history_length=FINAL_HIST_LEN)
    body_ori = ObsTerm(func=mdp.robot_body_ori_b, params={"command_name": "motion", "old": False}, history_length=FINAL_HIST_LEN)
    body_lin_vel = ObsTerm(func=mdp.robot_body_lin_vel_b, params={"command_name": "motion", "old": False}, history_length=FINAL_HIST_LEN)
    body_ang_vel = ObsTerm(func=mdp.robot_body_ang_vel_b, params={"command_name": "motion", "old": False}, history_length=FINAL_HIST_LEN)
    
    body_pos_extra = ObsTerm(func=mdp.robot_body_pos_b, params=EXTRA_PARAMS, history_length=FINAL_HIST_LEN)
    body_ori_extra = ObsTerm(func=mdp.robot_body_ori_b, params=EXTRA_PARAMS, history_length=FINAL_HIST_LEN)
    body_lin_vel_extra = ObsTerm(func=mdp.robot_body_lin_vel_b, params=EXTRA_PARAMS, history_length=FINAL_HIST_LEN)
    body_ang_vel_extra = ObsTerm(func=mdp.robot_body_ang_vel_b, params=EXTRA_PARAMS,  history_length=FINAL_HIST_LEN)  
    
    # robot_contact_forces = ObsTerm(func=mdp.robot_contact_forces, params={"sensor_cfg": SceneEntityCfg("contact_forces")}, history_length=FINAL_HIST_LEN)
    robot_body_sdf = ObsTerm(func=mdp.robot_body_sdf, params={"command_name": "motion"}, history_length=FINAL_HIST_LEN)
    robot_smplx_contact = ObsTerm(func=mdp.robot_smplx_contact, params={"command_name": "motion"}, history_length=FINAL_HIST_LEN)
    
    obj_bps = ObsTerm(func=mdp.bps_code, params={"command_name": "motion"})
    motion_obj_pos = ObsTerm(func=mdp.motion_obj_pos_b_seq, params={"command_name": "motion"})
    motion_obj_ori = ObsTerm(func=mdp.motion_obj_ori_b_seq, params={"command_name": "motion"})



@configclass
class ObjOnlyTrackObsCfg(ObsGroup):
    obj_pos = ObsTerm(func=mdp.robot_obj_pos_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.01, n_max=0.01))
    obj_ori = ObsTerm(func=mdp.robot_obj_ori_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.05, n_max=0.05))

@configclass
class ObjOnlyTrackObjPoseDiffObjCfg(ObsGroup):
    obj_pos_diff_b = ObsTerm(func=mdp.robot_obj_pos_diff_b, params={"command_name": "motion", "add_anchor_offset": False, "stoppable": False}, noise=Unoise(n_min=-0.01, n_max=0.01))
    # obj_ori_diff_b = ObsTerm(func=mdp.robot_obj_rot_diff_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.005, n_max=0.005))
    
@configclass
class ObjOnlyTrackPCDObsCfg(ObsGroup):
    obj_pcd = ObsTerm(func=mdp.robot_mesh_points_b, params={"command_name": "motion", "add_anchor_offset": False, "stoppable": False}, noise=Unoise(n_min=-0.01, n_max=0.01))

@configclass
class TrackWithObjTrajPCDObsCriticObsCfg(ObsGroup):
    joint_pos = ObsTerm(func=mdp.joint_pos_rel, history_length=FINAL_HIST_LEN)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel, history_length=FINAL_HIST_LEN)
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel, history_length=FINAL_HIST_LEN)
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, history_length=FINAL_HIST_LEN)
    projected_gravity = ObsTerm(func=mdp.projected_gravity, history_length=FINAL_HIST_LEN)
    # actions = ObsTerm(func=mdp.last_action)
    actions = ObsTerm(func=mdp.last_processed_action, history_length=FINAL_HIST_LEN)
    
    body_pos = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": "motion", "old": False}, history_length=FINAL_HIST_LEN)
    body_ori = ObsTerm(func=mdp.robot_body_ori_b, params={"command_name": "motion", "old": False}, history_length=FINAL_HIST_LEN)
    body_lin_vel = ObsTerm(func=mdp.robot_body_lin_vel_b, params={"command_name": "motion", "old": False}, history_length=FINAL_HIST_LEN)
    body_ang_vel = ObsTerm(func=mdp.robot_body_ang_vel_b, params={"command_name": "motion", "old": False}, history_length=FINAL_HIST_LEN)
    
    body_pos_extra = ObsTerm(func=mdp.robot_body_pos_b, params=EXTRA_PARAMS, history_length=FINAL_HIST_LEN)
    body_ori_extra = ObsTerm(func=mdp.robot_body_ori_b, params=EXTRA_PARAMS, history_length=FINAL_HIST_LEN)
    body_lin_vel_extra = ObsTerm(func=mdp.robot_body_lin_vel_b, params=EXTRA_PARAMS, history_length=FINAL_HIST_LEN)
    body_ang_vel_extra = ObsTerm(func=mdp.robot_body_ang_vel_b, params=EXTRA_PARAMS,  history_length=FINAL_HIST_LEN)  
    
    # robot_contact_forces = ObsTerm(func=mdp.robot_contact_forces, params={"sensor_cfg": SceneEntityCfg("contact_forces")}, history_length=FINAL_HIST_LEN)
    robot_body_sdf = ObsTerm(func=mdp.robot_body_sdf, params={"command_name": "motion"}, history_length=FINAL_HIST_LEN)
    robot_smplx_contact = ObsTerm(func=mdp.robot_smplx_contact, params={"command_name": "motion"}, history_length=FINAL_HIST_LEN)
    
    # motion_obj_pos = ObsTerm(func=mdp.motion_obj_pos_b_seq, params={"command_name": "motion"})
    # motion_obj_ori = ObsTerm(func=mdp.motion_obj_ori_b_seq, params={"command_name": "motion"})

    motion_obj_pos_rel_all = ObsTerm(func=mdp.motion_obj_pos_rel_all, params={"command_name": "motion", "add_anchor_offset": False}, noise=Unoise(n_min=-0.01, n_max=0.01))
    motion_obj_ori_rel_all = ObsTerm(func=mdp.motion_obj_ori_rel_all, params={"command_name": "motion", "add_anchor_offset": False}, noise=Unoise(n_min=-0.01, n_max=0.01))

    obj_pos_diff_b = ObsTerm(func=mdp.robot_obj_pos_diff_b, params={"command_name": "motion"}, history_length=FINAL_HIST_LEN)
    # obj_ori_diff_b = ObsTerm(func=mdp.robot_obj_rot_diff_b, params={"command_name": "motion"})

@configclass
class TrackWithObjTrajDistillObservationCfg(ObservationCfg):
    # teacher = TrackPrivilegedObsCfg()
    # teacher_residual = TrackWithObjTeacherObservationCfg()
    base_proprio = TrackWithObjPriorDistillObservationCfg().proprio
    base_task = TrackWithObjPriorDistillObservationCfg().task
    base_command = TrackWithObjPriorDistillObservationCfg().command
    
    proprio = ProprioObsCfg().replace(history_length=FINAL_HIST_LEN)
    command = ObjOnlyCommandObsCfg()
    task = ObjOnlyTrackObsCfg().replace(history_length=FINAL_HIST_LEN)
    # pointcloud = ObjOnlyTrackPCDObsCfg()
    
    critic = TrackWithObjTrajCriticObsCfg()
    
    def __post_init__(self):
        # del self.proprio.actions
        # self.command.actions = ProprioObsCfg().actions
        del self.proprio.base_lin_vel
        # del self.task

#==================
# Prior learning
#==================

# B-LH (also used for BLH)
@configclass
class TrackWithObjDMPPriorDistillObservationCfg(ObservationCfg):
    teacher = TrackPrivilegedObsCfg()
    teacher_residual = TrackWithObjTeacherObservationCfg()

    # proprio = ProprioObsCfg()
    proprio_body = BodyProprioObsCfg()
    proprio_hand = HandProprioObsCfg()
    task = TrackWithObjTaskObsCfg()
    command = TrackWithObjCommandObsCfg()
    
    task_body = TrackTaskObsCfg()
    command_body = TrackCommandObsCfg()
    
    data_type_idx = DataTypeIdxCfg()
    

    def __post_init__(self):
        super().__post_init__()
        self.task.obj_bps = TrackWithObjCommandObsCfg().obj_bps
        self.task.actions = ProprioObsCfg().actions
        
        self.task_body.actions = ProprioObsCfg().actions
        # print("REVIVE THIS!!!!")
        # del self.teacher_residual.feet_contact_forces
        del self.command.obj_bps
        del self.proprio
        del self.critic

# B-L-H
@configclass
class TrackWithObjDMPEachHandPriorDistillObservationCfg(ObservationCfg):
    teacher = TrackPrivilegedObsCfg()
    teacher_residual = TrackWithObjTeacherObservationCfg()

    # proprio = ProprioObsCfg()
    proprio_body = BodyProprioObsCfg()
    proprio_lhand = HandProprioObsCfg()
    proprio_rhand = HandProprioObsCfg()
    
    task = TrackWithObjTaskObsCfg()
    command = TrackWithObjCommandObsCfg()
    
    task_body = TrackTaskObsCfg()
    command_body = TrackCommandObsCfg()
    
    data_type_idx = DataTypeIdxCfg()
    

    def __post_init__(self):
        super().__post_init__()
        self.task.obj_bps = TrackWithObjCommandObsCfg().obj_bps
        self.task.actions = ProprioObsCfg().actions
        
        self.task_body.actions = ProprioObsCfg().actions

        del self.command.obj_bps
        del self.proprio
        del self.critic


@configclass
class TrackWithObjDMPPriorDistillWholebodyObservationCfg(ObservationCfg):
    teacher = TrackPrivilegedObsCfg()
    teacher_residual = TrackWithObjTeacherObservationCfg()

    # proprio = ProprioObsCfg()
    proprio_body = BodyProprioObsCfg()
    proprio_hand = HandProprioObsCfg()
    task = TrackWithObjTaskObsCfg()
    command = TrackWithObjCommandObsCfg()
    
    task_body = TrackTaskObsCfg()
    command_body = TrackCommandObsCfg()
    
    data_type_idx = DataTypeIdxCfg()
    

    def __post_init__(self):
        super().__post_init__()
        self.task.obj_bps = TrackWithObjCommandObsCfg().obj_bps
        self.task.actions = ProprioObsCfg().actions
        
        self.task_body.actions = ProprioObsCfg().actions
        
        del self.command.obj_bps
        del self.proprio
        del self.critic


@configclass
class TrackWithObjTrajDistillBodyHandObservationCfg(ObservationCfg):
    # teacher = TrackPrivilegedObsCfg()
    # teacher_residual = TrackWithObjTeacherObservationCfg()
    base_proprio_hand = TrackWithObjDMPPriorDistillObservationCfg().proprio_hand
    base_proprio_body = TrackWithObjDMPPriorDistillObservationCfg().proprio_body
    base_task = TrackWithObjDMPPriorDistillObservationCfg().task
    base_task_body = TrackWithObjDMPPriorDistillObservationCfg().task_body
    base_command = TrackWithObjDMPPriorDistillObservationCfg().command
    base_command_body = TrackWithObjDMPPriorDistillObservationCfg().command_body
    
    # proprio = ProprioObsCfg().replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    # command = ObjOnlyCommandObsCfg(enable_corruption=True)
    # task = ObjOnlyTrackObsCfg().replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    proprio = ProprioObsCfg().replace(history_length=FINAL_HIST_LEN)
    command = ObjOnlyCommandObsCfg()
    task = ObjOnlyTrackObsCfg().replace(history_length=FINAL_HIST_LEN)
    critic = TrackWithObjTrajCriticObsCfg()
    
    def __post_init__(self):
        # del self.proprio.actions
        # self.command.actions = ProprioObsCfg().actions
        del self.proprio.base_lin_vel



@configclass
class TrackWithObjTrajLongCommandCriticObsCfg(TrackWithObjTrajCriticObsCfg):
    motion_obj_pos_long = ObsTerm(func=mdp.motion_obj_pos_b_seq, params={"command_name": "motion", "long":True})
    motion_obj_ori_long = ObsTerm(func=mdp.motion_obj_ori_b_seq, params={"command_name": "motion", "long":True})


@configclass
class TrackWithObjTrajDistillBodyHandLongCommandObservationCfg(ObservationCfg):
    base_proprio_hand = TrackWithObjDMPPriorDistillObservationCfg().proprio_hand
    base_proprio_body = TrackWithObjDMPPriorDistillObservationCfg().proprio_body
    base_task = TrackWithObjDMPPriorDistillObservationCfg().task
    base_task_body = TrackWithObjDMPPriorDistillObservationCfg().task_body
    base_command = TrackWithObjDMPPriorDistillObservationCfg().command
    base_command_body = TrackWithObjDMPPriorDistillObservationCfg().command_body
    
    # proprio = ProprioObsCfg().replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    # command = ObjOnlyCommandObsCfg(enable_corruption=True)
    # task = ObjOnlyTrackObsCfg().replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    proprio = ProprioObsCfg().replace(history_length=FINAL_HIST_LEN)
    command = ObjOnlyLongCommandObsCfg()
    task = ObjOnlyTrackObsCfg().replace(history_length=FINAL_HIST_LEN)
    # critic = TrackWithObjTrajCriticObsCfg()
    critic = TrackWithObjTrajLongCommandCriticObsCfg()
    
    def __post_init__(self):
        # del self.proprio.actions
        # self.command.actions = ProprioObsCfg().actions
        del self.proprio.base_lin_vel



@configclass
class TrackWithObjTrajDistillBodyHandLongCommandStopObservationCfg(TrackWithObjTrajDistillBodyHandLongCommandObservationCfg):
    def __post_init__(self):
        super().__post_init__()
        self.task.obj_pos.params["stoppable"]=True
        self.task.obj_ori.params["stoppable"]=True
        # self.critic.stopped_update = ObsTerm(func=mdp.is_update_stopped, params={"command_name":"motion"})

@configclass
class TrackWithObjTrajDistillBodyHandPCDObservationCfg(ObservationCfg):
    # teacher = TrackPrivilegedObsCfg()
    # teacher_residual = TrackWithObjTeacherObservationCfg()
    base_proprio_hand = TrackWithObjDMPPriorDistillObservationCfg().proprio_hand
    base_proprio_body = TrackWithObjDMPPriorDistillObservationCfg().proprio_body
    base_task = TrackWithObjDMPPriorDistillObservationCfg().task
    base_task_body = TrackWithObjDMPPriorDistillObservationCfg().task_body
    base_command = TrackWithObjDMPPriorDistillObservationCfg().command
    base_command_body = TrackWithObjDMPPriorDistillObservationCfg().command_body
    
    # proprio = ProprioObsCfg().replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    # command = ObjOnlyCommandObsCfg(enable_corruption=True)
    # task = ObjOnlyTrackObsCfg().replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    proprio = ProprioObsCfg().replace(history_length=FINAL_HIST_LEN)
    command = ObjOnlyCommandObsCfg()
    # task = ObjOnlyTrackObsCfg().replace(history_length=FINAL_HIST_LEN)
    task = ObjOnlyTrackObjPoseDiffObjCfg().replace(history_length=FINAL_HIST_LEN)
    critic = TrackWithObjTrajPCDObsCriticObsCfg()
    points = ObjOnlyTrackPCDObsCfg(enable_corruption=True)
    critic_points = ObjOnlyTrackPCDObsCfg()
    
    def __post_init__(self):
        
        del self.command.obj_bps
        # del self.proprio.actions
        # self.command.actions = ProprioObsCfg().actions
        del self.proprio.base_lin_vel

@configclass
class ObjOnlyComPCDCommandObsCfg(ObsGroup):
    motion_obj_pos_rel_all = ObsTerm(func=mdp.motion_obj_pos_rel_all, params={"command_name": "motion", "add_anchor_offset": False}, noise=Unoise(n_min=-0.01, n_max=0.01))
    motion_obj_ori_rel_all = ObsTerm(func=mdp.motion_obj_ori_rel_all, params={"command_name": "motion", "add_anchor_offset": False}, noise=Unoise(n_min=-0.01, n_max=0.01))

@configclass
class ObjOnlyMotionPCDCommandObsCfg(ObsGroup):
    motion_obj_pcd = ObsTerm(func=mdp.motion_mesh_points_b, params={"command_name": "motion", "add_anchor_offset": False}, noise=Unoise(n_min=-0.01, n_max=0.01))
    # motion_obj_pcd = ObsTerm(func=mdp)
    # obj_bps = ObsTerm(func=mdp.bps_code, params={"command_name": "motion"}, noise=Unoise(n_min=0.9, n_max=1.1, operation='scale'))
    # motion_obj_pos = ObsTerm(func=mdp.motion_obj_pos_b_seq, params={"command_name": "motion"}, noise=Unoise(n_min=-0.02, n_max=0.02))
    # motion_obj_ori = ObsTerm(func=mdp.motion_obj_ori_b_seq, params={"command_name": "motion"}, noise=Unoise(n_min=-0.05, n_max=0.05))


@configclass
class TrackWithObjTrajDistillDexAMASSComPCDObservationCfg(ObservationCfg):
    # teacher = TrackPrivilegedObsCfg()
    # teacher_residual = TrackWithObjTeacherObservationCfg()
    # base_task = TrackDexTaskObsCfg()
    # base_command = TrackDexCommandObsCfg()
    
    proprio = ProprioObsCfg().replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    command = ObjOnlyComPCDCommandObsCfg(enable_corruption=True)
    task = ObjOnlyTrackObjPoseDiffObjCfg().replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    
    points = ObjOnlyTrackPCDObsCfg(enable_corruption=True)
    command_points = ObjOnlyMotionPCDCommandObsCfg(enable_corruption=True)
    
    critic = TrackWithObjTrajPCDObsCriticObsCfg(enable_corruption=False)
    critic_points = ObjOnlyTrackPCDObsCfg(enable_corruption=False)
    critic_command_points = ObjOnlyMotionPCDCommandObsCfg(enable_corruption=False)
    
    def __post_init__(self):
        # self.base_task.actions = ProprioObsCfg().actions
        # del self.base_proprio.actions
        self.task.actions = ProprioObsCfg().actions
        del self.proprio.actions
        # del self.proprio.base_lin_vel

@configclass
class TrackWithObjTrajDistillBodyHandComPCDObservationCfg(ObservationCfg):
    # teacher = TrackPrivilegedObsCfg()
    # teacher_residual = TrackWithObjTeacherObservationCfg()
    base_proprio_hand = TrackWithObjDMPPriorDistillObservationCfg().proprio_hand
    base_proprio_body = TrackWithObjDMPPriorDistillObservationCfg().proprio_body
    base_task = TrackWithObjDMPPriorDistillObservationCfg().task
    base_task_body = TrackWithObjDMPPriorDistillObservationCfg().task_body
    base_command = TrackWithObjDMPPriorDistillObservationCfg().command
    base_command_body = TrackWithObjDMPPriorDistillObservationCfg().command_body
    
    # proprio = ProprioObsCfg().replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    # command = ObjOnlyCommandObsCfg(enable_corruption=True)
    # task = ObjOnlyTrackObsCfg().replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    proprio = ProprioObsCfg().replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    command = ObjOnlyComPCDCommandObsCfg(enable_corruption=True)
    task = ObjOnlyTrackObjPoseDiffObjCfg().replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    
    points = ObjOnlyTrackPCDObsCfg(enable_corruption=True)
    command_points = ObjOnlyMotionPCDCommandObsCfg(enable_corruption=True)
    
    critic = TrackWithObjTrajPCDObsCriticObsCfg(enable_corruption=False)
    critic_points = ObjOnlyTrackPCDObsCfg(enable_corruption=False)
    critic_command_points = ObjOnlyMotionPCDCommandObsCfg(enable_corruption=False)
    
    def __post_init__(self):
        
        # del self.command.obj_bps
        # del self.proprio.actions
        # self.command.actions = ProprioObsCfg().actions
        del self.proprio.base_lin_vel


@configclass
class TrackWithObjTrajDistillBodyHandComPCDFinalObservationCfg(ObservationCfg):
    # teacher = TrackPrivilegedObsCfg()
    # teacher_residual = TrackWithObjTeacherObservationCfg()
    # base_proprio_hand = TrackWithObjDMPPriorDistillObservationCfg().proprio_hand
    # base_proprio_body = TrackWithObjDMPPriorDistillObservationCfg().proprio_body
    base_task = TrackWithObjDMPPriorDistillObservationCfg().task
    base_task_body = TrackWithObjDMPPriorDistillObservationCfg().task_body
    base_command = TrackWithObjDMPPriorDistillObservationCfg().command
    base_command_body = TrackWithObjDMPPriorDistillObservationCfg().command_body
    
    # proprio = ProprioObsCfg().replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    # command = ObjOnlyCommandObsCfg(enable_corruption=True)
    # task = ObjOnlyTrackObsCfg().replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    # proprio = ProprioObsCfg().replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    proprio_hand = TrackWithObjDMPPriorDistillObservationCfg().proprio_hand.replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    proprio_body = TrackWithObjDMPPriorDistillObservationCfg().proprio_body.replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    command = ObjOnlyComPCDCommandObsCfg(enable_corruption=True)
    task = ObjOnlyTrackObjPoseDiffObjCfg().replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    
    points = ObjOnlyTrackPCDObsCfg(enable_corruption=True)
    command_points = ObjOnlyMotionPCDCommandObsCfg(enable_corruption=True)
    
    critic = TrackWithObjTrajPCDObsCriticObsCfg(enable_corruption=False)
    critic_points = ObjOnlyTrackPCDObsCfg(enable_corruption=False)
    critic_command_points = ObjOnlyMotionPCDCommandObsCfg(enable_corruption=False)
    
    def __post_init__(self):
        # del self.command.obj_bps
        # del self.proprio.actions
        del self.proprio
        self.task.actions = ProprioObsCfg().actions.replace(history_length=FINAL_HIST_LEN)
        # self.command.actions = ProprioObsCfg().actions
        # del self.proprio.base_lin_vel

@configclass
class CamObsCfg(ObsGroup):
    concatenate_terms = True
    concatenate_dim = 1
    front_cam = ObsTerm(func=mdp.image, noise=Unoise(n_min=-0.01, n_max=0.01), params={"sensor_cfg": SceneEntityCfg("front_camera")})
    left_wrist_cam = ObsTerm(func=mdp.image, noise=Unoise(n_min=-0.01, n_max=0.01), params={"sensor_cfg": SceneEntityCfg("left_wrist_camera")})
    right_wrist_cam = ObsTerm(func=mdp.image, noise=Unoise(n_min=-0.01, n_max=0.01), params={"sensor_cfg": SceneEntityCfg("right_wrist_camera")})


@configclass
class TrackWithObjTrajDistillBodyHandComPCDFinalDistillObservationCfg(ObservationCfg):
    teacher_task = TrackWithObjTrajDistillBodyHandComPCDFinalObservationCfg().task.replace(enable_corruption=False)
    teacher_proprio_hand = TrackWithObjTrajDistillBodyHandComPCDFinalObservationCfg().proprio_hand.replace(enable_corruption=False)
    teacher_proprio_body = TrackWithObjTrajDistillBodyHandComPCDFinalObservationCfg().proprio_body.replace(enable_corruption=False)

    teacher_command = TrackWithObjTrajDistillBodyHandComPCDFinalObservationCfg().command.replace(enable_corruption=False)
    teacher_points = TrackWithObjTrajDistillBodyHandComPCDFinalObservationCfg().points.replace(enable_corruption=False)
    teacher_command_points = TrackWithObjTrajDistillBodyHandComPCDFinalObservationCfg().command_points.replace(enable_corruption=False)

    proprio_hand = TrackWithObjDMPPriorDistillObservationCfg().proprio_hand.replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    proprio_body = TrackWithObjDMPPriorDistillObservationCfg().proprio_body.replace(history_length=FINAL_HIST_LEN, enable_corruption=True)

    points = ObjOnlyTrackPCDObsCfg(enable_corruption=True)

    def __post_init__(self):
        del self.proprio
        del self.task
        
        self.teacher_task.actions = ProprioObsCfg().actions.replace(history_length=FINAL_HIST_LEN)



# deprecated
@configclass
class TrackSequenceCommandObsCfg(ObsGroup): # TODO better naming
    command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})

@configclass
class TrackSeqObservationCfg(ObservationCfg):
    task = TrackTaskObsCfg()
    critic = TrackPrivilegedObsCfg()
    command = TrackSequenceCommandObsCfg()
    
@configclass
class TrackDistillObservationCfg(ObservationCfg):
    proprio = ProprioObsCfg()
    task = TrackTaskObsCfg()
    # command = TrackSingleStepCommandObsCfg() # TODO experiment    
    command = TrackCommandObsCfg()
    teacher = TrackPrivilegedObsCfg()
    # teacher = TrackPrivilegedObsCfg_Old() #!!!!

    def __post_init__(self):
        del self.critic # use teacher not critic


@configclass
class TrackWithObjTrajTrackLongCommandObservationCfg(ObservationCfg):
    proprio = ProprioObsCfg().replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    command = ObjOnlyComPCDCommandObsCfg(enable_corruption=True)
    task = ObjOnlyTrackObjPoseDiffObjCfg().replace(history_length=FINAL_HIST_LEN, enable_corruption=True)
    
    points = ObjOnlyTrackPCDObsCfg(enable_corruption=True)
    command_points = ObjOnlyMotionPCDCommandObsCfg(enable_corruption=True)
    
    critic = TrackWithObjTrajPCDObsCriticObsCfg(enable_corruption=False)
    critic_points = ObjOnlyTrackPCDObsCfg(enable_corruption=False)
    critic_command_points = ObjOnlyMotionPCDCommandObsCfg(enable_corruption=False)
    
    def __post_init__(self):
        del self.proprio.base_lin_vel

@configclass
class TrackDexPrivilegedObsCfg(TrackDexCommandObsCfg, 
                               TrackDexTaskObsCfg, 
                               ProprioObsCfg):
    pass

@configclass
class TrackDexDistillObservationCfg(ObservationCfg):
    proprio = ProprioObsCfg()
    task = TrackDexTaskObsCfg()
    # command = TrackSingleStepCommandObsCfg() # TODO experiment    
    command = TrackDexCommandObsCfg()

    teacher = TrackPrivilegedObsCfg()
    teacher_residual = TrackDexPrivilegedObsCfg()
    
    # teacher = TrackPrivilegedObsCfg_Old() #!!!!

    def __post_init__(self):
        self.task.actions = ProprioObsCfg().actions
        # del self.teacher_residual.feet_contact_forces
        del self.proprio.actions
        del self.critic # use teacher not critic



@configclass
class TrackSequenceCommandObsCfg(ObsGroup): # TODO better naming
    command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})

@configclass
class TrackSeqObservationCfg(ObservationCfg):
    task = TrackTaskObsCfg()
    critic = TrackPrivilegedObsCfg()
    command = TrackSequenceCommandObsCfg()