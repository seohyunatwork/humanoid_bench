from __future__ import annotations
import os
from dataclasses import MISSING
from isaaclab.utils import configclass
from .motion_commands_continuous import MotionCommandContinuous
from .object_motion_commands_continuous import ObjectMotionCommandContinuous
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.markers.config import DEFORMABLE_TARGET_MARKER_CFG
from humanoid_isaac.assets import ASSET_DIR
import isaaclab.sim as sim_utils
from isaaclab.managers import CommandTermCfg
from typing import Mapping

@configclass
class MotionCommandContinuousCfg(CommandTermCfg):
    """Configuration for the motion command."""
    class_type: type = MotionCommandContinuous

    asset_name: str = MISSING

    # body names that are included in the observation
    body_names: list[str] = MISSING
    joint_names: list[str] = MISSING
    retargeted_joint_names: list[str] = MISSING

    # explicit list incl. extended names
    tracked_body_names: list[str] = MISSING

    # [{'joint_name','parent_name','pos','rot'}] as in H1-hand
    extend_config: list[dict] | None = None

    motionlib_cfg: Mapping = MISSING
    anchor_body_name: str = MISSING

    pose_range: dict[str, tuple[float, float]] = {}
    velocity_range: dict[str, tuple[float, float]] = {}
    joint_position_range: tuple[float, float] = (0.0, 0.0)

    eval_mode: bool = False
    max_clip_seconds: float = 10.0
    update_window_sec: float = 10.0
    min_clip_seconds: float = 0.1
    bin_size : float = 0.

    min_completion_level: float = 0.0
    press_coeff: float = 0.04
    sigma_sec: float = 2.0
    gamma: float = 0.67
    priortize_init_prob: float = 0.05
    press_ema: float = 0.5
    ema_press : bool = False

    randomize_heading: bool = False  # not used
    use_adaptive_sampling: bool = True
    use_curriculum_threshold: bool = True

    threshold_min: float = 0.15
    threshold_low: float = 0.25   # used if curriculum is disabled
    threshold_high: float = 0.6

    curriculum_log_freq: int = 1000
    motion_command_length: int = 10
    verbose: bool = False
    
    completion_checkpoint_path : str = ""

    anchor_visualizer_cfg: VisualizationMarkersCfg = DEFORMABLE_TARGET_MARKER_CFG.replace(
        prim_path="/Visuals/Command/pose"
    )
    body_visualizer_cfg: VisualizationMarkersCfg = DEFORMABLE_TARGET_MARKER_CFG.replace(
        prim_path="/Visuals/Command/pose"
    )
    goal_visualizer_cfg: VisualizationMarkersCfg = DEFORMABLE_TARGET_MARKER_CFG.replace(
        prim_path="/Visuals/Command/pose"
    )

    def __post_init__(self):
        # Anchor marker styling
        self.anchor_visualizer_cfg.markers["target"].radius = 0.03
        self.anchor_visualizer_cfg.markers["target"].visual_material = sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.0, 1.0, 0.0)
        )

        # Current body marker styling
        self.body_visualizer_cfg.markers["target"].radius = 0.05
        self.body_visualizer_cfg.markers["target"].visual_material = sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.0, 0.0, 1.0)
        )

        # Goal body marker styling
        self.goal_visualizer_cfg.markers["target"].radius = 0.03
        self.goal_visualizer_cfg.markers["target"].visual_material = sim_utils.PreviewSurfaceCfg(
            diffuse_color=(1.0, 0.0, 0.0)
        )


@configclass
class ObjectMotionCommandContinuousCfg(MotionCommandContinuousCfg):
    """Configuration for the motion command."""
    class_type: type = ObjectMotionCommandContinuous
    tracked_body_names_base: list[str] = MISSING
    retargeted_joint_names_obj: list[str] = MISSING
    extend_config_obj: list[dict] | None = None
    obj_name: str = "object"
    table_name: str = "table"
    bps_root_dir: str = str(os.path.join(ASSET_DIR, "objects_new"))

    pos_natural_freq = 2.5*2*3.14 # rad/s
    rot_natural_freq = 2.5*2*3.14
    zeta = 1.0
    
    ready_pos_natural_freq = 10.0*2*3.14
    ready_rot_natural_freq = 5*2*3.14
    ready_pos_zeta = 0.6
    ready_rot_zeta = 0.3
    
    threshold_min: float = 0.05
    threshold_low: float = 0.1   # used if curriculum is disabled
    threshold_high: float = 0.3
    press_ema: float = 0.2
    
    object_pose_range : dict[str, tuple[float, float]] = {}
    object_velocity_range : dict[str, tuple[float, float]] = {}
    
    virtual_force_ratio_init = 0.4
    virtual_curriculum_discount = 0.02
    vf_checkpoint_path : str = ""
    
    no_virtual_force = True
    # contact_bodies : list[dict] = MISSING
    contact_window: float = 2.0
    contact_body_to_body: dict = MISSING
    contact_sensor_name: str = "object_contact_forces"
    ready_step: int = 50
    recovery_steps: int = 100
    
    smplx_to_robot: dict = MISSING
    
    obj_error_scale: float = 0.5
    table_z_offset: float = 0.01
    
    # eval
    eval_method : str = "distribute" # if distribute, different motions are assigned to different envs.
    eval_threshold : float = 0.1
    
    # psi
    use_psi : bool = False
    psi_buffer_size : int = 3
    psi_window_front : int = 15
    psi_window_back : int = 15
    psi_min_ep_len : int = 50
    psi_min_score : float = 0.5
    # start_init_prob : float = 0.01
    random_init_prob: float = 0.05 # with this probability, start from +- random_init_window from the selected motion
    random_init_window: int = 25 # this is to prevent falling psi trapped in bad initial position.
    # reset_prob: float = 0.0
    priortize_within_init_prob : float = 0.0
    custom_obj_density : bool = False
    custom_obj_friction : bool = False
    
    filter_penetration : bool = False
    min_completion_level = 0.01
    # synthetic trajectories
    @configclass
    class TrajectoryGeneratorConfig:
        dtheta_max : float = 1.
        speed_min : float = 0.
        speed_max : float = 1.
        accel_max : float = 3.
        w_max : float = 1.
        alpha_max : float = 2.
        sharp_turn_prob : float = 0.05
        raise_time : float = 0.5
        table_removal_time_interval : tuple[float] = (2.5,3.5)
        rotation_change_interval : tuple[float] = (1.0, 2.5)
        max_episode_length : int = 500
        z_range: tuple[float] = (0.1, 1.5)
        dz_max : float = 0.3
        lift_xy_limit : float = 0.15
        # large_configs
        dtheta_max_L : float = 1.
        speed_min_L : float = 0.
        speed_max_L : float = 1.0
        accel_max_L : float = 2.0
        w_max_L : float = 0.4
        alpha_max_L : float = 0.2
        sharp_turn_prob_L : float = 0.02
        z_range_L : tuple[float] = (0.1, 1.0)
        dz_max_L : float = 0.2
        surf_pts_z_offset : float = 0.01
        lift_only: bool = False
        # drag
        drag_prob : float = 0.33
        dtheta_max_drag : float = 0.5
        speed_min_drag : float = 0.
        speed_max_drag : float = 1.0
        accel_max_drag : float = 2.0
        w_max_drag : float = 0.25
        alpha_max_drag : float = 0.05
        sharp_turn_prob_drag : float = 0.02
        trap_alpha_base_L : float = 0.1
        raise_time_L : float = 1.0
        # custom_obj_trajs_path : str = ""
        
    # trajectory generation randomization
    trajgen_pose_range : dict[str, tuple[float, float]] = {
        "x": (-0.1, 0.1),
        "y": (-0.1, 0.1),
        "z": (0., 0.),
        "roll": (0., 0.),
        "pitch": (0., 0.),
        "yaw": (-3.14, 3.14),
        # "x": (-0.05, 0.05),
        # "y": (-0.05, 0.05),
        # "z": (-0.05, 0.05),
        # "roll": (-0.1, 0.1),
        # "pitch": (-0.1, 0.1),
        # "yaw": (-0.1, 0.1),
    }
    
    # randomization for objs
    # TODO
    pose_range_gentraj: dict[str, tuple[float, float]] = {} # randomizes the starting pose of object
    velocity_range_gentraj: dict[str, tuple[float, float]] = {}
    joint_position_range_gentraj: tuple[float, float] = (0.0, 0.0)
    random_ref_init_prob_gentraj : float = 0.5
    # random_ref_init_file_path: str = "/root/Humanoid-IsaacLab/humanoid/amass_lafan_g1/static_dump_max100_merged_with_root.pkl"
    random_ref_init_file_path: str = "default_pos.pkl"

    pose_range_gentraj_L: dict[str, tuple[float, float]] = {
        "x": (-0.1, 0.1),
        "y": (-0.1, 0.1),
        "z": (-0.01, 0.01),
        "roll": (-0.1, 0.1),
        "pitch": (-0.1, 0.1),
        "yaw": (-0.1, 0.1),
    }

    velocity_range_gentraj_L: dict[str, tuple[float, float]] = {
        "x": (-0.5, 0.5),
        "y": (-0.5, 0.5),
        "z": (-0.2, 0.2),
        "roll": (-0.52, 0.52),
        "pitch": (-0.52, 0.52),
        "yaw": (-0.78, 0.78),
    }
    joint_position_range_gentraj_L: tuple[float, float] = (-0.1,0.1)

    traj_gen_config : TrajectoryGeneratorConfig = TrajectoryGeneratorConfig()
    use_gen_trajs : bool = False
    fixed_gen_trajs_ratio : float = -1.0
    init_gen_trajs_ratio : float = 0.
    randomize_when_gentraj : bool = False
    vis_all : bool = False
    
    body_motionlib_cfg: Mapping | None = None
    # obj_env_ratio = 0.25
    dummy_ratio : float = 0.
    use_large: bool = False

    longer_obj_command_ids : list = [20, 40, 60, 80, 100]
    obj_z_offset : float = 0.
    bug_fix : bool = False
    
    finger_joint_normals : dict = {
        'left_hand_index_0_link'  : [ 0,-1, 0],
        'left_hand_index_1_link'  : [ 0,-1, 0],
        'left_hand_middle_0_link' : [ 0,-1, 0],
        'left_hand_middle_1_link' : [ 0,-1, 0],
        'left_hand_thumb_0_link'  : [ 1, 0, 0],
        'left_hand_thumb_1_link'  : [ 1, 0, 0],
        'left_hand_thumb_2_link'  : [ 1, 0, 0],
        'right_hand_index_0_link' : [ 0, 1, 0],
        'right_hand_index_1_link' : [ 0, 1, 0],
        'right_hand_middle_0_link': [ 0, 1, 0],
        'right_hand_middle_1_link': [ 0, 1, 0],
        'right_hand_thumb_0_link' : [ 1, 0, 0],
        'right_hand_thumb_1_link' : [ 1, 0, 0],
        'right_hand_thumb_2_link' : [ 1, 0, 0],
     } # TODO move to somewhere
    
    filter_outside_contact : bool = False
    
    obj_pose_delay_prob : float = 0.
    obj_pose_max_delay : int = 2
    
    obj_state_stop_prob : float = 0.
    obj_state_stop_after_range : list[int] = [50, 100]

    random_anchor_offset_range : dict[str, tuple[float, float]] = {
        "x": (-0.01, 0.01),
        "y": (-0.01, 0.01),
        "z": (-0.01, 0.01),
        "roll": (-0.03, 0.03),
        "pitch": (-0.1, 0.1),
        "yaw": (-0.03, 0.03),
    }
    randomize_anchor_offset : bool = False
    pose_update_skip_prob : float = 0.

    randomize_table : bool = False
    table_height_range : list[float] = [0.0, 1.1]
    randomize_table_relative : bool = False
    table_height_relative_range : list[float] = [-0.1, 0.1]
    
    additional_init_states_path: str = ""
    include_vf_in_curr : bool = False
    no_vf_for_small_objs : bool = False
    no_psi_for_vf_init : bool = False
    load_mirrored_bps : bool = False

    infer_pregrasp_pose : bool = False
    pregrasp_pose_path : str = "/data3/minu/GRAB/grab_hands_fk.pkl" # TODO remove
    pregrasp_link_names_r : list[str] = ['right_hand_index_0_link', 'right_hand_index_1_link', 'right_hand_index_finger_tip', 'right_hand_middle_0_link', 'right_hand_middle_1_link', 'right_hand_middle_finger_tip', 'right_hand_thumb_0_link', 'right_hand_thumb_1_link', 'right_hand_thumb_2_link', 'right_hand_thumb_finger_tip',]
    pregrasp_link_names_l : list[str] = ['left_hand_index_0_link', 'left_hand_index_1_link', 'left_hand_index_finger_tip', 'left_hand_middle_0_link', 'left_hand_middle_1_link', 'left_hand_middle_finger_tip', 'left_hand_thumb_0_link', 'left_hand_thumb_1_link', 'left_hand_thumb_2_link', 'left_hand_thumb_finger_tip']
    pregrasp_time : float = 2.

    save_generated_trajs : bool = False