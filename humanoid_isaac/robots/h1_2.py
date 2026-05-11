import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from humanoid_isaac.assets import ASSET_DIR

H12_CFG_WITH_INSPIRE_HAND = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/robots/h1_2/h1_2_26dof_with_inspire_rev_1_0.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=True,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=30.0,
            max_angular_velocity=60.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # HOME keyframe-like standing pose (mjlab reference).
        pos=(0.0, 0.0, 0.98),
        joint_pos={
            # legs joints
            "left_hip_yaw_joint": 0.0,
            "left_hip_roll_joint": 0.0,
            "left_hip_pitch_joint": -0.28,
            "left_knee_joint": 0.79,
            "left_ankle_pitch_joint": -0.52,
            "left_ankle_roll_joint": 0.0,
            "right_hip_yaw_joint": 0.0,
            "right_hip_roll_joint": 0.0,
            "right_hip_pitch_joint": -0.28,
            "right_knee_joint": 0.79,
            "right_ankle_pitch_joint": -0.52,
            "right_ankle_roll_joint": 0.0,
            # arms joints
            "left_shoulder_pitch_joint": 0.28,
            "left_shoulder_roll_joint": 0.0,
            "left_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": 0.52,
            "left_wrist_roll_joint": 0.0,
            "left_wrist_pitch_joint": 0.0,
            "left_wrist_yaw_joint": 0.0,
            "right_shoulder_pitch_joint": 0.28,
            "right_shoulder_roll_joint": 0.0,
            "right_shoulder_yaw_joint": 0.0,
            "right_elbow_joint": 0.52,
            "right_wrist_roll_joint": 0.0,
            "right_wrist_pitch_joint": 0.0,
            "right_wrist_yaw_joint": 0.0,
            # fingers joints
            "L_index_proximal_joint": 0.0,
            "L_index_intermediate_joint": 0.0,
            "L_middle_proximal_joint": 0.0,
            "L_middle_intermediate_joint": 0.0,
            "L_pinky_proximal_joint": 0.0,
            "L_pinky_intermediate_joint": 0.0,
            "L_ring_proximal_joint": 0.0,
            "L_ring_intermediate_joint": 0.0,
            "L_thumb_proximal_yaw_joint": 0.0,
            "L_thumb_proximal_pitch_joint": 0.0,
            "L_thumb_intermediate_joint": 0.0,
            "L_thumb_distal_joint": 0.0,
            "R_index_proximal_joint": 0.0,
            "R_index_intermediate_joint": 0.0,
            "R_middle_proximal_joint": 0.0,
            "R_middle_intermediate_joint": 0.0,
            "R_pinky_proximal_joint": 0.0,
            "R_pinky_intermediate_joint": 0.0,
            "R_ring_proximal_joint": 0.0,
            "R_ring_intermediate_joint": 0.0,
            "R_thumb_proximal_yaw_joint": 0.0,
            "R_thumb_proximal_pitch_joint": 0.0,
            "R_thumb_intermediate_joint": 0.0,
            "R_thumb_distal_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        # Hips: velocity 23
        "hips_m107_24_2": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_yaw_joint",
                ".*_hip_pitch_joint",
                ".*_hip_roll_joint",
                "torso_joint",
            ],
            effort_limit_sim=200.0,
            velocity_limit_sim=23.0,
            stiffness=98.7,
            damping=6.3,
            armature=0.025,
        ),

        # Knees: velocity 14
        "knees_m107_24_1": ImplicitActuatorCfg(
            joint_names_expr=[".*_knee_joint"],
            effort_limit_sim=300.0,
            velocity_limit_sim=14.0,
            stiffness=157.7,
            damping=10.1,
            armature=0.04,
        ),

        # Ankles + shoulder pitch/roll: velocity 9
        "ankles_shoulders_go2hv_1": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_ankle_pitch_joint",
                ".*_ankle_roll_joint",
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
            ],
            effort_limit_sim=40.0,
            velocity_limit_sim=9.0,
            stiffness=19.7,
            damping=1.3,
            armature=0.005,
        ),

        # Shoulder yaw + elbow + wrists: URDF가 섞여있어서 dict로 분리 (yaw/elbow=20, wrists=31.4)
        "upper_go2hv_2": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
                ".*_wrist_pitch_joint",
                ".*_wrist_roll_joint",
                ".*_wrist_yaw_joint",
            ],
            effort_limit_sim=18.0,
            velocity_limit_sim={
                "left_shoulder_yaw_joint": 20.0,
                "right_shoulder_yaw_joint": 20.0,
                "left_elbow_joint": 20.0,
                "right_elbow_joint": 20.0,
                "left_wrist_roll_joint": 31.4,
                "right_wrist_roll_joint": 31.4,
                "left_wrist_pitch_joint": 31.4,
                "right_wrist_pitch_joint": 31.4,
                "left_wrist_yaw_joint": 31.4,
                "right_wrist_yaw_joint": 31.4,
            },
            stiffness=7.9,
            damping=0.5,
            armature=0.002,
        ),

        # Hands: URDF velocity 0.5
        "hands": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_index_proximal_joint",
                ".*_index_intermediate_joint",
                ".*_middle_proximal_joint",
                ".*_middle_intermediate_joint",
                ".*_pinky_proximal_joint",
                ".*_pinky_intermediate_joint",
                ".*_ring_proximal_joint",
                ".*_ring_intermediate_joint",
                ".*_thumb_proximal_yaw_joint",
                ".*_thumb_proximal_pitch_joint",
                ".*_thumb_intermediate_joint",
                ".*_thumb_distal_joint",
            ],
            effort_limit_sim=8.0,
            velocity_limit_sim=0.5,
            stiffness=2.0,
            damping=0.1,
            armature=0.001,
        ),
    },
)

H12_CFG_WITH_INSPIRE_HAND_SCALE = {}
H12_CFG_WITH_INSPIRE_HAND_CLIP = {}
for a in H12_CFG_WITH_INSPIRE_HAND.actuators.values():
    e = a.effort_limit_sim
    s = a.stiffness
    names = a.joint_names_expr
    if not isinstance(e, dict):
        e = {n: e for n in names}
    if not isinstance(s, dict):
        s = {n: s for n in names}
    for n in names:
        if n in e and n in s and s[n]:
            H12_CFG_WITH_INSPIRE_HAND_SCALE[n] = 0.25 * e[n] / s[n]
            H12_CFG_WITH_INSPIRE_HAND_CLIP[n] = [-5*e[n] / s[n], 5*e[n] / s[n]]

H12_BASE_NAME = "torso_link"
H12_JOINT_NAMES = ['left_hip_yaw_joint', 'right_hip_yaw_joint', 'torso_joint', 'left_hip_pitch_joint', 'right_hip_pitch_joint', 'left_shoulder_pitch_joint', 'right_shoulder_pitch_joint', 'left_hip_roll_joint', 'right_hip_roll_joint', 'left_shoulder_roll_joint', 'right_shoulder_roll_joint', 'left_knee_joint', 'right_knee_joint', 'left_shoulder_yaw_joint', 'right_shoulder_yaw_joint', 'left_ankle_pitch_joint', 'right_ankle_pitch_joint', 'left_elbow_joint', 'right_elbow_joint', 'left_ankle_roll_joint', 'right_ankle_roll_joint', 'left_wrist_roll_joint', 'right_wrist_roll_joint', 'left_wrist_pitch_joint', 'right_wrist_pitch_joint', 'left_wrist_yaw_joint', 'right_wrist_yaw_joint', 'L_index_proximal_joint', 'L_middle_proximal_joint', 'L_pinky_proximal_joint', 'L_ring_proximal_joint', 'L_thumb_proximal_yaw_joint', 'R_index_proximal_joint', 'R_middle_proximal_joint', 'R_pinky_proximal_joint', 'R_ring_proximal_joint', 'R_thumb_proximal_yaw_joint', 'L_index_intermediate_joint', 'L_middle_intermediate_joint', 'L_pinky_intermediate_joint', 'L_ring_intermediate_joint', 'L_thumb_proximal_pitch_joint', 'R_index_intermediate_joint', 'R_middle_intermediate_joint', 'R_pinky_intermediate_joint', 'R_ring_intermediate_joint', 'R_thumb_proximal_pitch_joint', 'L_thumb_intermediate_joint', 'R_thumb_intermediate_joint', 'L_thumb_distal_joint', 'R_thumb_distal_joint']
H12_BODY_NAMES = ['pelvis', 'left_hip_yaw_link', 'right_hip_yaw_link', 'torso_link', 'left_hip_pitch_link', 'right_hip_pitch_link', 'camera_link', 'imu_link', 'left_shoulder_pitch_link', 'lidar_link', 'logo_link', 'right_shoulder_pitch_link', 'left_hip_roll_link', 'right_hip_roll_link', 'left_shoulder_roll_link', 'right_shoulder_roll_link', 'left_knee_link', 'right_knee_link', 'left_shoulder_yaw_link', 'right_shoulder_yaw_link', 'left_ankle_pitch_link', 'right_ankle_pitch_link', 'left_elbow_link', 'right_elbow_link', 'left_ankle_roll_link', 'right_ankle_roll_link', 'left_wrist_roll_link', 'right_wrist_roll_link', 'left_wrist_pitch_link', 'right_wrist_pitch_link', 'left_wrist_yaw_link', 'right_wrist_yaw_link', 'L_hand_base_link', 'left_hand_camera_base_link', 'R_hand_base_link', 'right_hand_camera_base_link', 'L_index_proximal', 'L_middle_proximal', 'L_pinky_proximal', 'L_ring_proximal', 'L_thumb_proximal_base', 'R_index_proximal', 'R_middle_proximal', 'R_pinky_proximal', 'R_ring_proximal', 'R_thumb_proximal_base', 'L_index_intermediate', 'L_middle_intermediate', 'L_pinky_intermediate', 'L_ring_intermediate', 'L_thumb_proximal', 'R_index_intermediate', 'R_middle_intermediate', 'R_pinky_intermediate', 'R_ring_intermediate', 'R_thumb_proximal', 'L_thumb_intermediate', 'R_thumb_intermediate', 'L_thumb_distal', 'R_thumb_distal']

