import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from .actuators import DelayedImplicitActuatorCfg
from humanoid_isaac.assets import ASSET_DIR
from .g1_camera_configs import *

ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425

NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10Hz
DAMPING_RATIO = 2.0

STIFFNESS_5020 = ARMATURE_5020 * NATURAL_FREQ**2
STIFFNESS_7520_14 = ARMATURE_7520_14 * NATURAL_FREQ**2
STIFFNESS_7520_22 = ARMATURE_7520_22 * NATURAL_FREQ**2
STIFFNESS_4010 = ARMATURE_4010 * NATURAL_FREQ**2

DAMPING_5020 = 2.0 * DAMPING_RATIO * ARMATURE_5020 * NATURAL_FREQ
DAMPING_7520_14 = 2.0 * DAMPING_RATIO * ARMATURE_7520_14 * NATURAL_FREQ
DAMPING_7520_22 = 2.0 * DAMPING_RATIO * ARMATURE_7520_22 * NATURAL_FREQ
DAMPING_4010 = 2.0 * DAMPING_RATIO * ARMATURE_4010 * NATURAL_FREQ


H_ARM_I_MCP = 5e-4
H_ARM_I_IP  = 2e-4

H_K_MCP     = 11.67     # index_0, middle_0
H_K_THUMB0  = 16.33     # thumb_0
H_K_IP      = 14.0      # index_1, middle_1, thumb_1, thumb_2

H_C_MCP     = 0.168
H_C_THUMB0  = 0.199
H_C_IP      = 0.116



G1_DEX3_CFG_OLD = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/robots/g1/g1_dex3.usd",
        # usd_path=f"{ASSET_DIR}/robots/g1/g1_dex3_feet_circle_removed_ch_32.usd",
        # usd_path=f"{ASSET_DIR}/robots/g1/g1_dex3_feet_circle_togther_cd_4_32.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=16
        ),
        # collision_props=sim_utils.CollisionPropertiesCfg(
        #     torsional_patch_radius=0.01
        # )
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.76),
        joint_pos={
            ".*_hip_pitch_joint": -0.312,
            ".*_knee_joint": 0.669,
            ".*_ankle_pitch_joint": -0.363,
            ".*_elbow_joint": 0.6,
            "left_shoulder_roll_joint": 0.2,
            "left_shoulder_pitch_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            "right_shoulder_pitch_joint": 0.2,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        "legs": DelayedImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_yaw_joint",
                ".*_hip_roll_joint",
                ".*_hip_pitch_joint",
                ".*_knee_joint",
            ],
            effort_limit_sim={
                ".*_hip_yaw_joint": 88.0,
                ".*_hip_roll_joint": 139.0,
                ".*_hip_pitch_joint": 88.0,
                ".*_knee_joint": 139.0,
            },
            velocity_limit_sim={
                ".*_hip_yaw_joint": 32.0,
                ".*_hip_roll_joint": 20.0,
                ".*_hip_pitch_joint": 32.0,
                ".*_knee_joint": 20.0,
            },
            stiffness={
                ".*_hip_pitch_joint": STIFFNESS_7520_14,
                ".*_hip_roll_joint": STIFFNESS_7520_22,
                ".*_hip_yaw_joint": STIFFNESS_7520_14,
                ".*_knee_joint": STIFFNESS_7520_22,
            },
            damping={
                ".*_hip_pitch_joint": DAMPING_7520_14,
                ".*_hip_roll_joint": DAMPING_7520_22,
                ".*_hip_yaw_joint": DAMPING_7520_14,
                ".*_knee_joint": DAMPING_7520_22,
            },
            armature={
                ".*_hip_pitch_joint": ARMATURE_7520_14,
                ".*_hip_roll_joint": ARMATURE_7520_22,
                ".*_hip_yaw_joint": ARMATURE_7520_14,
                ".*_knee_joint": ARMATURE_7520_22,
            },
        ),
        "feet": DelayedImplicitActuatorCfg(
            effort_limit_sim=50.0,
            velocity_limit_sim=37.0,
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            stiffness=2.0 * STIFFNESS_5020,
            damping=2.0 * DAMPING_5020,
            armature=2.0 * ARMATURE_5020,
        ),
        "waist": DelayedImplicitActuatorCfg(
            effort_limit_sim=50,
            velocity_limit_sim=37.0,
            joint_names_expr=["waist_roll_joint", "waist_pitch_joint"],
            stiffness=2.0 * STIFFNESS_5020,
            damping=2.0 * DAMPING_5020,
            armature=2.0 * ARMATURE_5020,
        ),
        "waist_yaw": DelayedImplicitActuatorCfg(
            effort_limit_sim=88,
            velocity_limit_sim=32.0,
            joint_names_expr=["waist_yaw_joint"],
            stiffness=STIFFNESS_7520_14,
            damping=DAMPING_7520_14,
            armature=ARMATURE_7520_14,
        ),
        "arms": DelayedImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
                ".*_wrist_roll_joint",
                ".*_wrist_pitch_joint",
                ".*_wrist_yaw_joint",
            ],
            effort_limit_sim={
                ".*_shoulder_pitch_joint": 25.0,
                ".*_shoulder_roll_joint": 25.0,
                ".*_shoulder_yaw_joint": 25.0,
                ".*_elbow_joint": 25.0,
                ".*_wrist_roll_joint": 25.0,
                ".*_wrist_pitch_joint": 5.0,
                ".*_wrist_yaw_joint": 5.0,
            },
            velocity_limit_sim={
                ".*_shoulder_pitch_joint": 37.0,
                ".*_shoulder_roll_joint": 37.0,
                ".*_shoulder_yaw_joint": 37.0,
                ".*_elbow_joint": 37.0,
                ".*_wrist_roll_joint": 37.0,
                ".*_wrist_pitch_joint": 22.0,
                ".*_wrist_yaw_joint": 22.0,
            },
            stiffness={
                ".*_shoulder_pitch_joint": STIFFNESS_5020,
                ".*_shoulder_roll_joint": STIFFNESS_5020,
                ".*_shoulder_yaw_joint": STIFFNESS_5020,
                ".*_elbow_joint": STIFFNESS_5020,
                ".*_wrist_roll_joint": STIFFNESS_5020,
                ".*_wrist_pitch_joint": STIFFNESS_4010,
                ".*_wrist_yaw_joint": STIFFNESS_4010,
            },
            damping={
                ".*_shoulder_pitch_joint": DAMPING_5020,
                ".*_shoulder_roll_joint": DAMPING_5020,
                ".*_shoulder_yaw_joint": DAMPING_5020,
                ".*_elbow_joint": DAMPING_5020,
                ".*_wrist_roll_joint": DAMPING_5020,
                ".*_wrist_pitch_joint": DAMPING_4010,
                ".*_wrist_yaw_joint": DAMPING_4010,
            },
            armature={
                ".*_shoulder_pitch_joint": ARMATURE_5020,
                ".*_shoulder_roll_joint": ARMATURE_5020,
                ".*_shoulder_yaw_joint": ARMATURE_5020,
                ".*_elbow_joint": ARMATURE_5020,
                ".*_wrist_roll_joint": ARMATURE_5020,
                ".*_wrist_pitch_joint": ARMATURE_4010,
                ".*_wrist_yaw_joint": ARMATURE_4010,
            },
        ),
        "hands": DelayedImplicitActuatorCfg(
            # brought from https://github.com/unitreerobotics/unitree_sim_isaaclab/
            joint_names_expr=[
                ".*_hand_index_0_joint",
                ".*_hand_middle_0_joint",
                ".*_hand_thumb_0_joint",
                ".*_hand_index_1_joint",
                ".*_hand_middle_1_joint",
                ".*_hand_thumb_1_joint",
                ".*_hand_thumb_2_joint",
            ],
            effort_limit_sim={
                ".*_hand_index_0_joint": 1.4,
                ".*_hand_middle_0_joint": 1.4,
                ".*_hand_thumb_0_joint":  2.45,
                ".*_hand_index_1_joint": 1.4,
                ".*_hand_middle_1_joint": 1.4,
                ".*_hand_thumb_1_joint":  1.4,
                ".*_hand_thumb_2_joint":  1.4,
            },
            velocity_limit_sim={
                ".*_hand_index_0_joint": 12,
                ".*_hand_middle_0_joint": 12,
                ".*_hand_thumb_0_joint":  3.14,
                ".*_hand_index_1_joint": 12,
                ".*_hand_middle_1_joint": 12,
                ".*_hand_thumb_1_joint":  12,
                ".*_hand_thumb_2_joint":  12,
            },
            stiffness={
                ".*_hand_index_0_joint": H_K_MCP, # 11.67
                ".*_hand_middle_0_joint": H_K_MCP,
                ".*_hand_thumb_0_joint":  H_K_THUMB0, # 16.33
                ".*_hand_index_1_joint": H_K_IP, # 14.0
                ".*_hand_middle_1_joint": H_K_IP, 
                ".*_hand_thumb_1_joint":  H_K_IP,
                ".*_hand_thumb_2_joint":  H_K_IP,
            },
            damping={
                ".*_hand_index_0_joint": H_C_MCP, # 0.168
                ".*_hand_middle_0_joint": H_C_MCP, 
                ".*_hand_thumb_0_joint":  H_C_THUMB0, # 0.199
                ".*_hand_index_1_joint": H_C_IP, # 0.168
                ".*_hand_middle_1_joint": H_C_IP, 
                ".*_hand_thumb_1_joint":  H_C_IP,
                ".*_hand_thumb_2_joint":  H_C_IP,
            },
            armature={
                ".*_hand_index_0_joint": H_ARM_I_MCP,
                ".*_hand_middle_0_joint": H_ARM_I_MCP,
                ".*_hand_thumb_0_joint":  H_ARM_I_MCP,
                ".*_hand_index_1_joint": H_ARM_I_IP,
                ".*_hand_middle_1_joint": H_ARM_I_IP,
                ".*_hand_thumb_1_joint":  H_ARM_I_IP,
                ".*_hand_thumb_2_joint":  H_ARM_I_IP,
            }
        ),
    },
)

G1_DEX3_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        # usd_path=f"{ASSET_DIR}/robots/g1/g1_dex3.usd",
        # usd_path=f"{ASSET_DIR}/robots/g1/g1_dex3_capsule.usd",
        usd_path=f"{ASSET_DIR}/robots/g1/g1_dex3_capsule.usd",
        # usd_path=f"{ASSET_DIR}/robots/g1/g1_dex3_capsule_simplified.usd",
        # usd_path=f"{ASSET_DIR}/robots/g1/g1_dex3_feet_circle_removed_ch_32.usd",
        # usd_path=f"{ASSET_DIR}/robots/g1/g1_dex3_feet_circle_togther_cd_4_32.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.76),
        joint_pos={
            ".*_hip_pitch_joint": -0.312,
            ".*_knee_joint": 0.669,
            ".*_ankle_pitch_joint": -0.363,
            ".*_elbow_joint": 0.6,
            "left_shoulder_roll_joint": 0.2,
            "left_shoulder_pitch_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            "right_shoulder_pitch_joint": 0.2,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        "legs": DelayedImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_yaw_joint",
                ".*_hip_roll_joint",
                ".*_hip_pitch_joint",
                ".*_knee_joint",
            ],
            effort_limit_sim={
                ".*_hip_yaw_joint": 88.0,
                ".*_hip_roll_joint": 139.0,
                ".*_hip_pitch_joint": 88.0,
                ".*_knee_joint": 139.0,
            },
            velocity_limit_sim={
                ".*_hip_yaw_joint": 32.0,
                ".*_hip_roll_joint": 20.0,
                ".*_hip_pitch_joint": 32.0,
                ".*_knee_joint": 20.0,
            },
            stiffness={
                ".*_hip_pitch_joint": STIFFNESS_7520_14,
                ".*_hip_roll_joint": STIFFNESS_7520_22,
                ".*_hip_yaw_joint": STIFFNESS_7520_14,
                ".*_knee_joint": STIFFNESS_7520_22,
            },
            damping={
                ".*_hip_pitch_joint": DAMPING_7520_14,
                ".*_hip_roll_joint": DAMPING_7520_22,
                ".*_hip_yaw_joint": DAMPING_7520_14,
                ".*_knee_joint": DAMPING_7520_22,
            },
            armature={
                ".*_hip_pitch_joint": ARMATURE_7520_14,
                ".*_hip_roll_joint": ARMATURE_7520_22,
                ".*_hip_yaw_joint": ARMATURE_7520_14,
                ".*_knee_joint": ARMATURE_7520_22,
            },
        ),
        "feet": DelayedImplicitActuatorCfg(
            effort_limit_sim=50.0,
            velocity_limit_sim=37.0,
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            stiffness=2.0 * STIFFNESS_5020,
            damping=2.0 * DAMPING_5020,
            armature=2.0 * ARMATURE_5020,
        ),
        "waist": DelayedImplicitActuatorCfg(
            effort_limit_sim=50,
            velocity_limit_sim=37.0,
            joint_names_expr=["waist_roll_joint", "waist_pitch_joint"],
            stiffness=2.0 * STIFFNESS_5020,
            damping=2.0 * DAMPING_5020,
            armature=2.0 * ARMATURE_5020,
        ),
        "waist_yaw": DelayedImplicitActuatorCfg(
            effort_limit_sim=88,
            velocity_limit_sim=32.0,
            joint_names_expr=["waist_yaw_joint"],
            stiffness=STIFFNESS_7520_14,
            damping=DAMPING_7520_14,
            armature=ARMATURE_7520_14,
        ),
        "arms": DelayedImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
                ".*_wrist_roll_joint",
                ".*_wrist_pitch_joint",
                ".*_wrist_yaw_joint",
            ],
            effort_limit_sim={
                ".*_shoulder_pitch_joint": 25.0,
                ".*_shoulder_roll_joint": 25.0,
                ".*_shoulder_yaw_joint": 25.0,
                ".*_elbow_joint": 25.0,
                ".*_wrist_roll_joint": 25.0,
                ".*_wrist_pitch_joint": 5.0,
                ".*_wrist_yaw_joint": 5.0,
            },
            velocity_limit_sim={
                ".*_shoulder_pitch_joint": 37.0,
                ".*_shoulder_roll_joint": 37.0,
                ".*_shoulder_yaw_joint": 37.0,
                ".*_elbow_joint": 37.0,
                ".*_wrist_roll_joint": 37.0,
                ".*_wrist_pitch_joint": 22.0,
                ".*_wrist_yaw_joint": 22.0,
            },
            stiffness={
                ".*_shoulder_pitch_joint": STIFFNESS_5020,
                ".*_shoulder_roll_joint": STIFFNESS_5020,
                ".*_shoulder_yaw_joint": STIFFNESS_5020,
                ".*_elbow_joint": STIFFNESS_5020,
                ".*_wrist_roll_joint": STIFFNESS_5020,
                ".*_wrist_pitch_joint": STIFFNESS_4010,
                ".*_wrist_yaw_joint": STIFFNESS_4010,
            },
            damping={
                ".*_shoulder_pitch_joint": DAMPING_5020,
                ".*_shoulder_roll_joint": DAMPING_5020,
                ".*_shoulder_yaw_joint": DAMPING_5020,
                ".*_elbow_joint": DAMPING_5020,
                ".*_wrist_roll_joint": DAMPING_5020,
                ".*_wrist_pitch_joint": DAMPING_4010,
                ".*_wrist_yaw_joint": DAMPING_4010,
            },
            armature={
                ".*_shoulder_pitch_joint": ARMATURE_5020,
                ".*_shoulder_roll_joint": ARMATURE_5020,
                ".*_shoulder_yaw_joint": ARMATURE_5020,
                ".*_elbow_joint": ARMATURE_5020,
                ".*_wrist_roll_joint": ARMATURE_5020,
                ".*_wrist_pitch_joint": ARMATURE_4010,
                ".*_wrist_yaw_joint": ARMATURE_4010,
            },
        ),
        "hands": DelayedImplicitActuatorCfg(
            # brought from https://github.com/unitreerobotics/unitree_sim_isaaclab/
            joint_names_expr=[
                ".*_hand_index_0_joint",
                ".*_hand_middle_0_joint",
                ".*_hand_thumb_0_joint",
                ".*_hand_index_1_joint",
                ".*_hand_middle_1_joint",
                ".*_hand_thumb_1_joint",
                ".*_hand_thumb_2_joint",
            ],
            effort_limit_sim={
                ".*_hand_index_0_joint": 1.4,
                ".*_hand_middle_0_joint": 1.4,
                ".*_hand_thumb_0_joint":  2.45,
                ".*_hand_index_1_joint": 1.4,
                ".*_hand_middle_1_joint": 1.4,
                ".*_hand_thumb_1_joint":  1.4,
                ".*_hand_thumb_2_joint":  1.4,
            },
            velocity_limit_sim={
                ".*_hand_index_0_joint": 12,
                ".*_hand_middle_0_joint": 12,
                ".*_hand_thumb_0_joint":  3.14,
                ".*_hand_index_1_joint": 12,
                ".*_hand_middle_1_joint": 12,
                ".*_hand_thumb_1_joint":  12,
                ".*_hand_thumb_2_joint":  12,
            },
            stiffness={
                ".*_hand_index_0_joint": 0.5,
                ".*_hand_middle_0_joint": 0.5,
                ".*_hand_thumb_0_joint":  2.0,
                ".*_hand_index_1_joint": 0.5,
                ".*_hand_middle_1_joint": 0.5,
                ".*_hand_thumb_1_joint":  0.5,
                ".*_hand_thumb_2_joint":  0.5,
            },
            damping={
                ".*_hand_index_0_joint": 0.1,
                ".*_hand_middle_0_joint": 0.1,
                ".*_hand_thumb_0_joint": 0.1,
                ".*_hand_index_1_joint": 0.1,
                ".*_hand_middle_1_joint": 0.1,
                ".*_hand_thumb_1_joint": 0.1,
                ".*_hand_thumb_2_joint": 0.1,
            },
            # armature={
            #     ".*_hand_index_0_joint": H_ARM_I_MCP,
            #     ".*_hand_middle_0_joint": H_ARM_I_MCP,
            #     ".*_hand_thumb_0_joint":  H_ARM_I_MCP,
            #     ".*_hand_index_1_joint": H_ARM_I_IP,
            #     ".*_hand_middle_1_joint": H_ARM_I_IP,
            #     ".*_hand_thumb_1_joint":  H_ARM_I_IP,
            #     ".*_hand_thumb_2_joint":  H_ARM_I_IP,
            # }
        ),
    },
)

# G1_DEX3_HEAD_CFG = G1_DEX3_CFG.copy()
# G1_DEX3_HEAD_CFG.spawn.usd_path = f"{ASSET_DIR}/robots/g1/g1_dex3_head.usd"

G1_DEX3_CLENCHED_CFG = G1_DEX3_CFG.replace(init_state = G1_DEX3_CFG.init_state.replace(
    joint_pos = {
            ".*_hip_pitch_joint": -0.312,
            ".*_knee_joint": 0.669,
            ".*_ankle_pitch_joint": -0.363,
            ".*_elbow_joint": 0.6,
            "left_shoulder_roll_joint": 0.2,
            "left_shoulder_pitch_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            "right_shoulder_pitch_joint": 0.2,
            "left_hand_index_0_joint": -1.40,
            "left_hand_index_1_joint": -1.57,
            "left_hand_middle_0_joint": -1.40,
            "left_hand_middle_1_joint": -1.57,
            "left_hand_thumb_1_joint": 0.35,
            "left_hand_thumb_2_joint": 1.57,
            "right_hand_thumb_1_joint": 0.35,
            "right_hand_thumb_2_joint": -1.57,
            "right_hand_index_0_joint": 1.40,
            "right_hand_index_1_joint": 1.57,
            "right_hand_middle_0_joint": 1.40,
            "right_hand_middle_1_joint": 1.57,
            ".*_hand_thumb_0_joint": 0.,
        }
))

G1_DEX3_CLENCHED_CFG_OLD = G1_DEX3_CFG_OLD.replace(init_state = G1_DEX3_CFG_OLD.init_state.replace(
    joint_pos = {
            ".*_hip_pitch_joint": -0.312,
            ".*_knee_joint": 0.669,
            ".*_ankle_pitch_joint": -0.363,
            ".*_elbow_joint": 0.6,
            "left_shoulder_roll_joint": 0.2,
            "left_shoulder_pitch_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            "right_shoulder_pitch_joint": 0.2,
            "left_hand_index_0_joint": -1.40,
            "left_hand_index_1_joint": -1.57,
            "left_hand_middle_0_joint": -1.40,
            "left_hand_middle_1_joint": -1.57,
            "left_hand_thumb_1_joint": 0.35,
            "left_hand_thumb_2_joint": 1.57,
            "right_hand_thumb_1_joint": 0.35,
            "right_hand_thumb_2_joint": -1.57,
            "right_hand_index_0_joint": 1.40,
            "right_hand_index_1_joint": 1.57,
            "right_hand_middle_0_joint": 1.40,
            "right_hand_middle_1_joint": 1.57,
            ".*_hand_thumb_0_joint": 0.,
        }
))


G1_DEX3_DELAYED_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/robots/g1/g1_dex3.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.76),
        joint_pos={
            ".*_hip_pitch_joint": -0.312,
            ".*_knee_joint": 0.669,
            ".*_ankle_pitch_joint": -0.363,
            ".*_elbow_joint": 0.6,
            "left_shoulder_roll_joint": 0.2,
            "left_shoulder_pitch_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            "right_shoulder_pitch_joint": 0.2,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_yaw_joint",
                ".*_hip_roll_joint",
                ".*_hip_pitch_joint",
                ".*_knee_joint",
            ],
            effort_limit_sim={
                ".*_hip_yaw_joint": 88.0,
                ".*_hip_roll_joint": 139.0,
                ".*_hip_pitch_joint": 88.0,
                ".*_knee_joint": 139.0,
            },
            velocity_limit_sim={
                ".*_hip_yaw_joint": 32.0,
                ".*_hip_roll_joint": 20.0,
                ".*_hip_pitch_joint": 32.0,
                ".*_knee_joint": 20.0,
            },
            stiffness={
                ".*_hip_pitch_joint": STIFFNESS_7520_14,
                ".*_hip_roll_joint": STIFFNESS_7520_22,
                ".*_hip_yaw_joint": STIFFNESS_7520_14,
                ".*_knee_joint": STIFFNESS_7520_22,
            },
            damping={
                ".*_hip_pitch_joint": DAMPING_7520_14,
                ".*_hip_roll_joint": DAMPING_7520_22,
                ".*_hip_yaw_joint": DAMPING_7520_14,
                ".*_knee_joint": DAMPING_7520_22,
            },
            armature={
                ".*_hip_pitch_joint": ARMATURE_7520_14,
                ".*_hip_roll_joint": ARMATURE_7520_22,
                ".*_hip_yaw_joint": ARMATURE_7520_14,
                ".*_knee_joint": ARMATURE_7520_22,
            },
        ),
        "feet": ImplicitActuatorCfg(
            effort_limit_sim=50.0,
            velocity_limit_sim=37.0,
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            stiffness=2.0 * STIFFNESS_5020,
            damping=2.0 * DAMPING_5020,
            armature=2.0 * ARMATURE_5020,
        ),
        "waist": ImplicitActuatorCfg(
            effort_limit_sim=50,
            velocity_limit_sim=37.0,
            joint_names_expr=["waist_roll_joint", "waist_pitch_joint"],
            stiffness=2.0 * STIFFNESS_5020,
            damping=2.0 * DAMPING_5020,
            armature=2.0 * ARMATURE_5020,
        ),
        "waist_yaw": ImplicitActuatorCfg(
            effort_limit_sim=88,
            velocity_limit_sim=32.0,
            joint_names_expr=["waist_yaw_joint"],
            stiffness=STIFFNESS_7520_14,
            damping=DAMPING_7520_14,
            armature=ARMATURE_7520_14,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
                ".*_wrist_roll_joint",
                ".*_wrist_pitch_joint",
                ".*_wrist_yaw_joint",
            ],
            effort_limit_sim={
                ".*_shoulder_pitch_joint": 25.0,
                ".*_shoulder_roll_joint": 25.0,
                ".*_shoulder_yaw_joint": 25.0,
                ".*_elbow_joint": 25.0,
                ".*_wrist_roll_joint": 25.0,
                ".*_wrist_pitch_joint": 5.0,
                ".*_wrist_yaw_joint": 5.0,
            },
            velocity_limit_sim={
                ".*_shoulder_pitch_joint": 37.0,
                ".*_shoulder_roll_joint": 37.0,
                ".*_shoulder_yaw_joint": 37.0,
                ".*_elbow_joint": 37.0,
                ".*_wrist_roll_joint": 37.0,
                ".*_wrist_pitch_joint": 22.0,
                ".*_wrist_yaw_joint": 22.0,
            },
            stiffness={
                ".*_shoulder_pitch_joint": STIFFNESS_5020,
                ".*_shoulder_roll_joint": STIFFNESS_5020,
                ".*_shoulder_yaw_joint": STIFFNESS_5020,
                ".*_elbow_joint": STIFFNESS_5020,
                ".*_wrist_roll_joint": STIFFNESS_5020,
                ".*_wrist_pitch_joint": STIFFNESS_4010,
                ".*_wrist_yaw_joint": STIFFNESS_4010,
            },
            damping={
                ".*_shoulder_pitch_joint": DAMPING_5020,
                ".*_shoulder_roll_joint": DAMPING_5020,
                ".*_shoulder_yaw_joint": DAMPING_5020,
                ".*_elbow_joint": DAMPING_5020,
                ".*_wrist_roll_joint": DAMPING_5020,
                ".*_wrist_pitch_joint": DAMPING_4010,
                ".*_wrist_yaw_joint": DAMPING_4010,
            },
            armature={
                ".*_shoulder_pitch_joint": ARMATURE_5020,
                ".*_shoulder_roll_joint": ARMATURE_5020,
                ".*_shoulder_yaw_joint": ARMATURE_5020,
                ".*_elbow_joint": ARMATURE_5020,
                ".*_wrist_roll_joint": ARMATURE_5020,
                ".*_wrist_pitch_joint": ARMATURE_4010,
                ".*_wrist_yaw_joint": ARMATURE_4010,
            },
        ),
        "hands": ImplicitActuatorCfg(
            # brought from https://github.com/unitreerobotics/unitree_sim_isaaclab/
            joint_names_expr=[
                ".*_hand_index_0_joint",
                ".*_hand_middle_0_joint",
                ".*_hand_thumb_0_joint",
                ".*_hand_index_1_joint",
                ".*_hand_middle_1_joint",
                ".*_hand_thumb_1_joint",
                ".*_hand_thumb_2_joint",
            ],
            effort_limit_sim={
                ".*_hand_index_0_joint": 1.4,
                ".*_hand_middle_0_joint": 1.4,
                ".*_hand_thumb_0_joint":  2.45,
                ".*_hand_index_1_joint": 1.4,
                ".*_hand_middle_1_joint": 1.4,
                ".*_hand_thumb_1_joint":  1.4,
                ".*_hand_thumb_2_joint":  1.4,
            },
            velocity_limit_sim={
                ".*_hand_index_0_joint": 12,
                ".*_hand_middle_0_joint": 12,
                ".*_hand_thumb_0_joint":  3.14,
                ".*_hand_index_1_joint": 12,
                ".*_hand_middle_1_joint": 12,
                ".*_hand_thumb_1_joint":  12,
                ".*_hand_thumb_2_joint":  12,
            },
            stiffness={
                ".*_hand_index_0_joint": 0.5,
                ".*_hand_middle_0_joint": 0.5,
                ".*_hand_thumb_0_joint":  2.0,
                ".*_hand_index_1_joint": 0.5,
                ".*_hand_middle_1_joint": 0.5,
                ".*_hand_thumb_1_joint":  0.5,
                ".*_hand_thumb_2_joint":  0.5,
            },
            damping={
                ".*_hand_index_0_joint": 0.1,
                ".*_hand_middle_0_joint": 0.1,
                ".*_hand_thumb_0_joint": 0.1,
                ".*_hand_index_1_joint": 0.1,
                ".*_hand_middle_1_joint": 0.1,
                ".*_hand_thumb_1_joint": 0.1,
                ".*_hand_thumb_2_joint": 0.1,
            },
            # armature={
            #     ".*_hand_index_0_joint": H_ARM_I_MCP,
            #     ".*_hand_middle_0_joint": H_ARM_I_MCP,
            #     ".*_hand_thumb_0_joint":  H_ARM_I_MCP,
            #     ".*_hand_index_1_joint": H_ARM_I_IP,
            #     ".*_hand_middle_1_joint": H_ARM_I_IP,
            #     ".*_hand_thumb_1_joint":  H_ARM_I_IP,
            #     ".*_hand_thumb_2_joint":  H_ARM_I_IP,
            # }
        ),
    },
)


G1_ACTION_SCALE = {}
G1_ACTION_CLIP = {}
for a in G1_DEX3_CFG.actuators.values():
    e = a.effort_limit_sim
    s = a.stiffness
    names = a.joint_names_expr
    if not isinstance(e, dict):
        e = {n: e for n in names}
    if not isinstance(s, dict):
        s = {n: s for n in names}
    for n in names:
        if n in e and n in s and s[n]:
            G1_ACTION_SCALE[n] = 0.25 * e[n] / s[n]
            # G1_ACTION_CLIP[n] = [-e[n] / s[n], e[n] / s[n]]
            # G1_ACTION_SCALE[n] = 0.5 * e[n] / s[n]
            G1_ACTION_CLIP[n] = [-5*e[n] / s[n], 5*e[n] / s[n]]


G1_ACTION_SCALE_OLD = {}
G1_ACTION_CLIP_OLD = {}
for a in G1_DEX3_CFG_OLD.actuators.values():
    e = a.effort_limit_sim
    s = a.stiffness
    names = a.joint_names_expr
    if not isinstance(e, dict):
        e = {n: e for n in names}
    if not isinstance(s, dict):
        s = {n: s for n in names}
    for n in names:
        if n in e and n in s and s[n]:
            G1_ACTION_SCALE_OLD[n] = 0.25 * e[n] / s[n]
            # G1_ACTION_CLIP[n] = [-e[n] / s[n], e[n] / s[n]]
            # G1_ACTION_SCALE[n] = 0.5 * e[n] / s[n]
            G1_ACTION_CLIP_OLD[n] = [-5*e[n] / s[n], 5*e[n] / s[n]]

print(G1_ACTION_CLIP)
print("Im on g1.py")
G1_EXTEND_CONFIG = [
                        {
                            'body_name': 'left_toe_link',
                            'parent_name': 'left_ankle_roll_link',
                            'pos': [0.1, 0, -0.02],
                            'rot': [1., 0., 0., 0.]
                        },
                        {
                            'body_name': 'right_toe_link',
                            'parent_name': 'right_ankle_roll_link',
                            'pos': [0.1, 0, -0.02],
                            'rot': [1., 0., 0., 0.]
                        },
                    ]

G1_DEX3_EXTEND_CONFIG = [
                            {
                                'body_name': 'left_toe_link',
                                'parent_name': 'left_ankle_roll_link',
                                'pos': [0.1, 0, -0.02],
                                'rot': [1., 0., 0., 0.]
                            },
                            {
                                'body_name': 'right_toe_link',
                                'parent_name': 'right_ankle_roll_link',
                                'pos': [0.1, 0, -0.02],
                                'rot': [1., 0., 0., 0.]
                            },    
                            {
                                "body_name": "left_hand_thumb_finger_tip",
                                "parent_name": "left_hand_thumb_2_link",
                                "pos": [0.0, -0.048, 0.0],
                                "rot": [1.0, 0.0, 0.0, 0.0],
                            },
                            {
                                "body_name": "left_hand_middle_finger_tip",
                                "parent_name": "left_hand_middle_1_link",
                                "pos": [0.048, 0.0, 0.0],
                                "rot": [1.0, 0.0, 0.0, 0.0],
                            },
                            {
                                "body_name": "left_hand_index_finger_tip",
                                "parent_name": "left_hand_index_1_link",
                                "pos": [0.048, 0.0, 0.0],
                                "rot": [1.0, 0.0, 0.0, 0.0],
                            },
                            {
                                "body_name": "right_hand_thumb_finger_tip",
                                "parent_name": "right_hand_thumb_2_link",
                                "pos": [0.0, 0.048, 0.0],
                                "rot": [1.0, 0.0, 0.0, 0.0],
                            },
                            {
                                "body_name": "right_hand_middle_finger_tip",
                                "parent_name": "right_hand_middle_1_link",
                                "pos": [0.048, 0.0, 0.0],
                                "rot": [1.0, 0.0, 0.0, 0.0],
                            },
                            {
                                "body_name": "right_hand_index_finger_tip",
                                "parent_name": "right_hand_index_1_link",
                                "pos": [0.048, 0.0, 0.0],
                                "rot": [1.0, 0.0, 0.0, 0.0],
                            },
                        ]

G1_DEX3_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint"    ,
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint"    ,
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "left_hand_thumb_0_joint",
    "left_hand_thumb_1_joint",
    "left_hand_thumb_2_joint",
    "left_hand_middle_0_joint",
    "left_hand_middle_1_joint",
    "left_hand_index_0_joint",
    "left_hand_index_1_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
    "right_hand_thumb_0_joint",
    "right_hand_thumb_1_joint",
    "right_hand_thumb_2_joint",
    "right_hand_index_0_joint",
    "right_hand_index_1_joint",
    "right_hand_middle_0_joint",
    "right_hand_middle_1_joint"
]

G1_CONTACT_BODY_TO_BODY = {
    "left_ankle_roll_link": ["left_ankle_roll_link", "left_toe_link"],
    "right_ankle_roll_link": ["right_ankle_roll_link", "right_toe_link"],
    "left_hand_index_1_link": ["left_hand_index_1_link", "left_hand_index_finger_tip"],
    "right_hand_index_1_link": ["right_hand_index_1_link", "right_hand_index_finger_tip"],
    "left_hand_middle_1_link": ["left_hand_middle_1_link", "left_hand_middle_finger_tip"],
    "right_hand_middle_1_link": ["right_hand_middle_1_link", "right_hand_middle_finger_tip"],
    "left_hand_thumb_1_link": ["left_hand_thumb_1_link", "left_hand_thumb_finger_tip"],
    "right_hand_thumb_1_link": ["right_hand_thumb_1_link", "right_hand_thumb_finger_tip"],
    "left_hand_palm_link": "left_hand_thumb_0_link",
    "right_hand_palm_link": "right_hand_thumb_0_link",
    "pelvis_contour_link": "pelvis",
    "head_link": "torso_link",
    "logo_link": "torso_link"
}

G1_CONTACT_TO_SMPLX = {
    'pelvis': ['pelvis'],
    'pelvis_contour_link': ['pelvis'],

    'waist_yaw_link': ['spine1', 'spine2', 'spine3'],
    'waist_roll_link': ['spine1', 'spine2', 'spine3'],
    'torso_link': ['spine1', 'spine2', 'spine3', 'left_collar', 'right_collar'],
    'logo_link': ['spine1', 'spine2', 'spine3'],

    'head_link': ['neck', 'head', 'jaw', 'left_eye_smplhf', 'right_eye_smplhf'],

    'left_hip_pitch_link': ['left_hip'],
    'left_hip_roll_link': ['left_hip'],
    'right_hip_pitch_link': ['right_hip'],
    'right_hip_roll_link': ['right_hip'],

    'left_hip_yaw_link': ['left_knee'],
    'left_knee_link': ['left_knee'],
    'right_hip_yaw_link': ['right_knee'],
    'right_knee_link': ['right_knee'],

    'left_ankle_pitch_link': ['left_ankle'],
    'left_ankle_roll_link': ['left_ankle', 'left_foot',],
    'right_ankle_pitch_link': ['right_ankle'],
    'right_ankle_roll_link': ['right_ankle', 'right_foot'],

    'left_shoulder_pitch_link': ['left_collar', 'left_shoulder'],
    'right_shoulder_pitch_link': ['right_collar', 'right_shoulder'],

    'left_shoulder_roll_link': ['left_shoulder'],
    'right_shoulder_roll_link': ['right_shoulder'],

    'left_elbow_link': ['left_elbow'],
    'left_shoulder_yaw_link': ['left_elbow'],
    'left_wrist_roll_link': ['left_elbow', 'left_wrist'],

    'right_elbow_link': ['right_elbow'],
    'right_shoulder_yaw_link': ['right_elbow'],
    'right_wrist_roll_link': ['right_elbow', 'right_wrist'],

    'left_wrist_pitch_link': ['left_wrist'],
    'left_wrist_yaw_link': ['left_wrist'],
    'left_hand_palm_link': ['left_wrist'],

    'right_wrist_pitch_link': ['right_wrist'],
    'right_wrist_yaw_link': ['right_wrist'],
    'right_hand_palm_link': ['right_wrist'],

    'left_hand_index_0_link': ['left_index1', 'left_index2', 'left_index3'],
    'left_hand_index_1_link': ['left_index1', 'left_index2', 'left_index3'],

    'left_hand_middle_0_link': [
        'left_middle1', 'left_middle2', 'left_middle3',
        'left_ring1', 'left_ring2', 'left_ring3',
        'left_pinky1', 'left_pinky2', 'left_pinky3'
    ],
    'left_hand_middle_1_link': [
        'left_middle1', 'left_middle2', 'left_middle3',
        'left_ring1', 'left_ring2', 'left_ring3',
        'left_pinky1', 'left_pinky2', 'left_pinky3'
    ],

    'left_hand_thumb_0_link': ['left_thumb1', 'left_thumb2', 'left_thumb3'],
    'left_hand_thumb_1_link': ['left_thumb1', 'left_thumb2', 'left_thumb3'],
    'left_hand_thumb_2_link': ['left_thumb1', 'left_thumb2', 'left_thumb3'],

    'right_hand_index_0_link': ['right_index1', 'right_index2', 'right_index3'],
    'right_hand_index_1_link': ['right_index1', 'right_index2', 'right_index3'],

    'right_hand_middle_0_link': [
        'right_middle1', 'right_middle2', 'right_middle3',
        'right_ring1', 'right_ring2', 'right_ring3',
        'right_pinky1', 'right_pinky2', 'right_pinky3'
    ],
    'right_hand_middle_1_link': [
        'right_middle1', 'right_middle2', 'right_middle3',
        'right_ring1', 'right_ring2', 'right_ring3',
        'right_pinky1', 'right_pinky2', 'right_pinky3'
    ],

    'right_hand_thumb_0_link': ['right_thumb1', 'right_thumb2', 'right_thumb3'],
    'right_hand_thumb_1_link': ['right_thumb1', 'right_thumb2', 'right_thumb3'],
    'right_hand_thumb_2_link': ['right_thumb1', 'right_thumb2', 'right_thumb3']
}


G1_SMPLX_TO_ROBOT = {
    # === 몸통 / 골반 / 척추 ===
    "pelvis": [
        "pelvis",
        "pelvis_contour_link",
    ],
    "spine1": [
        "waist_yaw_link",
        "waist_roll_link",
        "torso_link",
        "logo_link"
    ],
    "spine2": [
        "waist_yaw_link",
        "waist_roll_link",
        "torso_link",
        "logo_link"
    ],
    "spine3": [
        "waist_yaw_link",
        "waist_roll_link",
        "torso_link",
        "logo_link"
    ],

    # 목/머리/얼굴
    "neck": ["head_link"],
    "head": ["head_link"],
    "jaw": ["head_link"],
    "left_eye_smplhf": ["head_link"],
    "right_eye_smplhf": ["head_link"],

    # === 엉덩이/다리 ===
    "left_hip": [
        "left_hip_pitch_link",
        "left_hip_roll_link",
    ],
    "right_hip": [
        "right_hip_pitch_link",
        "right_hip_roll_link",
    ],

    "left_knee": [
        "left_hip_yaw_link",
        "left_knee_link",
    ],
    "right_knee": [
        "right_hip_yaw_link",
        "right_knee_link",
    ],

    "left_ankle": [
        "left_ankle_pitch_link",
        "left_ankle_roll_link",
    ],
    "right_ankle": [
        "right_ankle_pitch_link",
        "right_ankle_roll_link",
    ],

    "left_foot": [
        "left_ankle_roll_link",
    ],
    "right_foot": [
        "right_ankle_roll_link",
    ],

    "left_collar": [
        "torso_link",
        "left_shoulder_pitch_link",
    ],
    "right_collar": [
        "torso_link",
        "right_shoulder_pitch_link",
    ],

    # 어깨
    "left_shoulder": [
        "left_shoulder_pitch_link",
        "left_shoulder_roll_link",
    ],
    "right_shoulder": [
        "right_shoulder_pitch_link",
        "right_shoulder_roll_link",
    ],

    # 팔꿈치
    "left_elbow": [
        "left_elbow_link",
        "left_shoulder_yaw_link",
        "left_wrist_roll_link",
    ],
    "right_elbow": [
        "right_elbow_link",
        "right_shoulder_yaw_link",
        "right_wrist_roll_link",
    ],

    # 손목
    "left_wrist": [
        "left_wrist_roll_link",
        "left_wrist_pitch_link",
        "left_wrist_yaw_link",
        "left_hand_palm_link",
    ],
    "right_wrist": [
        "right_wrist_roll_link",
        "right_wrist_pitch_link",
        "right_wrist_yaw_link",
        "right_hand_palm_link",
    ],

    # === 왼손 손가락들 ===
    "left_index1": [
        "left_hand_index_0_link",
        "left_hand_index_1_link",
    ],
    "left_index2": [
        "left_hand_index_0_link",
        "left_hand_index_1_link",
    ],
    "left_index3": [
        "left_hand_index_0_link",
        "left_hand_index_1_link",
    ],

    "left_middle1": [
        "left_hand_middle_0_link",
        "left_hand_middle_1_link",
    ],
    "left_middle2": [
        "left_hand_middle_0_link",
        "left_hand_middle_1_link",
    ],
    "left_middle3": [
        "left_hand_middle_0_link",
        "left_hand_middle_1_link",
    ],

    "left_ring1": [
        "left_hand_middle_0_link",
        "left_hand_middle_1_link",
    ],
    "left_ring2": [
        "left_hand_middle_0_link",
        "left_hand_middle_1_link",
    ],
    "left_ring3": [
        "left_hand_middle_0_link",
        "left_hand_middle_1_link",
    ],

    "left_pinky1": [
        "left_hand_middle_0_link",
        "left_hand_middle_1_link",
    ],
    "left_pinky2": [
        "left_hand_middle_0_link",
        "left_hand_middle_1_link",
    ],
    "left_pinky3": [
        "left_hand_middle_0_link",
        "left_hand_middle_1_link",
    ],

    "left_thumb1": [
        "left_hand_thumb_0_link",
        "left_hand_thumb_1_link",
        "left_hand_thumb_2_link",
    ],
    "left_thumb2": [
        "left_hand_thumb_0_link",
        "left_hand_thumb_1_link",
        "left_hand_thumb_2_link",
    ],
    "left_thumb3": [
        "left_hand_thumb_0_link",
        "left_hand_thumb_1_link",
        "left_hand_thumb_2_link",
    ],

    # === 오른손 손가락들 ===
    "right_index1": [
        "right_hand_index_0_link",
        "right_hand_index_1_link",
    ],
    "right_index2": [
        "right_hand_index_0_link",
        "right_hand_index_1_link",
    ],
    "right_index3": [
        "right_hand_index_0_link",
        "right_hand_index_1_link",
    ],

    "right_middle1": [
        "right_hand_middle_0_link",
        "right_hand_middle_1_link",
    ],
    "right_middle2": [
        "right_hand_middle_0_link",
        "right_hand_middle_1_link",
    ],
    "right_middle3": [
        "right_hand_middle_0_link",
        "right_hand_middle_1_link",
    ],

    "right_ring1": [
        "right_hand_middle_0_link",
        "right_hand_middle_1_link",
    ],
    "right_ring2": [
        "right_hand_middle_0_link",
        "right_hand_middle_1_link",
    ],
    "right_ring3": [
        "right_hand_middle_0_link",
        "right_hand_middle_1_link",
    ],

    "right_pinky1": [
        "right_hand_middle_0_link",
        "right_hand_middle_1_link",
    ],
    "right_pinky2": [
        "right_hand_middle_0_link",
        "right_hand_middle_1_link",
    ],
    "right_pinky3": [
        "right_hand_middle_0_link",
        "right_hand_middle_1_link",
    ],

    "right_thumb1": [
        "right_hand_thumb_0_link",
        "right_hand_thumb_1_link",
        "right_hand_thumb_2_link",
    ],
    "right_thumb2": [
        "right_hand_thumb_0_link",
        "right_hand_thumb_1_link",
        "right_hand_thumb_2_link",
    ],
    "right_thumb3": [
        "right_hand_thumb_0_link",
        "right_hand_thumb_1_link",
        "right_hand_thumb_2_link",
    ],
}

G1_BODY_NAMES_OLD = [
    'pelvis', 
    'left_hip_pitch_link', 
    'left_hip_roll_link', 
    'left_hip_yaw_link', 
    'left_knee_link', 
    'left_ankle_pitch_link', 
    'left_ankle_roll_link',  
    'right_hip_pitch_link', 
    'right_hip_roll_link', 
    'right_hip_yaw_link', 
    'right_knee_link', 
    'right_ankle_pitch_link', 
    'right_ankle_roll_link', 
    'waist_yaw_link', 
    'waist_roll_link', 
    'torso_link', 
    'left_shoulder_pitch_link', 
    'left_shoulder_roll_link', 
    'left_shoulder_yaw_link', 
    'left_elbow_link', 
    'left_wrist_roll_link', 
    'left_wrist_pitch_link', 
    'left_wrist_yaw_link', 
    'left_hand_thumb_0_link', 
    'left_hand_thumb_1_link', 
    'left_hand_thumb_2_link', 
    'left_hand_middle_0_link', 
    'left_hand_middle_1_link', 
    'left_hand_index_0_link', 
    'left_hand_index_1_link', 
    'right_shoulder_pitch_link', 
    'right_shoulder_roll_link', 
    'right_shoulder_yaw_link', 
    'right_elbow_link', 
    'right_wrist_roll_link', 
    'right_wrist_pitch_link', 
    'right_wrist_yaw_link', 
    'right_hand_thumb_0_link', 
    'right_hand_thumb_1_link', 
    'right_hand_thumb_2_link', 
    'right_hand_middle_0_link', 
    'right_hand_middle_1_link', 
    'right_hand_index_0_link', 
    'right_hand_index_1_link',
]

G1_BODY_NAMES = [
    'pelvis', 
    'left_hip_pitch_link', 
    'right_hip_pitch_link', 
    'waist_yaw_link', 
    'left_hip_roll_link', 
    'right_hip_roll_link', 
    'waist_roll_link', 
    'left_hip_yaw_link', 
    'right_hip_yaw_link', 
    'torso_link', 
    'left_knee_link', 
    'right_knee_link', 
    'left_shoulder_pitch_link', 
    'right_shoulder_pitch_link', 
    'left_ankle_pitch_link', 
    'right_ankle_pitch_link', 
    'left_shoulder_roll_link', 
    'right_shoulder_roll_link', 
    'left_ankle_roll_link', 
    'right_ankle_roll_link', 
    'left_shoulder_yaw_link', 
    'right_shoulder_yaw_link', 
    'left_elbow_link', 
    'right_elbow_link', 
    'left_wrist_roll_link', 
    'right_wrist_roll_link', 
    'left_wrist_pitch_link', 
    'right_wrist_pitch_link', 
    'left_wrist_yaw_link', 
    'right_wrist_yaw_link', 
    'left_hand_palm_link', 
    'right_hand_palm_link', 
    'left_hand_index_0_link', 
    'left_hand_middle_0_link', 
    'left_hand_thumb_0_link', 
    'right_hand_index_0_link', 
    'right_hand_middle_0_link', 
    'right_hand_thumb_0_link', 
    'left_hand_index_1_link', 
    'left_hand_middle_1_link', 
    'left_hand_thumb_1_link', 
    'right_hand_index_1_link', 
    'right_hand_middle_1_link', 
    'right_hand_thumb_1_link', 
    'left_hand_thumb_2_link', 
    'right_hand_thumb_2_link'
]

G1_CONTACT_BODY_NAMES = ['pelvis', 'left_hip_pitch_link', 'pelvis_contour_link', 'right_hip_pitch_link', 'waist_yaw_link', 'left_hip_roll_link', 'right_hip_roll_link', 'waist_roll_link', 'left_hip_yaw_link', 'right_hip_yaw_link', 'torso_link', 'left_knee_link', 'right_knee_link', 'head_link', 'left_shoulder_pitch_link', 'logo_link', 'right_shoulder_pitch_link', 'left_ankle_pitch_link', 'right_ankle_pitch_link', 'left_shoulder_roll_link', 'right_shoulder_roll_link', 'left_ankle_roll_link', 'right_ankle_roll_link', 'left_shoulder_yaw_link', 'right_shoulder_yaw_link', 'left_elbow_link', 'right_elbow_link', 'left_wrist_roll_link', 'right_wrist_roll_link', 'left_wrist_pitch_link', 'right_wrist_pitch_link', 'left_wrist_yaw_link', 'right_wrist_yaw_link', 'left_hand_palm_link', 'right_hand_palm_link', 'left_hand_index_0_link', 'left_hand_middle_0_link', 'left_hand_thumb_0_link', 'right_hand_index_0_link', 'right_hand_middle_0_link', 'right_hand_thumb_0_link', 'left_hand_index_1_link', 'left_hand_middle_1_link', 'left_hand_thumb_1_link', 'right_hand_index_1_link', 'right_hand_middle_1_link', 'right_hand_thumb_1_link', 'left_hand_thumb_2_link', 'right_hand_thumb_2_link']

DEX31_BODY_NAMES = [
    'left_hand_palm_link', 
    'right_hand_palm_link', 
    'left_hand_thumb_0_link', 
    'left_hand_thumb_1_link', 
    'left_hand_thumb_2_link', 
    'left_hand_middle_0_link', 
    'left_hand_middle_1_link', 
    'left_hand_index_0_link', 
    'left_hand_index_1_link', 
    'right_hand_thumb_0_link', 
    'right_hand_thumb_1_link', 
    'right_hand_thumb_2_link', 
    'right_hand_middle_0_link', 
    'right_hand_middle_1_link', 
    'right_hand_index_0_link', 
    'right_hand_index_1_link',
]

G1_WRIST_NAMES = [
    'left_wrist_yaw_link', 
    'right_wrist_yaw_link', 
]

G1_FEET_NAMES = ".*ankle_roll_link"

G1_BASE_NAME = "torso_link"

# G1_HEAD_NAME = 'mid360_link'

G1_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint"    ,
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint"    ,
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

G1_FINGER_JOINT_NAMES = [
    ".*_hand_index_0_joint",
    ".*_hand_middle_0_joint",
    ".*_hand_thumb_0_joint",
    ".*_hand_index_1_joint",
    ".*_hand_middle_1_joint",
    ".*_hand_thumb_1_joint",
    ".*_hand_thumb_2_joint",
]

G1_EE_NAMES = ["left_ankle_roll_link",
               "right_ankle_roll_link",
               "left_wrist_yaw_link",
               "right_wrist_yaw_link",]

G1_TRACKED_BODY_NAMES = [
        "pelvis",
        "left_hip_roll_link",
        "left_knee_link",
        # "left_ankle_roll_link",
        "left_toe_link",
        "right_hip_roll_link",
        "right_knee_link",
        # "right_ankle_roll_link",
        "right_toe_link",
        "torso_link",
        "left_shoulder_roll_link",
        "left_elbow_link",
        "left_wrist_yaw_link",
        "right_shoulder_roll_link",
        "right_elbow_link",
        "right_wrist_yaw_link",
    ]

G1_DEX3_TRACKED_BODY_NAMES = [
        "pelvis",
        "left_hip_roll_link",
        "left_knee_link",
        # "left_ankle_roll_link",
        "left_toe_link",
        "right_hip_roll_link",
        "right_knee_link",
        # "right_ankle_roll_link",
        "right_toe_link",
        "torso_link",
        "left_shoulder_roll_link",
        "left_elbow_link",
        "left_wrist_yaw_link",
        "left_hand_index_finger_tip",
        "left_hand_middle_finger_tip",
        "left_hand_thumb_finger_tip",
        "right_shoulder_roll_link",
        "right_elbow_link",
        "right_wrist_yaw_link",
        "right_hand_index_finger_tip",
        "right_hand_middle_finger_tip",
        "right_hand_thumb_finger_tip"
    ]

USD_JOINT_NAMES = ['left_hip_pitch_joint', 'right_hip_pitch_joint', 'waist_yaw_joint', 'left_hip_roll_joint', 'right_hip_roll_joint', 'waist_roll_joint', 'left_hip_yaw_joint', 'right_hip_yaw_joint', 'waist_pitch_joint', 'left_knee_joint', 'right_knee_joint', 'left_shoulder_pitch_joint', 'right_shoulder_pitch_joint', 'left_ankle_pitch_joint', 'right_ankle_pitch_joint', 'left_shoulder_roll_joint', 'right_shoulder_roll_joint', 'left_ankle_roll_joint', 'right_ankle_roll_joint', 'left_shoulder_yaw_joint', 'right_shoulder_yaw_joint', 'left_elbow_joint', 'right_elbow_joint', 'left_wrist_roll_joint', 'right_wrist_roll_joint', 'left_wrist_pitch_joint', 'right_wrist_pitch_joint', 'left_wrist_yaw_joint', 'right_wrist_yaw_joint', 'left_hand_index_0_joint', 'left_hand_middle_0_joint', 'left_hand_thumb_0_joint', 'right_hand_index_0_joint', 'right_hand_middle_0_joint', 'right_hand_thumb_0_joint', 'left_hand_index_1_joint', 'left_hand_middle_1_joint', 'left_hand_thumb_1_joint', 'right_hand_index_1_joint', 'right_hand_middle_1_joint', 'right_hand_thumb_1_joint', 'left_hand_thumb_2_joint', 'right_hand_thumb_2_joint']
USD_BODY_NAMES = []

G1_HEAD_CFG = {"parent": "torso_link", "offset": [0., 0., 0.5]}
G1_STAND_HEIGT = 1.28
G1_CRAWL_HEIGT = 0.6

G1_LHAND_ROOT = "left_wrist_yaw_link"
G1_RHAND_ROOT = "right_wrist_yaw_link"


TRUNK_NAMES = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",]

TRUNK_IDS = [USD_JOINT_NAMES.index(name) for name in TRUNK_NAMES]

LEFT_LEG_NAMES=["left_hip_pitch_joint",
                "left_hip_roll_joint",
                "left_hip_yaw_joint",
                "left_knee_joint",
                "left_ankle_pitch_joint",
                "left_ankle_roll_joint"]

LEFT_LEG_IDS = [USD_JOINT_NAMES.index(name) for name in LEFT_LEG_NAMES]

RIGHT_LEG_NAMES=[
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint"    ,
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]

RIGHT_LEG_IDS = [USD_JOINT_NAMES.index(name) for name in RIGHT_LEG_NAMES]

LEFT_ARM_NAMES=[
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]

LEFT_ARM_IDS = [USD_JOINT_NAMES.index(name) for name in LEFT_ARM_NAMES]

RIGHT_ARM_NAMES=[
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

RIGHT_ARM_IDS = [USD_JOINT_NAMES.index(name) for name in RIGHT_ARM_NAMES]

LEFT_HAND_NAMES=[
    "left_hand_thumb_0_joint",
    "left_hand_thumb_1_joint",
    "left_hand_thumb_2_joint",
    "left_hand_middle_0_joint",
    "left_hand_middle_1_joint",
    "left_hand_index_0_joint",
    "left_hand_index_1_joint",
]

LEFT_HAND_IDS = [USD_JOINT_NAMES.index(name) for name in LEFT_HAND_NAMES]

RIGHT_HAND_NAMES=[
    "right_hand_thumb_0_joint",
    "right_hand_thumb_1_joint",
    "right_hand_thumb_2_joint",
    "right_hand_middle_0_joint",
    "right_hand_middle_1_joint",
    "right_hand_index_0_joint",
    "right_hand_index_1_joint",
]

RIGHT_HAND_IDS = [USD_JOINT_NAMES.index(name) for name in RIGHT_HAND_NAMES]

BODY_WITHOUTHAND_NAMES = TRUNK_NAMES + LEFT_LEG_NAMES + RIGHT_LEG_NAMES + LEFT_ARM_NAMES + RIGHT_ARM_NAMES

G1_HANDS_TRUNK_GROUP_CFG = [
    TRUNK_IDS + LEFT_LEG_IDS + RIGHT_LEG_IDS + LEFT_ARM_IDS + RIGHT_ARM_IDS,
    LEFT_HAND_IDS + RIGHT_HAND_IDS
]

G1_HAND_TRUNK_GROUP_CFG = [
    TRUNK_IDS + LEFT_LEG_IDS + RIGHT_LEG_IDS + LEFT_ARM_IDS + RIGHT_ARM_IDS,
    LEFT_HAND_IDS,
    RIGHT_HAND_IDS
]


G1_GROUP_CFG = [
    TRUNK_IDS,
    LEFT_LEG_IDS,
    RIGHT_LEG_IDS,
    LEFT_ARM_IDS,
    RIGHT_ARM_IDS,
    LEFT_HAND_IDS,
    RIGHT_HAND_IDS
]

G1_LHAND_MIRROR_SIGN_INVERSE_NAMES = [
    "left_hand_thumb_1_joint",
    "left_hand_thumb_2_joint",
    "left_hand_middle_0_joint",
    "left_hand_middle_1_joint",
    "left_hand_index_0_joint",
    "left_hand_index_1_joint",
    # 23, 24, 25, 26, 27, 28 
]

G1_LHAND_MIRROR_SIGN_INVERSE_IDS = [LEFT_HAND_NAMES.index(name) for name in G1_LHAND_MIRROR_SIGN_INVERSE_NAMES]

G1_RHAND_MIRROR_SIGN_INVERSE_NAMES = [
    "right_hand_thumb_1_joint",
    "right_hand_thumb_2_joint",
    "right_hand_middle_0_joint",
    "right_hand_middle_1_joint",
    "right_hand_index_0_joint",
    "right_hand_index_1_joint",
    # 37, 38, 39, 40, 41, 42
]

G1_RHAND_MIRROR_SIGN_INVERSE_IDS = [RIGHT_HAND_NAMES.index(name) for name in G1_RHAND_MIRROR_SIGN_INVERSE_NAMES]

G1_BODY_WITHOUTHAND_MIRROR_SIGN_INVERSE_NAMES = [
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
] # 16

G1_BODY_WITHOUTHAND_NAMES = TRUNK_NAMES + LEFT_LEG_NAMES + RIGHT_LEG_NAMES + LEFT_ARM_NAMES + RIGHT_ARM_NAMES
G1_BODY_WITHOUTHAND_MIRROR_SIGN_INVERSE_IDS = [G1_BODY_WITHOUTHAND_NAMES.index(name) for name in G1_BODY_WITHOUTHAND_MIRROR_SIGN_INVERSE_NAMES]

G1_BODY_WITHOUTHAND_PERMUTATION_IDS = [
    G1_BODY_WITHOUTHAND_NAMES.index(name.replace('left', 'right') if 'left' in name else name.replace('right', 'left')) for name in G1_BODY_WITHOUTHAND_NAMES
]


# G1_GROUP_CFG =  [
#     # === Trunk ===
#     [12, 13, 14],                                         # waist yaw/roll/pitch
    
#     # === Legs ===
#     [0, 1, 2, 3, 4, 5],                                   # left leg
#     [6, 7, 8, 9, 10, 11],                                 # right leg

#     # === Arms ===
#     [15, 16, 17, 18, 19, 20, 21],                         # left arm (shoulder~wrist)
#     [29, 30, 31, 32, 33, 34, 35],                         # right arm (shoulder~wrist)

#     # === Hands ===
#     [22, 23, 24, 25, 26, 27, 28],                         # left hand (thumb/middle/index)
#     [36, 37, 38, 39, 40, 41, 42],                         # right hand (thumb/middle/index)
# ]

# G1_HANDS_TRUNK_GROUP_CFG =  [
#     # === Trunk ===
#     [12, 13, 14, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
#      15, 16, 17, 18, 19, 20, 21, 29, 30, 31, 32, 33, 34, 35],                                         # waist yaw/roll/pitch
#     # === Hands ===
#     [22, 23, 24, 25, 26, 27, 28, 36, 37, 38, 39, 40, 41, 42],                         # right hand (thumb/middle/index)
# ]


# G1_LHAND_MIRROR_IDS = [
#     23, 24, 25, 26, 27, 28 
# ]

# G1_RHAND_MIRROR_IDS = [
#     37, 38, 39, 40, 41, 42
# ]
SYSID_stiffness={
    ".*_hand_index_0_joint": 0.5233352780342102,
    ".*_hand_middle_0_joint": 0.5105586051940918,
    ".*_hand_thumb_0_joint":  1.9692968130111694,
    ".*_hand_index_1_joint": 0.5542033314704895,
    ".*_hand_middle_1_joint": 0.5990729331970215,
    ".*_hand_thumb_1_joint":  0.48725467920303345,
    ".*_hand_thumb_2_joint":  0.529918372631073,
},
SYSID_damping={
    ".*_hand_index_0_joint": 0.12263637036085129,
    ".*_hand_middle_0_joint": 0.0809699222445488,
    ".*_hand_thumb_0_joint": 0.1219857931137085,
    ".*_hand_index_1_joint": 0.11287464201450348,
    ".*_hand_middle_1_joint": 0.0842452123761177,
    ".*_hand_thumb_1_joint": 0.08003195375204086,
    ".*_hand_thumb_2_joint": 0.1076599508523941,
}