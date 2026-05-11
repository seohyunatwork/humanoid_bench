# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
import os
from isaaclab.actuators import DelayedPDActuatorCfg
from .action_scale import get_action_scale
from humanoid_isaac.assets import ASSET_DIR

"""Configuration for the Unitree H1 Humanoid robot."""

H1_HAND_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/robots/h1_hand.usd",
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
            enabled_self_collisions=True, solver_position_iteration_count=4, solver_velocity_iteration_count=4
        ),
    ),
    
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.05),
        joint_pos={
            ".*_hip_yaw_joint": 0.0,
            ".*_hip_roll_joint": 0.0,
            ".*_hip_pitch_joint": -0.28,
            ".*_knee_joint": 0.79,
            "torso_joint": 0.0,
            ".*_shoulder_pitch_joint": 0.28,
            ".*_shoulder_roll_joint": 0.0,
            ".*_shoulder_yaw_joint": 0.0,
            ".*_elbow_joint": 0.52,
            ".*_ankle_joint": -0.52,
            ".*_hand_joint": 0.0,
            ".*_thumb_proximal_pitch_joint": 0.0,
            ".*_thumb_proximal_yaw_joint": 0.0,
            ".*_thumb_intermediate_joint": 0.1,
            ".*_thumb_distal_joint": 0.1,
            ".*_index_proximal_joint": 0.1,
            ".*_index_intermediate_joint": 0.1,
            ".*_middle_proximal_joint": 0.1,
            ".*_middle_intermediate_joint": 0.1,
            ".*_ring_intermediate_joint": 0.1,
            ".*_ring_proximal_joint": 0.1,
            ".*_pinky_proximal_joint": 0.1,
            ".*_pinky_intermediate_joint": 0.1,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": DelayedPDActuatorCfg(
            joint_names_expr=[".*_hip_yaw_joint", ".*_hip_roll_joint", ".*_hip_pitch_joint", ".*_knee_joint", "torso_joint"],
            effort_limit_sim={
                ".*_hip_yaw_joint": 200.0,
                ".*_hip_roll_joint": 200.0,
                ".*_hip_pitch_joint": 200.0,
                ".*_knee_joint": 300.0,
                "torso_joint": 200.0,
            },
            velocity_limit_sim={
                ".*_hip_yaw_joint": 23.0,
                ".*_hip_roll_joint": 23.0,
                ".*_hip_pitch_joint": 23.0,
                ".*_knee_joint": 14.0,
                "torso_joint": 23.0,
            },
            stiffness={
                # ".*_hip_yaw_joint": 150.0,
                # ".*_hip_roll_joint": 150.0,
                # ".*_hip_pitch_joint": 200.0,
                # ".*_knee_joint": 200.0,
                # "torso_joint": 200.0,
                ".*_hip_yaw_joint": 350,
                ".*_hip_roll_joint": 350,
                ".*_hip_pitch_joint": 350,
                ".*_knee_joint": 350,
                "torso_joint": 200.0,
            },
            damping={
                # ".*_hip_yaw_joint": 5.0,
                # ".*_hip_roll_joint": 5.0,
                # ".*_hip_pitch_joint": 5.0,
                # ".*_knee_joint": 5.0,
                # "torso_joint": 5.0,
                ".*_hip_yaw_joint": 4.0,
                ".*_hip_roll_joint": 4.0,
                ".*_hip_pitch_joint": 4.0,
                ".*_knee_joint": 4.0,
                "torso_joint": 4.0,
            },
        ),
        "feet": DelayedPDActuatorCfg(
            joint_names_expr=[".*_ankle_joint"],
            effort_limit_sim=40,
            velocity_limit_sim=9.0,
            # stiffness={".*_ankle_joint": 20.0},
            # damping={".*_ankle_joint": 4.0},
            stiffness={".*_ankle_joint": 120.0},
            damping={".*_ankle_joint": 2.0},
        ),
        "arms": DelayedPDActuatorCfg(
            joint_names_expr=[".*_shoulder_pitch_joint", ".*_shoulder_roll_joint", ".*_shoulder_yaw_joint", ".*_elbow_joint"],
            effort_limit_sim={
                ".*_shoulder_pitch_joint": 40.0,
                ".*_shoulder_roll_joint": 40.0,
                ".*_shoulder_yaw_joint": 40.0,
                ".*_elbow_joint": 32.0,
            },
            velocity_limit_sim={
                ".*_shoulder_pitch_joint": 40.0,
                ".*_shoulder_roll_joint": 40.0,
                ".*_shoulder_yaw_joint": 40.0,
                ".*_elbow_joint": 40.0,
            },
            stiffness={
                ".*_shoulder_pitch_joint": 350.0,
                ".*_shoulder_roll_joint": 350.0,
                ".*_shoulder_yaw_joint": 350.0,
                ".*_elbow_joint": 350.0,
                # ".*_shoulder_pitch_joint": 40.0,
                # ".*_shoulder_roll_joint": 40.0,
                # ".*_shoulder_yaw_joint": 40.0,
                # ".*_elbow_joint": 40.0,
            },
            damping={
                ".*_shoulder_pitch_joint": 4.0,
                ".*_shoulder_roll_joint": 4.0,
                ".*_shoulder_yaw_joint": 4.0,
                ".*_elbow_joint": 4.0,
                # ".*_shoulder_pitch_joint": 10.0,
                # ".*_shoulder_roll_joint": 10.0,
                # ".*_shoulder_yaw_joint": 10.0,
                # ".*_elbow_joint": 10.0,
            },
        ),
        "hands": DelayedPDActuatorCfg(
            joint_names_expr=[".*_hand_joint", ".*_index_proximal_joint", ".*_middle_proximal_joint",
                              ".*_pinky_proximal_joint", ".*_ring_proximal_joint", ".*_thumb_proximal_yaw_joint",
                              ".*_index_intermediate_joint", ".*_middle_intermediate_joint",
                              ".*_pinky_intermediate_joint", ".*_ring_intermediate_joint", ".*_thumb_proximal_pitch_joint",
                              ".*_thumb_intermediate_joint", ".*_thumb_distal_joint"],
            effort_limit_sim = {
                ".*_hand_joint": 6,
                ".*_(index|middle|ring|pinky)_(proximal|intermediate)_joint": 2.5,
                ".*_thumb_(proximal_yaw|proximal_pitch|intermediate|distal)_joint": 2.5,
            },
            velocity_limit_sim = {
                ".*_hand_joint": 20,
                ".*_(index|middle|ring|pinky)_(proximal|intermediate)_joint": 12,
                ".*_thumb_(proximal_yaw|proximal_pitch|intermediate|distal)_joint": 12,
                # ".*_(index|middle|ring|pinky)_(proximal|intermediate)_joint": 0.5,
                # ".*_thumb_(proximal_yaw|proximal_pitch|intermediate|distal)_joint": 0.5,
            },
            stiffness={
                ".*_hand_joint": 1.0,
                ".*_(index|middle|ring|pinky)_(proximal|intermediate)_joint": 0.5,
                ".*_thumb_(proximal_yaw|proximal_pitch|intermediate|distal)_joint": 0.5,
                # ".*_hand_joint": 0.1,
                # ".*_index_proximal_joint": 0.1,
                # ".*_middle_proximal_joint": 0.1,
                # ".*_pinky_proximal_joint": 0.1,
                # ".*_ring_proximal_joint": 0.1,
                # ".*_thumb_proximal_yaw_joint": 0.1,
                # ".*_index_intermediate_joint": 0.1,
                # ".*_middle_intermediate_joint": 0.1,
                # ".*_pinky_intermediate_joint": 0.1,
                # ".*_ring_intermediate_joint": 0.1,
                # ".*_thumb_proximal_pitch_joint": 0.1,
                # ".*_thumb_intermediate_joint": 0.1,
                # ".*_thumb_distal_joint": 0.1,
            },
            damping={
                ".*_hand_joint": 0.1,
                ".*_(index|middle|ring|pinky)_(proximal|intermediate)_joint": 0.1,
                ".*_thumb_(proximal_yaw|proximal_pitch|intermediate|distal)_joint": 0.1,
                # ".*_hand_joint": 0.0,
                # ".*_index_proximal_joint": 0.0,
                # ".*_middle_proximal_joint": 0.0,
                # ".*_pinky_proximal_joint": 0.0,
                # ".*_ring_proximal_joint": 0.0,
                # ".*_thumb_proximal_yaw_joint": 0.0,
                # ".*_index_intermediate_joint": 0.0,
                # ".*_middle_intermediate_joint": 0.0,
                # ".*_pinky_intermediate_joint": 0.0,
                # ".*_ring_intermediate_joint": 0.0,
                # ".*_thumb_proximal_pitch_joint": 0.0,
                # ".*_thumb_intermediate_joint": 0.0,
                # ".*_thumb_distal_joint": 0.0,
            },
        ),
    },
)

H1_HAND_CLENCHED_CFG = H1_HAND_CFG.replace(init_state = H1_HAND_CFG.init_state.replace(
    joint_pos = {
            ".*_hip_yaw_joint": 0.0,
            ".*_hip_roll_joint": 0.0,
            ".*_hip_pitch_joint": -0.28,
            ".*_knee_joint": 0.79,
            "torso_joint": 0.0,
            ".*_shoulder_pitch_joint": 0.28,
            ".*_shoulder_roll_joint": 0.0,
            ".*_shoulder_yaw_joint": 0.0,
            ".*_elbow_joint": 0.52,
            ".*_ankle_joint": -0.52,
            ".*_hand_joint": 0.0,
            ".*_thumb_proximal_pitch_joint": 0.14,
            ".*_thumb_proximal_yaw_joint": 1.22,
            ".*_thumb_intermediate_joint": 0.58,
            ".*_thumb_distal_joint": 0.58,
            ".*_index_proximal_joint": 1.57,
            ".*_index_intermediate_joint": 1.57,
            ".*_middle_proximal_joint": 1.57,
            ".*_middle_intermediate_joint": 1.57,
            ".*_ring_intermediate_joint": 1.57,
            ".*_ring_proximal_joint": 1.57,
            ".*_pinky_proximal_joint": 1.57,
            ".*_pinky_intermediate_joint": 1.57,
        }
))

H1_HAND_SIMPLE_CFG = H1_HAND_CFG.replace(spawn=H1_HAND_CFG.spawn.replace(
    usd_path=f"{ASSET_DIR}/robots/h1_hand_simplify.usd"
))

H1_EXTEND_CONFIG = [
                    {
                        'body_name': 'head_link',
                        'parent_name': 'pelvis',
                        'pos': [0., 0., 0.75],
                        'rot': [1., 0., 0., 0.]
                    },
                    {
                        'body_name': 'R_hand_base_extend_link',
                        'parent_name': 'right_hand_link',
                        'pos': [0.028, 0., 0.],
                        'rot': [0.707107, 0, 0, 0.707107]
                    },
                    {
                        'body_name': 'L_hand_base_extend_link',
                        'parent_name': 'left_hand_link',
                        'pos': [0.028, 0., 0.],
                        'rot': [0.707107, 0, 0, 0.707107]
                    },
                ]

H1_ACTION_SCALE = get_action_scale(H1_HAND_CFG, 0.25)

H1_BODY_NAMES = ['pelvis', 'left_hip_yaw_link', 'left_hip_roll_link', 'left_hip_pitch_link', 'left_knee_link', 'left_ankle_link', 'right_hip_yaw_link', 'right_hip_roll_link', 'right_hip_pitch_link', 'right_knee_link', 'right_ankle_link', 'torso_link', 'left_shoulder_pitch_link', 'left_shoulder_roll_link', 'left_shoulder_yaw_link', 'left_elbow_link', 'left_hand_link', 'L_index_proximal', 'L_index_intermediate', 'L_middle_proximal', 'L_middle_intermediate', 'L_pinky_proximal', 'L_pinky_intermediate', 'L_ring_proximal', 'L_ring_intermediate', 'L_thumb_proximal_base', 'L_thumb_proximal', 'L_thumb_intermediate', 'L_thumb_distal', 'right_shoulder_pitch_link', 'right_shoulder_roll_link', 'right_shoulder_yaw_link', 'right_elbow_link', 'right_hand_link', 'R_index_proximal', 'R_index_intermediate', 'R_middle_proximal', 'R_middle_intermediate', 'R_pinky_proximal', 'R_pinky_intermediate', 'R_ring_proximal', 'R_ring_intermediate', 'R_thumb_proximal_base', 'R_thumb_proximal', 'R_thumb_intermediate', 'R_thumb_distal']

H1_FEET_NAMES = ".*ankle_link"

H1_TRACKED_BODY_NAMES = [
        "pelvis",
        "left_hip_yaw_link",
        "left_hip_roll_link",
        "left_hip_pitch_link",
        "left_knee_link",
        "left_ankle_link",
        "right_hip_yaw_link",
        "right_hip_roll_link",
        "right_hip_pitch_link",
        "right_knee_link",
        "right_ankle_link",
        "torso_link",
        "left_shoulder_pitch_link",
        "left_shoulder_roll_link",
        "left_shoulder_yaw_link",
        "left_elbow_link",
        "right_shoulder_pitch_link",
        "right_shoulder_roll_link",
        "right_shoulder_yaw_link",
        "right_elbow_link",
        "head_link",
        "R_hand_base_extend_link",
        "L_hand_base_extend_link",
    ]

H1_JOINT_NAMES = ['left_hip_yaw_joint', 'left_hip_roll_joint', 'left_hip_pitch_joint', 'left_knee_joint', 'left_ankle_joint', 'right_hip_yaw_joint', 'right_hip_roll_joint', 'right_hip_pitch_joint', 'right_knee_joint', 'right_ankle_joint', 'torso_joint', 'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint', 'left_elbow_joint', 'left_hand_joint', 'L_index_proximal_joint', 'L_index_intermediate_joint', 'L_middle_proximal_joint', 'L_middle_intermediate_joint', 'L_pinky_proximal_joint', 'L_pinky_intermediate_joint', 'L_ring_proximal_joint', 'L_ring_intermediate_joint', 'L_thumb_proximal_yaw_joint', 'L_thumb_proximal_pitch_joint', 'L_thumb_intermediate_joint', 'L_thumb_distal_joint', 'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint', 'right_elbow_joint', 'right_hand_joint', 'R_index_proximal_joint', 'R_index_intermediate_joint', 'R_middle_proximal_joint', 'R_middle_intermediate_joint', 'R_pinky_proximal_joint', 'R_pinky_intermediate_joint', 'R_ring_proximal_joint', 'R_ring_intermediate_joint', 'R_thumb_proximal_yaw_joint', 'R_thumb_proximal_pitch_joint', 'R_thumb_intermediate_joint', 'R_thumb_distal_joint']

H1_JOINT_NOHAND_NAMES = [
    'left_hip_yaw_joint','left_hip_roll_joint','left_hip_pitch_joint',
    'left_knee_joint','left_ankle_joint',
    'right_hip_yaw_joint','right_hip_roll_joint','right_hip_pitch_joint',
    'right_knee_joint','right_ankle_joint',
    'torso_joint',
    'left_shoulder_pitch_joint','left_shoulder_roll_joint','left_shoulder_yaw_joint',
    'left_elbow_joint',
    'right_shoulder_pitch_joint','right_shoulder_roll_joint','right_shoulder_yaw_joint',
    'right_elbow_joint',
]

H1_BASE_NAME = "torso_link"

