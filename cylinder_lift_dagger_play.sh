#!/bin/bash

CHECKPOINT=""
HEADLESS=false
VIDEO=false

for arg in "$@"; do
    case $arg in
        checkpoint=*) CHECKPOINT="${arg#checkpoint=}" ;;
        headless=*) HEADLESS="${arg#headless=}" ;;
        video=*) VIDEO="${arg#video=}" ;;
    esac
done

if [ -z "$CHECKPOINT" ]; then
    echo "Usage: $0 checkpoint=<path> [headless=true] [video=true]"
    exit 1
fi

ARGS=(
    python scripts/rsl_rl/play.py
    --task Tracking-Obj-G1-DMP-BodyHand-ComPCD-DR-longcommand-final-distill-v0
    --prior_path pretrained/motion_prior/model_0.pt
    --teacher_checkpoint pretrained/hotdex_fsq/model_0.pt
    --motion_file=motions/centerized_cylinder_lift_motion.pkl
    --num_envs 1
    --checkpoint "$CHECKPOINT"
    env.terminations.bad_object_pos.params.norm_threshold=0.3
    agent.n_action_tokens=1
    env.scene.replicate_physics=True
    agent.distillation_coef_init=0.05
    agent.use_extra=True
    agent.motion_completion_threshold=0.25
    agent.traj_gen_ratio_step=0.001
    agent.save_interval=200
    agent.disable_rl=True
    agent.algorithm.use_teacher=True
    agent.policy.pcd_encoder_dims=[128]
    agent.policy.actor_hidden_dims=[2048,1024,1024,512,512]
    agent.policy.critic_hidden_dims=[2048,1024,1024,512,512]
    "agent.policy.actor_pcd_keys=[\"points\"]"
    env.rewards.contact_dist.weight=20.
    env.rewards.contact_dist.params.std=0.1
    env.rewards.contact_force_penalty.weight=-0.05
    env.rewards.object_acceleration.weight=-0.01
    env.rewards.object_pose.weight=10.
    env.rewards.object_pose.params.std=1.5
    env.rewards.feet_slip.weight=-5.0
    env.commands.motion.use_gen_trajs=True
    env.commands.motion.randomize_when_gentraj=True
    env.commands.motion.randomize_table=False
    env.commands.motion.randomize_table_relative=True
    env.commands.motion.random_ref_init_prob_gentraj=0.
    env.commands.motion.fixed_gen_trajs_ratio=1.
    env.commands.motion.bug_fix=True
    env.commands.motion.debug_vis=False
    env.commands.motion.trajgen_pose_range.yaw=[-0.5,0.5]
    env.commands.motion.pose_range.yaw=[-0.5,0.5]
    env.commands.motion.pose_range_gentraj.x=[-0.2,0.2]
    env.commands.motion.pose_range_gentraj.y=[-0.2,0.2]
    env.commands.motion.traj_gen_config.lift_only=True
    env.commands.motion.traj_gen_config.max_episode_length=250
    env.scene.robot.actuators.legs.max_delay=0
    env.scene.robot.actuators.feet.max_delay=0
    env.scene.robot.actuators.waist.max_delay=0
    env.scene.robot.actuators.waist_yaw.max_delay=0
    env.scene.robot.actuators.arms.max_delay=0
    env.scene.robot.actuators.hands.max_delay=0
    env.events.add_joint_default_pos.params.pos_distribution_params=[0.,0.]
    env.events.base_com.params.com_range.x=[0.,0.]
    env.events.base_com.params.com_range.y=[0.,0.]
    env.events.base_com.params.com_range.z=[0.,0.]
    env.events.push_robot.params.velocity_range.x=[0.,0.]
    env.events.push_robot.params.velocity_range.y=[0.,0.]
    env.events.push_robot.params.velocity_range.z=[0.,0.]
    env.events.push_robot.params.velocity_range.roll=[0.,0.]
    env.events.push_robot.params.velocity_range.pitch=[0.,0.]
    env.events.push_robot.params.velocity_range.yaw=[0.,0.]
    env.events.physics_material.params.static_friction_range=[0.7,0.7]
    env.events.physics_material.params.dynamic_friction_range=[0.7,0.7]
    env.events.physics_material.params.restitution_range=[0.1,0.1]
    env.events.physics_material_hand.params.static_friction_range=[0.7,0.7]
    env.events.physics_material_hand.params.dynamic_friction_range=[0.7,0.7]
    env.events.physics_material_hand.params.restitution_range=[0.1,0.1]
    env.events.physics_material_obj.params.static_friction_range=[0.7,0.7]
    env.events.physics_material_obj.params.dynamic_friction_range=[0.7,0.7]
    env.events.physics_material_obj.params.restitution_range=[0.1,0.1]
    env.events.physics_material_table.params.static_friction_range=[0.7,0.7]
    env.events.physics_material_table.params.dynamic_friction_range=[0.7,0.7]
    env.events.physics_material_table.params.restitution_range=[0.1,0.1]
    env.events.reset_object_rigid_body_mass.params.mass_distribution_params=[1.0,1.0]
    env.observations.proprio_hand.enable_corruption=False
    env.observations.proprio_body.enable_corruption=False
    env.observations.points.enable_corruption=False
)

[ "$HEADLESS" = "true" ] && ARGS+=(--headless)
[ "$VIDEO" = "true" ] && ARGS+=(--video)

"${ARGS[@]}"
