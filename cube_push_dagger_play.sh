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
    --task Push-G1-Distill-v0
    --prior_path pretrained/hotdex_vq/model_0.pt
    --teacher_checkpoint pretrained/push_small/model_0.pt
    --num_envs 1
    --checkpoint "$CHECKPOINT"
    agent.n_action_tokens=1
    env.scene.replicate_physics=True
    agent.policy.actor_hidden_dims=[1024,1024,512,512]
    agent.policy.critic_hidden_dims=[1024,1024,512,512]
    agent.save_interval=500
    env.scene.push.spawn.usd_path=humanoid_isaac/assets/scenes/push_really_small.usd
    agent.disable_rl=True
    agent.distillation_coef_init=0.05
    agent.algorithm.use_teacher=True
)

[ "$HEADLESS" = "true" ] && ARGS+=(--headless)
[ "$VIDEO" = "true" ] && ARGS+=(--video)

"${ARGS[@]}"
