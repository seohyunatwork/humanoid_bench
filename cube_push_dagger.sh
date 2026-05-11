python \
scripts/rsl_rl/train.py \
--task Push-G1-Distill-v0 \
--prior_path pretrained/hotdex_vq/model_0.pt \
--teacher_checkpoint pretrained/push_small/model_0.pt \
--headless \
agent.n_action_tokens=1 \
env.scene.replicate_physics=True \
agent.policy.actor_hidden_dims=[1024,1024,512,512] \
agent.policy.critic_hidden_dims=[1024,1024,512,512] \
agent.save_interval=500 \
env.scene.push.spawn.usd_path=humanoid_isaac/assets/scenes/push_really_small.usd  \
--num_envs 1024 \
agent.disable_rl=True \
agent.distillation_coef_init=1.0 