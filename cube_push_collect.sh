python scripts/rsl_rl/play.py \
--task Push-G1-DMP-cam-v0  \
--prior_path pretrained/hotdex_vq/model_0.pt \
--checkpoint pretrained/push_small/model_0.pt \
agent.n_action_tokens=1 env.scene.replicate_physics=True \
agent.policy.actor_hidden_dims=[1024,1024,512,512] \
agent.policy.critic_hidden_dims=[1024,1024,512,512] \
agent.save_interval=500 \
--headless \
env.scene.push.spawn.usd_path=humanoid_isaac/assets/scenes/push_really_small.usd \
--num_envs 144 \
--parallel_render \
--headless \
--video_dir etri \
--parallel_render_cam front_camera,left_wrist_camera,right_wrist_camera \
--video \
--record_lerobot
