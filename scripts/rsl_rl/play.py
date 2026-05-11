# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

def csv_list(s: str):
    return s.split(',')

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_dir", type=str, default="", help="Directory name for video.")
parser.add_argument("--video_length", type=int, default=0, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--log_root", type=str, default=None, help="log root")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--prior_path", type=str, default=None, help="Path of the prior. ")
parser.add_argument("--teacher_checkpoint", type=str, default=None, help="Path of the teacher. ")
parser.add_argument("--teacher_residual",nargs="+",type=str,default=None,help="Path(s) of the checkpoint(s) of the base policy for the teacher (Residual setting)")
parser.add_argument("--use_teacher", action="store_true", default=False, help="Only use teacher/prior policy for dubugging")
parser.add_argument("--export_policy", action="store_true", default=False, help="Export policy to jit/onnx")
parser.add_argument("--parallel_render", action="store_true", default=False, help="Whether to use parallel rendering")
parser.add_argument("--parallel_render_cam", type=csv_list, default=["render_camera"],
                    help="Comma-separated camera names for parallel rendering (e.g. 'render_camera,side_camera')")
parser.add_argument("--record_lerobot", action="store_true", default=False,
                    help="Save data for lerobot data (only with --parallel_render)")
parser.add_argument("--motion_file", type=str, default=None, help="Override motion file path (re-runs assign_objects accordingly)")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import time
import torch

# from rsl_rl.runners import OnPolicyRunner
from humanoid_isaac.rsl_rl.custom_runner import CustomRunner
from humanoid_isaac.rsl_rl.dmp_runner import DmpRunner
from humanoid_isaac.rsl_rl.dmp_prior_runner import DmpPriorRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, export_policy_as_jit, export_policy_as_onnx
from humanoid_isaac.rsl_rl.vecenv_wrapper import CustomRslRlVecEnvWrapper
from humanoid_isaac.isaac_utils.record_video import RecordVideoIsaacLab
from humanoid_isaac.isaac_utils.record_video_parallel import ParallelRecordVideoIsaacLab
from humanoid_isaac.rsl_rl.prior_wrapper import PriorWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import humanoid_isaac.tasks  # noqa: F401

@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Play with RSL-RL agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    if not args_cli.parallel_render:
        if hasattr(env_cfg.scene, "render_camera"):
            del env_cfg.scene.render_camera

    # Override motion file: re-derive objects and re-run assign_objects before scene creation
    if args_cli.motion_file is not None:
        import gc
        import joblib
        from easydict import EasyDict as edict

        new_motion_file_path = args_cli.motion_file
        print(f"[INFO] Overriding motion file: {new_motion_file_path}")
        motion_file = joblib.load(new_motion_file_path)
        motion_keys = list(motion_file.keys())
        motion_obj_names = sorted(set([
            key.split('_')[2] if '__gen__' not in key else key.split('__')[-1].split('_')[2]
            for key in motion_keys if key.split('_')[2] != 'doorknob'
        ]))
        print(f"[INFO] Derived objects from motion file: {motion_obj_names}")

        # Clear previously appended objects and re-assign (only if scene has object assets)
        if hasattr(env_cfg.scene, "object") and hasattr(env_cfg.scene.object, "spawn"):
            env_cfg.scene.object.spawn.assets_cfg = []
            env_cfg.scene.assign_objects(list(motion_obj_names), no_table=['GRAB' not in key for key in motion_file.keys()])

        # Update motionlib_cfg (preserve contact_bodies from existing cfg)
        contact_bodies = env_cfg.commands.motion.motionlib_cfg.get("contact_bodies", [])
        env_cfg.commands.motion.motionlib_cfg = edict(
            motion_file=new_motion_file_path,
            filter_motion_keys="",
            target_motion_keys="",
            contact_bodies=contact_bodies,
        )
        env_cfg.motion_file_path = new_motion_file_path
        del motion_file
        gc.collect()

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        if args_cli.checkpoint:
            checkpoint_step = "_"+str(args_cli.checkpoint.split("/")[-1].split("_")[1].split(".")[0])
        else:
            checkpoint_step = ""

        video_dir_name = args_cli.video_dir if args_cli.video_dir else "play"+checkpoint_step 
        video_folder = os.path.join(log_dir, "videos", video_dir_name)
        
        video_kwargs = {
            "video_folder": video_folder,
            "step_trigger": lambda step: True, # record all episodes
            "video_length": args_cli.video_length,
            "disable_logger": True,
            "verbose": True,
            "on_training": False,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)

        if args_cli.parallel_render:
            cam_names = args_cli.parallel_render_cam  # list from csv_list
            scene_has_cam = any(hasattr(env_cfg.scene, c) for c in cam_names)
            if scene_has_cam:
                env = ParallelRecordVideoIsaacLab(
                    env,
                    camera_names=cam_names,
                    record_lerobot=args_cli.record_lerobot,
                    **video_kwargs,
                )
            else:
                print(f"None of {cam_names} found in scene. Fallback to viewer render")
                env = RecordVideoIsaacLab(env, **video_kwargs)
        else:
            env = RecordVideoIsaacLab(env, **video_kwargs)
    
    if args_cli.prior_path is not None:
        env = PriorWrapper(env, 
                       args_cli.prior_path, 
                       use_teacher=args_cli.use_teacher,
                       n_action_tokens=getattr(agent_cfg, 'n_action_tokens', 1),
                       skip_prior=args_cli.export_policy)
        
    # wrap around environment for rsl-rl
    env = CustomRslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    # create runner from rsl-rl
    if type(agent_cfg).__name__ == "DMPRunnerCfg":
        runner_cls = DmpRunner
    elif 'DMPPrior' in args_cli.task:
        # TODO unified.
        runner_cls = DmpPriorRunner
    else:
        runner_cls = CustomRunner
    
    ppo_runner = runner_cls(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    

    if args_cli.teacher_checkpoint:
        print(f"[INFO]: Loading teacher model checkpoint from: {args_cli.teacher_checkpoint}")
        teacher_path = retrieve_file_path(args_cli.teacher_checkpoint)
        # load previously trained model
        ppo_runner.load_teacher(teacher_path)
    
    ppo_runner.load(resume_path, load_optimizer=False)

    # obtain the trained policy for inference

    # reset environment
    obs, _ = env.get_observations()
    # breakpoint()
    if args_cli.export_policy and args_cli.prior_path is not None:
        print("Merging policy with prior")
        from humanoid_isaac.rsl_rl.prior_wrapper_policy import (
            flatten_obs_and_build_slices,
            PriorWrapperPolicy,
            PriorWrapperPolicyActor,
            FlatDictEmpiricalNormalizer,
        )

        key_order = ("command", "task", "points", "command_points", "proprio_body", "proprio_hand")
        obs_flat, slice_cfg = flatten_obs_and_build_slices(obs, key_order=key_order)

        obs_dim = int(obs_flat.shape[1])
        action_dim = int(env.unwrapped.action_space.shape[-1])

        flat_normalizer = FlatDictEmpiricalNormalizer(
            slice_cfg=slice_cfg,
            key_order=key_order,
            normalizer_state_dict=ppo_runner.obs_normalizer.state_dict(),
            until=0,
        )

        actor_core = PriorWrapperPolicyActor(
            obs_dim=obs_dim,
            action_dim=action_dim,
            slice_cfg=slice_cfg,
            prior_path=args_cli.prior_path,
            actor_hidden_dims=agent_cfg.policy.actor_hidden_dims,
            pcd_encoder_dims=agent_cfg.policy.pcd_encoder_dims,
            pcd_embedding_dim=agent_cfg.policy.pcd_embedding_dim,
            activation=agent_cfg.policy.activation,
            n_action_tokens=getattr(agent_cfg, "n_action_tokens", 1),
            greedy_discrete=True,
            ppo_flat_normalizer=flat_normalizer,   # <-- 추가
        )
        actor_core.load_discrete_from_ppo(ppo_runner.alg.policy)

        policy = PriorWrapperPolicy(obs_dim=obs_dim, actor_core=actor_core)
        policy.eval()
        export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")

        flat_normalizer.to(env.unwrapped.device)
        policy.to(env.unwrapped.device)

        # # IMPORTANT: policy_nn 말고 policy를 export해야 merge가 반영됨
        # export_policy_as_jit(policy, flat_normalizer, path=export_model_dir, filename="policy.pt")
        export_policy_as_onnx(policy, normalizer=torch.nn.Identity(), path=export_model_dir, filename="policy.onnx", verbose=True)
    else:
        policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

        # extract the neural network module
        # we do this in a try-except to maintain backwards compatibility.
        try:
            # version 2.3 onwards
            policy_nn = ppo_runner.alg.policy
        except AttributeError:
            # version 2.2 and below
            policy_nn = ppo_runner.alg.actor_critic

    # export policy to onnx/jit
        try:
            if args_cli.export_policy:
                export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
                export_policy_as_jit(policy_nn, ppo_runner.obs_normalizer, path=export_model_dir, filename="policy.pt")
                export_policy_as_onnx(
                    policy_nn, normalizer=ppo_runner.obs_normalizer, path=export_model_dir, filename="policy.onnx", verbose=True
                )
        except:
            print("Policy Export Failed")
        
    #     breakpoint()

    dt = env.unwrapped.step_dt
    timestep = 0
    env_0_reward_sum = 0 # TODO remove
    
    # simulate environment
    
    # #### debug onnx
    # import joblib
    # import onnxruntime as ort
    # input_feed = joblib.load("/root/Humanoid-IsaacLab/humanoid/input_feed.pkl")
    # policy_cpu = policy.to('cpu')
    # my_out = policy_cpu(torch.tensor(input_feed['obs']))
    # sess = ort.InferenceSession(os.path.join(export_model_dir, "policy.onnx"), providers=["CPUExecutionProvider"])
    # onnx_out = sess.run(None, input_feed)
    # breakpoint()
    # #### debug onnx
    # summary = []
    # breakpoint()
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            if args_cli.export_policy and args_cli.prior_path is not None:
                obs_flat, _ = flatten_obs_and_build_slices(obs, key_order=key_order)
                actions = policy(obs_flat)
            else:
                actions = policy(obs)
            
            # env stepping
            # summary.append({"observations": obs_flat[0].detach().cpu().numpy(), "actions": actions[0].detach().cpu().numpy()})
            # breakpoint()
            obs, rew, dones, _ = env.step(actions)

        env_0_reward_sum += rew[0]
        if dones[0]:
            env_0_reward_sum = 0
        
        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
