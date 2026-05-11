# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--upload_video", action="store_true", default=False, help="Upload video to wandb. May result memory leakage")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--visual_obs_type", type=str, default="", nargs="+", help="List of visual observation (rgb, rgbd, depth, pcd).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--prior_path", type=str, default=None, help="Path of the prior. ")
parser.add_argument("--teacher_checkpoint", type=str, default=None, help="Path of the teacher checkpoint. ")
parser.add_argument("--teacher_residual",nargs="+",type=str,default=None,help="Path(s) of the checkpoint(s) of the base policy for the teacher (Residual setting)")
# parser.add_argument("--teacher_residual_2", type=str, default=None, help="Path of the checkpoint of the base policy for the teacher (Residual setting)")
parser.add_argument("--use_teacher", action="store_true", default=False, help="Only use teacher/prior policy for dubugging")
parser.add_argument("--log_root", type=str, default=None, help="log root")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
parser.add_argument("--motion_file", type=str, default=None, help="Override motion file path (re-runs assign_objects accordingly)")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

if len(args_cli.visual_obs_type)>0:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Check for minimum supported RSL-RL version."""

import importlib.metadata as metadata
import platform

from packaging import version

# for distributed training, check minimum supported rsl-rl version
RSL_RL_VERSION = "2.3.1"
installed_version = metadata.version("rsl-rl-lib")
if args_cli.distributed and version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    if platform.system() == "Windows":
        cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    else:
        cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
        f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
        f"\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)

"""Rest everything follows."""

import gymnasium as gym
import os
import torch
from datetime import datetime

import sys
sys.path.append(os.path.join(os.getcwd(), 'rsl_rl'))

# from rsl_rl.runners import OnPolicyRunner
# from neural_wbc.isaac_lab_wrapper.custom_runner import CustomRunner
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
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_pickle, dump_yaml

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg
# from neural_wbc.env.vecenv_wrapper import RslRlNeuralWBCVecEnvWrapper
from humanoid_isaac.rsl_rl.vecenv_wrapper import CustomRslRlVecEnvWrapper
from isaaclab_rl.rsl_rl.vecenv_wrapper import RslRlVecEnvWrapper
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config
from isaaclab.utils.assets import retrieve_file_path

import humanoid_isaac.tasks  # noqa: F401
from humanoid_isaac.isaac_utils.record_video import RecordVideoIsaacLab
from humanoid_isaac.rsl_rl.prior_wrapper import PriorWrapper

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False

@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.visual_obs_type = args_cli.visual_obs_type

    if hasattr(env_cfg.scene, 'render_camera'):
        del env_cfg.scene.render_camera
        print("Render camera only for pla. Removing ... #TODO")

    # multi-gpu training configuration
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    # specify directory for logging experiments
    if args_cli.log_root is None:
        log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    else:
        log_root_path = os.path.join(args_cli.log_root, "logs", "rsl_rl", agent_cfg.experiment_name)
        
    # log_root_path = os.path.join("/data3/minu/logs", "rsl_rl", agent_cfg.experiment_name) # TODO remove
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # The Ray Tune workflow extracts experiment name using the logging line below, hence, do not change it (see PR #2346, comment-2819298849)
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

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

    if args_cli.prior_path is not None:
        # gamma = agent_cfg.algorithm.gamma if hasattr(agent_cfg.algorithm, 'gamma') else None
        env = PriorWrapper(env, args_cli.prior_path, n_action_tokens=getattr(agent_cfg, 'n_action_tokens', 1), use_teacher=args_cli.use_teacher)
        if hasattr(env, 'action_group_cfg'):
            agent_cfg.policy.action_group_cfg = env.action_group_cfg

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # save resume path before creating a new log_dir
    if agent_cfg.resume: # or "Distillation" in agent_cfg.algorithm.class_name:
        if args_cli.checkpoint:
            resume_path = retrieve_file_path(args_cli.checkpoint)
        else:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
            "upload_video": args_cli.upload_video,
            "on_training": True
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        # env = gym.wrappers.RecordVideo(env, **video_kwargs)
        env = RecordVideoIsaacLab(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = CustomRslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    # env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # create runner from rsl-rl
    if type(agent_cfg).__name__ == "DMPRunnerCfg":
        runner_cls = DmpRunner
    elif 'DMPPrior' in args_cli.task or args_cli.task in ['Tracking-Flat-G1-Pulse-DR-DexAMASS-v0', 'Tracking-Flat-G1-Plt-DR-DexAMASS-v0']:
        # TODO unified.
        runner_cls = DmpPriorRunner
    else:
        runner_cls = CustomRunner
    
    runner = runner_cls(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)

    # breakpoint()
    # validate group index!!!!!!!!
    if hasattr(agent_cfg.policy, 'action_group_cfg'):
        # TODO name based ordering
        print("===============")
        print("ROBOT ORDERING")
        robot_joint_names = env.unwrapped.scene["robot"].joint_names
        print(robot_joint_names)

        print("===============")
        print("ACTION ORDERING")
        action_joint_names = env.unwrapped.action_manager.get_term('joint_pos')._joint_names
        print(action_joint_names)

        print("===============")
        print("PER GROUP ACTION NAMES")
        for i, gids in enumerate(agent_cfg.policy.action_group_cfg):
            print(f"Group {i}: {[action_joint_names[gid] for gid in gids]}")

        print("===============")
        print("OBSGROUPS")
        candidates = env.unwrapped.observation_manager.active_terms

        # find joint_pos / joint_vel of ['proprio_*']
        for obs_group, obs_term in candidates.items():
            if 'proprio_' in obs_group and ('joint_pos' in obs_term or 'joint_vel' in obs_term):
                print(f"{obs_group}:")
                obs_joint_ids = getattr(env.unwrapped.observation_manager.cfg, obs_group).joint_pos.params['joint_ids']
                print(f"  joint names: {[robot_joint_names[jid] for jid in obs_joint_ids]}")

    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if args_cli.teacher_checkpoint:
        print(f"[INFO]: Loading teacher model checkpoint from: {args_cli.teacher_checkpoint}")
        teacher_path = retrieve_file_path(args_cli.teacher_checkpoint)
        # load previously trained model
        runner.load_teacher(teacher_path)
        
    if args_cli.teacher_residual:
        print(f"[INFO]: Loading teacher model (residual) checkpoint from: {args_cli.teacher_residual}")
        teacher_residual_path = args_cli.teacher_residual
        runner.load_teacher(teacher_residual_path, residual=True)

    if agent_cfg.resume:
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)

    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
