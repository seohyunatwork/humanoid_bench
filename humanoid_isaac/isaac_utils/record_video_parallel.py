import os
import gc
import pickle
from typing import Optional, Callable, List, Dict, Any

import gymnasium as gym
import numpy as np

try:
    import torch
except Exception:
    torch = None

try:
    import imageio.v2 as imageio
except Exception as e:
    imageio = None
    print("[ParallelRecordVideoIsaacLab] imageio import failed:", e)

try:
    import wandb
except Exception:
    wandb = None


def _to_bool(x):
    if hasattr(x, "item"):
        return bool(x.item())
    return bool(x)


def _extract_obs_for_env(obs: Any, env_id: int) -> Any:
    """Convert obs[env_id] to CPU numpy. Supports dict / Tensor / ndarray."""
    if isinstance(obs, dict):
        result = {}
        for k, v in obs.items():
            if torch is not None and isinstance(v, torch.Tensor):
                result[k] = v[env_id].detach().cpu().numpy()
            else:
                result[k] = np.asarray(v[env_id])
        return result
    if torch is not None and isinstance(obs, torch.Tensor):
        return obs[env_id].detach().cpu().numpy()
    return np.asarray(obs[env_id])


class ParallelRecordVideoIsaacLab(gym.Wrapper):
    """
    Parallel video recorder wrapper for IsaacLab vector env.

    - step_trigger is "arm"-style:
        -> when it becomes True, all envs get armed
        -> each env starts recording at its next episode start
    - episode_trigger works per-env on episode_id
    - Holds writers per env, records independently per env
    - video_length == 0 records full episode
        -> close_on_truncated=True closes also on truncation
    - on_training=False and motion key is available:
        -> filename includes motion key + env index
    - camera_names: list of camera names to record.
        -> each camera is saved as a separate video file.
    - record_lerobot:
        -> if True, do NOT write mp4. Instead save raw lerobot-style episode data:
           obs/action/reward/terminated/truncated + per-camera frames as .npy.

    Output folder structure:
        video_folder/
          {name}-env-{i}-episode-{ep}/
            render_camera.mp4            (record_lerobot=False)
            side_camera.mp4              (record_lerobot=False, multi-cam)
            render_camera.npy            (record_lerobot=True)
            side_camera.npy              (record_lerobot=True, multi-cam)
            obs.pkl                      (record_lerobot=True)
            actions.npy                  (record_lerobot=True)
            rewards.npy                  (record_lerobot=True)
            terminated.npy               (record_lerobot=True)
            truncated.npy                (record_lerobot=True)
    """

    def __init__(
        self,
        env: gym.Env,
        video_folder: str,
        episode_trigger: Optional[Callable[[int], bool]] = None,
        step_trigger: Optional[Callable[[int], bool]] = None,
        video_length: int = 0,
        name_prefix: str = "rl-video",
        *,
        verbose: bool = False,
        close_on_truncated: bool = True,
        upload_video: bool = False,
        on_training: bool = True,
        disable_logger: bool = False,  # kept for signature compatibility
        camera_names: Optional[List[str]] = None,
        record_lerobot: bool = False,
    ):
        super().__init__(env)

        if imageio is None and not record_lerobot:
            raise ImportError("imageio is required for ParallelRecordVideoIsaacLab when record_lerobot=False")

        self.video_folder = os.path.abspath(video_folder)
        os.makedirs(self.video_folder, exist_ok=True)

        self.episode_trigger = episode_trigger
        self.step_trigger = step_trigger
        self.video_length = video_length
        self.name_prefix = name_prefix
        self.fps = env.unwrapped.metadata["render_fps"]
        self.verbose = verbose
        self.close_on_truncated = close_on_truncated
        self.upload_video = upload_video
        self.on_training = on_training
        self.camera_names = camera_names if camera_names is not None else ["render_camera"]
        self.record_lerobot = record_lerobot

        # Number of envs
        self.num_envs = getattr(self.env, "num_envs", None)
        if self.num_envs is None:
            raise ValueError("ParallelRecordVideoIsaacLab expects a vectorized env with `num_envs` attribute.")

        # Global step id (shared across all envs)
        self.step_id = 0

        # Episode id per env
        self.episode_ids: List[int] = [0 for _ in range(self.num_envs)]

        # Per-env recording state
        self._recording: List[bool] = [False for _ in range(self.num_envs)]
        self._recorded_frames: List[int] = [0 for _ in range(self.num_envs)]
        self._pending_new_episode: List[bool] = [True for _ in range(self.num_envs)]

        # Per-env episode output directory
        self._episode_dirs: List[Optional[str]] = [None] * self.num_envs

        # Writers/paths per camera (used only when record_lerobot=False)
        self._writers: Dict[str, List] = {cam: [None] * self.num_envs for cam in self.camera_names}
        self._video_paths: Dict[str, List] = {cam: [None] * self.num_envs for cam in self.camera_names}

        # Buffers for lerobot raw saving (used only when record_lerobot=True)
        self._obs_buffers: List[List] = [[] for _ in range(self.num_envs)]
        self._action_buffers: List[List] = [[] for _ in range(self.num_envs)]
        self._reward_buffers: List[List] = [[] for _ in range(self.num_envs)]
        self._terminated_buffers: List[List] = [[] for _ in range(self.num_envs)]
        self._truncated_buffers: List[List] = [[] for _ in range(self.num_envs)]
        self._image_buffers: Dict[str, List[List]] = {cam: [[] for _ in range(self.num_envs)] for cam in self.camera_names}

        # step_trigger arm state
        self._armed_for_env: List[bool] = [False for _ in range(self.num_envs)]
        self._last_arm_step: int = -1  # avoid double arm on same step

    # ------------- Internal utils ------------- #

    def _edge_arm_from_step_trigger(self):
        """Arm only on rising edge of step_trigger."""
        if self.step_trigger is None:
            return
        if self.step_trigger(self.step_id) and self._last_arm_step != self.step_id:
            if self.verbose:
                print(f"[ParallelVideo] ARM at global step {self.step_id}")
            for i in range(self.num_envs):
                self._armed_for_env[i] = True
            self._last_arm_step = self.step_id

    def _episode_boundary_now(self, env_id: int, terminateds, truncateds) -> bool:
        return _to_bool(terminateds[env_id]) or _to_bool(truncateds[env_id])

    def _should_close_now(self, env_id: int, terminateds, truncateds) -> bool:
        t = _to_bool(terminateds[env_id])
        u = _to_bool(truncateds[env_id])
        return t or (self.close_on_truncated and u)

    def _maybe_start_at_episode_start(self):
        for env_id in range(self.num_envs):
            if not self._pending_new_episode[env_id]:
                continue

            start = False
            if self.episode_trigger is not None and self.episode_trigger(self.episode_ids[env_id]):
                start = True
            if self._armed_for_env[env_id]:
                start = True

            if start and not self._recording[env_id]:
                self._start_writer(env_id)
                if self.verbose:
                    print(
                        f"[ParallelVideo] START env={env_id}, "
                        f"episode={self.episode_ids[env_id]}, step={self.step_id}, "
                        f"cameras={self.camera_names}, record_lerobot={self.record_lerobot}"
                    )

            self._pending_new_episode[env_id] = False
            self._armed_for_env[env_id] = False

    def _get_motion_key_for_env(self, env_id: int) -> Optional[str]:
        if self.on_training:
            return None
        try:
            cmd = self.env.unwrapped.command_manager.get_term("motion")
            keys = cmd.get_curr_motion_keys()
            return keys[env_id]
        except Exception:
            return None

    def _make_episode_dir(self, env_id: int) -> str:
        """Create episode output directory and return its path."""
        motion_key = self._get_motion_key_for_env(env_id)
        base = motion_key if motion_key is not None else self.name_prefix

        if self.episode_trigger is not None:
            dir_name = f"{base}-env-{env_id}-episode-{self.episode_ids[env_id]}"
        else:
            dir_name = f"{base}-env-{env_id}-step-{self.step_id}"

        dir_path = os.path.join(self.video_folder, dir_name)
        os.makedirs(dir_path, exist_ok=True)
        return dir_path

    def _start_writer(self, env_id: int):
        # Close existing (if any)
        self._close_and_upload(env_id)

        episode_dir = self._make_episode_dir(env_id)
        self._episode_dirs[env_id] = episode_dir

        if not self.record_lerobot:
            for cam_name in self.camera_names:
                path = os.path.join(episode_dir, f"{cam_name}.mp4")
                writer = imageio.get_writer(path, fps=self.fps)
                self._writers[cam_name][env_id] = writer
                self._video_paths[cam_name][env_id] = path
        else:
            for cam_name in self.camera_names:
                self._writers[cam_name][env_id] = None
                self._video_paths[cam_name][env_id] = None

        self._recording[env_id] = True
        self._recorded_frames[env_id] = 0

        # Reset buffers
        self._obs_buffers[env_id] = []
        self._action_buffers[env_id] = []
        self._reward_buffers[env_id] = []
        self._terminated_buffers[env_id] = []
        self._truncated_buffers[env_id] = []
        for cam_name in self.camera_names:
            self._image_buffers[cam_name][env_id] = []

    def _grab_rgb_frames_for_cam(self, cam_name: str) -> Optional[np.ndarray]:
        """Return rgb as uint8 numpy [num_envs, H, W, 3]."""
        scene = getattr(self.env.unwrapped, "scene", None)
        if scene is None:
            if self.verbose:
                print("[ParallelVideo] env.unwrapped.scene not found.")
            return None

        cam_obj = None
        if hasattr(scene, "get"):
            cam_obj = scene.get(cam_name, None)
        if cam_obj is None:
            try:
                cam_obj = scene[cam_name]
            except Exception:
                cam_obj = None

        if cam_obj is None:
            if self.verbose:
                print(f"[ParallelVideo] Camera '{cam_name}' not found in scene.")
            return None

        data = getattr(cam_obj, "data", None)
        if data is None:
            if self.verbose:
                print(f"[ParallelVideo] scene['{cam_name}'].data not found.")
            return None

        output = getattr(data, "output", None)
        if output is None or "rgb" not in output:
            if self.verbose:
                print(f"[ParallelVideo] scene['{cam_name}'].data.output['rgb'] not found.")
            return None

        rgb = output["rgb"]
        if torch is not None and isinstance(rgb, torch.Tensor):
            rgb_np = rgb.detach().cpu().numpy()
        else:
            rgb_np = np.asarray(rgb)

        if rgb_np.ndim == 3:
            rgb_np = rgb_np[None, ...]

        if rgb_np.dtype != np.uint8:
            rgb_np = np.clip(rgb_np * 255.0, 0, 255).astype(np.uint8)

        return rgb_np

    def _buffer_action_before_step(self, action):
        if not self.record_lerobot:
            return
        if not any(self._recording):
            return

        if torch is not None and isinstance(action, torch.Tensor):
            action_np = action.detach().cpu().numpy()
        else:
            action_np = np.asarray(action)

        if action_np.ndim == 1:
            action_np = action_np[:, None]

        for env_id in range(self.num_envs):
            if self._recording[env_id]:
                self._action_buffers[env_id].append(np.asarray(action_np[env_id]))

    def _buffer_step_signals_after_step(self, rew, terminateds, truncateds):
        if not self.record_lerobot:
            return
        if not any(self._recording):
            return

        rew_np = rew.detach().cpu().numpy() if (torch is not None and isinstance(rew, torch.Tensor)) else np.asarray(rew)

        for env_id in range(self.num_envs):
            if self._recording[env_id]:
                self._reward_buffers[env_id].append(float(rew_np[env_id]))
                self._terminated_buffers[env_id].append(_to_bool(terminateds[env_id]))
                self._truncated_buffers[env_id].append(_to_bool(truncateds[env_id]))

    def _write_frames(self, obs: Any = None):
        """
        Grab frames from all cameras and write/buffer per env.
        If record_lerobot=True, buffer frames/obs instead of writing mp4.
        """
        if not any(self._recording):
            return

        cam_frames: Dict[str, Optional[np.ndarray]] = {
            cam: self._grab_rgb_frames_for_cam(cam) for cam in self.camera_names
        }

        for env_id in range(self.num_envs):
            if not self._recording[env_id]:
                continue

            wrote_any = False
            for cam_name, frames in cam_frames.items():
                if frames is None or env_id >= frames.shape[0]:
                    continue

                if self.record_lerobot:
                    self._image_buffers[cam_name][env_id].append(frames[env_id])
                    wrote_any = True
                else:
                    writer = self._writers[cam_name][env_id]
                    if writer is None:
                        continue
                    writer.append_data(frames[env_id])
                    wrote_any = True

            if not wrote_any:
                continue

            if self.record_lerobot and obs is not None:
                self._obs_buffers[env_id].append(_extract_obs_for_env(obs, env_id))

            self._recorded_frames[env_id] += 1

            # Fixed-length mode
            if self.video_length > 0 and self._recorded_frames[env_id] >= self.video_length:
                self._close_and_upload(env_id)

    def _clear_env_state(self, env_id: int):
        """Clear per-env writers/paths/buffers."""
        for cam_name in self.camera_names:
            self._writers[cam_name][env_id] = None
            self._video_paths[cam_name][env_id] = None
            self._image_buffers[cam_name][env_id] = []
        self._obs_buffers[env_id] = []
        self._action_buffers[env_id] = []
        self._reward_buffers[env_id] = []
        self._terminated_buffers[env_id] = []
        self._truncated_buffers[env_id] = []
        self._recorded_frames[env_id] = 0
        self._recording[env_id] = False
        self._episode_dirs[env_id] = None

    def _close_and_upload(self, env_id: int):
        """Close writers for an env, save lerobot raw if enabled, upload mp4 if enabled."""
        if not self._recording[env_id]:
            self._clear_env_state(env_id)
            return

        episode_dir = self._episode_dirs[env_id]

        # Save lerobot raw (no mp4)
        if self.record_lerobot and episode_dir is not None:
            for cam_name in self.camera_names:
                frames = self._image_buffers[cam_name][env_id]
                if frames:
                    arr = np.stack(frames, axis=0)  # [T, H, W, 3] uint8
                    np.save(os.path.join(episode_dir, f"{cam_name}.npy"), arr)

            if self._obs_buffers[env_id]:
                with open(os.path.join(episode_dir, "obs.pkl"), "wb") as f:
                    pickle.dump(self._obs_buffers[env_id], f)

            if self._action_buffers[env_id]:
                np.save(
                    os.path.join(episode_dir, "actions.npy"),
                    np.stack(self._action_buffers[env_id], axis=0),
                )

            if self._reward_buffers[env_id]:
                np.save(
                    os.path.join(episode_dir, "rewards.npy"),
                    np.asarray(self._reward_buffers[env_id], dtype=np.float32),
                )

            if self._terminated_buffers[env_id]:
                np.save(
                    os.path.join(episode_dir, "terminated.npy"),
                    np.asarray(self._terminated_buffers[env_id], dtype=np.bool_),
                )

            if self._truncated_buffers[env_id]:
                np.save(
                    os.path.join(episode_dir, "truncated.npy"),
                    np.asarray(self._truncated_buffers[env_id], dtype=np.bool_),
                )

            print(f"[ParallelVideo] saved lerobot raw env={env_id}: {episode_dir}")
            self._clear_env_state(env_id)
            gc.collect()
            return

        # Default mp4 path (record_lerobot=False)
        for cam_name in self.camera_names:
            writer = self._writers[cam_name][env_id]
            path = self._video_paths[cam_name][env_id]

            if writer is not None:
                writer.close()

            if path is not None and os.path.exists(path):
                print(f"[ParallelVideo] saved env={env_id} cam={cam_name}: {path}")
                if self.upload_video and wandb is not None and getattr(wandb, "run", None) is not None:
                    wandb.log({f"video_env_{env_id}_{cam_name}": wandb.Video(path, fps=self.fps, format="mp4")})
                    if self.verbose:
                        print(f"[wandb] Uploaded env={env_id} cam={cam_name}: {path}")

        self._clear_env_state(env_id)
        gc.collect()

    # ------------- gym API overrides ------------- #

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)

        # IsaacLab reset returns (obs, info) tuple; extract actual obs for recording
        actual_obs = result[0] if isinstance(result, tuple) else result

        for i in range(self.num_envs):
            self._pending_new_episode[i] = True

        self._edge_arm_from_step_trigger()
        self._maybe_start_at_episode_start()

        # Include reset obs as first frame/obs in buffers/videos
        self._write_frames(obs=actual_obs)

        return result

    def step(self, action):
        # 1) step_trigger -> arm check
        self._edge_arm_from_step_trigger()

        # 2) start recording for envs that just began an episode
        self._maybe_start_at_episode_start()

        # 2.5) buffer action before stepping (lerobot mode)
        self._buffer_action_before_step(action)

        # 3) step environment
        obs, rew, terminateds, truncateds, infos = self.env.step(action)

        # 3.5) buffer reward/done after stepping (lerobot mode)
        self._buffer_step_signals_after_step(rew, terminateds, truncateds)

        # 4) record frames + obs
        self._write_frames(obs=obs)

        # 5) full-episode mode: close on termination/truncation
        if self.video_length == 0:
            for env_id in range(self.num_envs):
                if self._recording[env_id] and self._should_close_now(env_id, terminateds, truncateds):
                    self._close_and_upload(env_id)

        # 6) episode boundary -> bump episode id and mark pending
        for env_id in range(self.num_envs):
            if self._episode_boundary_now(env_id, terminateds, truncateds):
                self.episode_ids[env_id] += 1
                self._pending_new_episode[env_id] = True

        # 7) global step++
        self.step_id += 1

        return obs, rew, terminateds, truncateds, infos

    def close(self):
        try:
            self.env.close()
        finally:
            for env_id in range(self.num_envs):
                self._close_and_upload(env_id)