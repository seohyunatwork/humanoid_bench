from pathlib import Path

import time
import pickle
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

NUM_EPISODES = 8000

REQUIRED_EPISODE_FILES = (
    "obs.pkl",
    "actions.npy",
    "rewards.npy",
    "terminated.npy",
    "truncated.npy",
    "front_camera.npy",
    "left_wrist_camera.npy",
    "right_wrist_camera.npy",
)


def _missing_episode_files(ep_dir: Path) -> list[str]:
    return [name for name in REQUIRED_EPISODE_FILES if not (ep_dir / name).is_file()]


def convert_push_to_lerobot(
    data_dir: str,
    root_id: str,
    repo_id: str,
    *,
    continuous: bool = False,
    poll_seconds: float = 10.0,
    processed_state_path: str | None = None,
) -> None:
    data_dir = Path(data_dir)
    if processed_state_path is None:
        processed_state_path = str(Path(root_id) / "processed_episodes.pkl")
    processed_state_path = Path(processed_state_path)

    # Load processed set
    processed: set[str] = set()
    if processed_state_path.exists():
        with open(processed_state_path, "rb") as f:
            processed = pickle.load(f)

    # dims from your sample:
    features = {
        "observation.proprio_body": {
            "dtype": "float32",
            "shape": (67,),
            "names": ["proprio_body"],
        },
        "observation.proprio_hand": {
            "dtype": "float32",
            "shape": (28,),
            "names": ["proprio_hand"],
        },
        "observation.task_vec": {
            "dtype": "float32",
            "shape": (70,),
            "names": ["task_vec"],
        },
        "observation.critic": {
            "dtype": "float32",
            "shape": (165,),
            "names": ["critic"],
        },
        "observation.images.front_camera": {
            "dtype": "video",
            "shape": (240, 320, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.images.left_wrist_camera": {
            "dtype": "video",
            "shape": (240, 320, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.images.right_wrist_camera": {
            "dtype": "video",
            "shape": (240, 320, 3),
            "names": ["height", "width", "channels"],
        },
        "action": {
            "dtype": "float32",
            "shape": (43,),
        },
        "next.reward": {
            "dtype": "float32",
            "shape": (1,),
        },
        "next.done": {
            "dtype": "bool",
            "shape": (1,),
        },
    }

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        root=root_id,
        fps=50,
        use_videos=True,
        features=features,
        image_writer_processes=16,
        image_writer_threads=4,
    )

    def _persist_processed() -> None:
        processed_state_path.parent.mkdir(parents=True, exist_ok=True)
        with open(processed_state_path, "wb") as f:
            pickle.dump(processed, f)

    def _newest_required_file_mtime(ep_dir: Path) -> float:
        mtimes: list[float] = []
        for name in REQUIRED_EPISODE_FILES:
            p = ep_dir / name
            if p.exists():
                mtimes.append(p.stat().st_mtime)
        return max(mtimes) if mtimes else 0.0

    try:
        while True:
            # Stop once we have NUM_EPISODES processed episodes
            if len(processed) >= NUM_EPISODES:
                break

            episode_dirs = sorted([p for p in data_dir.glob("*") if p.is_dir()])

            new_eps = [p for p in episode_dirs if str(p) not in processed]
            for ep_dir in new_eps:
                # Stop check inside loop too (in case we cross NUM_EPISODES mid-iteration)
                if len(processed) >= NUM_EPISODES:
                    break

                missing = _missing_episode_files(ep_dir)
                if missing:
                    mode_text = "wait" if continuous else "skip"
                    print(f"[{mode_text}] {ep_dir}: missing files: {', '.join(missing)}")
                    continue

                if continuous:
                    newest_mtime = _newest_required_file_mtime(ep_dir)
                    if newest_mtime > 0.0 and (time.time() - newest_mtime) < poll_seconds:
                        continue

                with open(ep_dir / "obs.pkl", "rb") as f:
                    obs_list = pickle.load(f)

                actions = np.load(ep_dir / "actions.npy")
                rewards = np.load(ep_dir / "rewards.npy")
                terminated = np.load(ep_dir / "terminated.npy")
                truncated = np.load(ep_dir / "truncated.npy")

                front = np.load(ep_dir / "front_camera.npy")
                left = np.load(ep_dir / "left_wrist_camera.npy")
                right = np.load(ep_dir / "right_wrist_camera.npy")

                T = min(
                    len(obs_list) - 1,
                    actions.shape[0],
                    rewards.shape[0],
                    terminated.shape[0],
                    truncated.shape[0],
                    front.shape[0],
                    left.shape[0],
                    right.shape[0],
                )
                if T <= 0:
                    mode_text = "wait" if continuous else "skip"
                    print(f"[{mode_text}] {ep_dir}: empty episode (T={T})")
                    if not continuous:
                        processed.add(str(ep_dir))
                        _persist_processed()
                    continue

                proprio_body_arr = np.asarray([o["proprio_body"] for o in obs_list[:T]], dtype=np.float32)
                proprio_hand_arr = np.asarray([o["proprio_hand"] for o in obs_list[:T]], dtype=np.float32)
                task_vec_arr = np.asarray([o["task"] for o in obs_list[:T]], dtype=np.float32)
                critic_arr = np.asarray([o["critic"] for o in obs_list[:T]], dtype=np.float32)

                actions_arr = np.asarray(actions[:T], dtype=np.float32)

                rewards_arr = np.asarray(rewards[:T], dtype=np.float32).reshape(T, 1)
                done_arr = np.logical_or(terminated[:T], truncated[:T]).reshape(T, 1)

                front_arr = np.ascontiguousarray(front[:T]).astype(np.uint8, copy=False)
                left_arr = np.ascontiguousarray(left[:T]).astype(np.uint8, copy=False)
                right_arr = np.ascontiguousarray(right[:T]).astype(np.uint8, copy=False)

                for t in range(T):
                    timeframe = {
                        "observation.proprio_body": proprio_body_arr[t],
                        "observation.proprio_hand": proprio_hand_arr[t],
                        "observation.task_vec": task_vec_arr[t],
                        "observation.critic": critic_arr[t],
                        "observation.images.front_camera": front_arr[t],
                        "observation.images.left_wrist_camera": left_arr[t],
                        "observation.images.right_wrist_camera": right_arr[t],
                        "action": actions_arr[t],
                        "next.reward": rewards_arr[t],
                        "next.done": done_arr[t],
                        "task": "push",
                    }
                    dataset.add_frame(timeframe)

                dataset.save_episode()

                processed.add(str(ep_dir))
                _persist_processed()

            if not continuous:
                break

            time.sleep(poll_seconds)

    finally:
        dataset.finalize()


if __name__ == "__main__":
    convert_push_to_lerobot(
        data_dir="/data5/minu/logs/rsl_rl/g1_dmp/2026-02-23_22-21-08_push_really_small/videos/etri_lerobot",
        root_id="/data5/minu/lerobot_push_50",
        repo_id="minu/push_delta",
        continuous=True,
        poll_seconds=10.0,
    )