from pathlib import Path

import time
import pickle
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

NUM_EPISODES = 2000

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


def _files_are_stable(ep_dir: Path, *, settle_seconds: float, size_check_delay: float) -> bool:
    # All required files must exist
    for name in REQUIRED_EPISODE_FILES:
        if not (ep_dir / name).is_file():
            return False

    # Avoid reading files that were modified too recently
    now = time.time()
    for name in REQUIRED_EPISODE_FILES:
        p = ep_dir / name
        if (now - p.stat().st_mtime) < settle_seconds:
            return False

    # Basic "still writing" guard: sizes should not change over a short interval
    sizes_before = [(ep_dir / name).stat().st_size for name in REQUIRED_EPISODE_FILES]
    time.sleep(size_check_delay)
    sizes_after = [(ep_dir / name).stat().st_size for name in REQUIRED_EPISODE_FILES]
    return sizes_before == sizes_after


def _load_processed_set(processed_state_path: Path) -> set[str]:
    if not processed_state_path.is_file():
        return set()
    with open(processed_state_path, "rb") as f:
        return pickle.load(f)


def _save_processed_set(processed_state_path: Path, processed: set[str]) -> None:
    processed_state_path.parent.mkdir(parents=True, exist_ok=True)
    with open(processed_state_path, "wb") as f:
        pickle.dump(processed, f)


def convert_push_to_lerobot(
    data_dir: str,
    root_id: str,
    repo_id: str,
    *,
    continuous: bool = False,
    poll_seconds: float = 10.0,
    processed_state_path: str | None = None,
    settle_seconds: float = 2.0,
    size_check_delay: float = 0.2,
) -> None:
    data_dir = Path(data_dir)
    if processed_state_path is None:
        processed_state_path = str(Path(root_id) / "processed_episodes.pkl")
    processed_state_path = Path(processed_state_path)

    processed = _load_processed_set(processed_state_path)

    features = {
        "observation.proprio_body": {"dtype": "float32", "shape": (335,), "names": ["proprio_body"]},
        "observation.proprio_hand": {"dtype": "float32", "shape": (140,), "names": ["proprio_hand"]},
        "observation.task_vec": {"dtype": "float32", "shape": (230,), "names": ["task_vec"]},
        "observation.images.front_camera": {"dtype": "video", "shape": (240, 320, 3), "names": ["height", "width", "channels"]},
        "observation.images.left_wrist_camera": {"dtype": "video", "shape": (240, 320, 3), "names": ["height", "width", "channels"]},
        "observation.images.right_wrist_camera": {"dtype": "video", "shape": (240, 320, 3), "names": ["height", "width", "channels"]},
        "action": {"dtype": "float32", "shape": (43,)},
        "next.reward": {"dtype": "float32", "shape": (1,)},
        "next.done": {"dtype": "bool", "shape": (1,)},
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

    try:
        while True:
            # Stop once we have NUM_EPISODES processed episodes
            if len(processed) >= NUM_EPISODES:
                break

            episode_dirs = sorted([p for p in data_dir.glob("*") if p.is_dir()])

            # Only process unseen episodes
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

                if not _files_are_stable(
                    ep_dir,
                    settle_seconds=settle_seconds,
                    size_check_delay=size_check_delay,
                ):
                    print(f"[skip] {ep_dir}: files not stable yet")
                    continue

                # If we reach here, we assume files are complete enough to read without exceptions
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
                        _save_processed_set(processed_state_path, processed)
                    continue

                done = np.logical_or(terminated[:T], truncated[:T])

                for t in range(T):
                    obs_t = obs_list[t]

                    proprio_body = obs_t["proprio_body"].astype(np.float32)
                    proprio_hand = obs_t["proprio_hand"].astype(np.float32)
                    task_vec = obs_t["task"].astype(np.float32)
                    action = actions[t].astype(np.float32)

                    timeframe = {
                        "observation.proprio_body": proprio_body,
                        "observation.proprio_hand": proprio_hand,
                        "observation.task_vec": task_vec,
                        "observation.images.front_camera": front[t],
                        "observation.images.left_wrist_camera": left[t],
                        "observation.images.right_wrist_camera": right[t],
                        "action": action,
                        "next.reward": np.array([rewards[t]], dtype=np.float32),
                        "next.done": np.array([bool(done[t])], dtype=bool),
                        "task": "push",
                    }
                    dataset.add_frame(timeframe)

                dataset.save_episode()

                processed.add(str(ep_dir))
                _save_processed_set(processed_state_path, processed)
                print(f"[ok] {ep_dir}: saved")

            if not continuous:
                break

            time.sleep(poll_seconds)

    finally:
        dataset.finalize()


if __name__ == "__main__":
    convert_push_to_lerobot(
        data_dir="/data5/minu/logs/rsl_rl/g1_dmp/2026-01-29_06-44-04_all_b_lr_entfixed/videos/cylinder_lift_lerobot/",
        root_id="/data5/minu/lerobot_lift_50",
        repo_id="minu/lift_delta",
        continuous=True,
        poll_seconds=10.0,
        settle_seconds=2.0,
        size_check_delay=0.2,
    )