import os
from typing import Optional, Callable

import gymnasium as gym
from gymnasium.wrappers.monitoring import video_recorder
import gc

try:
    import wandb
except Exception:
    wandb = None

def _to_bool(x):
    try:
        return bool(x)
    except Exception:
        return bool(x.item()) if hasattr(x, "item") else bool(x)

import time
DEBUG_TIME = False

class TimeDebugger:
    def __init__(self):
        self.prev_time = time.time()
    
    def __call__(self, name):
        if not DEBUG_TIME:
            return
        new_time = time.time()
        print(f"{name} took {new_time-self.prev_time:.4f}.")
        self.prev_time = new_time
    
    def reset(self):
        if not DEBUG_TIME:
            return
        print("=====================================")
        self.prev_time = time.time()
    
    def __enter__(self, name):
        self.prev = time.time()
        self.block_name = name
        return self

    def __exit__(self, *args):
        if DEBUG_TIME:
            print(f"{self.block_name} took {time.time() - self.prev:.4f}s")

td = TimeDebugger()

class RecordVideoIsaacLab(gym.wrappers.RecordVideo):
    """
    - step_trigger는 'arm' 전용: 중간에 True가 되면 플래그만 켜고, 녹화는 에피소드 시작에서만 시작
    - episode_trigger가 True면 해당 에피소드 시작 시 바로 시작
    - vector env에서는 vector_index(기본 0)만 에피소드 경계로 사용
    - video_length==0이면 종료 조건은 termination(기본), 옵션으로 truncation 포함 가능
    - wandb.run 활성화 시 mp4 업로드
    """

    def __init__(
        self,
        env: gym.Env,
        video_folder: str,
        episode_trigger: Optional[Callable[[int], bool]] = None,
        step_trigger: Optional[Callable[[int], bool]] = None,
        video_length: int = 0,
        name_prefix: str = "rl-video",
        disable_logger: bool = False,
        *,
        vector_index: int = 0,
        verbose: bool = False,
        close_on_truncated: bool = True,
        upload_video: bool = False,
        on_training: bool = True,
    ):
        super().__init__(
            env=env,
            video_folder=video_folder,
            episode_trigger=episode_trigger,
            step_trigger=step_trigger,
            video_length=video_length,
            name_prefix=name_prefix,
            disable_logger=disable_logger,
        )
        self.vector_index = vector_index
        self.verbose = verbose
        self.upload_video = upload_video
        self.on_training = on_training

        # 외부 reset 없이도 에피소드 시작을 step() 초입에서 처리
        self._pending_new_episode = True

        # arm 상태 및 디바운스
        self._armed = False
        self._last_arm_step = -1  # 같은 step_id에서 중복 arm 방지

        # 종료 정책
        self.close_on_truncated = close_on_truncated 

    # ---------------- 내부 유틸 ----------------
    def _term_trunc_at_index(self, terminateds, truncateds) -> tuple[bool, bool]:
        if getattr(self, "is_vector_env", False):
            t = _to_bool(terminateds[self.vector_index])
            u = _to_bool(truncateds[self.vector_index])
        else:
            t = _to_bool(terminateds)
            u = _to_bool(truncateds)
        return t, u

    def _episode_boundary_now(self, terminateds, truncateds) -> bool:
        # 에피소드 경계 감지는 termination OR truncation (새 에피소드 시작을 알기 위함)
        t, u = self._term_trunc_at_index(terminateds, truncateds)
        return t or u

    def _should_close_now(self, terminateds, truncateds) -> bool:
        # 파일을 닫는 조건은 정책적으로 분리: termination만(기본) 또는 truncation도 포함(옵션)
        t, u = self._term_trunc_at_index(terminateds, truncateds)
        return t or (self.close_on_truncated and u)

    def _edge_arm_from_step_trigger(self):
        """step_trigger의 'rising edge'에서만 arm (디바운스)."""
        if self.step_trigger is None:
            return
        if self.step_trigger(self.step_id) and self._last_arm_step != self.step_id:
            self._armed = True
            self._last_arm_step = self.step_id

    def _maybe_start_at_episode_start(self):
        """
        에피소드 시작 시점에만 시작 여부 판단:
        - episode_trigger True 이거나
        - _armed True
        → start
        """
        if not self._pending_new_episode:
            return

        should_start = False
        if self.episode_trigger is not None and self.episode_trigger(self.episode_id):
            should_start = True
        elif self._armed:
            should_start = True

        if should_start and not self.recording:
            self.start_video_recorder()
            if self.verbose:
                print(f"[Video] START (episode {self.episode_id}, step {self.step_id}, armed={self._armed})")

        self._pending_new_episode = False
        self._armed = False  # arm은 소비

    def start_video_recorder(self):
        """Starts video recorder using :class:`video_recorder.VideoRecorder`."""
        self.close_video_recorder()
        video_name = None
        if not self.on_training:
            try:
                video_name = self.env.unwrapped.command_manager.get_term('motion').get_curr_motion_keys()[0]
                if self.episode_trigger:
                    video_name = f"{video_name}-step-{self.episode_id}"
                else:
                    video_name = f"{video_name}-step-{self.step_id}"
            except:
                pass
        
        if video_name is None:
            video_name = f"{self.name_prefix}-step-{self.step_id}"
            if self.episode_trigger:
                video_name = f"{self.name_prefix}-episode-{self.episode_id}"

        base_path = os.path.join(self.video_folder, video_name)
        self.video_recorder = video_recorder.VideoRecorder(
            env=self.env,
            base_path=base_path,
            metadata={"step_id": self.step_id, "episode_id": self.episode_id},
            disable_logger=self.disable_logger,
        )

        self.video_recorder.capture_frame()
        self.recorded_frames = 1
        self.recording = True


    # ---------------- API 오버라이드 ----------------
    def reset(self, **kwargs):
        # 원본 reset()의 자동시작을 피하고, 시작 타이밍을 우리가 제어
        obs = self.env.reset(**kwargs)
        self._pending_new_episode = True
        self._edge_arm_from_step_trigger()
        self._maybe_start_at_episode_start()
        return obs
    
    def step(self, action):
        # 0) 스텝 시작: 트리거 edge 체크(arm만)
        td.reset()
        self._edge_arm_from_step_trigger()
        td("arm")
        # 1) 에피소드 시작이면 필요 시 녹화 시작
        self._maybe_start_at_episode_start()
        td("maybe start")
        # 2) 실제 환경 스텝
        obs, rew, terminateds, truncateds, infos = self.env.step(action)
        td("sim step")
        # 3) 녹화 중이면 프레임 캡처 및 길이 체크
        # print(f"terminated: {terminateds[0]}")
        # print(f"truncated : {truncateds[0]}")
        # print(f"recording : {self.recording}")
        # print(f"n_frames : {self.recorded_frames}")
        
        if self.recording:
            assert self.video_recorder is not None
            self.video_recorder.capture_frame()
            td("caputer frame")
            self.recorded_frames += 1
            if self.verbose and (self.recorded_frames % 50 == 0):
                print(f"[Video] frames={self.recorded_frames} (ep {self.episode_id})")

            if self.video_length > 0 and self.recorded_frames >= self.video_length:
                self._close_and_upload()
                td("close")

        # 4) (에피소드 길이 모드) 종료 조건 검사: 기본은 termination에서만 닫기
        if self.video_length == 0 and self.recording and self._should_close_now(terminateds, truncateds):
            self._close_and_upload()
            td("close")

        # 5) 에피소드 경계 감지: termination OR truncation → 다음 에피소드 플래그 세팅
        if self._episode_boundary_now(terminateds, truncateds):
            self.episode_id += 1
            self._pending_new_episode = True

        # 6) 전역 스텝 증가
        self.step_id += 1
        return obs, rew, terminateds, truncateds, infos

    # ---------------- 업로드/닫기 ----------------
    def _close_and_upload(self):
        if not self.recording or self.video_recorder is None:
            return
        video_path = getattr(self.video_recorder, "path", None)
        self.close_video_recorder()  # 상태 리셋 포함

        if video_path and os.path.exists(video_path):
            print(f"[Video] saved: {video_path}")
            if self.upload_video:
                # WARNING : This can cause memory leakage. Recommend not to use this or have long upload interval
                if wandb is not None and getattr(wandb, "run", None) is not None and video_path.endswith(".mp4"):
                    try:
                        wandb.log({"video": wandb.Video(video_path, fps=30, format="mp4")})
                        if self.verbose:
                            print(f"[wandb] Uploaded: {video_path}")
                    except Exception as e:
                        if self.verbose:
                            print(f"[wandb] upload failed: {e}")
                            
        # somehow memory is leaking. see https://github.com/isaac-sim/IsaacLab/issues/1996
        # guess newest gymnasium is doing this https://github.com/Farama-Foundation/Gymnasium/pull/1378
        gc.collect()

    def close_video_recorder(self):
        # 원본보다 강하게 리셋
        if self.recording and self.video_recorder is not None:
            try:
                self.video_recorder.close()
            except Exception:
                pass
        self.recording = False
        self.recorded_frames = 0
        self.video_recorder = None
