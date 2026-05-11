from humanoid_isaac.tasks.locomotion.basic_locomotions.config import (
    StandEnvCfg,
    WalkEnvCfg,
    RunEnvCfg,
    StairEnvCfg,
    SlideEnvCfg,
    CrawlEnvCfg,
    HurdleEnvCfg,
    JumpEnvCfg
)
from humanoid_isaac.robots.h1_2 import *
from easydict import EasyDict as edict
from isaaclab.utils import configclass

@configclass
class H12BaseEnvCfg:
    """Base config shared by all H1-2 locomotion envs."""
    def __post_init__(self):
        super().__post_init__()

        # 공통 세팅
        self.scene.robot = H12_CFG_WITH_INSPIRE_HAND.replace(prim_path="{ENV_REGEX_NS}/Robot")

        if hasattr(self.actions, "joint_pos"):
            self.actions.joint_pos.scale = H12_CFG_WITH_INSPIRE_HAND_SCALE
            if hasattr(self.actions.joint_pos, "clip"):
                self.actions.joint_pos.clip = H12_CFG_WITH_INSPIRE_HAND_CLIP

        self.events.cache_ids.params["joint_names"] = H12_JOINT_NAMES
        self.events.cache_ids.params["base_name"] = H12_BASE_NAME
        self.events.cache_ids.params["body_names"] = H12_BODY_NAMES



# -------------------- Stand --------------------
@configclass
class H12StandEnvCfg(H12BaseEnvCfg, StandEnvCfg):
    pass

# -------------------- Walk --------------------
@configclass
class H12WalkEnvCfg(H12BaseEnvCfg, WalkEnvCfg):
    pass

# -------------------- Run --------------------
@configclass
class H12RunEnvCfg(H12BaseEnvCfg, RunEnvCfg):
    pass

# -------------------- Run --------------------
@configclass
class H12JumpEnvCfg(H12BaseEnvCfg, JumpEnvCfg):
    pass

# -------------------- Stair --------------------
@configclass
class H12StairEnvCfg(H12BaseEnvCfg, StairEnvCfg):
    pass

# -------------------- Slide --------------------
@configclass
class H12SlideEnvCfg(H12BaseEnvCfg, SlideEnvCfg):
    pass

# -------------------- Crawl --------------------
@configclass
class H12CrawlEnvCfg(H12BaseEnvCfg, CrawlEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.tunnel.spawn.usd_path=f"{ASSET_DIR}/scenes/crawl_low.usd"

# -------------------- Hurdle --------------------
@configclass
class H12HurdleEnvCfg(H12BaseEnvCfg, HurdleEnvCfg):
    pass