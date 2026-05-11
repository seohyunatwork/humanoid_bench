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
from humanoid_isaac.robots.g1 import *
from easydict import EasyDict as edict
from isaaclab.utils import configclass

@configclass
class G1BaseEnvCfg:
    """Base config shared by all G1 locomotion envs."""
    def __post_init__(self):
        super().__post_init__()

        # 공통 세팅
        self.scene.robot = G1_DEX3_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        try:
            self.observations.critic.body_pose.params["asset_cfg"].body_names = G1_BODY_NAMES
            self.observations.critic.body_twist.params["asset_cfg"].body_names = G1_BODY_NAMES
        except:
            pass

        # 각 env마다 clip은 다를 수 있으므로 getattr로 안전하게 처리
        if hasattr(self.actions, "joint_pos"):
            self.actions.joint_pos.scale = G1_ACTION_SCALE
            if hasattr(self.actions.joint_pos, "clip"):
                self.actions.joint_pos.clip = G1_ACTION_CLIP

        self.events.cache_ids.params["joint_names"] = G1_JOINT_NAMES
        self.events.cache_ids.params["base_name"] = G1_BASE_NAME
        self.events.cache_ids.params["body_names"] = G1_BODY_NAMES


# -------------------- Stand --------------------
@configclass
class G1StandEnvCfg(G1BaseEnvCfg, StandEnvCfg):
    pass

# -------------------- Walk --------------------
@configclass
class G1WalkEnvCfg(G1BaseEnvCfg, WalkEnvCfg):
    pass

# -------------------- Run --------------------
@configclass
class G1RunEnvCfg(G1BaseEnvCfg, RunEnvCfg):
    pass

# -------------------- Run --------------------
@configclass
class G1JumpEnvCfg(G1BaseEnvCfg, JumpEnvCfg):
    pass

# -------------------- Stair --------------------
@configclass
class G1StairEnvCfg(G1BaseEnvCfg, StairEnvCfg):
    pass
    
# -------------------- Slide --------------------
@configclass
class G1SlideEnvCfg(G1BaseEnvCfg, SlideEnvCfg):
    pass

# -------------------- Crawl --------------------
@configclass
class G1CrawlEnvCfg(G1BaseEnvCfg, CrawlEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.tunnel.spawn.usd_path=f"{ASSET_DIR}/scenes/crawl_low.usd"
    
# -------------------- Hurdle --------------------
@configclass
class G1HurdleEnvCfg(G1BaseEnvCfg, HurdleEnvCfg):
    pass