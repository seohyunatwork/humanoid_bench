from humanoid_isaac.tasks.manipulation.door.config import DoorEnvCfg
from humanoid_isaac.robots.h1_2 import *
from easydict import EasyDict as edict
from isaaclab.utils import configclass

H12_HAND_NAMES = ["L_thumb_proximal_base", "R_thumb_proximal_base"]


@configclass
class H12DoorEnvCfg(DoorEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = H12_CFG_WITH_INSPIRE_HAND.replace(prim_path="{ENV_REGEX_NS}/Robot")

        self.rewards.hand_close.params["hand_names"] = H12_HAND_NAMES

        self.actions.joint_pos.scale = H12_CFG_WITH_INSPIRE_HAND_SCALE
        self.actions.joint_pos.clip = H12_CFG_WITH_INSPIRE_HAND_CLIP

        self.events.cache_ids.params["joint_names"] = H12_JOINT_NAMES
        self.events.cache_ids.params["base_name"] = H12_BASE_NAME
        self.events.cache_ids.params["body_names"] = H12_BODY_NAMES
