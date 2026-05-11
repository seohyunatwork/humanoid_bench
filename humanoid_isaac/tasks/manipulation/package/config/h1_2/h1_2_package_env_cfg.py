from humanoid_isaac.tasks.manipulation.package.config import PackageEnvCfg
from humanoid_isaac.robots.h1_2 import *
from easydict import EasyDict as edict
from isaaclab.utils import configclass

H12_LEFT_HAND_LINK = "L_thumb_proximal_base"
H12_RIGHT_HAND_LINK = "R_thumb_proximal_base"


@configclass
class H12PackageEnvCfg(PackageEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = H12_CFG_WITH_INSPIRE_HAND.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.observations.task.left_hand_pos.params["body_names"] = [H12_LEFT_HAND_LINK]
        self.observations.critic.left_hand_pos.params["body_names"] = [H12_LEFT_HAND_LINK]
        self.observations.task.right_hand_pos.params["body_names"] = [H12_RIGHT_HAND_LINK]
        self.observations.critic.right_hand_pos.params["body_names"] = [H12_RIGHT_HAND_LINK]

        self.actions.joint_pos.scale = H12_CFG_WITH_INSPIRE_HAND_SCALE
        self.actions.joint_pos.clip = H12_CFG_WITH_INSPIRE_HAND_CLIP

        self.events.cache_ids.params["joint_names"] = H12_JOINT_NAMES
        self.events.cache_ids.params["base_name"] = H12_BASE_NAME
        self.events.cache_ids.params["body_names"] = H12_BODY_NAMES
