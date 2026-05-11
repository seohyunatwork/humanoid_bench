from humanoid_isaac.tasks.manipulation.package.config import PackageEnvCfg
from humanoid_isaac.robots.g1 import *
from easydict import EasyDict as edict
from isaaclab.utils import configclass

@configclass
class G1PackageEnvCfg(PackageEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        
        self.scene.robot = G1_DEX3_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        
        self.observations.task.left_hand_pos.params["body_names"] = ["left_hand_thumb_0_link"]
        self.observations.critic.left_hand_pos.params["body_names"] = ["left_hand_thumb_0_link"]
        self.observations.task.right_hand_pos.params["body_names"] = ["right_hand_thumb_0_link"]
        self.observations.critic.right_hand_pos.params["body_names"] = ["right_hand_thumb_0_link"]
        
        self.actions.joint_pos.scale = G1_ACTION_SCALE
        self.actions.joint_pos.clip = G1_ACTION_CLIP

        self.events.cache_ids.params["joint_names"] = G1_JOINT_NAMES
        self.events.cache_ids.params["base_name"] = G1_BASE_NAME
        self.events.cache_ids.params["body_names"] = G1_BODY_NAMES
