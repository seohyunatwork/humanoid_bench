from humanoid_isaac.tasks.manipulation.truck.config import TruckEnvCfg
from humanoid_isaac.robots.h1_2 import *
from easydict import EasyDict as edict
from isaaclab.utils import configclass

H12_TRUCK_POS = (2.0, 0.0, 0.76)


@configclass
class H12TruckEnvCfg(TruckEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = H12_CFG_WITH_INSPIRE_HAND.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.init_state.pos = H12_TRUCK_POS

        self.actions.joint_pos.scale = H12_CFG_WITH_INSPIRE_HAND_SCALE
        self.actions.joint_pos.clip = H12_CFG_WITH_INSPIRE_HAND_CLIP

        self.events.cache_ids.params["joint_names"] = H12_JOINT_NAMES
        self.events.cache_ids.params["base_name"] = H12_BASE_NAME
        self.events.cache_ids.params["body_names"] = H12_BODY_NAMES
