from humanoid_isaac.tasks.manipulation.truck.config import TruckEnvCfg
from humanoid_isaac.robots.g1 import *
from easydict import EasyDict as edict
from isaaclab.utils import configclass

G1_TRUCK_POS = (2.0, 0., 0.76)

@configclass
class G1TruckEnvCfg(TruckEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        
        self.scene.robot = G1_DEX3_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.init_state.pos = G1_TRUCK_POS
        
        self.actions.joint_pos.scale = G1_ACTION_SCALE
        self.actions.joint_pos.clip = G1_ACTION_CLIP

        self.events.cache_ids.params["joint_names"] = G1_JOINT_NAMES
        self.events.cache_ids.params["base_name"] = G1_BASE_NAME
        self.events.cache_ids.params["body_names"] = G1_BODY_NAMES
