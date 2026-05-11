from humanoid_isaac.tasks.manipulation.push.config import PushEnvCfg
from humanoid_isaac.robots.g1 import *
from easydict import EasyDict as edict
from isaaclab.utils import configclass

@configclass
class G1PushEnvCfg(PushEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        
        self.scene.robot = G1_DEX3_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        
        # self.observations.critic.body_pose.params["asset_cfg"].body_names = G1_BODY_NAMES # TODO give this or not?
        # self.observations.critic.body_twist.params["asset_cfg"].body_names = G1_BODY_NAMES
        self.observations.task.left_hand_pos.params["body_names"] = ["left_hand_thumb_0_link"]
        self.observations.critic.left_hand_pos.params["body_names"] = ["left_hand_thumb_0_link"]
        
        self.actions.joint_pos.scale = G1_ACTION_SCALE
        self.actions.joint_pos.clip = G1_ACTION_CLIP

        self.events.cache_ids.params["joint_names"] = G1_JOINT_NAMES
        self.events.cache_ids.params["base_name"] = G1_BASE_NAME
        self.events.cache_ids.params["body_names"] = G1_BODY_NAMES

from humanoid_isaac.tasks.manipulation.push.config.push_env_cfg import PushDMPObservationCfg, PushSmallSceneCfg
@configclass
class G1PushDMPEnvCfg(PushEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene = PushSmallSceneCfg(num_envs=4096, env_spacing=20.0, replicate_physics=True)
        self.scene.robot = G1_DEX3_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.commands.target.ranges.pos_z=(0.84,0.84)
        self.observations = PushDMPObservationCfg()
        self.observations.proprio_body.joint_pos.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[0]
        self.observations.proprio_hand.joint_pos.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[1]
        self.observations.proprio_body.joint_vel.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[0]
        self.observations.proprio_hand.joint_vel.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[1]
        # self.observations.critic.body_pose.params["asset_cfg"].body_names = G1_BODY_NAMES # TODO give this or not?
        # self.observations.critic.body_twist.params["asset_cfg"].body_names = G1_BODY_NAMES
        self.observations.task.left_hand_pos.params["body_names"] = ["left_hand_thumb_0_link"]
        self.observations.critic.left_hand_pos.params["body_names"] = ["left_hand_thumb_0_link"]
        
        self.actions.joint_pos.scale = G1_ACTION_SCALE
        self.actions.joint_pos.clip = G1_ACTION_CLIP

        self.events.cache_ids.params["joint_names"] = G1_JOINT_NAMES
        self.events.cache_ids.params["base_name"] = G1_BASE_NAME
        self.events.cache_ids.params["body_names"] = G1_BODY_NAMES

from humanoid_isaac.robots.g1_camera_configs import CameraPresets
@configclass
class G1PushDMPCamEnvCfg(G1PushDMPEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot.spawn.usd_path=f"{ASSET_DIR}/robots/g1/g1_dex3_capsule_wrist_cam.usd"
        self.scene.front_camera = CameraPresets.g1_front_camera()
        self.scene.left_wrist_camera = CameraPresets.left_dex3_wrist_camera()
        self.scene.right_wrist_camera = CameraPresets.right_dex3_wrist_camera()
        self.scene.terrain.visual_material.diffuse_color = (0.5,0.5,0.5)
        self.scene.env_spacing=20
        self.scene.front_camera.clipping_range = (0.1, 10.)
        self.scene.left_wrist_camera.clipping_range = (0.1, 10.)
        self.scene.right_wrist_camera.clipping_range = (0.1, 10.)

from humanoid_isaac.tasks.manipulation.push.config.push_env_cfg import PushDistillObservationCfg
@configclass
class G1PushDistillEnvCfg(PushEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene = PushSmallSceneCfg(num_envs=4096, env_spacing=20.0, replicate_physics=True)
        self.scene.robot = G1_DEX3_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.commands.target.ranges.pos_z=(0.84,0.84)
        self.observations = PushDistillObservationCfg()
        self.observations.proprio_body.joint_pos.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[0]
        self.observations.proprio_hand.joint_pos.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[1]
        self.observations.proprio_body.joint_vel.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[0]
        self.observations.proprio_hand.joint_vel.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[1]
        self.observations.task.left_hand_pos.params["body_names"] = ["left_hand_thumb_0_link"]

        self.observations.teacher_proprio_body.joint_pos.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[0]
        self.observations.teacher_proprio_hand.joint_pos.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[1]
        self.observations.teacher_proprio_body.joint_vel.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[0]
        self.observations.teacher_proprio_hand.joint_vel.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[1]
        self.observations.teacher_task.left_hand_pos.params["body_names"] = ["left_hand_thumb_0_link"]

        self.actions.joint_pos.scale = G1_ACTION_SCALE
        self.actions.joint_pos.clip = G1_ACTION_CLIP

        self.events.cache_ids.params["joint_names"] = G1_JOINT_NAMES
        self.events.cache_ids.params["base_name"] = G1_BASE_NAME
        self.events.cache_ids.params["body_names"] = G1_BODY_NAMES