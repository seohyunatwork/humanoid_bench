from humanoid_isaac.tasks.motion_tracking.config import *
from humanoid_isaac.tasks.motion_tracking.config.track_observations_cfg import *
from humanoid_isaac.robots.g1 import *
from easydict import EasyDict as edict
from isaaclab.utils import configclass
import joblib

ZERO_VELOCITY_RANGE = {
    "x": (0., 0.),
    "y": (-0., 0.),
    "z": (-0., 0.),
    "roll": (-0., 0.),
    "pitch": (-0., 0.),
    "yaw": (-0., 0.),
}
print("LOADED CFG")

@configclass 
class RenderCameraScene(TrackWithObjectSceneCfg):
    render_camera = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Camera",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.0, -2., 1.1), rot=(0.766, 0.643, 0., 0.0), convention="opengl"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=18.0, focus_distance=2500.0, horizontal_aperture=20.955, clipping_range=(0.1, 20.0)
        ),
        width=720,
        height=720,
    )

@configclass
class G1TrackWithObjectEnvCfg(TrackWithObjectNewCmdEnvCfg):
    # TODO unify Track / Tracking
    # TODO make this clean

    scene = RenderCameraScene(num_envs=4096, env_spacing=2.5, replicate_physics=False)
    # motion_file_path = "/data3/minu/GRAB/cubemediums_12_0116.pkl"
    motion_file_path = "/data3/minu/GRAB/cubemediums_10_0206.pkl"
    target_motion_keys = ""
    filter_motion_keys = ""
    filter_objects = []
    target_objects = []

    def __post_init__(self):
        super().__post_init__()
        import numpy as np
        try:
            self.observations.base_proprio.joint_pos.params["joint_ids"] = G1_HAND_TRUNK_GROUP_CFG[0]
            self.observations.base_proprio.joint_vel.params["joint_ids"] = G1_HAND_TRUNK_GROUP_CFG[0]
            print("FIXTHIS!!!!")
            self.observations.base_proprio.actions.params["joint_ids"] = list(range(len(G1_JOINT_NAMES)))
        except:
            print("No base proprio")
        # G1_HAND_TRUNK_GROUP_CFG[0]

        # self.sim.physx.gpu_found_lost_pairs_capacity = 2**32-1
        # self.sim.physx.gpu_found_lost_pairs_capacity = 2**30-1
        
        # self.sim.physx.gpu_found_lost_pairs_capacity = 100_000_000
        
        # self.sim.physx.gpu_total_aggregate_pairs_capacity = 10_000_000
        
        self.sim.physx.gpu_found_lost_pairs_capacity = 100_000_000
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 50_000_000
        
        # self.scene.robot = G1_DEX3_CLENCHED_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot = G1_DEX3_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")         
        print("ROBOT VELOCITY ITERATION CNT 16")
        self.scene.robot.spawn.articulation_props.solver_velocity_iteration_count=16
        self.scene.object_contact_forces.filter_prim_paths_expr = [
            "{ENV_REGEX_NS}/Robot/"+body for body in G1_CONTACT_BODY_NAMES
        ]
        
        # self.scene._set_robot_ground_contact_sensor(G1_CONTACT_BODY_NAMES)
        self.scene.set_self_collision_sensor(G1_CONTACT_BODY_NAMES)
        try:
            self.observations.task.base_height.params["base_name"] = G1_BASE_NAME
        except:
            pass
        try:
            self.observations.task.feet_contact_forces.params["feet_names"] = G1_FEET_NAMES
        except:
            pass
        
        try:
            self.observations.base_task.base_height.params["base_name"] = G1_BASE_NAME
            self.observations.base_task.feet_contact_forces.params["feet_names"] = G1_FEET_NAMES
            self.observations.critic.base_height.params["base_name"] = G1_BASE_NAME
            self.observations.critic.feet_contact_forces.params["feet_names"] = G1_FEET_NAMES
        except:
            pass
        
        # self.observations.task.hand_contact_forces.params["hand_names"] = DEX31_BODY_NAMES
        # self.observations.task.wrist_ft.params["wrist_names"] = G1_WRIST_NAMES
        
        self.events.cache_ids.params["joint_names"] = G1_JOINT_NAMES
        self.events.cache_ids.params["base_name"] = G1_BASE_NAME
        self.events.cache_ids.params["body_names"] = G1_BODY_NAMES

        self.actions.joint_pos.scale = G1_ACTION_SCALE #_OLD
        self.actions.joint_pos.clip = G1_ACTION_CLIP #_OLD
        
        self.commands.motion.anchor_body_name = G1_BASE_NAME
        self.commands.motion.tracked_body_names = G1_DEX3_TRACKED_BODY_NAMES # modified
        self.commands.motion.tracked_body_names_base = G1_TRACKED_BODY_NAMES # added
        self.commands.motion.extend_config = G1_EXTEND_CONFIG
        self.commands.motion.extend_config_obj = G1_DEX3_EXTEND_CONFIG # added
        self.commands.motion.body_names = G1_BODY_NAMES
        self.commands.motion.joint_names = G1_DEX3_JOINT_NAMES
        self.commands.motion.retargeted_joint_names = G1_JOINT_NAMES
        self.commands.motion.retargeted_joint_names_obj = G1_DEX3_JOINT_NAMES # added
        self.commands.motion.contact_body_to_body = G1_CONTACT_BODY_TO_BODY
        self.commands.motion.smplx_to_robot = G1_SMPLX_TO_ROBOT
        try:
            self.rewards.feet_slip.params['feet_name'] = G1_FEET_NAMES
        except:
            print("no feet slip")
            pass
        motion_file_path = self.motion_file_path
        if type(self.target_motion_keys) == str and self.target_motion_keys.endswith('.json'):
            import json
            with open(self.target_motion_keys, "r") as f:
                target_motion_keys = json.load(f)
        else:
            target_motion_keys = self.target_motion_keys

        self.commands.motion.motionlib_cfg = edict(
            motion_file = motion_file_path,
            filter_motion_keys = self.filter_motion_keys,
            target_motion_keys = target_motion_keys,
            contact_bodies = G1_CONTACT_BODY_NAMES
        )

        motion_obj_list_path = "/data3/minu/GRAB/grab_final_obj_names.pkl"
        motion_file = joblib.load(motion_file_path)
        motion_keys = list(motion_file.keys())
        if len(self.target_motion_keys) > 0:
            motion_keys = [key for key in motion_keys if key in target_motion_keys]
        
        if len(self.filter_motion_keys) > 0:
            motion_keys = [key for key in motion_keys if key not in self.filter_motion_keys]

        # motion_obj_names = sorted(set([key.split('_')[2] for key in motion_keys if 'doorknob' != key.split('_')[2]]))
        # TODO
        if len(self.target_objects) > 0:
            motion_obj_names = self.target_objects
        else:
            motion_obj_names = sorted(set([key.split('_')[2] if '__gen__' not in key else key.split('__')[-1].split('_')[2] for key in motion_keys if 'doorknob' != key.split('_')[2]]))
            motion_obj_names = [name for name in motion_obj_names if name not in self.filter_objects]

            # if len(target_motion_keys) > 0:
            #     target_motion_obj_names = list(set([key.split('_')[2] for key in target_motion_keys]))
            #     motion_obj_names = sorted(set([file['obj_name'] for file in motion_file.values() if 'doorknob' != file['obj_name'] and file['obj_name'] in target_motion_obj_names]))
            # else:
            #     motion_obj_names = sorted(set([file['obj_name'] for file in motion_file.values() if 'doorknob' != file['obj_name']]))

            motion_obj_names = [name for name in motion_obj_names if name not in self.filter_objects]

        # motion_obj_names = ['waterbottle']
        # motion_obj_names = sorted(set([file['obj_name'] for file in motion_file.values() if 'doorknob' != file['obj_name']]))
        # # motion_obj_names = ['cup']
        # # candidates = ["apple", "airplane", "train", "cup", "wineglass", "banana", "hammer", "alarmclock", "piggybank", "elephant", "binocular", "eyeglasses", "headset", "cubemedium", "cubelarge", "cubesmall", "conemedium", "conelarge", "cylindermedium"]
        # candidates = ["clothesstand","largebox","monitor","mop_bottom","plasticbox","smalltable","trashcan","vacuum","vacuum_top","woodchair","floorlamp","largetable","mop","mop_top","smallbox","suitcase","tripod","vacuum_bottom","whitechair"]
        # # candidates = ["floorlamp"]
        # # candidates = ["largebox"]
        # real_objs = []
        # for obj in candidates:
        #     if obj in motion_obj_names:
        #         real_objs.append(obj)ㅔ

        # motion_obj_names = real_objs
        
        self.scene.assign_objects(list(motion_obj_names), no_table=['GRAB' not in key for key in motion_file.keys()])
        import gc
        del motion_file
        gc.collect()

from humanoid_isaac.tasks.motion_tracking.config.track_observations_cfg import TrackWithObjTrajDistillBodyHandObservationCfg as oldcfg_bodyhand
@configclass
class G1TrackingWithObjectDMPBodyHandEnvCfg(G1TrackWithObjectEnvCfg):
    observations = oldcfg_bodyhand()
    # observations = TrackWithObjTrajDistillObservationCfg()
    rewards = TrakcWithOnlyObjectRewardCfg()
    flatten_obs = True
    def __post_init__(self):
        super().__post_init__()
        try:
            self.observations.base_proprio_body.joint_pos.params["joint_ids"] = G1_HAND_TRUNK_GROUP_CFG[0]
            self.observations.base_proprio_body.joint_vel.params["joint_ids"] = G1_HAND_TRUNK_GROUP_CFG[0]
        except:
            print("No proprio_body")
        # print("FIXTHIS!!!!")
        # self.observations.base_proprio_body.actions.params["joint_ids"] = list(range(len(G1_JOINT_NAMES)))

        # from humanoid_isaac.tasks.motion_tracking.mdp.object_motion_commands_continuous_refactored import ObjectMotionCommandContinuous as OMC_Refactor
        
        # self.commands.motion.class_type = OMC_Refactor
        try:
            self.observations.base_task.base_height.params["base_name"] = G1_BASE_NAME        
            self.observations.base_task.feet_contact_forces.params["feet_names"] = G1_FEET_NAMES
            
            
            self.observations.base_proprio_body.joint_pos.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[0]
            self.observations.base_proprio_hand.joint_pos.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[1]
            self.observations.base_proprio_body.joint_vel.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[0]
            self.observations.base_proprio_hand.joint_vel.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[1]
            
            self.observations.base_task_body.base_height.params["base_name"] = G1_BASE_NAME
            self.observations.base_task_body.feet_contact_forces.params["feet_names"] = G1_FEET_NAMES
        except:
            pass
        
        
        try:
            self.observations.critic.base_height.params["base_name"] = G1_BASE_NAME
            self.observations.critic.feet_contact_forces.params["feet_names"] = G1_FEET_NAMES
        except:
            pass
        
        self.commands.motion.use_adaptive_sampling = False
        self.commands.motion.use_curriculum_threshold = False
        self.commands.motion.no_virtual_force = True
        self.commands.motion.max_clip_seconds = 0
        self.commands.motion.ready_step = 0
        del self.terminations.body_pos        

@configclass
class G1TrackingWithObjectDMPBodyHandDREnvCfg(G1TrackingWithObjectDMPBodyHandEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        try:
            self.observations.proprio.enable_corruption = True
        except:
            pass
        
        try:
            self.observations.task.enable_corruption = True
        except:
            pass

        try:
            self.observations.command.enable_corruption = True
        except:
            pass
        
        self.events.add_joint_default_pos = EventTerm(
            func=mdp.randomize_joint_default_pos,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
                "pos_distribution_params": (-0.01, 0.01),
                "operation": "add",
            },
        )
        
        self.events.base_com = EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
            },
        )
        
        self.events.physics_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="^(?!.*hand).*"),
                "static_friction_range": (0.3, 1.6),
                "dynamic_friction_range": (0.3, 1.2),
                "restitution_range": (0.0, 0.5),
                "num_buckets": 64,
            },
        )
        
        self.events.physics_material_hand = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_hand_.*"),
                "static_friction_range": (0.5, 1.5),
                "dynamic_friction_range": (0.5, 1.5),
                "restitution_range": (0.0, 0.5),
                "num_buckets": 64,
            },
        )
        
        self.events.push_robot = EventTerm(
            func=mdp.push_by_setting_velocity_when_not_hoi,
            mode="interval",
            interval_range_s=(2.0, 4.0),
            params={"velocity_range": PUSH_VELOCITY_RANGE},
        )

from humanoid_isaac.tasks.motion_tracking.config.track_observations_cfg import TrackWithObjTrajDistillBodyHandLongCommandObservationCfg as oldcfg_bodyhand_longcommand
@configclass
class G1TrackingWithObjectDMPBodyHandDRLongCommandEnvCfg(G1TrackingWithObjectDMPBodyHandDREnvCfg):
    observations = oldcfg_bodyhand_longcommand()

from humanoid_isaac.tasks.motion_tracking.config.track_observations_cfg import TrackWithObjTrajDistillBodyHandComPCDFinalObservationCfg as compcdfinalobs
@configclass
class G1TrackingWithObjectDMPComPCDLongCommandBodyHandDRBaseEnvCfg(G1TrackingWithObjectDMPBodyHandDREnvCfg):
    observations = compcdfinalobs()
    flatten_obs = False
    def __post_init__(self):
        super().__post_init__()
        self.observations.proprio_body.joint_pos.params["joint_ids"] = G1_HAND_TRUNK_GROUP_CFG[0]
        self.observations.proprio_body.joint_vel.params["joint_ids"] = G1_HAND_TRUNK_GROUP_CFG[0]

        try:
            self.observations.base_task_body.base_height.params["base_name"] = G1_BASE_NAME        
            self.observations.base_task_body.feet_contact_forces.params["feet_names"] = G1_FEET_NAMES
        
        except:
            pass

        self.observations.proprio_body.joint_pos.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[0]
        self.observations.proprio_hand.joint_pos.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[1]
        self.observations.proprio_body.joint_vel.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[0]
        self.observations.proprio_hand.joint_vel.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[1]

@configclass
class G1TrackingWithObjectDMPComPCDLongCommandBodyHandDRFinalEnvCfg(G1TrackingWithObjectDMPComPCDLongCommandBodyHandDRBaseEnvCfg):
    motion_file_path = "/data3/minu/GRAB/grab_omomo_selected_111_filtered.pkl"
    target_motion_keys = ['OMOMO_sub10_clothesstand_008', 'OMOMO_sub10_clothesstand_012', 'OMOMO_sub10_clothesstand_029', 'OMOMO_sub10_floorlamp_005', 'OMOMO_sub10_floorlamp_018', 'OMOMO_sub10_floorlamp_020', 'OMOMO_sub10_floorlamp_037', 'OMOMO_sub10_largebox_000', 'OMOMO_sub10_largebox_045', 'OMOMO_sub10_largebox_046', 'OMOMO_sub10_largebox_048', 'OMOMO_sub10_largebox_064', 'OMOMO_sub10_largebox_072', 'OMOMO_sub10_largebox_079', 'OMOMO_sub10_smallbox_000', 'OMOMO_sub10_smallbox_004', 'OMOMO_sub10_smallbox_078', 'OMOMO_sub10_smallbox_095', 'OMOMO_sub10_tripod_000', 'OMOMO_sub10_tripod_007', 'OMOMO_sub10_tripod_026', 'OMOMO_sub10_whitechair_007', 'OMOMO_sub10_whitechair_082', 'OMOMO_sub11_clothesstand_004', 'OMOMO_sub11_clothesstand_011', 'OMOMO_sub11_floorlamp_001', 'OMOMO_sub11_floorlamp_002', 'OMOMO_sub11_floorlamp_003', 'OMOMO_sub11_floorlamp_022', 'OMOMO_sub11_floorlamp_055', 'OMOMO_sub11_trashcan_011', 'OMOMO_sub11_trashcan_052', 'OMOMO_sub11_trashcan_053', 'OMOMO_sub11_trashcan_065', 'OMOMO_sub12_largebox_056', 'OMOMO_sub12_largebox_071', 'OMOMO_sub12_plasticbox_001', 'OMOMO_sub12_plasticbox_008', 'OMOMO_sub12_plasticbox_041', 'OMOMO_sub12_plasticbox_042', 'OMOMO_sub12_plasticbox_043', 'OMOMO_sub12_plasticbox_053', 'OMOMO_sub12_smalltable_000', 'OMOMO_sub12_smalltable_027', 'OMOMO_sub12_smalltable_042', 'OMOMO_sub12_smalltable_051', 'OMOMO_sub12_tripod_015', 'OMOMO_sub12_woodchair_015', 'OMOMO_sub12_woodchair_016', 'OMOMO_sub12_woodchair_018', 'OMOMO_sub14_woodchair_038', 'OMOMO_sub14_woodchair_052', 'OMOMO_sub15_largetable_000', 'OMOMO_sub15_largetable_001', 'OMOMO_sub15_largetable_029', 'OMOMO_sub15_largetable_037', 'OMOMO_sub15_plasticbox_034', 'OMOMO_sub15_plasticbox_035', 'OMOMO_sub16_largetable_001', 'OMOMO_sub16_plasticbox_033', 'OMOMO_sub1_clothesstand_014', 'OMOMO_sub1_largetable_000', 'OMOMO_sub1_largetable_045', 'OMOMO_sub1_largetable_051', 'OMOMO_sub2_trashcan_010', 'OMOMO_sub2_trashcan_014', 'OMOMO_sub3_largetable_017', 'OMOMO_sub3_woodchair_013', 'OMOMO_sub4_smallbox_018', 'OMOMO_sub4_smallbox_019', 'OMOMO_sub5_largetable_026', 'OMOMO_sub5_whitechair_049', 'OMOMO_sub6_smalltable_029', 'OMOMO_sub6_smalltable_041', 'OMOMO_sub6_smalltable_051', 'OMOMO_sub7_largebox_016', 'OMOMO_sub7_smallbox_002', 'OMOMO_sub9_smalltable_062',
                          'GRAB_s10_alarmclock_see_1', 'GRAB_s10_apple_eat_1', 'GRAB_s10_apple_pass_1', 'GRAB_s10_binoculars_pass_1', 'GRAB_s10_binoculars_see_1', 'GRAB_s10_bowl_drink_1_Retake', 'GRAB_s10_bowl_pass_1', 'GRAB_s10_cubelarge_inspect_1', 'GRAB_s10_cubelarge_pass_1', 'GRAB_s10_cubemedium_inspect_1', 'GRAB_s10_cubemedium_pass_1', 'GRAB_s10_cubesmall_inspect_1', 'GRAB_s10_cubesmall_pass_1', 'GRAB_s10_cup_pass_1', 'GRAB_s10_cup_pour_1', 'GRAB_s10_cylindermedium_inspect_1', 'GRAB_s10_cylindermedium_pass_1', 'GRAB_s10_cylindersmall_inspect_1', 'GRAB_s10_cylindersmall_pass_1', 'GRAB_s10_duck_pass_1', 'GRAB_s10_flashlight_on_1', 'GRAB_s10_gamecontroller_play_1', 'GRAB_s10_hammer_use_1', 'GRAB_s10_hand_shake_1', 'GRAB_s10_lightbulb_pass_1', 'GRAB_s10_mouse_use_1', 'GRAB_s10_mug_pass_1', 'GRAB_s10_mug_toast_1', 'GRAB_s10_piggybank_use_1', 'GRAB_s10_pyramidlarge_pass_1', 'GRAB_s10_pyramidmedium_inspect_1', 'GRAB_s10_pyramidmedium_pass_1', 'GRAB_s10_pyramidsmall_inspect_1', 'GRAB_s10_scissors_use_1', 'GRAB_s10_spherelarge_inspect_1', 'GRAB_s10_spherelarge_pass_1', 'GRAB_s10_spheremedium_inspect_1', 'GRAB_s10_spheremedium_pass_1', 'GRAB_s10_spheresmall_inspect_1', 'GRAB_s10_spheresmall_pass_1', 'GRAB_s10_stamp_stamp_1', 'GRAB_s10_stanfordbunny_inspect_1', 'GRAB_s10_stapler_pass_1', 'GRAB_s10_stapler_staple_1', 'GRAB_s10_teapot_pass_1', 'GRAB_s10_teapot_pour_1', 'GRAB_s10_teapot_pour_2', 'GRAB_s10_toruslarge_pass_1', 'GRAB_s10_torusmedium_inspect_1', 'GRAB_s10_torusmedium_pass_1', 'GRAB_s10_torussmall_inspect_1', 'GRAB_s10_train_pass_1', 'GRAB_s10_train_play_1', 'GRAB_s10_watch_pass_1', 'GRAB_s10_waterbottle_drink_1', 'GRAB_s10_waterbottle_pass_1', 'GRAB_s10_waterbottle_pour_1', 'GRAB_s10_wineglass_toast_1', 'GRAB_s1_alarmclock_offhand_1', 'GRAB_s1_alarmclock_pass_1', 'GRAB_s1_alarmclock_see_1', 'GRAB_s1_apple_eat_1', 'GRAB_s1_apple_offhand_1', 'GRAB_s1_apple_pass_1', 'GRAB_s1_bowl_drink_1', 'GRAB_s1_cubelarge_pass_1', 'GRAB_s1_cubemedium_inspect_1', 'GRAB_s1_cubemedium_offhand_1', 'GRAB_s1_cubesmall_inspect_1', 'GRAB_s1_cubesmall_offhand_1', 'GRAB_s1_cubesmall_pass_1', 'GRAB_s1_cup_drink_2', 'GRAB_s1_cup_pass_1', 'GRAB_s1_cup_pour_1', 'GRAB_s1_cylindermedium_inspect_1', 'GRAB_s1_cylindermedium_offhand_1', 'GRAB_s1_cylindermedium_pass_1', 'GRAB_s1_cylindersmall_inspect_1', 'GRAB_s1_cylindersmall_offhand_1', 'GRAB_s1_cylindersmall_pass_1', 'GRAB_s1_duck_offhand_2', 'GRAB_s1_elephant_inspect_1', 'GRAB_s1_flashlight_offhand_1', 'GRAB_s1_flashlight_pass_1', 'GRAB_s1_flute_pass_1', 'GRAB_s1_fryingpan_cook_1', 'GRAB_s1_fryingpan_cook_2', 'GRAB_s1_gamecontroller_offhand_1', 'GRAB_s1_hammer_pass_1', 'GRAB_s1_hammer_use_1', 'GRAB_s1_hand_pass_1', 'GRAB_s1_headphones_pass_1', 'GRAB_s1_lightbulb_pass_1', 'GRAB_s1_mouse_pass_1', 'GRAB_s1_mouse_use_1', 'GRAB_s1_mug_offhand_1', 'GRAB_s1_mug_pass_1', 'GRAB_s1_mug_toast_1', 'GRAB_s1_pyramidlarge_inspect_1', 'GRAB_s1_pyramidlarge_pass_1', 'GRAB_s1_pyramidmedium_inspect_1', 'GRAB_s1_pyramidmedium_offhand_1', 'GRAB_s1_pyramidmedium_pass_1', 'GRAB_s1_scissors_offhand_1', 'GRAB_s1_scissors_pass_1', 'GRAB_s1_spherelarge_inspect_1', 'GRAB_s1_spherelarge_offhand_1', 'GRAB_s1_spherelarge_pass_1', 'GRAB_s1_spheremedium_inspect_1', 'GRAB_s1_spheremedium_offhand_1', 'GRAB_s1_spheremedium_pass_1', 'GRAB_s1_spheresmall_pass_1', 'GRAB_s1_stamp_pass_1', 'GRAB_s1_stamp_stamp_1', 'GRAB_s1_stanfordbunny_inspect_1', 'GRAB_s1_stanfordbunny_offhand_1', 'GRAB_s1_stapler_offhand_1', 'GRAB_s1_stapler_staple_1', 'GRAB_s1_stapler_staple_2', 'GRAB_s1_teapot_pass_1', 'GRAB_s1_teapot_pour_1', 'GRAB_s1_toothpaste_squeeze_1', 'GRAB_s1_toruslarge_inspect_1', 'GRAB_s1_torusmedium_inspect_1', 'GRAB_s1_torusmedium_offhand_1', 'GRAB_s1_torussmall_offhand_1', 'GRAB_s1_torussmall_pass_1', 'GRAB_s1_watch_offhand_1', 'GRAB_s1_watch_set_1', 'GRAB_s1_watch_set_2', 'GRAB_s1_waterbottle_open_1', 'GRAB_s1_waterbottle_pass_1', 'GRAB_s2_airplane_fly_1', 'GRAB_s2_banana_pass_1', 'GRAB_s2_cubelarge_inspect_1', 'GRAB_s2_cubesmall_inspect_1', 'GRAB_s2_cubesmall_pass_1', 'GRAB_s2_cup_drink_1', 'GRAB_s2_cylindermedium_inspect_1', 'GRAB_s2_cylindermedium_pass_1', 'GRAB_s2_cylindersmall_pass_1', 'GRAB_s2_elephant_inspect_1', 'GRAB_s2_eyeglasses_clean_1', 'GRAB_s2_gamecontroller_pass_1', 'GRAB_s2_toruslarge_pass_1', 'GRAB_s2_train_play_1', 'GRAB_s3_alarmclock_see_1', 'GRAB_s3_apple_eat_1', 'GRAB_s3_apple_offhand_1', 'GRAB_s3_apple_pass_1', 'GRAB_s3_bowl_drink_1', 'GRAB_s3_bowl_drink_2', 'GRAB_s3_cubelarge_offhand_1', 'GRAB_s3_cubelarge_pass_1', 'GRAB_s3_cubemedium_inspect_1', 'GRAB_s3_cubesmall_inspect_1', 'GRAB_s3_cup_drink_1', 'GRAB_s3_cylindermedium_pass_1', 'GRAB_s3_cylindersmall_inspect_1', 'GRAB_s3_elephant_pass_1', 'GRAB_s3_mouse_offhand_1', 'GRAB_s3_mouse_use_1', 'GRAB_s3_mug_drink_3', 'GRAB_s3_mug_drink_4', 'GRAB_s3_phone_call_1', 'GRAB_s3_piggybank_pass_1', 'GRAB_s3_piggybank_use_1', 'GRAB_s3_pyramidlarge_offhand_1', 'GRAB_s3_pyramidmedium_inspect_1', 'GRAB_s3_spherelarge_pass_1', 'GRAB_s3_stamp_pass_1', 'GRAB_s3_stamp_stamp_1', 'GRAB_s3_stanfordbunny_inspect_1', 'GRAB_s3_toothpaste_pass_1', 'GRAB_s3_toothpaste_squeeze_1', 'GRAB_s3_toruslarge_inspect_1', 'GRAB_s4_airplane_fly_1', 'GRAB_s4_alarmclock_pass_1', 'GRAB_s4_alarmclock_see_1', 'GRAB_s4_apple_eat_1', 'GRAB_s4_binoculars_pass_1', 'GRAB_s4_binoculars_see_1', 'GRAB_s4_cubelarge_inspect_1', 'GRAB_s4_cubemedium_inspect_1', 'GRAB_s4_cubemedium_pass_1', 'GRAB_s4_cubesmall_pass_1', 'GRAB_s4_cup_drink_2', 'GRAB_s4_cup_pour_1', 'GRAB_s4_cylinderlarge_inspect_1', 'GRAB_s4_cylinderlarge_pass_1', 'GRAB_s4_cylindersmall_pass_1', 'GRAB_s4_duck_inspect_1', 'GRAB_s4_elephant_inspect_1', 'GRAB_s4_flashlight_pass_1', 'GRAB_s4_fryingpan_cook_1', 'GRAB_s4_fryingpan_cook_2', 'GRAB_s4_fryingpan_cook_3', 'GRAB_s4_gamecontroller_pass_1', 'GRAB_s4_hammer_use_2', 'GRAB_s4_hammer_use_3', 'GRAB_s4_hand_inspect_1', 'GRAB_s4_hand_pass_1', 'GRAB_s4_headphones_pass_1', 'GRAB_s4_mouse_pass_1', 'GRAB_s4_mouse_use_1', 'GRAB_s4_mouse_use_2', 'GRAB_s4_phone_pass_1', 'GRAB_s4_piggybank_pass_1', 'GRAB_s4_pyramidlarge_pass_1', 'GRAB_s4_pyramidmedium_inspect_1', 'GRAB_s4_spherelarge_inspect_1', 'GRAB_s4_spherelarge_pass_1', 'GRAB_s4_spheremedium_inspect_1', 'GRAB_s4_spheremedium_pass_1', 'GRAB_s4_spheresmall_pass_1', 'GRAB_s4_stamp_stamp_1', 'GRAB_s4_stanfordbunny_inspect_1', 'GRAB_s4_stapler_pass_1', 'GRAB_s4_stapler_staple_1', 'GRAB_s4_stapler_staple_2', 'GRAB_s4_teapot_pour_2', 'GRAB_s4_toothpaste_pass_1', 'GRAB_s4_toruslarge_pass_1', 'GRAB_s4_torusmedium_inspect_1', 'GRAB_s4_train_pass_1', 'GRAB_s4_watch_set_1', 'GRAB_s4_watch_set_2', 'GRAB_s4_waterbottle_drink_1', 'GRAB_s4_waterbottle_pour_1', 'GRAB_s4_wineglass_drink_2', 'GRAB_s5_apple_pass_1', 'GRAB_s5_cubesmall_inspect_1', 'GRAB_s5_cylindersmall_inspect_1', 'GRAB_s5_duck_inspect_1', 'GRAB_s5_elephant_inspect_1', 'GRAB_s5_mouse_use_1', 'GRAB_s5_phone_pass_1', 'GRAB_s5_pyramidlarge_inspect_1', 'GRAB_s5_pyramidmedium_inspect_1', 'GRAB_s5_spherelarge_inspect_1', 'GRAB_s5_spheremedium_inspect_1', 'GRAB_s6_alarmclock_pass_1', 'GRAB_s6_apple_pass_1', 'GRAB_s6_camera_browse_1', 'GRAB_s6_camera_takepicture_3', 'GRAB_s6_flute_play_1', 'GRAB_s7_banana_peel_2', 'GRAB_s7_bowl_drink_1', 'GRAB_s7_camera_pass_1', 'GRAB_s7_cubemedium_inspect_1', 'GRAB_s7_cylinderlarge_inspect_1', 'GRAB_s7_cylindersmall_inspect_1', 'GRAB_s7_duck_inspect_1', 'GRAB_s7_elephant_inspect_1', 'GRAB_s7_elephant_pass_1', 'GRAB_s7_flashlight_on_2', 'GRAB_s7_gamecontroller_play_1', 'GRAB_s7_hand_inspect_1', 'GRAB_s7_knife_chop_1', 'GRAB_s7_phone_pass_1', 'GRAB_s7_pyramidlarge_inspect_1', 'GRAB_s7_pyramidmedium_inspect_1', 'GRAB_s7_spheremedium_inspect_1', 'GRAB_s7_spheresmall_inspect_1', 'GRAB_s7_stamp_pass_1', 'GRAB_s7_stamp_stamp_1', 'GRAB_s7_toruslarge_inspect_1_Retake', 'GRAB_s7_waterbottle_drink_1', 'GRAB_s8_alarmclock_see_1', 'GRAB_s8_apple_eat_1', 'GRAB_s8_apple_pass_1', 'GRAB_s8_banana_eat_1', 'GRAB_s8_banana_peel_1', 'GRAB_s8_binoculars_pass_1', 'GRAB_s8_bowl_drink_1', 'GRAB_s8_camera_browse_1', 'GRAB_s8_camera_offhand_1', 'GRAB_s8_camera_pass_1', 'GRAB_s8_cubelarge_inspect_1', 'GRAB_s8_cubelarge_pass_1', 'GRAB_s8_cubemedium_inspect_1', 'GRAB_s8_cubemedium_offhand_1', 'GRAB_s8_cubemedium_pass_1', 'GRAB_s8_cubesmall_inspect_1', 'GRAB_s8_cubesmall_offhand_1', 'GRAB_s8_cubesmall_pass_1', 'GRAB_s8_cup_pass_1', 'GRAB_s8_cup_pour_1', 'GRAB_s8_cylinderlarge_inspect_1', 'GRAB_s8_cylinderlarge_offhand_1', 'GRAB_s8_cylinderlarge_pass_1', 'GRAB_s8_cylindermedium_inspect_1', 'GRAB_s8_cylindermedium_pass_1', 'GRAB_s8_cylindersmall_inspect_1', 'GRAB_s8_duck_inspect_1', 'GRAB_s8_duck_pass_1', 'GRAB_s8_elephant_inspect_1', 'GRAB_s8_flashlight_offhand_1', 'GRAB_s8_flashlight_on_1', 'GRAB_s8_flashlight_on_2', 'GRAB_s8_flashlight_pass_1', 'GRAB_s8_fryingpan_cook_1', 'GRAB_s8_fryingpan_cook_2', 'GRAB_s8_fryingpan_offhand_1', 'GRAB_s8_fryingpan_pass_1', 'GRAB_s8_gamecontroller_play_1', 'GRAB_s8_hammer_pass_1', 'GRAB_s8_hand_inspect_1', 'GRAB_s8_knife_chop_1', 'GRAB_s8_knife_pass_1', 'GRAB_s8_knife_peel_1', 'GRAB_s8_lightbulb_pass_1', 'GRAB_s8_mouse_pass_1', 'GRAB_s8_mouse_use_1', 'GRAB_s8_mug_drink_1', 'GRAB_s8_mug_pass_1', 'GRAB_s8_mug_toast_1', 'GRAB_s8_phone_call_1', 'GRAB_s8_phone_pass_1', 'GRAB_s8_piggybank_pass_1', 'GRAB_s8_piggybank_use_1', 'GRAB_s8_pyramidlarge_inspect_1', 'GRAB_s8_pyramidlarge_pass_1', 'GRAB_s8_pyramidmedium_inspect_1', 'GRAB_s8_spherelarge_inspect_1', 'GRAB_s8_spherelarge_pass_1', 'GRAB_s8_spheremedium_pass_1', 'GRAB_s8_spheresmall_inspect_1', 'GRAB_s8_stamp_stamp_1', 'GRAB_s8_stanfordbunny_inspect_1', 'GRAB_s8_stapler_staple_1', 'GRAB_s8_teapot_pour_1', 'GRAB_s8_teapot_pour_2', 'GRAB_s8_toothbrush_brush_1', 'GRAB_s8_toothpaste_pass_1', 'GRAB_s8_toothpaste_squeeze_1', 'GRAB_s8_toothpaste_squeeze_2', 'GRAB_s8_toruslarge_inspect_1', 'GRAB_s8_torusmedium_inspect_1', 'GRAB_s8_torussmall_inspect_1', 'GRAB_s8_train_play_1', 'GRAB_s8_watch_set_2', 'GRAB_s8_waterbottle_pass_1', 'GRAB_s9_alarmclock_see_1', 'GRAB_s9_apple_eat_1', 'GRAB_s9_apple_pass_1', 'GRAB_s9_banana_eat_1', 
                          'GRAB_s9_banana_peel_1', 'GRAB_s9_cubelarge_inspect_1', 'GRAB_s9_cubelarge_pass_1', 'GRAB_s9_cubesmall_inspect_1', 'GRAB_s9_cubesmall_pass_1', 'GRAB_s9_cup_pass_1', 'GRAB_s9_cylindermedium_inspect_1', 'GRAB_s9_cylindermedium_pass_1', 'GRAB_s9_cylindersmall_inspect_1', 'GRAB_s9_cylindersmall_pass_1', 'GRAB_s9_elephant_pass_1', 'GRAB_s9_flashlight_pass_1', 'GRAB_s9_flute_play_1', 'GRAB_s9_hand_inspect_1', 'GRAB_s9_lightbulb_pass_1', 'GRAB_s9_lightbulb_screw_1', 'GRAB_s9_mouse_use_1', 'GRAB_s9_piggybank_use_1', 'GRAB_s9_pyramidlarge_inspect_1', 'GRAB_s9_pyramidlarge_pass_1', 'GRAB_s9_pyramidmedium_inspect_1', 'GRAB_s9_pyramidmedium_lift_Retake', 'GRAB_s9_pyramidmedium_pass_1', 'GRAB_s9_spherelarge_inspect_1', 'GRAB_s9_spherelarge_pass_1', 'GRAB_s9_spheremedium_inspect_1', 'GRAB_s9_spheremedium_pass_1', 'GRAB_s9_spheresmall_inspect_1', 'GRAB_s9_stanfordbunny_inspect_1', 'GRAB_s9_stanfordbunny_pass_1', 'GRAB_s9_teapot_pass_1', 'GRAB_s9_teapot_pour_2', 'GRAB_s9_toothpaste_squeeze_1', 'GRAB_s9_toruslarge_inspect_1', 'GRAB_s9_torusmedium_inspect_1', 'GRAB_s9_torusmedium_pass_1', 'GRAB_s9_torussmall_inspect_1', 'GRAB_s9_torussmall_pass_1', 'GRAB_s9_watch_set_1']
    # motion_file_path = "generated_trajs/gen_trajs_1_20260130_193334.pkl"
    # target_motion_keys = ['lightbulb__gen__0000__GRAB_s10_lightbulb_pass_1']
    # target_motion_keys = ['GRAB_s10_lightbulb_pass_1']
    filter_motion_keys = ['GRAB_s1_mouse_use_1', 'GRAB_s4_fryingpan_cook_1', 'GRAB_s4_stamp_stamp_1', 'GRAB_s4_fryingpan_cook_3', 'GRAB_s10_mouse_use_1', 'GRAB_s6_camera_browse_1', 'GRAB_s10_stamp_stamp_1', 'GRAB_s4_piggybank_use_1', 'GRAB_s7_gamecontroller_play_1', 'GRAB_s1_cubesmall_pass_1', 'GRAB_s8_fryingpan_cook_2', 'GRAB_s3_mouse_use_1', 'GRAB_s8_mouse_use_1', 'GRAB_s1_cup_pour_1', 'GRAB_s8_pyramidlarge_inspect_1', 'GRAB_s4_stapler_staple_1', 'GRAB_s4_spherelarge_inspect_1', 'GRAB_s7_elephant_inspect_1', 'GRAB_s1_stamp_stamp_1', 'GRAB_s1_fryingpan_cook_1', 'GRAB_s9_cylindersmall_inspect_1', 'GRAB_s5_mouse_use_1', 'GRAB_s10_pyramidlarge_pass_1', 'GRAB_s8_stapler_staple_1', 'GRAB_s7_stamp_stamp_1', 'GRAB_s9_cup_pass_1', 'GRAB_s8_stamp_stamp_1', 'GRAB_s8_knife_chop_1', 'GRAB_s4_hand_inspect_1', 'GRAB_s3_watch_set_1', 'GRAB_s8_piggybank_use_1', 'GRAB_s1_stapler_staple_2', 'GRAB_s3_mouse_offhand_1', 'GRAB_s8_teapot_pour_2', 'GRAB_s4_mouse_use_1', 'GRAB_s8_cubesmall_inspect_1', 'GRAB_s10_torussmall_inspect_1', 'GRAB_s10_waterbottle_pour_1', 'GRAB_s5_elephant_inspect_1', 'GRAB_s8_gamecontroller_play_1', 'GRAB_s10_teapot_pour_2', 'GRAB_s2_eyeglasses_clean_1', 'GRAB_s7_knife_chop_1', 'GRAB_s7_spheremedium_inspect_1', 'GRAB_s1_teapot_pour_1', 'GRAB_s4_duck_inspect_1', 'GRAB_s4_elephant_inspect_1', 'GRAB_s7_banana_peel_2', 'GRAB_s9_pyramidmedium_lift_Retake', 'GRAB_s2_cubelarge_inspect_1', 'GRAB_s4_teapot_pour_2', 'GRAB_s8_toothpaste_squeeze_1', 'GRAB_s5_pyramidmedium_inspect_1', 'GRAB_s3_toothpaste_squeeze_1', 'GRAB_s8_train_play_1', 'GRAB_s10_knife_chop_1', 'GRAB_s1_hammer_use_1', 'GRAB_s7_cylinderlarge_inspect_1', 'GRAB_s8_cup_pour_1', 'GRAB_s1_stapler_staple_1', 'GRAB_s3_stamp_stamp_1', 'GRAB_s7_duck_inspect_1', 'GRAB_s6_apple_pass_1', 'GRAB_s10_teapot_pour_1', 'GRAB_s8_toruslarge_inspect_1', 'GRAB_s1_waterbottle_open_1', 'GRAB_s4_train_play_1', 'GRAB_s10_stapler_staple_1', 'GRAB_s9_mouse_use_1', 'GRAB_s4_mouse_use_2', 'GRAB_s2_train_play_1', 'GRAB_s8_alarmclock_see_1', 'GRAB_s8_hand_inspect_1', 'GRAB_s8_fryingpan_cook_1', 'GRAB_s5_cylindersmall_inspect_1', 'GRAB_s1_teapot_pass_1', 'GRAB_s2_cubesmall_inspect_1', 'GRAB_s9_alarmclock_see_1', 'GRAB_s8_toothpaste_squeeze_2', 'GRAB_s4_torusmedium_inspect_1', 'GRAB_s2_cylindermedium_inspect_1', 'GRAB_s8_teapot_pour_1', 'GRAB_s4_stapler_staple_2',
                          'OMOMO_sub10_clothesstand_034', 'OMOMO_sub10_clothesstand_038', 'OMOMO_sub5_whitechair_049', 'OMOMO_sub10_floorlamp_037', 'OMOMO_sub10_smallbox_095', 'OMOMO_sub10_tripod_035', 'OMOMO_sub11_floorlamp_042', 'OMOMO_sub10_tripod_031']
    # filter_objects = ['airplane', 'alarmclock', 'apple', 'banana', 'binoculars', 'bowl', 'camera', 'clothesstand', 'cubelarge', 'cubemedium', 'cubesmall', 'cup', 'cylinderlarge', 'cylindermedium', 'cylindersmall', 'duck', 'elephant', 'eyeglasses', 'flashlight', 'floorlamp', 'flute', 'fryingpan', 'gamecontroller', 'hammer', 'hand', 'headphones', 'knife', 'largebox', 'largetable', 'lightbulb', 'mouse', 'mug']
    filter_objects = ['pyramidsmall', 'knife', 'scissors', 'toothbrush', 'flute', "clothesstand", "largebox", "monitor", "plasticbox", "smalltable", "trashcan", "woodchair", "floorlamp", "largetable", "smallbox", "suitcase", "tripod", "whitechair"]

from humanoid_isaac.robots.g1_camera_configs import CameraPresets

@configclass
class G1TrackingWithObjectDMPComPCDLongCommandBodyHandDRFinalCamEnvCfg(G1TrackingWithObjectDMPComPCDLongCommandBodyHandDRFinalEnvCfg):
    
    def __post_init__(self):
        super().__post_init__()
        del self.scene.render_camera
        self.scene.robot.spawn.usd_path=f"{ASSET_DIR}/robots/g1/g1_dex3_capsule_wrist_cam.usd"
        self.scene.front_camera = CameraPresets.g1_front_camera()
        self.scene.left_wrist_camera = CameraPresets.left_dex3_wrist_camera()
        self.scene.right_wrist_camera = CameraPresets.right_dex3_wrist_camera()
        self.scene.terrain.visual_material.diffuse_color = (0.5,0.5,0.5)
        self.scene.env_spacing=20
        self.scene.front_camera.clipping_range = (0.1, 10.)
        self.scene.left_wrist_camera.clipping_range = (0.1, 10.)
        self.scene.right_wrist_camera.clipping_range = (0.1, 10.)
        # left_wrist_camera = CameraPresets.left_dex3_wrist_camera()
        # right_wrist_camera = CameraPresets.right_dex3_wrist_camera()


from humanoid_isaac.tasks.motion_tracking.config.track_observations_cfg import TrackWithObjTrajDistillBodyHandComPCDFinalDistillObservationCfg as compcdfinaldistillobs
@configclass
class G1TrackingWithObjectDMPComPCDLongCommandBodyHandDRFinalDistillEnvCfg(G1TrackingWithObjectDMPComPCDLongCommandBodyHandDRFinalEnvCfg):
    
    observations = compcdfinaldistillobs()

    def __post_init__(self):
        super().__post_init__()
        self.observations.teacher_proprio_body.joint_pos.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[0]
        self.observations.teacher_proprio_hand.joint_pos.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[1]
        self.observations.teacher_proprio_body.joint_vel.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[0]
        self.observations.teacher_proprio_hand.joint_vel.params["joint_ids"] = G1_HANDS_TRUNK_GROUP_CFG[1]
        self.scene.robot.spawn.usd_path=f"{ASSET_DIR}/robots/g1/g1_dex3_capsule_wrist_cam.usd"

@configclass
class G1TrackingWithObjectDMPComPCDLongCommandBodyHandDRFinalFilteredEnvCfg(G1TrackingWithObjectDMPComPCDLongCommandBodyHandDRFinalEnvCfg):
    filter_objects = ['pyramidsmall', 'knife', 'scissors', 'toothbrush', 'flute', "clothesstand", "largebox", "monitor", "plasticbox", "smalltable", "trashcan", "woodchair", "floorlamp", "largetable", "smallbox", "suitcase", "tripod", "whitechair",
                       'airplane', 'alarmclock', 'banana', 'binoculars', 'bowl', 'camera', 'cubelarge', 'cup', 'cylinderlarge', 'duck', 'elephant', 'eyeglasses', 'flashlight', 'flute', 'fryingpan', 'gamecontroller', 'hammer', 'hand', 'headphones', 'knife', 'lightbulb', 'mouse', 'mug', 'phone', 'piggybank', 'pyramidlarge', 'pyramidmedium', 'pyramidsmall', 'scissors', 'spherelarge', 'stamp', 'stanfordbunny', 'stapler', 'teapot', 'toothbrush', 'toothpaste', 'toruslarge', 'torusmedium', 'torussmall', 'train', 'watch', 'wineglass',]