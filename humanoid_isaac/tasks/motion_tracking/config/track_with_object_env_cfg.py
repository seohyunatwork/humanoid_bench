from humanoid_isaac.tasks.base import FrontViewerCfg, FrontObjectViewerCfg, TopViewerCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass
import humanoid_isaac.tasks.motion_tracking.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import SceneEntityCfg
from .track_observations_cfg import TrackObservationCfg, TrackSeqObservationCfg, TrackWithObjObservationCfg
from .track_env_cfg import TrackRewardCfg, TrackSceneCfg, TrackEventCfg, TrackTerminationCfg, TrackEnvCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.sensors import ContactSensorCfg, TiledCameraCfg
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg
import isaaclab.sim as sim_utils
from isaaclab.envs.common import ViewerCfg
from humanoid_isaac.isaac_utils.multi_critic import make_grouped_rewards_cfg
from humanoid_isaac.assets import ASSET_DIR
from isaaclab.sim.simulation_cfg import PhysxCfg
from humanoid_isaac.isaac_utils.spawners import CustomMultiAssetSpawnerCfg
import re
# VELOCITY_RANGE = {
#     "x": (-0.5, 0.5),
#     "y": (-0.5, 0.5),
#     "z": (-0.2, 0.2),
#     "roll": (-0.52, 0.52),
#     "pitch": (-0.52, 0.52),
#     "yaw": (-0.78, 0.78),
# }

# POSE_RANGE = {
#     "x": (-0.05, 0.05),
#     "y": (-0.05, 0.05),
#     "z": (-0.01, 0.01),
#     "roll": (-0.1, 0.1),
#     "pitch": (-0.1, 0.1),
#     "yaw": (-0.2, 0.2),
# }

# OBJECT_POSE_RANGE = {
#     "x": (-0.05, 0.05),
#     "y": (-0.05, 0.05),
#     "z": (-0.0, 0.0),
#     "roll": (-0.1, 0.1),
#     "pitch": (-0.1, 0.1),
#     "yaw": (-0.1, 0.1),
# }

# OBJECT_VELOCITY_RANGE = {
#     "x": (-0.1, 0.1),
#     "y": (-0.1, 0.1),
#     "z": (-0.1, 0.1),
#     "roll": (-0.17, 0.17),
#     "pitch": (-0.17, 0.17),
#     "yaw": (-0.17, 0.17),
# }

# PUSH_VELOCITY_RANGE = {
#     "x": (-0.2, 0.2),
#     "y": (-0.2, 0.2),
#     "z": (-0.2, 0.2),
#     "roll": (-0.26, 0.26),
#     "pitch": (-0.26, 0.26),
#     "yaw": (-0.26, 0.26),
# }

VELOCITY_RANGE = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.2, 0.2),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
}

POSE_RANGE_GENTRAJ = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.01, 0.01),
    "roll": (-0.1, 0.1),
    "pitch": (-0.1, 0.1),
    "yaw": (-0.78, 0.78),
}

OBJECT_POSE_RANGE = {
    # "x": (-0.1, 0.1),
    # "y": (-0.1, 0.1),
    # "z": (0., 0.),
    # "roll": (0., 0.),
    # "pitch": (0., 0.),
    # "yaw": (-3.14, 3.14),
    "x": (-0.05, 0.05),
    "y": (-0.05, 0.05),
    "z": (-0.0, 0.0),
    "roll": (0., 0.),
    "pitch": (0., 0.),
    "yaw": (-0.1, 0.1),
} # randomizes the difference between the command / actual starting pose of the object

OBJECT_VELOCITY_RANGE = {
    # "x": (-0.1, 0.1),
    # "y": (-0.1, 0.1),
    # "z": (-0.1, 0.1),
    # "roll": (-0.17, 0.17),
    # "pitch": (-0.17, 0.17),
    # "yaw": (-0.17, 0.17),
}

PUSH_VELOCITY_RANGE = {
    "x": (-0.2, 0.2),
    "y": (-0.2, 0.2),
    "z": (-0.2, 0.2),
    "roll": (-0.26, 0.26),
    "pitch": (-0.26, 0.26),
    "yaw": (-0.26, 0.26),
}

JOINT_POSITION_RANGE = (-0.1,0.1)
# VELOCITY_RANGE = {
#     "x": (-0., 0.),
#     "y": (-0., 0.),
#     "z": (-0., 0.),
#     "roll": (-0., 0.),
#     "pitch": (-0., 0.),
#     "yaw": (-0., 0.),
# }
# !!!!
# POSE_RANGE = {
#     "x": (-0.0, 0.0),
#     "y": (-0.0, 0.0),
#     "z": (-0.0, 0.0),
#     "roll": (-0., 0.),
#     "pitch": (-0., 0.),
#     "yaw": (-0., 0.),
# }


MESH_ROOT_PATH = "/data3/minu/GRAB/contact_meshes/"

# @configclass
# class TrackWithObjectSceneCfg(TrackSceneCfg):
#     # object_collection : RigidObjectCollectionCfg = RigidObjectCollectionCfg(
#     #     rigid_objects = {}
#     # )
    
#     object: RigidObjectCfg = RigidObjectCfg(
#         prim_path="/World/envs/env_.*/Object",
#         spawn=sim_utils.UsdFileCfg(
#             usd_path=f"{ASSET_DIR}/objects/cubemedium/cubemedium.usd",
#             rigid_props=sim_utils.RigidBodyPropertiesCfg(
#                 kinematic_enabled=True, 
#                 disable_gravity=True,
#                 enable_gyroscopic_forces=True,
#                 solver_position_iteration_count=8,
#                 solver_velocity_iteration_count=0,
#                 sleep_threshold=0.005,
#                 stabilization_threshold=0.0025,
#                 max_depenetration_velocity=1000.0,
#             ),
#             mass_props=sim_utils.MassPropertiesCfg(density=100.0),
#             activate_contact_sensors=True,
#         ),
#     )
    
#     table: RigidObjectCfg = RigidObjectCfg(
#         prim_path="/World/envs/env_.*/Table",
#         spawn=sim_utils.UsdFileCfg(
#             usd_path=f"{ASSET_DIR}/objects/table/table.usd",
#             rigid_props=sim_utils.RigidBodyPropertiesCfg(
#                 kinematic_enabled=True, 
#                 disable_gravity=True,
#                 enable_gyroscopic_forces=True,
#                 solver_position_iteration_count=8,
#                 solver_velocity_iteration_count=0,
#                 sleep_threshold=0.005,
#                 stabilization_threshold=0.0025,
#                 max_depenetration_velocity=1000.0,
#             ),
#             mass_props=sim_utils.MassPropertiesCfg(density=100.0),
#             activate_contact_sensors=False,
#         ),
#     )
    
#     object_contact_forces: ContactSensorCfg = ContactSensorCfg(
#             # prim_path="{ENV_REGEX_NS}/Robot/.*", 
#             # filter_prim_paths_expr=[f"/World/envs/env_{i}/Object" for i in range(self.num_envs)],
#             prim_path = "{ENV_REGEX_NS}/Object",
#             # filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/.*"],
#             # filter_prim_paths_expr=[]
#             history_length=1, 
#             track_air_time=False, 
#             force_threshold=1.0, 
#             debug_vis=False
#         )
#     def __post_init__(self):
#         super().__post_init__()
#         import glob

#         import os
#         import glob

#         # objects 밑에 있는 /name/name.usd 패턴만 모두 찾기
#         objects_root = os.path.join(ASSET_DIR, "objects")
#         usd_pattern = os.path.join(objects_root, "*", "*.usd")
#         usd_files = glob.glob(usd_pattern)

#         for usd_path in usd_files:
#             # .../objects/{obj_name}/{file}.usd 에서 폴더, 파일 이름 뽑기
#             folder = os.path.basename(os.path.dirname(usd_path))
#             file_stem, ext = os.path.splitext(os.path.basename(usd_path))

#             # /{obj_name}/{obj_name}.usd 패턴만 허용
#             if folder != file_stem:
#                 continue

#             obj_name = folder  # 예: "cubesmall", "mug", ...

#             # 이미 같은 이름 필드가 있으면(예: table) 건너뛰기
#             if hasattr(self, obj_name):
#                 continue

#             prim_path = f"/World/envs/env_.*/{obj_name}"

#             # 디버깅이니 일단 기존 object와 비슷한 rigid/mass 설정 복붙
#             obj_cfg = RigidObjectCfg(
#                 prim_path=prim_path,
#                 spawn=sim_utils.UsdFileCfg(
#                     usd_path=usd_path,
#                     rigid_props=sim_utils.RigidBodyPropertiesCfg(
#                         kinematic_enabled=True,
#                         disable_gravity=True,
#                         enable_gyroscopic_forces=True,
#                         solver_position_iteration_count=8,
#                         solver_velocity_iteration_count=0,
#                         sleep_threshold=0.005,
#                         stabilization_threshold=0.0025,
#                         max_depenetration_velocity=1000.0,
#                     ),
#                     mass_props=sim_utils.MassPropertiesCfg(density=100.0),
#                     activate_contact_sensors=False,
#                 ),
#             )

#             # SceneCfg에 동적으로 필드 추가
#             # 예: self.cubesmall, self.mug, self.knife ...
#             setattr(self, obj_name, obj_cfg)
        
#     def assign_objects(self, obj_list):
#         pass

@configclass
class TrackWithObjectSceneCfg(TrackSceneCfg):
    # object_collection : RigidObjectCollectionCfg = RigidObjectCollectionCfg(
    #     rigid_objects = {}
    # )
    
    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Object",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[],
            random_choice=False,
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.,0.,10.),
            # rot=(0.707, 0., 0.707, 0)
        )
    )
    
    # table: RigidObjectCfg = RigidObjectCfg(
    #     prim_path="/World/envs/env_.*/Table",
    #     spawn=CustomMultiAssetSpawnerCfg(
    #         assets_cfg=[sim_utils.UsdFileCfg(
    #             usd_path=f"{ASSET_DIR}/objects/table/table.usd",
    #             rigid_props=sim_utils.RigidBodyPropertiesCfg(
    #                 kinematic_enabled=True, 
    #                 disable_gravity=True,
    #                 enable_gyroscopic_forces=True,
    #                 solver_position_iteration_count=8,
    #                 solver_velocity_iteration_count=0,
    #                 sleep_threshold=0.005,
    #                 stabilization_threshold=0.0025,
    #                 max_depenetration_velocity=1000.0,
    #             ),
    #             mass_props=sim_utils.MassPropertiesCfg(density=100.0),
    #             activate_contact_sensors=True,
    #         )],
    #         activate_contact_sensors=True,
    #     ),
    #     init_state=RigidObjectCfg.InitialStateCfg(
    #         pos=(0.,0.,-10.0),
    #         # rot=(0.707, 0., 0.707, 0)
    #     )
    # )
    
    table: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Table",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ASSET_DIR}/objects_new/table/table.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True, 
                disable_gravity=True,
                enable_gyroscopic_forces=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.0025,
                max_depenetration_velocity=1000.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(density=100.0),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.,0.,20.0),
            # rot=(0.707, 0., 0.707, 0)
        )
    )
    
    object_contact_forces: ContactSensorCfg = ContactSensorCfg(
            # prim_path="{ENV_REGEX_NS}/Robot/.*", 
            # filter_prim_paths_expr=[f"/World/envs/env_{i}/Object" for i in range(self.num_envs)],
            prim_path = "{ENV_REGEX_NS}/Object",
            # filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/.*"],
            # filter_prim_paths_expr=[]
            history_length=1, 
            track_air_time=False, 
            force_threshold=1.0, 
            debug_vis=False
        )         
    
    def assign_objects(self, obj_list, no_table):
        # set property
        for obj in obj_list:
            if obj == 'largebox':
                density = 50.
            elif obj == 'smallbox' or obj == 'suitcase':
                density = 100.
            elif obj in ["clothestand", "floorlamp"]:
                density = 400.
            else:
                density = 200.
            print("OBJECT VELOCITY ITERATION CNT 16")
            self.object.spawn.assets_cfg.append(
                sim_utils.UsdFileCfg(
                    usd_path=f"{ASSET_DIR}/objects_new/{obj}/{obj}.usd",
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(
                        kinematic_enabled=False, 
                        disable_gravity=(obj=="doorknob"),
                        enable_gyroscopic_forces=True,
                        solver_position_iteration_count=32,
                        # solver_position_iteration_count=256,
                        # solver_velocity_iteration_count=0,
                        solver_velocity_iteration_count=16,
                        sleep_threshold=0.00,
                        stabilization_threshold=0.0025,
                        max_depenetration_velocity=1.0,
                    ),
                    mass_props=sim_utils.MassPropertiesCfg(
                        density=density
                    ),
                    activate_contact_sensors=False,
                    collision_props=sim_utils.CollisionPropertiesCfg(
                        contact_offset=0.01, 
                        rest_offset=0.002,
                        torsional_patch_radius=0.01,
                    ),
                ),
            )
        print(f"Objects : {obj_list}")
        
        # self.table.spawn.dummy_mask = no_table
        
    # def set_self_collision_sensor(self, contact_body_names):
    #     # TODO more elegant...
    #     # TODO rename
    #     for contact_body in contact_body_names:
    #         setattr(self, f'self_collision_sensor_{contact_body}', ContactSensorCfg(
    #                 prim_path = "{ENV_REGEX_NS}/Robot/"+contact_body,
    #                 filter_prim_paths_expr=[
    #                     "{ENV_REGEX_NS}/Robot/"+body for body in contact_body_names if body != contact_body
    #                 ]+["{ENV_REGEX_NS}/Table", "{ENV_REGEX_NS}/Object"],
    #                 history_length=1, 
    #                 track_air_time=False, 
    #                 force_threshold=1.0, 
    #                 debug_vis=False
    #             )         
    #         )

    def set_self_collision_sensor(self, contact_body_names):
        # TODO more elegant...
        # TODO rename
        for contact_body in contact_body_names:
            setattr(
                self,
                f"self_collision_sensor_{contact_body}",
                ContactSensorCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/" + contact_body,
                    filter_prim_paths_expr=[
                        "{ENV_REGEX_NS}/Robot/" + body
                        for body in contact_body_names
                        if body != contact_body
                    ],
                    history_length=1,
                    track_air_time=False,
                    force_threshold=1.0,
                    debug_vis=False,
                ),
            )

        for contact_body in contact_body_names:
            setattr(
                self,
                f"external_collision_sensor_{contact_body}",
                ContactSensorCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/" + contact_body,
                    filter_prim_paths_expr=[
                        "{ENV_REGEX_NS}/Table",
                        "{ENV_REGEX_NS}/Object",
                    ],
                    history_length=1,
                    track_air_time=False,
                    force_threshold=1.0,
                    debug_vis=False,
                ),
            )

    # def _set_robot_ground_contact_sensor(self, contact_body_names):
    #     for body in contact_body_names:
    #         setattr(self, f'robot_ground_contact_sensor_{body}', ContactSensorCfg(
    #                 prim_path = "{ENV_REGEX_NS}/Robot/"+body,
    #                 filter_prim_paths_expr=["/World/ground"],
    #                 history_length=1, 
    #                 track_air_time=False, 
#                 force_threshold=1.0, 
    #                 debug_vis=False
    #             )         
    #         )

# NUM_OBJ_ENVS = 2048

# NUM_OBJ_ENVS=2
# @configclass

@configclass
class TrackWithObjectCotrainingSceneCfg(TrackWithObjectSceneCfg):
    table: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Table",
        spawn=CustomMultiAssetSpawnerCfg(
            assets_cfg=[sim_utils.UsdFileCfg(
                usd_path=f"{ASSET_DIR}/objects/table/table.usd",
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    kinematic_enabled=True, 
                    disable_gravity=True,
                    enable_gyroscopic_forces=True,
                    solver_position_iteration_count=8,
                    solver_velocity_iteration_count=0,
                    sleep_threshold=0.005,
                    stabilization_threshold=0.0025,
                    max_depenetration_velocity=1000.0,
                ),
                mass_props=sim_utils.MassPropertiesCfg(density=100.0),
                activate_contact_sensors=True,
            )],
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.,0.,-10.0),
            # rot=(0.707, 0., 0.707, 0)
        )
    )
    
    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Object",
        spawn=CustomMultiAssetSpawnerCfg(
            assets_cfg=[],
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.,0.,-10.),
            # rot=(0.707, 0., 0.707, 0)
        )
    )
        
    # def assign_objects(self, obj_list):
    #     self.object.spawn.obj_list = obj_list    
    #     env_indices = "|".join(str(i) for i in range(NUM_OBJ_ENVS))
    #     _obj_env_regex = rf"/World/envs/env_({env_indices})"
    #     self.object.prim_path = f"{_obj_env_regex}/Object"
    #     self.table.prim_path  = f"{_obj_env_regex}/Table"
    #     self.object_contact_forces.prim_path = f"{_obj_env_regex}/Object"

    # def set_self_collision_sensor(self, contact_body_names):
    #     # 1) 로봇 self-collision은 전체 env 기준으로 부모가 생성
    #     super().set_self_collision_sensor(contact_body_names)

    #     env_indices = "|".join(str(i) for i in range(NUM_OBJ_ENVS))
    #     _obj_env_regex = rf"/World/envs/env_({env_indices})"
        
    #     # 2) external collision sensor는 object가 있는 env에만 "존재"하도록 생성
    #     obj_tbl_filters = [
    #         f"{_obj_env_regex}/Table",
    #         f"{_obj_env_regex}/Object",
    #     ]

    #     for contact_body in contact_body_names:
    #         setattr(
    #             self,
    #             f"external_collision_sensor_{contact_body}",
    #             ContactSensorCfg(
    #                 # 핵심: prim_path 자체를 제한 env regex로
    #                 prim_path=f"{_obj_env_regex}/Robot/{contact_body}",
    #                 filter_prim_paths_expr=obj_tbl_filters,
    #                 history_length=1,
    #                 track_air_time=False,
    #                 force_threshold=1.0,
    #                 debug_vis=False,
    #             ),
    #         )

@configclass
class TrackWithObjectEventCfg(TrackEventCfg):
    physics_material_obj = EventTerm(
        # func=mdp.randomize_rigid_body_material,
        func=mdp.randomize_object_material_and_log,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object", body_names=".*"),
            "static_friction_range": (0.4, 1.0),
            "dynamic_friction_range": (0.3, 0.9),
            "restitution_range": (0.05, 0.5),
            "num_buckets": 256,
            "make_consistent": True
        },
    )
    
    physics_material_table = EventTerm(
        # func=mdp.randomize_rigid_body_material,
        func=mdp.randomize_object_material_and_log,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("table", body_names=".*"),
            "static_friction_range": (0.4, 1.0),
            "dynamic_friction_range": (0.3, 0.9),
            "restitution_range": (0.05, 0.5),
            "num_buckets": 256,
            "make_consistent": True
        },
    )
    
    reset_object_rigid_body_mass = EventTerm(
        # func=mdp.randomize_rigid_body_mass,
        func=mdp.randomize_object_mass_and_log,
        mode="startup", # TODO interval?
        # mode="interval", # TODO only on reset?
        # interval_range_s=(400., 400.),
        # is_global_time=True,
        params={
            "asset_cfg": SceneEntityCfg("object"),
            # "mass_distribution_params": (0.7, 8.0),
            # "mass_distribution_params": (0.5, 2.5),
            "mass_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    
    # push_robot = EventTerm(
    #     func=mdp.push_by_setting_velocity,
    #     mode="interval",
    #     interval_range_s=(1.0, 3.0),
    #     params={"velocity_range": VELOCITY_RANGE,}
    #             # "command_name": "motion"},
    # )
    
    def __post_init__(self):
        del self.push_robot # !!!!
    
@configclass
class TrackContCommandCfg:
    """Command specifications for the MDP."""

    motion = mdp.ObjectMotionCommandContinuousCfg(
        asset_name="robot",
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=True,
        pose_range_gentraj=POSE_RANGE_GENTRAJ, # only applied when using synthetic trajectory
        velocity_range_gentraj=VELOCITY_RANGE,
        object_pose_range=OBJECT_POSE_RANGE,
        object_velocity_range=OBJECT_VELOCITY_RANGE,
        joint_position_range_gentraj=JOINT_POSITION_RANGE,
        pose_range= { # only applied for non-object motions
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        }, 
        velocity_range={
            "x": (-0.5, 0.5),
            "y": (-0.5, 0.5),
            "z": (-0.2, 0.2),
            "roll": (-0.52, 0.52),
            "pitch": (-0.52, 0.52),
            "yaw": (-0.78, 0.78),
        },
        joint_position_range=(-0.1, 0.1),
        # pose_range={},
        # velocity_range={},
        # object_pose_range={},
        # object_velocity_range={},
        # joint_position_range=(0.,0.),
        max_clip_seconds=10.
    )

@configclass
class TrackWithObjectRewardCfg(TrackRewardCfg):
    # TODO
    # motion_body_pos = RewTerm(
    #     func=mdp.motion_relative_body_position_error_exp,
    #     weight=1.0,
    #     params={"command_name": "motion", "std": 0.3, "extra": True},
    # )
    motion_body_pos_extra = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        # weight=2.0,
        weight=1.0,
        params={"command_name": "motion", "std": 0.1, "extra": True},
    )
    
    motion_body_ori_extra = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=1.0, # 1.0
        params={"command_name": "motion", "std": 0.4, "extra": True}, # std 0.4
    )
    motion_body_lin_vel_extra = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp,
        weight=1.0, # 1.0
        params={"command_name": "motion", "std": 1.0, "extra": True}, # std 1.0
    )
    motion_body_ang_vel_extra = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=1.0, # 1.0
        params={"command_name": "motion", "std": 3.14, "extra": True}, # std 3.14
    )
    
    motion_joint_pos_extra = RewTerm(
        func=mdp.motion_joint_pos_error_exp,
        weight=0.2, # 0.2
        params={"command_name": "motion", "std": 0.52, "extra": True}
    )
    
    motion_joint_vel_extra = RewTerm(
        func=mdp.motion_joint_vel_error_exp,
        weight=0.2, # 0.2
        params={"command_name": "motion", "std": 3.14, "extra": True}
    )
    
    # object_total = RewTerm(
    #     func=mdp.object_total,
    #     weight=10.,
    #     params={"command_name":"motion", "std_list":[0.5, 1.25, 1.25]}
    # )
    # object_pose = RewTerm(
    #     func=mdp.object_surface_position_error_exp,
    #     weight=4.,
    #     # params={"command_name": "motion", "std": 1.0},
    #     params={"command_name": "motion", "std": 0.3},
    # )
    
    object_pose_when_contact = RewTerm(
        func=mdp.object_surface_position_error_exp_when_aligned,
        weight=1.,
        # params={"command_name": "motion", "std": 1.0},
        params={"command_name": "motion", "std": 1.0},
    )
    
    contact = RewTerm(
        func=mdp.object_contact,
        weight=1.,
        params={"command_name": "motion", 
                "std": 0.3,}
    )
    
    contact_dist = RewTerm(
        func=mdp.motion_relative_contact_dist_error_exp,
        weight=1.0,
        params={"command_name": "motion", 
                "std": 0.5,}
    )

    contact_force_penalty = RewTerm(
        func=mdp.object_contact_forces,
        weight=-0.1,
        params={"command_name": "motion", }
    )
    
    object_acceleration = RewTerm(
        func=mdp.body_lin_acc_l2,
        weight=-1e-4,
        params={"asset_cfg": SceneEntityCfg("object")}
    )
    
    lost_contact = RewTerm(
        func=mdp.lost_contact,
        weight=-0.05,
        params={"command_name": "motion"}
    )

    bad_contact = RewTerm(
        func=mdp.bad_contact,
        weight=-0.0,
        params={"command_name": "motion"}
    )

@configclass
class TrakcWithOnlyObjectRewardCfg:
    alive = RewTerm(
        func=mdp.is_alive,
        weight=5.0
    )
    
    object_pose = RewTerm(
        func=mdp.object_surface_position_error_exp_when_contact,
        weight=1.,
        # params={"command_name": "motion", "std": 1.0},
        params={"command_name": "motion", "std": 1.0},
    )
    
    contact_dist = RewTerm(
        func=mdp.contact_dist,
        weight=1.0,
        params={"command_name": "motion", 
                "std": 0.5,}
    )

    contact_force_penalty = RewTerm(
        func=mdp.object_contact_forces,
        weight=-0.1,
        params={"command_name": "motion", }
    )
    
    object_acceleration = RewTerm(
        func=mdp.body_lin_acc_l2,
        weight=-1e-4,
        params={"asset_cfg": SceneEntityCfg("object")}
    )
    
    action_rate_l2 = RewTerm(func=mdp.processed_action_rate_l2, weight=-5e-2, params={"old":False})
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    feet_slip = RewTerm(func=mdp.feet_slip, weight=-0.1)
    
    joint_acc_l2 = RewTerm(func=mdp.joint_acc_l1, 
        weight=-5e-6, 
        params={"asset_cfg": SceneEntityCfg("robot")}
    )
    joint_vel_l2 = RewTerm(func=mdp.joint_vel_l1, 
        weight=-2e-3, 
        params={"asset_cfg": SceneEntityCfg("robot")}
    )


@configclass
class TrakcWithOnlyObjectPregraspRewardCfg:
    approach = RewTerm(
        func=mdp.pregrasp_far,
        weight=1.,
        params={"command_name": "motion",
                "threshold": 0.2}
    )

    pregrasp = RewTerm(
        func=mdp.pregrasp_near,
        weight=1.,
        params={"command_name": "motion",
                "k_pos": 100,
                "k_rot": 10,
                "threshold":0.2}
    )

    obj_pos = RewTerm(
        func=mdp.obj_pos,
        weight=0.5,
        params={"command_name": "motion",
                "k_pos": 100,}
    )

    obj_ori = RewTerm(
        func=mdp.obj_ori,
        weight=0.3,
        params={"command_name": "motion",
                "k_rot": 10,}
    )

    obj_lin_vel = RewTerm(
        func=mdp.obj_lin_vel,
        weight=0.05,
        params={"command_name": "motion",
                "k_lin_vel": 0.1,}
    )

    obj_ang_vel = RewTerm(
        func=mdp.obj_ang_vel,
        weight=0.05,
        params={"command_name": "motion",
                "k_ang_vel": 0.1,}
    )

    contact = RewTerm(
        func=mdp.contact_rew,
        weight=0.1,
        params={"command_name": "motion"}
    )

    feet_slip = RewTerm(func=mdp.feet_slip, weight=-0.03)

    power = RewTerm(func=mdp.dof_power, weight=1., params={"asset_cfg": SceneEntityCfg("robot"),
                                                               "command_name": "motion",
                                                               "weight": 0.00005})

    # contact_force_penalty = RewTerm(
    #     func=mdp.object_contact_forces,
    #     weight=-0.1,
    #     params={"command_name": "motion", }
    # )
    
    # object_acceleration = RewTerm(
    #     func=mdp.body_lin_acc_l2,
    #     weight=-1e-4,
    #     params={"asset_cfg": SceneEntityCfg("object")}
    # )
    
    # action_rate_l2 = RewTerm(func=mdp.processed_action_rate_l2, weight=-5e-2, params={"old":False})
    # joint_limit = RewTerm(
    #     func=mdp.joint_pos_limits,
    #     weight=-10.0,
    #     params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    # )
    # feet_slip = RewTerm(func=mdp.feet_slip, weight=-0.1)
    
    # joint_acc_l2 = RewTerm(func=mdp.joint_acc_l1, 
    #     weight=-5e-6, 
    #     params={"asset_cfg": SceneEntityCfg("robot")}
    # )
    # joint_vel_l2 = RewTerm(func=mdp.joint_vel_l1, 
    #     weight=-2e-3, 
    #     params={"asset_cfg": SceneEntityCfg("robot")}
    # )

@configclass
class TrackWithObjectTerminationCfg(TrackTerminationCfg):
    # TODO
    body_pos = DoneTerm(
        func=mdp.bad_motion_body_pos,
        params={
            "command_name": "motion",
            # "fixed_threshold": 0.4,
            "fixed_threshold": 0.4,
            "all": True
            # "min_step": 50,
        },
    )

    # bad_object_pos = DoneTerm(
    #     func=mdp.bad_object_pos,
    #     params={
    #         "command_name": "motion",
    #         "fixed_threshold": 0.15,
    #         # "threshold": 0.15,
    #         # "min_step": 50,
    #     },
    # )
    
    bad_object_pos = DoneTerm(
        func=mdp.bad_object_pos_xyz,
        params={
            "command_name": "motion",
            "fixed_threshold": [0.15, 0.15, 0.05],
            "norm_threshold": 0.,
        }
    )
    
    # bad_joint_vel = DoneTerm(
    #     func=mdp.joint_vel_out_of_limit,
    #     # params={
    #     #     "max_velocity": 100.,
    #     # }
    # )
    
    bad_joint_vel = DoneTerm(
        func=mdp.joint_vel_out_of_manual_limit,
        params={
            "max_velocity": 100.,
        }
    )
    
    bad_object_lin_vel = DoneTerm(
        func=mdp.root_lin_vel_over_threshold,
        params={
            "threshold": 50.,
        }
    )
    
    bad_object_ang_vel = DoneTerm(
        func=mdp.root_ang_vel_over_threshold,
        params={
            "threshold": 100.,
        }
    )

    # contact_lost = DoneTerm(
    #     func=mdp.contact_lost,
    #     params={
    #         "command_name": "motion",
    #         "threshold": 50
    #     },
    # )
    
    # def __post_init__(self):
    #     del self.time_out
        # del self.body_pos
        # del self.bad_object_pos
        ## DEBUG!!!!!!
    



@configclass
class TrackWithObjectNewCmdEnvCfg(TrackEnvCfg):
    scene = TrackWithObjectSceneCfg(num_envs=4096, env_spacing=2.5, replicate_physics=False)
    events = TrackWithObjectEventCfg()
    rewards = TrackWithObjectRewardCfg()
    observations = TrackWithObjObservationCfg()
    terminations = TrackWithObjectTerminationCfg()
    commands = TrackContCommandCfg()
    # viewer = FrontViewerCfg()
    # viewer = TopViewerCfg()
    viewer = FrontObjectViewerCfg().replace(asset_name="object") # # DEBUG!!!!!!
    # viewer = TopViewerCfg()
     
    # def __post_init__(self):
        # self.sim.physx=PhysxCfg(
        #     # bounce_threshold_velocity=0.2,
        #     # gpu_max_rigid_contact_count=2**25,
        #     gpu_max_rigid_patch_count=2**23,
        # )