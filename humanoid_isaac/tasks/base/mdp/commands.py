
from __future__ import annotations

import torch
from isaaclab.managers import CommandTermCfg, CommandTerm
from isaaclab.utils.configclass import configclass
from isaaclab.markers import VisualizationMarkersCfg, SPHERE_MARKER_CFG
from isaaclab.markers import VisualizationMarkers
from isaaclab.assets import RigidObject
from isaaclab.envs import ManagerBasedEnv
from collections.abc import Sequence
from isaaclab.utils.math import compute_pose_error, quat_from_euler_xyz, quat_unique



class ObjectPoseCommand(CommandTerm):
    """Goal pose command for an object in WORLD frame.

    command: (num_envs, 6) = [x, y, z, roll, pitch, yaw] in world frame
    metrics:
        - pos_error
        - rot_error
    """

    cfg: ObjectPoseCommandCfg

    def __init__(self, cfg: ObjectPoseCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        # object articulation in the scene
        self.object: RigidObject = env.scene[cfg.asset_name]

        # world-frame goal pose buffers
        self.goal_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.goal_rpy_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.goal_quat_w = torch.zeros(self.num_envs, 4, device=self.device)
        self.goal_quat_w[:, 0] = 1.0  # identity quaternion as default

        # metrics
        self.metrics["pos_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["rot_error"] = torch.zeros(self.num_envs, device=self.device)
        
        # selected dimensions of the command
        self.command_dims = [i for i, dim in enumerate(['x', 'y', 'z', 'r', 'p', 'y']) if dim in cfg.command_dims]

    def __str__(self) -> str:
        msg = "ObjectPoseCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        msg += (
            f"\tRanges: "
            f"x={self.cfg.ranges.pos_x}, y={self.cfg.ranges.pos_y}, z={self.cfg.ranges.pos_z}, "
            f"roll={self.cfg.ranges.roll}, pitch={self.cfg.ranges.pitch}, yaw={self.cfg.ranges.yaw}\n"
        )
        return msg

    # -----------------
    # Properties
    # -----------------
    @property
    def command(self) -> torch.Tensor:
        """World-frame pose: [x, y, z, roll, pitch, yaw]. Shape: (num_envs, 6)."""
        return torch.cat([self.goal_pos_w-self._env.scene.env_origins, 
                          self.goal_rpy_w], dim=-1)[:, self.command_dims]

    # -----------------
    # CommandTerm hooks
    # -----------------
    def _resample_command(self, env_ids: Sequence[int]):
        """Sample new world-frame goal poses (pos + rpy) for given env_ids."""
        n = len(env_ids)

        # position
        r = torch.empty(n, device=self.device)
        self.goal_pos_w[env_ids, 0] = r.uniform_(*self.cfg.ranges.pos_x)
        self.goal_pos_w[env_ids, 1] = r.uniform_(*self.cfg.ranges.pos_y)
        self.goal_pos_w[env_ids, 2] = r.uniform_(*self.cfg.ranges.pos_z)
        self.goal_pos_w[env_ids] += self._env.scene.env_origins[env_ids]
        # roll, pitch, yaw
        r_roll = torch.empty(n, device=self.device)
        r_pitch = torch.empty(n, device=self.device)
        r_yaw = torch.empty(n, device=self.device)

        self.goal_rpy_w[env_ids, 0] = r_roll.uniform_(*self.cfg.ranges.roll)
        self.goal_rpy_w[env_ids, 1] = r_pitch.uniform_(*self.cfg.ranges.pitch)
        self.goal_rpy_w[env_ids, 2] = r_yaw.uniform_(*self.cfg.ranges.yaw)

        # convert rpy → quaternion (w, x, y, z)
        quat = quat_from_euler_xyz(
            self.goal_rpy_w[env_ids, 0],
            self.goal_rpy_w[env_ids, 1],
            self.goal_rpy_w[env_ids, 2],
        )
        self.goal_quat_w[env_ids] = quat_unique(quat)

    def _update_command(self):
        """No transform needed: command is already in world frame."""
        pass

    def _update_metrics(self):
        """Compute pose error between object root pose and goal pose in world frame."""
        obj_pos_w = self.object.data.root_pos_w[:, :3]
        obj_quat_w = self.object.data.root_quat_w

        pos_error, rot_error = compute_pose_error(
            self.goal_pos_w,
            self.goal_quat_w,
            obj_pos_w,
            obj_quat_w,
        )
        self.metrics["pos_error"] = torch.norm(pos_error, dim=-1)
        self.metrics["rot_error"] = torch.norm(rot_error, dim=-1)

    # -----------------
    # Debug visualization
    # -----------------
    def _set_debug_vis_impl(self, debug_vis: bool):
        """Create and show/hide a frame marker at the goal pose."""
        if debug_vis:
            if not hasattr(self, "goal_visualizer"):
                self.goal_visualizer = VisualizationMarkers(self.cfg.goal_visualizer_cfg)
            self.goal_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_visualizer"):
                self.goal_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        """Update frame marker to match goal pose."""
        if not hasattr(self, "goal_visualizer"):
            return

        self.goal_visualizer.visualize(
            translations=self.goal_pos_w,
            orientations=self.goal_quat_w,
        )
        

@configclass
class ObjectPoseCommandCfg(CommandTermCfg):
    """Configuration for ObjectPoseCommand.

    Samples a full pose (position + rpy) for an object in WORLD frame
    and visualizes it with a frame marker.
    """

    # name of the object articulation in env.scene
    class_type: type = ObjectPoseCommand
    
    asset_name: str = "object"

    @configclass
    class Ranges:
        """World-frame randomization ranges for object pose."""
        # position ranges (world)
        pos_x: tuple[float, float] = (-1.0, 1.0)
        pos_y: tuple[float, float] = (-1.0, 1.0)
        pos_z: tuple[float, float] = (0.5, 1.5)

        # orientation ranges (radians, world)
        roll: tuple[float, float] = (-3.14, 3.14)
        pitch: tuple[float, float] = (-3.14, 3.14)
        yaw: tuple[float, float] = (-3.14, 3.14)

    # ranges for position/orientation randomization
    ranges: Ranges = Ranges()
    
    # dimensions of the command to use (subset of ['x','y','z','r','p','y'])
    command_dims : list[str] = ['x', 'y', 'z', 'r', 'p', 'y']

    # use frame marker for debug vis, reuse FRAME_MARKER_CFG markers
    goal_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/World/Visuals/ObjectGoalFrame",
        markers=SPHERE_MARKER_CFG.markers,
    )
    
    def __post_init__(self):
        self.goal_visualizer_cfg.markers["sphere"].radius = 0.02
