from __future__ import annotations
import torch
from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse
from humanoid_isaac.isaac_utils.maths import my_quat_rotate, quat_to_tan_norm, convert_quat, quat_mul, quat_apply

def dof_pos_heading(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """
    Privileged observations in the **base heading frame**.
    - dof_pos      : (Nb-1)*3        # all bodies EXCEPT base; (p_body - p_base) in heading frame
    """

    asset: Articulation = env.scene[asset_cfg.name]
    B = env.num_envs
    Nb = len(asset.body_names)
    base_id = env._base_id
    body_pos_w      = asset.data.body_pos_w
    root_pos_w      = asset.data.body_pos_w[:, base_id, :].clone()    

    keep = (torch.arange(Nb, device=env.device) != base_id)
    p_rel_w = body_pos_w[:, keep, :] - root_pos_w.view(B, 1, 3)                 # [B, Nb-1, 3]
    pos_h_flat = my_quat_rotate(                                                 # xyzw rotate
        env.heading_inv_xy.unsqueeze(1).expand(B, keep.sum(), 4).reshape(-1, 4),
        p_rel_w.reshape(-1, 3)
    )  # [B*(Nb-1), 3]
    dof_pos = pos_h_flat.view(B, -1)                                             # [B, (Nb-1)*3]
    return dof_pos

def dof_rot_heading(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """
    Privileged observations in the **base heading frame**.
    - dof_pos      : (Nb-1)*3        # all bodies EXCEPT base; (p_body - p_base) in heading frame
    """
    asset: Articulation = env.scene[asset_cfg.name]
    B = env.num_envs
    body_quat_w_xy  = asset.data.body_quat_w
    
    h_inv_w_all = convert_quat(env.heading_inv_xy_all.reshape(-1, 4), to="wxyz")     # [B*Nb, 4] (wxyz)
    q_body_w    = convert_quat(body_quat_w_xy.reshape(-1, 4), to="wxyz")         # [B*Nb, 4] (wxyz)
    q_local_w   = quat_mul(h_inv_w_all, q_body_w)                                # [B*Nb, 4] (wxyz)
    q_local_xy  = convert_quat(q_local_w, to="xyzw")                              # [B*Nb, 4] (xyzw)
    rot_tan_flat = quat_to_tan_norm(q_local_xy)                                  # [B*Nb, 6]
    dof_rot = rot_tan_flat.view(B, -1)                                           # [B, Nb*6]
    return dof_rot

def dof_lin_vel_heading(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """
    Privileged observations in the **base heading frame**.
    - dof_lin_vel      : Nb*3        # all bodies EXCEPT base; (p_body - p_base) in heading frame
    """
    asset: Articulation = env.scene[asset_cfg.name]
    B = env.num_envs

    body_lin_vel_w  = asset.data.body_lin_vel_w    # [B, Nb, 3]

    lin_h_flat = my_quat_rotate(
        env.heading_inv_xy_all.reshape(-1, 4), body_lin_vel_w.reshape(-1, 3)
    )  # [B*Nb, 3]
    dof_lin_vel = lin_h_flat.view(B, -1)    
    return dof_lin_vel

def dof_ang_vel_heading(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """
    Privileged observations in the **base heading frame**.
    - dof_pos      : (Nb-1)*3        # all bodies EXCEPT base; (p_body - p_base) in heading frame
    """
    asset: Articulation = env.scene[asset_cfg.name]
    B = env.num_envs
    body_ang_vel_w = asset.data.body_ang_vel_w
    
    # 4) dof_ang_vel: ALL bodies; rotate world ang vel by inv(heading) → heading frame
    ang_h_flat = my_quat_rotate(
        env.heading_inv_xy_all.reshape(-1, 4), body_ang_vel_w.reshape(-1, 3)
    )  # [B*Nb, 3]
    dof_ang_vel = ang_h_flat.view(B, -1)    
    return dof_ang_vel

def base_height(
    env: ManagerBasedEnv,
    base_name : str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    asset: Articulation = env.scene[asset_cfg.name]
    base_id = asset.find_bodies(base_name)[0][0]
    
    body_pos_w      = asset.data.body_pos_w
    root_pos_w      = body_pos_w[:, base_id, :].clone()
    base_height     = root_pos_w[:, 2:3]
    return base_height

# TODO if this is not used elsewhere, move this to rewards                                    # [N_env, 1]
def extended_pos(
    env: ManagerBasedEnv,
    parent: str,
    offset: list[float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    parent_id = asset.find_bodies(parent, preserve_order=True)[0][0]

    body_pos_w  = asset.data.body_pos_w[:, parent_id, :]    # [N_env, 3]
    body_quat_w = asset.data.body_quat_w[:, parent_id, :]   # [N_env, 4]

    device = body_pos_w.device
    N = body_pos_w.shape[0]

    offset = torch.tensor(offset, device=device).unsqueeze(0).expand(N, -1)     # [N_env, 3]

    return body_pos_w + quat_apply(body_quat_w, offset) - env.scene._default_env_origins # [N_env, 3] 

def link_pos_w(
    env: ManagerBasedEnv,
    body_names: str | list[str],
    body_group_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """The flattened link positions of the asset w.r.t the env.scene.origin.

    Note: Only the bodies configured in :attr:`asset_cfg.body_ids` will have their poses returned.

    Args:
        env: The environment.
        body_names: The name or list of names of the bodies whose positions are to be returned.
        body_group_name: The name of the body group to which the bodies belong.
        asset_cfg: The SceneEntity associated with this observation.

    Returns:
        The positions of bodies in articulation [num_env, 3 * num_bodies]. Position order is [x,y,z].
        Output is stacked horizontally per body.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]

    # find body ids
    if not hasattr(env, '_link_id_'+body_group_name):
        setattr(env, '_link_id_'+body_group_name, asset.find_bodies(
            body_names,
            preserve_order=True,
        )[0])
    # access the body poses in world frame
    body_id = getattr(env, '_link_id_'+body_group_name)
    # need to check whether body_pos_w already subtracts env origin
    return (asset.data.body_pos_w[:, body_id, :] - env.scene.env_origins[:, None, :].expand(-1, len(body_id), -1)).reshape(
                env.num_envs,
                -1,
            )

def body_pose_w(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """The flattened body poses of the asset w.r.t the env.scene.origin.

    Note: Only the bodies configured in :attr:`asset_cfg.body_ids` will have their poses returned.

    Args:
        env: The environment.
        asset_cfg: The SceneEntity associated with this observation.

    Returns:
        The poses of bodies in articulation [num_env, 7 * num_bodies]. Pose order is [x,y,z,qw,qx,qy,qz].
        Output is stacked horizontally per body.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]

    # access the body poses in world frame
    pose = asset.data.body_pose_w[:, asset_cfg.body_ids, :7].clone()
    pose[..., :3] = pose[..., :3] - env.scene.env_origins.unsqueeze(1)
    return pose.reshape(env.num_envs, -1)

def body_twist_w(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """The flattened body poses of the asset w.r.t the env.scene.origin.

    Note: Only the bodies configured in :attr:`asset_cfg.body_ids` will have their poses returned.

    Args:
        env: The environment.
        asset_cfg: The SceneEntity associated with this observation.

    Returns:
        The poses of bodies in articulation [num_env, 7 * num_bodies]. Pose order is [x,y,z,qw,qx,qy,qz].
        Output is stacked horizontally per body.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]

    # access the body poses in world frame
    lin_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids]
    ang_vel = asset.data.body_ang_vel_w[:, asset_cfg.body_ids]
    return torch.cat([lin_vel, ang_vel], dim=-1).reshape(lin_vel.shape[0], -1)

def last_processed_action(env: ManagerBasedEnv, action_name: str | None = None, old=False, joint_ids=None) -> torch.Tensor:
    """The last input action to the environment.

    The name of the action term for which the action is required. If None, the
    entire action tensor is returned.
    """
    if old:
        if action_name is None:
            last_action = torch.cat([t.processed_actions for t in env.action_manager._terms.values()], dim=1)
        else:
            last_action = env.action_manager.get_term(action_name).processed_actions

    else:
        if action_name is None:
            last_action = env.action_manager.action
        else:
            last_action = env.action_manager.get_term(action_name).raw_actions

    if joint_ids is not None:
        last_action = last_action[:, joint_ids]

    return last_action


def last_processed_action_mirrored(env: ManagerBasedEnv, action_name: str | None = None, old=False, joint_ids=None, mirror_ids=None, permutation=None) -> torch.Tensor:
    assert mirror_ids is not None, "mirror_ids must be provided for mirrored action"
    assert permutation is not None, "permutation must be provided for mirrored action"
    """The last input action to the environment.

    The name of the action term for which the action is required. If None, the
    entire action tensor is returned.
    """
    if action_name is None:
        last_action = env.action_manager.action
    else:
        last_action = env.action_manager.get_term(action_name).raw_actions

    # mirror the action
    last_action_mirrored = last_action.clone()
    last_action_mirrored[:, mirror_ids] *= -1.0
    last_action_mirrored = last_action_mirrored[:, permutation]

    if joint_ids is not None:
        last_action_mirrored = last_action_mirrored[:, joint_ids]

    return last_action_mirrored