# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import random
import re
from typing import TYPE_CHECKING

import carb
import isaacsim.core.utils.prims as prim_utils
import isaacsim.core.utils.stage as stage_utils
from isaacsim.core.utils.stage import get_current_stage
from pxr import Sdf, Usd

import isaaclab.sim as sim_utils
from isaaclab.sim.spawners.from_files import UsdFileCfg

from dataclasses import MISSING
from isaaclab.sim.spawners.spawner_cfg import DeformableObjectSpawnerCfg, RigidObjectSpawnerCfg, SpawnerCfg
from isaaclab.utils import configclass

def custom_spawn_multi_asset(
    prim_path: str,
    cfg: CustomMultiAssetSpawnerCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    clone_in_fabric: bool = False,
    replicate_physics: bool = False,
) -> Usd.Prim:
    """Spawn assets sequentially, then fill remaining with dummy sequentially.

    - No probabilistic dummy insertion.
    - Let N = number of spawn targets (resolved prim paths).
    - Let Ndummy = floor(N * cfg.dummy_ratio) clamped to [0, N]
    - First spawn (N - Ndummy) as real assets (round-robin over cfg.assets_cfg)
    - Then spawn Ndummy as dummy.
    - Dummy translation is forced to (0., 0., -10.)
    """
    stage = get_current_stage()

    root_path, asset_path = prim_path.rsplit("/", 1)

    # check if input is a regex expression
    is_regex_expression = re.match(r"^[a-zA-Z0-9/_]+$", root_path) is None

    # resolve matching prims for source prim path expression
    if is_regex_expression and root_path != "":
        source_prim_paths = sim_utils.find_matching_prim_paths(root_path)
        if len(source_prim_paths) == 0:
            raise RuntimeError(
                f"Unable to find source prim path: '{root_path}'. Please create the prim before spawning."
            )
    else:
        source_prim_paths = [root_path]

    # resolve prim paths for spawning and cloning
    prim_paths = [f"{source_prim_path}/{asset_path}" for source_prim_path in source_prim_paths]
    n_targets = len(prim_paths)

    # sanity checks
    if n_targets == 0:
        raise RuntimeError("No spawn targets resolved from prim_path.")
    if cfg.dummy_ratio < 0.0 or cfg.dummy_ratio > 1.0:
        raise ValueError(f"dummy_ratio must be in [0, 1]. Got: {cfg.dummy_ratio}")

    use_mask = len(cfg.dummy_mask) > 0

    if use_mask:
        # mask 기반 계산
        expanded_mask = [
            cfg.dummy_mask[i % len(cfg.dummy_mask)]
            for i in range(n_targets)
        ]
        is_dummy = expanded_mask
    else:
        # 기존 ratio 로직
        if cfg.assets_cfg is None or len(cfg.assets_cfg) == 0:
            is_dummy = [True] * n_targets
        else:
            n_dummy = int(n_targets * cfg.dummy_ratio)
            is_dummy = [False] * (n_targets - n_dummy) + [True] * n_dummy

    n_real = sum(not d for d in is_dummy)

    # find a free prim path to hold all the template prims
    template_prim_path = stage_utils.get_next_free_path("/World/Template")
    prim_utils.create_prim(template_prim_path, "Scope")

    proto_asset_paths: list[str] = []
    
    # spawn proto prims for real assets
    if n_real > 0:
        for index, asset_cfg in enumerate(cfg.assets_cfg):
            # append semantic tags if specified
            if cfg.semantic_tags is not None:
                if asset_cfg.semantic_tags is None:
                    asset_cfg.semantic_tags = cfg.semantic_tags
                else:
                    asset_cfg.semantic_tags += cfg.semantic_tags

            # override settings for properties
            attr_names = ["mass_props", "rigid_props", "collision_props", "activate_contact_sensors", "deformable_props"]
            for attr_name in attr_names:
                attr_value = getattr(cfg, attr_name)
                if hasattr(asset_cfg, attr_name) and attr_value is not None:
                    setattr(asset_cfg, attr_name, attr_value)

            proto_prim_path = f"{template_prim_path}/Asset_{index:04d}"
            asset_cfg.func(
                proto_prim_path,
                asset_cfg,
                translation=translation,
                orientation=orientation,
                clone_in_fabric=clone_in_fabric,
                replicate_physics=replicate_physics,
            )
            proto_asset_paths.append(proto_prim_path)

    # spawn proto prim for dummy (forced translation)
    dummy_proto_path = f"{template_prim_path}/Dummy"
    dummy_translation = (0.0, 0.0, -10.0)

    dummy_cfg = cfg.dummy_spawner_cfg
    dummy_cfg.func(
        dummy_proto_path,
        dummy_cfg,
        translation=dummy_translation,
        orientation=orientation,
        clone_in_fabric=clone_in_fabric,
        replicate_physics=replicate_physics,
    )

    # clone specs into target prim paths:
    # first n_real -> real assets round-robin, then n_dummy -> dummy
    real_idx = 0

    with Sdf.ChangeBlock():
        for i, prim_path_i in enumerate(prim_paths):
            env_spec = Sdf.CreatePrimInLayer(stage.GetRootLayer(), prim_path_i)

            if is_dummy[i]:
                Sdf.CopySpec(
                    env_spec.layer,
                    Sdf.Path(dummy_proto_path),
                    env_spec.layer,
                    Sdf.Path(prim_path_i),
                )
            else:
                proto_path = proto_asset_paths[real_idx % len(proto_asset_paths)]
                real_idx += 1
                Sdf.CopySpec(
                    env_spec.layer,
                    Sdf.Path(proto_path),
                    env_spec.layer,
                    Sdf.Path(prim_path_i),
                )
    # with Sdf.ChangeBlock():
    #     # real assets first
    #     for i in range(n_real):
    #         prim_path_i = prim_paths[i]
    #         env_spec = Sdf.CreatePrimInLayer(stage.GetRootLayer(), prim_path_i)

    #         proto_path = proto_asset_paths[i % len(proto_asset_paths)]
    #         Sdf.CopySpec(env_spec.layer, Sdf.Path(proto_path), env_spec.layer, Sdf.Path(prim_path_i))

    #     # then dummy
    #     for i in range(n_real, n_real + n_dummy):
    #         prim_path_i = prim_paths[i]
    #         env_spec = Sdf.CreatePrimInLayer(stage.GetRootLayer(), prim_path_i)

    #         Sdf.CopySpec(env_spec.layer, Sdf.Path(dummy_proto_path), env_spec.layer, Sdf.Path(prim_path_i))

    # delete template prim after spawning
    prim_utils.delete_prim(template_prim_path)

    # inform Isaac Lab about multi-asset spawning (stage parsing optimization off)
    carb_settings_iface = carb.settings.get_settings()
    carb_settings_iface.set_bool("/isaaclab/spawn/multi_assets", True)

    return prim_utils.get_prim_at_path(prim_paths[0])

@configclass
class CustomMultiAssetSpawnerCfg(RigidObjectSpawnerCfg, DeformableObjectSpawnerCfg):
    """Configuration parameters for loading multiple assets from their individual configurations.

    Specifying values for any properties at the configuration level will override the settings of
    individual assets' configuration. For instance if the attribute
    :attr:`MultiAssetSpawnerCfg.mass_props` is specified, its value will overwrite the values of the
    mass properties in each configuration inside :attr:`assets_cfg` (wherever applicable).
    This is done to simplify configuring similar properties globally. By default, all properties are set to None.

    The following is an exception to the above:

    * :attr:`visible`: This parameter is ignored. Its value for the individual assets is used.
    * :attr:`semantic_tags`: If specified, it will be appended to each individual asset's semantic tags.

    """

    func = custom_spawn_multi_asset

    assets_cfg: list[SpawnerCfg] = MISSING
    """List of asset configurations to spawn."""

    dummy_ratio : float = 0.0
    
    dummy_mask : list = []
    
    dummy_spawner_cfg : RigidObjectSpawnerCfg = sim_utils.SphereCfg(
        visible=False,
        activate_contact_sensors=True,
        radius=1e-6,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            kinematic_enabled=False,
            disable_gravity=True,
            enable_gyroscopic_forces=False,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(
            collision_enabled=False
        )
    )
    
    