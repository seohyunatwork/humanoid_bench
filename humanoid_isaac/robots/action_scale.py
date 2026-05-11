from isaaclab.assets import ArticulationCfg

def get_action_scale(robot_cfg: ArticulationCfg, scale: float):
    action_scale = {}
    for a in robot_cfg.actuators.values():
        e = a.effort_limit_sim
        s = a.stiffness
        names = a.joint_names_expr
        if not isinstance(e, dict):
            e = {n: e for n in names}
        if not isinstance(s, dict):
            s = {n: s for n in names}
        for n in names:
            if n in e and n in s and s[n]:
                action_scale[n] = scale * e[n] / s[n]
    return action_scale
