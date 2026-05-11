import torch
def mirror_g1_rhand_action(gid, action) -> torch.Tensor:
    # negative indexes
    assert gid == 2
    mirror_ids = [1,2,3,4,5,6]
    action_m = action.clone()
    action_m[..., mirror_ids] = -action_m[..., mirror_ids]
    return action_m

def mirror_proprio(obs):
    assert "proprio_rhand" in obs
    return {"proprio_rhand": obs["proprio_rhand"]}  # placeholder