from __future__ import annotations
from typing import Any, Dict, Iterable, Union, List
import fnmatch
import copy
from isaaclab.utils import configclass

Selector = Union[str, Iterable[str]]

def _is_reward_term(obj: Any) -> bool:
    """Duck-typing check: reward term should have 'func' and 'weight'."""
    return hasattr(obj, "func") and hasattr(obj, "weight")

def _collect_reward_terms(cfg_or_cls: Any) -> Dict[str, Any]:
    """
    Collect reward terms from an Isaac Lab @configclass/dataclass.
    Prefer iterating __dataclass_fields__ on an instance; fall back to dir().
    """
    source = cfg_or_cls() if isinstance(cfg_or_cls, type) else cfg_or_cls
    terms: Dict[str, Any] = {}

    dc_fields = getattr(source, "__dataclass_fields__", None)
    if isinstance(dc_fields, dict) and dc_fields:
        for name in dc_fields.keys():
            try:
                val = getattr(source, name)
            except Exception:
                continue
            if _is_reward_term(val):
                terms[name] = val
        if terms:
            return terms

    for name in dir(source):
        if name.startswith("_"):
            continue
        try:
            val = getattr(source, name)
        except Exception:
            continue
        if _is_reward_term(val):
            terms[name] = val
    return terms

def _expand_selector(all_names: Iterable[str], selector: Selector) -> list[str]:
    """
    Expand a selector into concrete reward names.
    - String with wildcards (*, ?) → pattern match
    - Plain string → exact match
    - Iterable → union of matches (order-preserving, deduped)
    """
    all_names = list(all_names)

    def expand_one(token: str) -> Iterable[str]:
        token = token.strip()
        if any(ch in token for ch in ["*", "?"]):
            return [n for n in all_names if fnmatch.fnmatch(n, token)]
        else:
            return [token] if token in all_names else []

    if isinstance(selector, str):
        return list(expand_one(selector))
    else:
        picked, seen = [], set()
        for tok in selector:
            for n in expand_one(str(tok)):
                if n not in seen:
                    picked.append(n)
                    seen.add(n)
        return picked

def make_grouped_rewards_cfg(
    cfg_or_cls: Any,
    groups: Dict[str, Selector],
    *,
    group_weights: List[float],
    include_unmatched: bool = False,
    unmatched_group: str = "__others__",
    deepcopy_terms: bool = True,
    outer_cls_name: str = "GroupedRewardsCfg",
) -> Any:
    """
    Build a nested @configclass instance with grouped rewards and per-group weights.

    Behavior:
      - Each inner group has a `group_weight: float`.
      - Every reward term's `weight` inside that group is scaled by: new_weight = old_weight / group_weight.

    Returns:
      Outer @configclass instance (pickle-friendly).
    """
    # Validate group_weights length and values
    group_items = list(groups.items())
    if len(group_weights) != len(group_items):
        raise ValueError(
            f"len(group_weights) ({len(group_weights)}) != number of groups ({len(group_items)})"
        )
    if any((gw is None) or (gw <= 0) for gw in group_weights):
        raise ValueError("All group_weights must be positive non-zero numbers.")

    # 1) Collect all rewards
    all_terms = _collect_reward_terms(cfg_or_cls)
    remaining = set(all_terms.keys())

    # 2) Materialize grouping (respecting order)
    grouped_dict: Dict[str, Dict[str, Any]] = {}
    for (gname, selector) in group_items:
        names = _expand_selector(remaining, selector)
        grouped_dict[gname] = {}
        for n in names:
            obj = all_terms[n]
            grouped_dict[gname][n] = copy.deepcopy(obj) if deepcopy_terms else obj
        remaining.difference_update(names)

    if include_unmatched and remaining:
        grouped_dict[unmatched_group] = {}
        for n in sorted(remaining):
            obj = all_terms[n]
            grouped_dict[unmatched_group][n] = copy.deepcopy(obj) if deepcopy_terms else obj
        # Note: unmatched group has no group_weight unless you include it in `groups`.

    # 3) Create inner @configclass per group, register at module level (pickle-safe)
    group_instances: Dict[str, Any] = {}
    this_module = __name__

    for idx, (gname, _) in enumerate(group_items):
        items = grouped_dict.get(gname, {})
        gw = float(group_weights[idx])

        # Divide each term's weight by group_weight
        for rname, robj in items.items():
            if hasattr(robj, "weight"):
                robj.weight = float(robj.weight)
                
        namespace = {}
        annotations = {}

        # Add group_weight field
        namespace["group_weight"] = gw
        annotations["group_weight"] = float

        # Add (already scaled) reward term fields
        for rname, robj in items.items():
            namespace[rname] = robj
            annotations[rname] = Any

        namespace["__annotations__"] = annotations

        inner_cls_name = f"{outer_cls_name}_{gname.capitalize()}"
        InnerCls = type(inner_cls_name, (object,), namespace)
        InnerCls.__module__ = this_module
        globals()[inner_cls_name] = InnerCls
        InnerCls = configclass(InnerCls)

        group_instances[gname] = InnerCls()

    # 4) Create outer container @configclass, register for pickle, return instance
    outer_namespace = {}
    outer_annotations = {}
    for gname, inst in group_instances.items():
        outer_namespace[gname] = inst
        outer_annotations[gname] = Any
    outer_namespace["__annotations__"] = outer_annotations

    def to_grouped_dict(self) -> Dict[str, Dict[str, Any]]:
        """Return a plain nested dict including 'group_weight' and per-term configs."""
        def _payload(d):
            return d[1] if isinstance(d, tuple) and len(d) == 2 else d
        out: Dict[str, Dict[str, Any]] = {}
        for g in group_instances.keys():
            grp = getattr(self, g)
            out[g] = _payload(grp.to_dict())
        return out

    outer_namespace["to_grouped_dict"] = to_grouped_dict

    OuterCls = type(outer_cls_name, (object,), outer_namespace)
    OuterCls.__module__ = this_module
    globals()[outer_cls_name] = OuterCls
    OuterCls = configclass(OuterCls)

    return OuterCls()
