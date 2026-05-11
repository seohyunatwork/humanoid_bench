import re
import lxml
import lxml.etree as ET
from easydict import EasyDict as edict


def _to_regex(pat: str) -> str:
    if pat.startswith("^") or pat.endswith("$"):
        return pat
    return "^" + pat.replace("*", ".*") + "$"

def _resolve_names(all_names: list[str], patterns: list[str]) -> list[str]:
    regs = [re.compile(_to_regex(p)) for p in patterns]
    out = []
    seen = set()
    for name in all_names:
        if any(r.match(name) for r in regs):
            if name not in seen:
                out.append(name)
                seen.add(name)
    return out

def _resolve_indices(all_names: list[str], patterns: list[str]) -> list[int]:
    names = _resolve_names(all_names, patterns)
    return [all_names.index(n) for n in names]

def _add_xml_joints(xml_path: str, ignores: list[str]):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    joint_names = []
    def _add_xml_joint_recursive(xml_node):
        node_name = xml_node.attrib.get("name")
        all_joints = xml_node.findall("joint")
        for jn in all_joints:
            jn_name = jn.attrib.get("name")
            if jn_name in joint_names:
                continue
            joint_names.append(jn_name)
        for next_node in xml_node.findall("body"):
            _add_xml_joint_recursive(next_node)
    _add_xml_joint_recursive(root.find("worldbody").find("body"))
    for ignore_joint in ignores:
        if ignore_joint in joint_names:
            joint_names.remove(ignore_joint)
    
    return joint_names

def _parse_pattern(pattern: str, name: str):
    return re.match(pattern, name)