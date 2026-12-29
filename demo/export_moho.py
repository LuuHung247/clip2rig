"""Bake tracked 2D joints into an editable, bone-only Moho project."""

import argparse
from copy import deepcopy
from datetime import datetime
import json
from math import atan2, cos, hypot, pi, sin, tau
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile, is_zipfile


PROJECT_ENTRY = "Project.mohoproj"
# An empty project of Moho's own, made by tools/moho/make_template.py.
TEMPLATE = Path(__file__).resolve().parents[1] / "clip2rig" / "export" / "moho_template.json"
PARENT_JOINT = "pelvis"
MIN_LENGTH = 1e-6
# A bone tip may miss its target by this much, in Moho units (the picture is 2 high).
VERIFY_LIMIT = 1e-5


class MohoMismatch(AssertionError):
    """The written bones do not hold the motion they were made from."""


def hold_length(bone, tolerance):
    """A bone whose length never changes by more than tolerance (a share of it) keeps no
    scale keys. One that does change keeps them: with constant true lengths that is still
    the neck-to-head bone, which follows the measured middle of the head."""
    if max(abs(s - 1) for s in bone["anim_scale"]["val"]) < tolerance:
        bone["anim_scale"] = channel(bone["anim_scale"], [1.])


def read_project(path):
    if is_zipfile(path):
        with ZipFile(path) as archive:
            entry = next(name for name in archive.namelist() if name.lower() == PROJECT_ENTRY.lower())
            return json.loads(archive.read(entry))
    return json.loads(path.read_text(encoding="utf-8"))


def channel(template, values):
    interp = dict(template["interp"][0], im=0)
    return {
        "type": template["type"], "ref": False, "mute": False,
        "when": list(range(len(values))), "val": values, "interp": [interp] * len(values),
    }


def vec(x, y):
    return {"x": x, "y": y}


def uuid():
    return str(uuid4()).upper()


def rest_pose():
    # Symmetric arms and legs make frame 0 a convenient pose for artwork binding.
    return {
        "pelvis": (0., -.16), "neck": (0., .28), "nose": (0., .49),
        "right_shoulder": (-.15, .23), "right_elbow": (-.27, .19),
        "right_front_paw": (-.38, .15), "left_shoulder": (.15, .23),
        "left_elbow": (.27, .19), "left_front_paw": (.38, .15),
        "right_hip": (-.14, -.21), "right_knee": (-.20, -.40),
        "right_hind_paw": (-.24, -.59), "left_hip": (.14, -.21),
        "left_knee": (.20, -.40), "left_hind_paw": (.24, -.59),
    }


def source_poses(data):
    points = [joint for frame in data["frames"] for joint in frame["joints"].values()]
    min_x = min(point["x"] for point in points)
    max_x = max(point["x"] for point in points)
    min_y = min(point["y"] for point in points)
    max_y = max(point["y"] for point in points)
    center_x, center_y = (min_x + max_x) / 2, (min_y + max_y) / 2
    unit = min(1.45 / (max_y - min_y), 1.65 * data["width"] / data["height"] / (max_x - min_x))
    return [{
        name: ((point["x"] - center_x) * unit, (center_y - point["y"]) * unit)
        for name, point in frame["joints"].items()
    } for frame in data["frames"]]


# A bone that starts where another starts, not at its parent's end: the one to the middle of the head
# hangs on the bone to the face, so whoever turns "head" turns the head's drawing with it.
AT_BASE = {"head_center": "nose"}


def motion(data, setup_pose=None, source=None):
    # Each tuple identifies a bone by its tail joint. The zero-length root
    # supplies a single pelvis control at the top of the hierarchy.
    edges = [(None, PARENT_JOINT), *map(tuple, data["bones"])]
    bone_for_joint = {end: i for i, (_, end) in enumerate(edges)}
    parents = [-1] + [bone_for_joint[AT_BASE[end] if AT_BASE.get(end) in bone_for_joint else start]
                      for start, end in edges[1:]]
    if any(parent >= i for i, parent in enumerate(parents)):
        raise ValueError("Bones must be listed parent-first.")
    source = source_poses(data) if source is None else source
    poses = [rest_pose() if setup_pose is None else setup_pose, *source]
    lengths = [0.]
    for start, end in edges[1:]:
        lengths.append(hypot(poses[0][end][0] - poses[0][start][0], poses[0][end][1] - poses[0][start][1]))
    angles = [[] for _ in edges]
    scales = [[] for _ in edges]
    for pose in poses:
        world_angles = [0.]
        angles[0].append(0.)
        scales[0].append(1.)
        for i, (start, end) in enumerate(edges[1:], 1):
            base, tip = pose[start], pose[end]
            dx, dy = tip[0] - base[0], tip[1] - base[1]
            world_angle = atan2(dy, dx)
            parent = parents[i]
            local_angle = world_angle - world_angles[parent]
            if angles[i]:
                previous = angles[i][-1]
                local_angle = previous + (local_angle - previous + pi) % tau - pi
            world_angles.append(world_angle)
            angles[i].append(local_angle)
            scales[i].append(max(hypot(dx, dy), MIN_LENGTH) / lengths[i])
    return poses, edges, parents, lengths, angles, scales


def make_project(data, template, setup_pose=None, source=None):
    poses, edges, parents, lengths, angles, scales = motion(data, setup_pose, source)
    project = deepcopy(template)
    layer = next(layer for layer in project["layers"] if layer["type"] == "BoneLayer")
    prototype = layer["skeleton"]["bones"][0]
    stamp = datetime.now().astimezone().strftime("%a %b %d %H:%M:%S %Y")
    project.update(
        comment="2D motion from tracked joints",
        doc_uuid=uuid(), created_date=stamp, modified_date=stamp,
        thumbnail="", styles=[], layercomps=[], action_refs=[], actions_list=[], layers=[layer],
    )
    project["project_data"].update(
        width=data["width"], height=data["height"], fps=float(data["fps"]),
        start_frame=1, end_frame=len(data["frames"]), soundtrack="",
    )
    project["documentviewstate"].update(DocState_zoom0=1.0, DocState_viewOffset0=vec(0., 0.))
    layer.update(
        name="Bones", uuid=uuid(), layers=[], actions=[], grandpa_bone=False,
        visible=True, shown_in_timeline=True, expanded=True, layer_user_comments="",
        layer_user_tags="", flexi_bone_subset="",
    )
    layer["physics"]["enabled"] = False
    bones = []
    for i, (_, end) in enumerate(edges):
        parent = parents[i]
        bone = deepcopy(prototype)
        if parent < 0:
            positions = [vec(*pose[end]) for pose in poses]
        else:       # at the parent's end, or at its start for a sibling hung on it
            positions = [vec(0. if AT_BASE.get(end) == edges[parent][1] else lengths[parent], 0.)]
        bone.update(
            name="Root" if parent < 0 else end,
            parent=parent, selected=False, hidden=False, shy=False,
            length=lengths[i], strength=lengths[i] * .55, scaling_mode=0,
            fixed_angle=False, bone_label_showing=False, bone_enable_arc_solver=False,
            constraints=False, ignored_by_ik=False, offset=vec(0., 0.),
            angle_control_parent=-1, pos_control_parent=-1, scale_control_parent=-1,
            bone_smartaction_uuid_c="", bone_smartaction_uuid_cc="",
            anim_pos=channel(prototype["anim_pos"], positions),
            anim_angle=channel(prototype["anim_angle"], angles[i] if i else [0.]),
            anim_scale=channel(prototype["anim_scale"], scales[i] if i else [1.]),
            anim_parent=channel(prototype["anim_parent"], [float(parent)]),
        )
        bones.append(bone)
    layer["skeleton"]["bones"] = bones
    return project, poses, edges


def verify(path, poses, edges):
    with ZipFile(path) as archive:
        assert archive.testzip() is None and archive.namelist() == [PROJECT_ENTRY]
    project = read_project(path)
    layer, = project["layers"]
    bones = layer["skeleton"]["bones"]
    assert layer["type"] == "BoneLayer"
    # Optional artwork: vector layers bound to bones of this skeleton.
    for child in layer["layers"]:
        assert child["type"] == "MeshLayer" and 0 <= child["parent_bone"] < len(bones)
        mesh = child["mesh"]
        assert len(mesh["curves"]) == len(mesh["shapes"]) == 1 and mesh["curves"][0]["closed"]
        assert all(abs(point["position"]["val"][0][axis]) < 1e6 for point in mesh["points"] for axis in "xy")
    assert len(bones) == len(edges) and project["project_data"]["end_frame"] == len(poses) - 1
    for i, bone in enumerate(bones):
        parent = bone["parent"]
        assert -1 <= parent < i
        for name in ("anim_pos", "anim_angle", "anim_scale"):
            values = bone[name]
            assert values["when"] == list(range(len(values["val"])))
            assert len(values["interp"]) == len(values["val"])
        if parent >= 0:
            assert bone["anim_pos"]["val"][0] in (vec(bones[parent]["length"], 0.), vec(0., 0.))

    max_error = []
    for frame, expected in enumerate(poses):
        bases, tips = [], []
        world_angles = []
        for i, bone in enumerate(bones):
            parent = bone["parent"]
            angle = bone["anim_angle"]["val"]
            scale = bone["anim_scale"]["val"]
            heading = angle[min(frame, len(angle) - 1)]
            length = bone["length"] * scale[min(frame, len(scale) - 1)]
            if parent < 0:
                pos = bone["anim_pos"]["val"][frame]
                base = (pos["x"], pos["y"])
            else:
                heading += world_angles[parent]
                base = tips[parent] if bone["anim_pos"]["val"][0]["x"] else bases[parent]
            world_angles.append(heading)
            bases.append(base)
            tip = (base[0] + cos(heading) * length, base[1] + sin(heading) * length)
            tips.append(tip)
            target = expected[edges[i][1]]
            max_error.append(hypot(tip[0] - target[0], tip[1] - target[1]))
    if not max(max_error) < VERIFY_LIMIT:
        frame, index = divmod(max(range(len(max_error)), key=max_error.__getitem__), len(bones))
        pixels = max(max_error) * project["project_data"]["height"] / 2
        raise MohoMismatch(f"Could not export the Moho file: the bone to joint {edges[index][1]} is off by {pixels:.1f} "
                           f"pixels from the data at frame {max(frame, 1)}. Try another bone mode.")
    return median(max_error), max(max_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("joints", type=Path)
    parser.add_argument("template", type=Path, help="A native Moho project containing a simple Bone Layer")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".moho":
        parser.error("Output must end in .moho")
    data = json.loads(args.joints.read_text(encoding="utf-8"))
    project, poses, edges = make_project(data, read_project(args.template))
    with TemporaryDirectory(dir=args.output.parent) as stage:
        staged_file = Path(stage) / args.output.name
        with ZipFile(staged_file, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr(PROJECT_ENTRY, json.dumps(project, separators=(",", ":"), allow_nan=False))
        median_error, max_error = verify(staged_file, poses, edges)
        staged_file.replace(args.output)
    print(f"{args.output}: {len(edges)} bones, {len(poses)-1} frames at {data['fps']:g} fps")
    print(f"Verified serialized channel round-trip, median error {median_error:.2g}, max error {max_error:.2g}")


if __name__ == "__main__":
    main()
