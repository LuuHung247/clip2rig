"""The fitted MHR body as a BVH skeleton.

Rotations are the body model's own joint rotations (they hold twist, which points
cannot give). "Up frame" below is the camera's with y up and z towards the
viewer; the MHR rest body stands in it facing +z with its left at +x.
"""

import numpy as np

from clip2rig.motion3d import maths

# BVH name, parent, MHR joint giving the position, MHR joint giving the rotation
_BODY = [("Hips", None, "root", "root"), ("Spine", "Hips", "c_spine0", "c_spine0"),
         ("Spine1", "Spine", "c_spine1", "c_spine1"), ("Spine2", "Spine1", "c_spine2", "c_spine3"),
         ("Neck", "Spine2", "c_neck", "c_neck"), ("Head", "Neck", "c_head", "c_head")]
for side, s in (("Left", "l"), ("Right", "r")):
    _BODY += [(f"{side}Shoulder", "Spine2", f"{s}_clavicle", f"{s}_clavicle"),
              (f"{side}Arm", f"{side}Shoulder", f"{s}_uparm", f"{s}_uparm"),
              (f"{side}ForeArm", f"{side}Arm", f"{s}_lowarm", f"{s}_lowarm"),
              (f"{side}Hand", f"{side}ForeArm", f"{s}_wrist", f"{s}_wrist"),
              (f"{side}UpLeg", "Hips", f"{s}_upleg", f"{s}_upleg"),
              (f"{side}Leg", f"{side}UpLeg", f"{s}_lowleg", f"{s}_lowleg"),
              (f"{side}Foot", f"{side}Leg", f"{s}_foot", f"{s}_transversetarsal"),
              (f"{side}ToeBase", f"{side}Foot", f"{s}_ball", f"{s}_ball")]
NAMES = [row[0] for row in _BODY]
PARENTS = [-1 if row[1] is None else NAMES.index(row[1]) for row in _BODY]
POSITION, ROTATION = [row[2] for row in _BODY], [row[3] for row in _BODY]
# the child whose direction a bone follows
CHILD = {"Spine": "Spine1", "Spine1": "Spine2", "Spine2": "Neck", "Neck": "Head"}
for side in ("Left", "Right"):
    CHILD.update({f"{side}{a}": f"{side}{b}" for a, b in
                  (("Shoulder", "Arm"), ("Arm", "ForeArm"), ("ForeArm", "Hand"), ("UpLeg", "Leg"), ("Leg", "Foot"),
                   ("Foot", "ToeBase"))})
# T-pose directions, where the rest body is not already there
T_POSE = {}
for side, x in (("Left", 1.), ("Right", -1.)):
    T_POSE.update({f"{side}ForeArm": (x, 0, 0), f"{side}Hand": (x, 0, 0),
                   f"{side}Leg": (0, -1., 0), f"{side}Foot": (0, -1., 0)})


def pick(joint_names, wanted):
    joint_names = list(joint_names)
    return [joint_names.index(name) for name in wanted]


def rest(rest_points, lengths):
    """T-pose offsets (J, 3) with the given bone lengths, and for every joint the
    rotation that takes a T-pose bone to where the body model's rest has it."""
    bones = np.array([rest_points[j] - rest_points[p] if p >= 0 else (0, 0, 0) for j, p in enumerate(PARENTS)], float)
    offsets = np.array([(np.array(T_POSE[name]) if name in T_POSE else maths.unit(bone)) * length
                        for name, bone, length in zip(NAMES, bones, lengths)])
    offsets[0] = 0
    align = np.tile(np.eye(3), (len(NAMES), 1, 1))
    for name, child in CHILD.items():
        if child in T_POSE:
            c = NAMES.index(child)
            align[NAMES.index(name)] = maths.between(offsets[c], bones[c])
    for side in ("Left", "Right"):      # a hand goes with its forearm
        align[NAMES.index(f"{side}Hand")] = align[NAMES.index(f"{side}ForeArm")]
    # offsets of bones that stay as they are, seen in the aligned frame of their parent
    for j, p in enumerate(PARENTS):
        if p >= 0 and NAMES[j] not in T_POSE:
            offsets[j] = align[p].T @ offsets[j]
    return offsets, align


def lengths(points):
    """(T, J) bone lengths of (T, J, 3) joint positions; the root's is 0."""
    return np.stack([np.linalg.norm(points[:, j] - points[:, p], axis=1) if p >= 0 else np.zeros(len(points))
                     for j, p in enumerate(PARENTS)], 1)


def world_rotations(points, turns, rest_turns, offsets, align):
    """(T, J, 3, 3) BVH world rotations from the model's (T, J, 3, 3), and the
    degrees each bone was swung to lie along the measured joints (twist kept)."""
    world = turns @ np.swapaxes(rest_turns, -1, -2)[None] @ align[None]
    swung = np.zeros(turns.shape[:2])
    for name, child in CHILD.items():
        j, c = NAMES.index(name), NAMES.index(child)
        for t in range(len(points)):
            now, wanted = world[t, j] @ maths.unit(offsets[c]), points[t, c] - points[t, j]
            if np.linalg.norm(wanted) > 1e-6:
                swing = maths.between(now, wanted)
                swung[t, j] = maths.turn(swing, np.eye(3))
                world[t, j] = swing @ world[t, j]
    return world, swung


def local(world):
    return np.stack([world[:, p].swapaxes(-1, -2) @ world[:, j] if p >= 0 else world[:, j]
                     for j, p in enumerate(PARENTS)], 1)
