"""One clip's people and film camera in one world, cleaned and written.

The world is camera-relative: the film camera stands still, the people move in
front of it, and one rigid transform per clip puts y up and the floor near y=0.
"""

import numpy as np

from clip2rig.motion3d import bvh, legs, maths, skeleton

CM = 100.
FLIP = np.array([1., -1, -1])          # camera (x right, y down, z ahead) <-> up frame
PLACE_SIGMA = .7 / 30       # seconds


def person(raw, joint_names, clean=True, cuts=None):
    """One person's motion in the up frame (cm, camera at the origin); `depth` is the reading's own of each frame.
    One skeleton for the clip; everything that looks across time stays within a shot (cuts).

    raw: read (T,), points (T, 127, 3) up frame about the body, cam_t (T, 3)
    camera metres, turns (T, 127, 3, 3), rest_points (127, 3), rest_turns."""
    read = np.asarray(raw["read"], bool)
    at, spin = skeleton.pick(joint_names, skeleton.POSITION), skeleton.pick(joint_names, skeleton.ROTATION)
    points = (raw["points"][read][:, at] + raw["cam_t"][read][:, None] * FLIP) * CM
    size = skeleton.lengths(points)
    fixed = np.median(size, 0)
    # one size per person: scale each reading about the camera, which keeps its picture
    points = points * (np.median(size.sum(1)) / size.sum(1))[:, None, None]
    offsets, align = skeleton.rest(np.asarray(raw["rest_points"])[at] * CM, fixed)
    world, swung = skeleton.world_rotations(points, raw["turns"][read][:, spin],
                                            np.asarray(raw["rest_turns"])[spin], offsets, align)
    swapped = np.zeros(len(world), bool)
    if clean:
        left, right, frames = *leg_vectors(points), np.flatnonzero(read)
        for a, b in maths.shots(cuts, len(read)):
            here = (frames >= a) & (frames < b)
            if here.any():
                swapped[here] = legs.swaps(left[here], right[here], np.ones(here.sum(), bool), raw.get("fps", 30),
                                           frames[here])
        for side, other in zip(LEFT, RIGHT):
            world[swapped, side], world[swapped, other] = world[swapped, other], world[swapped, side]
            points[swapped, side], points[swapped, other] = points[swapped, other], points[swapped, side]
    turns = skeleton.local(world)
    # the root that brings the constant skeleton closest to the reading
    posed, _ = bvh.forward(skeleton.PARENTS, offsets, points[:, 0], turns)
    root = points[:, 0] + (points - posed).mean(1)

    full = lambda values: np.zeros((len(read), *values.shape[1:]))
    roots, all_turns = full(root), full(turns)
    roots[read], all_turns[read] = root, turns
    all_turns = maths.fill_by(all_turns, read, cuts, rotations=True)
    # where in the picture (u, v) and how far (z): the depth of single frames is only evidence, onefit.py decides
    depth = np.where(read, -roots[:, 2], 1.)
    ray = np.c_[roots[:, :2] / depth[:, None]]
    ray, depth = maths.fill_by(ray, read, cuts), maths.fill_by(depth, read, cuts)
    fps = raw.get("fps", 30)
    for a, b in maths.shots(cuts, len(read)) if clean else []:
        all_turns[a:b] = np.stack([maths.smooth_rotations(all_turns[a:b, j], fps)
                                   for j in range(len(skeleton.NAMES))], 1)
        ray[a:b] = maths.gaussian(ray[a:b], PLACE_SIGMA * fps)
    for a, b in maths.shots(cuts, len(read)):
        if not read[a:b].any():     # nothing to go by: the T-pose, at the middle of where the person is read
            all_turns[a:b] = np.eye(3)
            ray[a:b], depth[a:b] = np.median(ray[read], 0), np.median(depth[read])
    roots = np.c_[ray * depth[:, None], -depth]
    flipped = np.zeros(len(read), bool)
    flipped[read] = swapped
    own = (np.asarray(raw["cam_t"])[:, 2] - np.asarray(raw["points"])[:, at[0], 2]) * CM
    return {"read": read, "offsets": offsets, "root": roots, "turns": all_turns, "swung": swung, "swapped": flipped,
            "depth": np.where(read, own, 1.)}


LEG = ("UpLeg", "Leg", "Foot", "ToeBase")
LEFT, RIGHT = ([skeleton.NAMES.index(side + joint) for joint in LEG] for side in ("Left", "Right"))


def leg_vectors(points):
    """(left, right) (T, 3, 3): knee, ankle and toe from their own hip, in leg lengths."""
    long = np.median(np.linalg.norm(points[:, LEFT[1]] - points[:, LEFT[0]], axis=1)
                     + np.linalg.norm(points[:, LEFT[2]] - points[:, LEFT[1]], axis=1))
    return [(points[:, side[1:]] - points[:, side[:1]]) / long for side in (LEFT, RIGHT)]


def positions(body):
    return bvh.forward(skeleton.PARENTS, body["offsets"], body["root"], body["turns"])[0]


FEET = [skeleton.NAMES.index(s + j) for s in ("Left", "Right") for j in ("Foot", "ToeBase")]


def place_in_world(body, rotation, origin):
    """rotation (3, 3) and origin (3,), or one of each per frame."""
    count = len(body["root"])
    rotation = np.broadcast_to(rotation, (count, 3, 3))
    turns = body["turns"].copy()
    turns[:, 0] = rotation @ turns[:, 0]
    return {**body, "root": np.einsum("tij,tj->ti", rotation, body["root"] - origin), "turns": turns}


def camera(rotation, origin, depth, fov, frames, turns=None, path=None):
    """The film camera in the world, one entry per frame: it is at `path` (T, 3) before levelling (at one
    spot without it), turns by `turns` (T, 3, 3); fov is one angle or one per frame. rotation and
    origin may be one per frame, where shots have their own floor."""
    rotation = np.broadcast_to(rotation, (frames, 3, 3))
    path = np.zeros((frames, 3)) if path is None else path
    position = np.einsum("tij,tj->ti", rotation, path - np.broadcast_to(origin, (frames, 3)))
    turns = np.tile(np.eye(3), (frames, 1, 1)) if turns is None else turns
    fov = np.broadcast_to(fov, frames)
    return [{"position": position[t].round(3).tolist(),
             "target": (position[t] + rotation[t] @ turns[t] @ [0., 0, -1] * depth).round(3).tolist(),
             "up": (rotation[t] @ turns[t] @ [0., 1, 0]).round(6).tolist(), "fovY": round(float(fov[t]), 4)}
            for t in range(frames)]


def project(points, view, width, height):
    """World points to film pixels through one camera entry."""
    position, up = np.array(view["position"]), np.array(view["up"])
    ahead = maths.unit(np.array(view["target"]) - position)
    right = maths.unit(np.cross(ahead, up))
    up = np.cross(right, ahead)
    rel = points - position
    focal = height / 2 / np.tan(np.radians(view["fovY"]) / 2)
    depth = rel @ ahead
    return np.stack([width / 2 + focal * (rel @ right) / depth, height / 2 - focal * (rel @ up) / depth], -1)
