"""Frames without a full reading: fit what is still known, or say the pose is unknown.

Known on such a frame are the joints the job still shows as read, the masks and
the floor. The fit starts from the blend between the readings around it and
moves the constant skeleton until those agree. With too few joints, or an error
that stays high, nothing is claimed: the frame is left as the blend and listed
for a person or an agent to pose.
"""

import numpy as np

from clip2rig.motion3d import bvh, check, maths, scene, skeleton, sway

SHORT = .2              # seconds: a dropout this short is blended without evidence
MIN_JOINTS = 4          # joints a frame needs, on at least two parts of the body
FIT_MEDIAN, FIT_WORST = .15, .5         # torso lengths a fitted frame may miss them by
# cm along the camera's ray that cost as much: between readings, with one side only, or once it is settled
ALONG, FREE, SETTLED = 3., 15., .1
UNSURE = .1             # share of its distance that a body placed by its joints alone may be nearer or further
# evidence joint (the job's name) -> BVH joint
EVIDENCE = {"left_shoulder": "LeftArm", "right_shoulder": "RightArm", "left_elbow": "LeftForeArm",
            "right_elbow": "RightForeArm", "left_front_paw": "LeftHand", "right_front_paw": "RightHand",
            "left_hip": "LeftUpLeg", "right_hip": "RightUpLeg", "left_knee": "LeftLeg", "right_knee": "RightLeg",
            "left_hind_paw": "LeftFoot", "right_hind_paw": "RightFoot"}
# how far (radians) a joint may move from the blend before it costs as much as 1 torso/20 of picture error
LOOSE = {"Hips": .5, "Spine": .25, "Spine1": .25, "Spine2": .25, "Neck": .2, "Head": .2, "Shoulder": .15, "Arm": .9,
         "ForeArm": .8, "Hand": .2, "UpLeg": .9, "Leg": .8, "Foot": .3, "ToeBase": .15}
# largest turn (degrees) of a joint away from the T-pose
LIMIT = {"Spine": 60, "Spine1": 60, "Spine2": 60, "Neck": 60, "Head": 70, "Shoulder": 45, "Hand": 90, "Leg": 160,
         "Foot": 70, "ToeBase": 60, "UpLeg": 160}


def _part(name):
    return name.replace("Left", "").replace("Right", "")


SIGMA = np.array([LOOSE[_part(n)] for n in skeleton.NAMES])
LIMITS = np.radians([LIMIT.get(_part(n), 181) for n in skeleton.NAMES])


def supported(names):
    """Whether these evidence joints can hold a pose."""
    parts = {("leg" if n.split("_")[-1] in ("knee", "paw") and "front" not in n else
              "arm" if n.split("_")[-1] in ("elbow", "paw") else "trunk") for n in names}
    return len(names) >= MIN_JOINTS and len(parts) >= 2


def rotation(vectors):
    """Rotation matrices of (..., 3) axis-angle vectors."""
    angle = np.linalg.norm(vectors, axis=-1)[..., None]
    axis = vectors / np.maximum(angle, 1e-12)
    x, y, z = np.moveaxis(axis, -1, 0)
    o = np.zeros_like(x)
    k = np.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*x.shape, 3, 3)
    return np.eye(3) + np.sin(angle)[..., None] * k + (1 - np.cos(angle))[..., None] * (k @ k)


def fit_frame(offsets, root, turns, view, size, targets, joints, torso, outside, scale, previous=None, fps=30,
              along=ALONG):
    """(root, turns, errors in torso lengths) with the joints `joints` brought to
    `targets` (pixels). outside: grid of distances to any person, or None."""
    count = len(skeleton.NAMES)
    bones = np.array([(j, p) for j, p in enumerate(skeleton.PARENTS) if p >= 0])

    # the picture cannot say how far off a body is: that stays with the readings around this frame
    ray = maths.unit(root - np.asarray(view["position"], float))

    def pose(x):
        return root + x[:, :3], turns @ rotation(x[:, 3:].reshape(-1, count, 3))

    def residuals(x):
        """One row for each row of x."""
        at_root, local = pose(x)
        at = bvh.forward(skeleton.PARENTS, offsets, at_root, local)[0]
        pixels, far = scene.project(at, view, *size), x[:, :3] @ ray[:, None]
        found = [((pixels[:, joints] - targets) / torso / .05).reshape(len(x), -1),
                 (x[:, :3] - far * ray) / np.array([40., 60., 40.]), far / along,
                 x[:, 3:] / np.repeat(SIGMA, 3),
                 np.minimum(at[..., 1], 0) / 4.,
                 np.maximum(np.arccos(np.clip((np.trace(local, axis1=2, axis2=3) - 1) / 2, -1, 1)) - LIMITS, 0) / .1]
        if outside is not None:     # no limb in open background: it is on a person or out of the picture
            points = np.concatenate([pixels, (pixels[:, bones[:, 0]] + pixels[:, bones[:, 1]]) / 2], 1)
            rows, columns, inside = check.cells(points.reshape(-1, 2), scale, outside.shape)
            found.append(np.where(inside, outside[rows, columns], 0).reshape(len(x), -1) / scale / torso / .15)
        if previous is not None:
            # a step of a 30th of a second: a joint may turn and the body move so much
            found.append((x - previous) / (np.r_[[10., 10, 10], np.full(3 * count, .15)] * 30 / fps))
        return np.concatenate(found, 1)

    start = np.zeros(3 + 3 * count) if previous is None else previous.copy()
    # A straight limb gives no slope towards bending it: also start from a crouch.
    crouch = start.copy()
    for side in ("Left", "Right"):
        crouch[3 + 3 * skeleton.NAMES.index(f"{side}UpLeg")] -= .4
        crouch[3 + 3 * skeleton.NAMES.index(f"{side}Leg")] += .8
    # A translation is in cm and a turn in radians: damped alike, the body as a whole hardly moves at all. Where
    # its depth is free to be found it is damped as little as its size asks.
    damped = np.r_[np.full(3, 1. if along == ALONG else 1e-3), np.ones(3 * count)]
    solved = [_solve(residuals, x, np.r_[[.5, .5, .5], np.full(3 * count, 1e-3)], damped) for x in (start, crouch)]
    x = min(solved, key=lambda found: found[1])[0]
    at_root, local = pose(x[None])
    at = bvh.forward(skeleton.PARENTS, offsets, at_root, local)[0][0]
    errors = np.linalg.norm(scene.project(at, view, *size)[joints] - targets, axis=1) / torso
    return at_root[0], local[0], errors, x


def _solve(residuals, x, step, damped):
    """(x, cost) by damped Gauss-Newton with a numeric Jacobian."""
    value, damping = residuals(x[None])[0], 1.
    for _ in range(25):
        jacobian = ((residuals(x + np.diag(step)) - value) / step[:, None]).T
        gain = 0
        while damping < 1e5:
            move = -np.linalg.solve(jacobian.T @ jacobian + damping * np.diag(damped), jacobian.T @ value)
            tried = residuals((x + move)[None])[0]
            # a distance read off a grid steps, so only a real gain is taken
            if tried @ tried < value @ value:
                gain = 1 - tried @ tried / (value @ value)
                x, value, damping = x + move, tried, damping / 3
                break
            damping *= 5
        if gain < 1e-3:
            break
    return x, value @ value


def keyframes(shapes, first, last, fps=30):
    """3-6 frames of [first, last] to pose by hand: the ends, then the frames
    whose mask outline is farthest from those already chosen."""
    span = last - first + 1
    if span <= 3:
        return list(range(first, last + 1))
    wanted = min(6, 2 + max(1, round(span / fps * 30 / 7)))       # one more about every quarter second
    frames = np.arange(first, last + 1)
    outlines = shapes[first:last + 1].reshape(span, -1).astype(float)
    # masks alike are still spread in time: the whole span weighs as much as half the outline
    looks = np.c_[outlines, np.linspace(0, 1, span) * np.sqrt(max(outlines.sum(1).mean(), 1.))]
    chosen = [0, span - 1]
    while len(chosen) < wanted:
        apart = np.min([np.linalg.norm(looks - looks[c], axis=1) for c in chosen], 0)
        chosen.append(int(np.argmax(apart)))
    return sorted(int(frames[c]) for c in chosen)


# part of the body -> the joint that says where it is; nothing says where the head is
PARTS = {f"{side}{part}": (f"{side}_{joint}",) for side in ("left", "right")
         for part, joint in (("UpperArm", "elbow"), ("Forearm", "front_paw"), ("Thigh", "knee"), ("Shin", "hind_paw"))}
PARTS["trunk"] = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
PARTS["head"] = ()


def blended(kind, evidence):
    """{part: (T,) fitted frames on which a joint that places the part is missing: it is partly or wholly the
    blend there}."""
    return {part: np.array([k == "fitted" and (not joints or not set(joints) <= set(seen))
                            for k, seen in zip(kind, evidence)]) for part, joints in PARTS.items()}


def gaps(body, evidence, views, size, fps, torso, masks, scale, cuts=None):
    """Fit or give up every frame without a reading. Changes nothing in `body`.

    evidence: per frame {job joint name: pixel}; masks: (T, H, W) of anybody.
    Returns (root, turns, kind per frame, support per frame)."""
    read = body["read"]
    root, turns = body["root"].copy(), body["turns"].copy()
    kind = np.where(read, "read", "needsPose").astype(object)
    support = np.array([len(e) for e in evidence])
    for first, last in maths.ranges_in(~read, cuts):
        a, b = next(shot for shot in maths.shots(cuts, len(read)) if shot[0] <= first < shot[1])
        inner = first > a and last < b - 1
        short = last - first + 1 <= SHORT * fps
        previous = None
        for t in range(first, last + 1):
            if supported(evidence[t]):
                joints = [skeleton.NAMES.index(EVIDENCE[n]) for n in evidence[t]]
                outside = check.distance(masks[t]) if masks[t].any() else None
                new_root, new_turns, errors, previous = fit_frame(
                    body["offsets"], body["root"][t], body["turns"][t], views[t], size,
                    np.array(list(evidence[t].values())), joints, torso, outside, scale, previous, fps,
                    # a reading on one side only does not say how far off the body still is
                    ALONG if read[a:first].any() and read[last + 1:b].any() else FREE)
                if np.median(errors) <= FIT_MEDIAN and errors.max() <= FIT_WORST:
                    root[t], turns[t], kind[t] = new_root, new_turns, "fitted"
                    continue
            previous = None
            if short and inner:
                kind[t] = "interpolated"
    guessed = np.flatnonzero(kind == "fitted")
    if len(guessed):
        root = _calmed(root, read, views, fps, cuts)
        for t in guessed:       # the pose again, now that the distance is settled
            root[t], turns[t], *_ = fit_frame(body["offsets"], root[t], turns[t], views[t], size,
                                              np.array(list(evidence[t].values())),
                                              [skeleton.NAMES.index(EVIDENCE[n]) for n in evidence[t]], torso,
                                              check.distance(masks[t]) if masks[t].any() else None, scale,
                                              np.zeros(3 + 3 * len(skeleton.NAMES)), fps, SETTLED)
    return root, turns, kind, support


def _calmed(root, read, views, fps, cuts):
    """The root with the distance of the frames without a reading as a body can move, on the same lines of sight."""
    out = root.copy()
    for a, b in maths.shots(cuts, len(read)):
        eye = np.array([view["position"] for view in views[a:b]], float)
        far = np.linalg.norm(root[a:b] - eye, axis=1)
        out[a:b] = eye + maths.unit(root[a:b] - eye) * sway.calm(far, UNSURE * far, read[a:b], fps)[:, None]
    return out
