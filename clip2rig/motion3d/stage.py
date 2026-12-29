"""The stage version of a clip: true to the floor rather than to the picture.

For a character filmed from new angles: nobody is under the floor and a foot
that stands is on it. The height of the whole body changes, slowly and within a
shot. Between two stands the correction runs from one to the other, so a jump, a
fall or lying down keeps its height over the ground around it. A foot or hand
still under the floor then is bent up at its knee or elbow - never stretched -
and only what no limb can bend away lifts the body. Nothing moves along the floor.
"""

import numpy as np

from clip2rig.motion3d import bvh, maths, pin, skeleton

EASE = .3           # seconds the correction is smoothed over between stands
LIFT = .15          # seconds a lift out of the floor comes and goes over
RAISED = 40.        # cm above the floor from which a stand is on something else, not misread depth
ENOUGH = 1.         # seconds stood on it for that height to be known
LOWERED, RAISED_UP = "lowered to the floor", "raised to the floor"
KEPT, UNKNOWN = "kept on something higher", "height unknown: moved with the stands around it"
TOWARDS = "moved towards the floor, not onto it"
ON = 2.             # cm from the floor at which a stand is on it
ROUNDS = 20         # of bending and lifting until nothing is under the floor


def _stands(stands, height):
    """[(first, last)] of the runs of standing frames, parted where the height steps to something else."""
    found = []
    for a, b in maths.ranges(stands):
        steps = a + 1 + np.flatnonzero(np.abs(np.diff(height[a:b + 1])) > RAISED / 2)
        found += list(zip([a, *steps], [*(steps - 1), b]))
    return found


def _levels(stands, height, fps):
    """[(frames, height or None)] of the stands above the floor, grouped by height; None where too short."""
    high = sorted((float(np.median(height[a:b + 1])), a, b) for a, b in stands
                  if np.median(height[a:b + 1]) > RAISED)
    groups = []
    for level, a, b in high:
        if groups and level - groups[-1][-1][0] < RAISED / 2:
            groups[-1].append((level, a, b))
        else:
            groups.append([(level, a, b)])
    found = []
    for group in groups:
        frames = np.concatenate([np.arange(a, b + 1) for _, a, b in group])
        found.append((np.sort(frames), float(np.median(height[frames])) if len(frames) >= ENOUGH * fps else None))
    return found


# (upper, lower, end, what hangs from the end, the way the middle joint points)
LIMBS = [(*(skeleton.NAMES.index(side + joint) for joint in joints), forward)
         for side in ("Left", "Right")
         for joints, forward in ((("UpLeg", "Leg", "Foot", "ToeBase"), 1.), (("Arm", "ForeArm", "Hand", "Hand"), -1.))]


def bend(body, lift):
    """(body raised by lift (T,) with the feet and hands still under the floor bent up out of it,
    its joints (T, J, 3))."""
    root = body["root"] + np.outer(lift, [0, 1, 0])
    at, world = bvh.forward(skeleton.PARENTS, body["offsets"], root, body["turns"])
    world = world.copy()
    for up, low, end, tip, forward in LIMBS:
        deep = np.maximum(0., -np.minimum(at[:, end, 1], at[:, tip, 1]))
        for t in np.flatnonzero(deep > 1e-6):
            hip, knee, ankle = at[t, up], at[t, low], at[t, end]
            new_knee, new_end = pin.two_bone(hip, knee, ankle, ankle + [0, deep[t], 0],
                                             world[t, up] @ [0., 0, forward])
            swing = maths.between(knee - hip, new_knee - hip)
            world[t, up] = swing @ world[t, up]
            carried = swing @ world[t, low]
            world[t, low] = maths.between(swing @ (ankle - knee), new_end - new_knee) @ carried
    turns = skeleton.local(world)     # the end keeps the way it was turned in the world
    moved = {**body, "root": root, "turns": turns}
    return moved, bvh.forward(skeleton.PARENTS, body["offsets"], root, turns)[0]


def apply(body, anchors, posed, cuts, fps):
    """(body true to the floor, lift (T,) cm of its height, stands above the floor, every stand). body: world, floor at
    y = 0. anchors (T,): the joint that stands in each frame, -1 without one. posed (T,): frames with a pose."""
    at = bvh.forward(skeleton.PARENTS, body["offsets"], body["root"], body["turns"])[0]
    trunk = float(np.median(np.linalg.norm(at[:, skeleton.NAMES.index("Neck")] - at[:, 0], axis=1)))
    lift, levels, stands = settle(at, anchors, posed, cuts, fps, trunk)
    for _ in range(ROUNDS):     # bent from the lifted body: nothing stays bent for a floor it was lifted from
        moved, bent = bend(body, lift)
        rest = np.zeros(len(at))
        for a, b in maths.shots(cuts, len(at)):     # what bending could not clear lifts the whole body
            rest[a:b] = _eased(np.where(posed[a:b], np.maximum(0., -bent[a:b, :, 1].min(1)), 0.), fps)
        if rest.max() < .01:
            break
        lift = lift + rest
    else:
        moved, bent = bend(body, lift)
    last = np.where(posed, np.maximum(0., -bent[:, :, 1].min(1)), 0.)     # under .01 unless the rounds ran out
    moved, lift = {**moved, "root": moved["root"] + np.outer(last, [0, 1, 0])}, lift + last
    at = bvh.forward(skeleton.PARENTS, moved["offsets"], moved["root"], moved["turns"])[0]
    for stand in stands:
        frames = np.arange(stand["range"][0], stand["range"][1] + 1)
        ends = float(np.median(at[frames, anchors[frames], 1]))
        stand["endsCm"] = round(ends, 1)
        if stand["done"] in (LOWERED, RAISED_UP) and abs(ends) > ON:
            stand["done"] = TOWARDS
    return moved, lift, levels, stands


def _eased(under, fps):
    """A lift of at least `under` in every frame that comes and goes slowly: smoothed no wider than it looked."""
    sigma = LIFT * fps
    reach = int(3 * sigma + .5)
    most = np.array([under[max(0, t - reach):t + reach + 1].max() for t in range(len(under))])
    return maths.gaussian(most, sigma)


def _shot(at, anchors, posed, fps, trunk):
    count = len(at)
    lowest = np.where(posed, at[..., 1].min(1), np.inf)
    height = np.where(anchors >= 0, at[np.arange(count), np.maximum(anchors, 0), 1], np.inf)
    stands = posed & (anchors >= 0)
    stands[stands] = height[stands] - lowest[stands] < .2 * trunk
    target, known, levels = np.where(stands, -height, 0.), stands.copy(), []
    runs = _stands(stands, height)
    for frames, level in _levels(runs, np.where(stands, height, 0.), fps):
        if level is None:       # not stood on long enough to say how high it is: left to the stands around it
            known[frames] = False
        else:
            target[frames] += level
        for a, b in maths.ranges(np.isin(np.arange(count), frames)):
            levels.append({"range": [a, b], "heightCm": None if level is None else round(level, 1),
                           "known": level is not None})
    lift = maths.gaussian(maths.fill(target, known), EASE * fps) if known.any() else np.zeros(count)
    record = []
    for a, b in runs:
        found = float(np.median(height[a:b + 1]))
        done = (KEPT if known[a] else UNKNOWN) if found > RAISED else LOWERED if found >= 0 else RAISED_UP
        record.append({"range": [int(a), int(b)], "heightCm": round(found, 1), "done": done})
    return lift, sorted(levels, key=lambda entry: entry["range"]), record


def settle(at, anchors, posed, cuts, fps, trunk):
    """(lift (T,) cm to add to the body's height, [{range, heightCm, known}] of stands above the floor,
    [{range, heightCm, done}] of every stand: where it was read and what was done with it).

    Only what the stands ask for: nothing here keeps a body out of the floor.

    at (T, J, 3) cm, y up, floor at 0. anchors (T,): the joint that stands in each frame, -1 without one.
    posed (T,): frames that hold a pose."""
    lift, levels, stands = np.zeros(len(at)), [], []
    for a, b in maths.shots(cuts, len(at)):
        lift[a:b], *found = _shot(at[a:b], anchors[a:b], posed[a:b], fps, trunk)
        for whole, part in zip((levels, stands), found):
            whole += [{**entry, "range": [entry["range"][0] + a, entry["range"][1] + a]} for entry in part]
    return lift, levels, stands
