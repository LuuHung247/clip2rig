"""Resting feet held on one spot.

The film says when a foot rests: the picture patch under its toe or ankle moves
with the ground around it. While it does, the ankle (or, on the ball of the
foot, the toe) stays on one point of the floor. The body first follows along the
camera's ray, which the picture hardly shows, then the leg is solved from the
hip with its bone lengths, and the correction eases in and out. A foot that moves
against the ground in the film is left to move.
"""

import numpy as np

from clip2rig.motion3d import bvh, film, maths, skeleton, sway

STILL = .5          # torso lengths a second against the ground, net over HOLD
LIMIT = .06         # torso lengths the written joint may stray from its spot in the picture during a rest
HOLD = .2           # seconds a rest lasts at least
BRIDGE = .07        # seconds of doubt inside a rest that do not break it
GUESS = .5          # seconds a rest is held over frames that show nothing
EASE = .12          # seconds the correction takes to come and go
BESIDE = .2         # trunk lengths a resting point may be above the lowest foot point
AIR = .5            # and the lowest foot point above the floor
SINK = .06          # trunk lengths a rest may be moved up or down onto the floor
BODY, LOOSE = 5., .02    # cm a foot is read off its body; share of its distance the body is off before any foot says so
REACH = .997        # share of its length a leg is stretched at most
POINTS = {"Foot": (0, 2), "ToeBase": (1,)}     # film points (ankle, toe, heel) that speak for each joint
KEYPOINTS = ((13, 15, 17), (14, 18, 20))
SIDES = ("Left", "Right")
index = skeleton.NAMES.index


def foot_speed(raw, seen, person, fps, torso_px, known, size):
    """((T, 2 feet, 3 points) net speed of each picture point against the ground,
    torso lengths a second; (T, 2, 2) how far the ground under each foot has gone, torso lengths).

    The speed is infinite, never zero, where nothing shows it: the frame was not
    read (known), the point is outside the picture (size), or there is no
    background to hold it against, anywhere within the time it is taken over.
    Where the patch under a point could not be followed, the point's own motion is
    taken from the reading; the third result (T, 2, 3) is True only where the
    film's patches alone were used."""
    count = len(raw["kp2d"])
    step, ground = np.zeros((count, 2, 3, 2)), np.zeros((count, 2, 2))
    shown, patch = np.zeros((count, 2, 3), bool), np.zeros((count, 2, 3), bool)
    for t in range(count - 1):
        for side, points in enumerate(KEYPOINTS):
            for k, p in enumerate(points):
                here = raw["kp2d"][t, p]
                if not known[t] or not ((here >= 0) & (here < size)).all():
                    continue
                under = film.ground_motion(seen["background"], t, here)
                if under is None:
                    continue
                ground[t, side] += under / len(points)
                if seen["followed"][t, person, side, k]:
                    moved, patch[t, side, k] = seen["moved"][t, person, side, k], True
                elif known[t + 1]:
                    moved = raw["kp2d"][t + 1, p] - here
                else:
                    continue
                step[t, side, k], shown[t, side, k] = moved - under, True
    path = np.concatenate([np.zeros((1, 2, 3, 2)), np.cumsum(step[:-1], 0)])
    reach = max(int(round(HOLD * fps / 2)), 1)
    speed, filmed = np.zeros((count, 2, 3)), np.zeros((count, 2, 3), bool)
    for t in range(count):
        a, b = max(t - reach, 0), min(t + reach, count - 1)
        speed[t] = np.linalg.norm(path[b] - path[a], axis=-1) * fps / max(b - a, 1) / torso_px
        speed[t][~shown[a:max(b, a + 1)].all(0)] = np.inf
        filmed[t] = patch[a:max(b, a + 1)].all(0)
    gone = np.concatenate([np.zeros((1, 2, 2)), np.cumsum(ground[:-1], 0)])
    return speed, gone / torso_px, filmed


def steady(flags, seen, fps):
    """flags cut into rests during each of which the joint, seen against the
    ground (seen (T, 2), torso lengths), stays within LIMIT of one spot; too
    short ones dropped. A gap is left between two rests for one to ease into the next."""
    out, gap = np.zeros(len(flags), bool), max(int(round(EASE * fps)), 1)
    for a, b in maths.ranges(flags):
        start = a
        while start <= b:
            end = start
            while end < b:
                here = seen[start:end + 2]
                if np.linalg.norm(here - np.median(here, 0), axis=1).max() > LIMIT:
                    break
                end += 1
            if end - start + 1 >= HOLD * fps:
                out[start:end + 1] = True
                start = end + 1 + gap
            else:
                start += 1
    return out


def rests(at, speed, known, fps, trunk, seen):
    """({(side, joint): (T,) bool} where the joint is held, the same for the held frames the film does not
    show). The film and the pose must agree the joint rests; a stretch of at most GUESS seconds that the film
    does not show, with a shown rest on both sides, is held as a guess."""
    low = at[:, [index(s + j) for s in SIDES for j in POINTS], 1].min(1)
    found, guessed = {}, {}
    for side, name in enumerate(SIDES):
        for joint, points in POINTS.items():
            fast = speed[:, side][:, list(points)].max(1)
            near = known & (at[:, index(name + joint), 1] - low < BESIDE * trunk) & (low < AIR * trunk)
            shown = (fast < STILL) & near
            still = shown.copy()
            for a, b in maths.ranges(~still):
                if a == 0 or b == len(still) - 1 or not known[a:b + 1].all():
                    continue
                unseen = np.isinf(fast[a:b + 1]).all() and near[a:b + 1].all()
                if b - a + 1 <= round(BRIDGE * fps) or (unseen and b - a + 1 <= round(GUESS * fps)):
                    still[a:b + 1] = True
            held = steady(still, seen[name, joint], fps)
            unseen = np.isinf(fast)
            for a, b in maths.ranges(held):
                if not shown[a:b + 1].any():
                    held[a:b + 1] = False
                    continue
                # steady() cuts rests where the joint moves on: a guess still needs a shown frame on both sides
                for c, d in maths.ranges(unseen[a:b + 1], a):
                    if not (shown[a:c].any() and shown[d + 1:b + 1].any()):
                        held[c:d + 1] = False
            found[name, joint], guessed[name, joint] = held, held & np.isinf(fast)
    return found, guessed


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def eased(values, held, fps):
    """(correction (T, 3), weight (T,)): the held corrections, coming and going over EASE."""
    count, ease = len(held), max(int(round(EASE * fps)), 1)
    total, weight, strength = np.zeros((count, 3)), np.zeros(count), np.zeros(count)
    time = np.arange(count)
    for a, b in maths.ranges(held):
        near = smoothstep(1 - np.maximum(a - time, time - b).clip(0) / (ease + 1))
        total += near[:, None] * values[np.clip(time, a, b)]
        weight += near
        strength = np.maximum(strength, near)
    return total / np.maximum(weight, 1e-9)[:, None] * strength[:, None], strength


def targets(at, world, side, still, fps, trunk):
    """(move of the ankle (T, 3), strength (T,), foot rotations (T, 3, 3)) for one leg."""
    ankle, toe = index(side + "Foot"), index(side + "ToeBase")
    flat, ball = still[side, "Foot"], still[side, "ToeBase"]
    move, foot = np.zeros((len(at), 3)), world[:, ankle].copy()
    for a, b in maths.ranges(flat | ball):
        span = np.arange(a, b + 1)
        whole, tip = span[flat[span]], span[ball[span]]
        pins = np.median(at[whole if len(whole) else span, ankle], 0)
        offset = np.median(at[span, toe] - at[span, ankle], 0)
        tips = np.median(at[tip if len(tip) else span, toe], 0)
        if len(whole):
            tips = pins + offset
        lowest = min(pins[1] if len(whole) else np.inf, tips[1])
        if abs(lowest) < SINK * trunk:
            pins, tips = pins - [0, lowest, 0], tips - [0, lowest, 0]
        for t in span:
            move[t] = (pins if flat[t] else tips - (at[t, toe] - at[t, ankle])) - at[t, ankle]
        if len(whole):
            foot[whole] = maths.nearest(world[whole, ankle].mean(0))
    move, strength = eased(move, flat | ball, fps)
    if flat.any():
        turned, share = eased_rotations(foot, flat, fps)
        foot = maths.nearest((1 - share)[:, None, None] * world[:, ankle] + share[:, None, None] * turned)
    return move, strength, foot


def eased_rotations(rotations, held, fps):
    count, ease = len(held), max(int(round(EASE * fps)), 1)
    time, share = np.arange(count), np.zeros(count)
    out = rotations.copy()
    for a, b in maths.ranges(held):
        near = smoothstep(1 - np.maximum(a - time, time - b).clip(0) / (ease + 1))
        use = near > share
        out[use], share[use] = rotations[np.clip(time, a, b)][use], near[use]
    return out, share


def two_bone(hip, knee, ankle, goal, forward):
    """(new knee, new ankle): the leg from the same hip reaching goal, bent the same way."""
    a, b = np.linalg.norm(knee - hip), np.linalg.norm(ankle - knee)
    reach = goal - hip
    d = np.clip(np.linalg.norm(reach), abs(a - b) + 1e-3, a + b - 1e-6)
    u, was = maths.unit(reach), maths.unit(ankle - hip)
    pole = (knee - hip) - ((knee - hip) @ was) * was + .02 * a * forward
    pole = maths.between(was, u) @ pole
    pole = maths.unit(pole - (pole @ u) * u)
    cos = np.clip((a * a + d * d - b * b) / (2 * a * d), -1, 1)
    return hip + a * (cos * u + np.sqrt(1 - cos * cos) * pole), hip + d * u


def solve(body, still, eye, fps, trunk):
    """The body with the resting joints of `still` held on one spot."""
    if not any(flags.any() for flags in still.values()):
        return body
    offsets, parents = body["offsets"], skeleton.PARENTS
    at, world = bvh.forward(parents, offsets, body["root"], body["turns"])
    eye = np.broadcast_to(eye, body["root"].shape)
    legs = {side: targets(at, world, side, still, fps, trunk) for side in SIDES}
    # first the whole body along the camera's ray, as hard as a body moves
    ray = maths.unit(body["root"] - eye)
    wanted, total = np.zeros(len(eye)), np.zeros(len(eye))
    for move, strength, _ in legs.values():
        wanted += strength * (move * ray).sum(1)
        total += strength
    far = LOOSE * np.linalg.norm(body["root"] - eye, axis=1)
    sigma = 1 / np.sqrt(total / BODY ** 2 + 1 / far ** 2)
    along = sway.calm(wanted / BODY ** 2 * sigma ** 2, sigma, np.zeros(len(eye), bool), fps)[:, None] * ray
    goals = {}
    for side, (move, strength, _) in legs.items():
        ankle = at[:, index(side + "Foot")]
        goals[side] = ankle + move + along * (1 - strength)[:, None]
    # then down or towards a foot the leg cannot reach
    pull, count = np.zeros_like(along), np.zeros(len(eye))
    for side, goal in goals.items():
        hip = at[:, index(side + "UpLeg")] + along
        long = np.linalg.norm(offsets[index(side + "Leg")]) + np.linalg.norm(offsets[index(side + "Foot")])
        far = np.linalg.norm(goal - hip, axis=1)
        limit = np.maximum(np.linalg.norm(at[:, index(side + "Foot")] - at[:, index(side + "UpLeg")], axis=1),
                           REACH * long)
        excess = np.clip(far - limit, 0, None) * (legs[side][1] > 0)
        pull += excess[:, None] * maths.unit(goal - hip)
        count += excess > 0
    shift = along + maths.gaussian(pull / np.maximum(count, 1)[:, None], .05 * fps)
    world = world.copy()
    for side, goal in goals.items():
        _, strength, foot = legs[side]
        up, low, ankle, toe = (index(side + j) for j in ("UpLeg", "Leg", "Foot", "ToeBase"))
        local_toe = body["turns"][:, toe]
        for t in range(len(eye)):
            if strength[t] <= 0 and not np.any(shift[t]):
                continue
            hip = at[t, up] + shift[t]
            knee, end = at[t, low] + shift[t], at[t, ankle] + shift[t]
            if strength[t] <= 0:      # a leg that is not held moves with the body
                continue
            new_knee, new_end = two_bone(hip, knee, end, goal[t], world[t, up] @ [0., 0, 1])
            swing = maths.between(knee - hip, new_knee - hip)
            world[t, up] = swing @ world[t, up]
            carried = swing @ world[t, low]
            world[t, low] = maths.between(swing @ (end - knee), new_end - new_knee) @ carried
            world[t, ankle] = foot[t]
            world[t, toe] = foot[t] @ local_toe[t]
    return {**body, "root": body["root"] + shift, "turns": skeleton.local(world)}
