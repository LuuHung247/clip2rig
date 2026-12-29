"""Frames of a written pose that a reader must not take as right, and why.

Nothing here changes a pose. Each signal holds the pose against something it
was not made to agree with: the job's own joints in the picture, or the frames
beside it.
"""

import numpy as np

from clip2rig.motion3d import check, fit, jolts, maths, skeleton

JOB = fit.EVIDENCE          # the job's joint name -> BVH joint
LIMBS = {f"{side}{part}": (f"{side}_{one}", f"{side}_{two}") for side in ("left", "right")
         for part, one, two in (("Leg", "knee", "hind_paw"), ("Arm", "elbow", "front_paw"))}
LEGS = [(f"left_{joint}", f"right_{joint}") for joint in ("knee", "hind_paw")]
CLEARLY = .5        # exchanged the legs must lie this much closer than as named ...
APART = .15         # ... while as named they miss by this much (torso lengths)
FAR_APART = .1      # trunk lengths the legs must move in a frame for an exchange to be told
SWAP = .25          # seconds within which an exchange is undone
NEAR = .2           # seconds between two jumps that are one bad stretch
GUESS = 1.          # seconds: a longer guessed run is not all marked for a jump at its edge
MOST = .5           # share of a shot's posed frames past which it is not to be patched


def strangers(raw, read):
    """(T,) readings with the hips elsewhere than the job has them: somebody else's lower body, or a pose the
    job does not have. The check's median over all joints misses it when the upper body is right. Such a frame
    is fitted to the job's joints instead of kept."""
    if not read.any():
        return np.zeros_like(read)
    asked = raw["asked"].tolist()
    column = lambda part: [asked.index(f"left_{part}"), asked.index(f"right_{part}")]
    middle = lambda part: raw["served"][:, column(part)].mean(1)
    torso = np.median(np.linalg.norm(middle("shoulder") - middle("hip"), axis=1)[read])
    apart = np.linalg.norm(raw["kp2d"][:, [9, 10]].mean(1) - middle("hip"), axis=1)
    return read & raw["ok"][:, column("hip")].all(1) & (apart > check.SAME_BODY * torso)


def picture(pixels, job, seen, posed, torso):
    """[(why, (T,) flags)]: legs that the job has the other way round, and limbs far from its joints.
    pixels (T, J, 2) of the written pose; job {name: (T, 2)}; seen {name: (T,)} joints it is sure of."""
    at = lambda name: pixels[:, skeleton.NAMES.index(JOB[name])]
    gap = lambda one, other: np.linalg.norm(at(one) - job[other], axis=1)
    named = sum(gap(left, left) + gap(right, right) for left, right in LEGS) / 4 / torso
    other = sum(gap(left, right) + gap(right, left) for left, right in LEGS) / 4 / torso
    both = np.logical_and.reduce([seen[name] for pair in LEGS for name in pair])
    swapped = posed & both & (other < CLEARLY * named) & (named > APART)
    found = [("the job has the legs the other way round", swapped)]
    for limb, names in LIMBS.items():
        off = np.logical_or.reduce([seen[name] & (gap(name, name) > check.APART * torso) for name in names])
        found.append((f"{limb} off the job's joints", off & posed & ~(swapped & limb.endswith("Leg"))))
    return [(why, flags) for why, flags in found if flags.any()]


def exchanged(at, posed, fps):
    """(T,) frames between a frame where the two legs take each other's place about the hips and the frame,
    soon after, where they take it back. at (T, J, 3)."""
    place = at - at[:, :1]
    left, right = (place[:, [skeleton.NAMES.index(side + joint) for joint in ("Leg", "Foot")]]
                   for side in ("Left", "Right"))
    step = lambda one, two: np.linalg.norm(one[1:] - two[:-1], axis=2).sum(1)
    kept, swapped = step(left, left) + step(right, right), step(left, right) + step(right, left)
    trunk = np.median(np.linalg.norm(at[:, skeleton.NAMES.index("Neck")] - at[:, 0], axis=1))
    events = np.flatnonzero((swapped < CLEARLY * kept) & (kept / 4 > FAR_APART * trunk)
                            & posed[1:] & posed[:-1]) + 1
    found, i = np.zeros(len(at), bool), 0
    while i + 1 < len(events):
        if events[i + 1] - events[i] <= max(1, round(SWAP * fps)):
            found[events[i]:events[i + 1]] = True
            i += 2
        else:
            i += 1
    return found


def stretch(jumps, kind, fps):
    """(T,) the wrong stretch of each jump, not only the frame that leaps: jumps close together with what
    lies between them, and the short run of guessed frames a jump borders."""
    found = np.array(jumps, bool)
    at = np.flatnonzero(found)
    for a, b in zip(at, at[1:]):
        if b - a <= max(1, round(NEAR * fps)):
            found[a:b] = True
    for a, b in maths.ranges(np.isin(kind, ["fitted", "interpolated"])):
        if b - a + 1 <= GUESS * fps and found[max(a - 1, 0):b + 2].any():
            found[a:b + 1] = True
    return found


def lone(kind, fps):
    """(T,) guessed frames, few in a row, beside frames with no pose: nothing to hold them against."""
    found = np.zeros(len(kind), bool)
    for a, b in maths.ranges(np.isin(kind, ["fitted", "interpolated"])):
        beside = [kind[t] for t in (a - 1, b + 1) if 0 <= t < len(kind)]
        if b - a + 1 <= NEAR * fps and "needsPose" in beside:
            found[a:b + 1] = True
    return found


def jumps(root, kind, cuts, fps):
    """[(why, flags)] of the hips' own jumps and the guesses nothing vouches for."""
    posed = ~np.isin(kind, jolts.NOBODY)
    found = [("the hips jump", stretch(jolts.found(root, posed, cuts, fps), kind, fps) & posed),
             ("a guessed frame or two beside frames without a pose", lone(kind, fps))]
    return [(why, flags) for why, flags in found if flags.any()]


def unseen(seen, posed):
    """[{part, range}] where the job sees neither knee nor ankle of a leg: the pose of it is a guess there,
    which is not to say it is wrong."""
    hidden = {side: posed & ~seen[f"{side}_knee"] & ~seen[f"{side}_hind_paw"] for side in ("left", "right")}
    both = hidden["left"] & hidden["right"]
    found = [{"part": part, "range": run}
             for part, flags in (("leftLeg", hidden["left"] & ~both), ("rightLeg", hidden["right"] & ~both),
                                 ("legs", both)) for run in maths.ranges(flags)]
    return sorted(found, key=lambda entry: entry["range"])
