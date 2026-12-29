"""The checks read from the numbers of the motion: duplicates, off the body, jumps, flicker, swaps, camera."""

from collections import Counter

import cv2
import numpy as np

from clip2rig.camera import geometry
from clip2rig.camera import schema as camera_schema
from clip2rig.interchange.build import HUMANOID
from clip2rig.motion.motion_cleanup import MIN_VISIBLE_SECONDS
from clip2rig.tracking.mask_pose import REACH
from tools.rig_qa_common import findings, frames, grouped, ranges, shot_ids
from tools.rig_qa_body import MOST


# Two rigs on one body: median joint distance / body size (all joints), or the
# upper body alone. Grappling people have different poses and stay above this.
SAME_HIGH, SAME_MEDIUM, SAME_TORSO, SAME_SIZE_RATIO = .09, .16, .09, 1.5
# Served skeleton against measured joints.
OFF_MEDIUM, OFF_HIGH, OFF_JOINT, OFF_MIN_JOINTS = .2, .4, .5, 4
UNMEASURED_SECONDS = 1.
# A joint read on a rebuilt figure is shown where it was read: rounding only.
EXACT = .02
# Movement in one frame that the neighbouring frames do not explain.
ROOT_SPIKE, LIMB_SPIKE, SCALE_STEP = .3, .45, 1.2
WINDOW_SECONDS = 1 / 6      # the neighbours that say what a usual step is
# Gaps this short join two ranges of one fault.
DUPLICATE_GAP_SECONDS, READERS_GAP_SECONDS = .08, .25
# Flicker: visible or hidden for less than this, inside one shot.
BLINK_ON_SECONDS, BLINK_OFF_SECONDS = .5, 1.25
# Swap: the crossed assignment must explain the movement this much better.
SWAP_RATIO, SWAP_MIN_MOVE, SWAP_MIN_APART = .5, .12, .12
# Camera steps that the neighbouring frames do not explain.
CAMERA_TURN_DEG, CAMERA_MOVE, CAMERA_ZOOM = 3., .06, .07


def _mirror(names):
    swap = {"_L": "_R", "_R": "_L"}
    return [names.index(n[:-2] + swap[n[-2:]]) if n[-2:] in swap else i for i, n in enumerate(names)]


def _apart(a, b, paired, size):
    """Frames where both people were measured, clearly in different places:
    two readings of two bodies, however close the two stand."""
    ra, rb = paired.get(a.index), paired.get(b.index)
    if ra is None or rb is None:
        return np.zeros(len(size), bool)
    shared = [n for n in a.names if n in b.names]
    ra, rb = ra[:, a.column(*shared)], rb[:, b.column(*shared)]
    gap = np.minimum(np.linalg.norm(ra - rb, axis=2), np.linalg.norm(ra - rb[:, _mirror(shared)], axis=2))
    enough = np.isfinite(gap).sum(1) >= OFF_MIN_JOINTS
    middle = np.zeros(len(size))
    middle[enough] = np.nanmedian(gap[enough], axis=1)
    return middle / size >= SAME_HIGH


def check_duplicates(characters, shots, paired=None, fps=24.):
    """paired: measured joints per character index; without it only the served
    skeletons are compared."""
    out = []
    for i, a in enumerate(characters):
        for b in characters[i + 1:]:
            shared = [n for n in a.names if n in b.names]
            pa, pb = a.xy[:, a.column(*shared)], b.xy[:, b.column(*shared)]
            size = np.maximum(a.size, b.size)
            direct = np.linalg.norm(pa - pb, axis=2)
            crossed = np.linalg.norm(pa - pb[:, _mirror(shared)], axis=2)
            whole = np.minimum(np.median(direct, 1), np.median(crossed, 1)) / size
            upper = [k for k, n in enumerate(shared) if n in ("head", "neck", "shoulder_L", "shoulder_R")]
            torso = np.minimum(direct[:, upper].mean(1), crossed[:, upper].mean(1)) / size if upper else whole
            alike = np.maximum(a.size / b.size, b.size / a.size) < SAME_SIZE_RATIO
            both = a.shown & b.shown
            near = (whole < SAME_MEDIUM) & ~_apart(a, b, paired or {}, size)
            level = np.where(whole < SAME_HIGH, 3, np.where(near | (torso < SAME_TORSO), 2, 0))
            mask = both & alike & (level > 0)
            out += findings("duplicate", f"{a.id}+{b.id}", mask, level, 1 - whole, shots,
                            bridge=frames(DUPLICATE_GAP_SECONDS, fps))
    return out


def raw_points(raw, character, width, height):
    """Measured joints of a raw rig.json as (T, J, 2) with NaN where not measured."""
    out = np.full(character.xy.shape, np.nan)
    ratio = np.array([width / raw["width"], height / raw["height"]])
    for t, frame in enumerate(raw["frames"][:len(out)]):
        for tracker, joint in frame["joints"].items():
            name = HUMANOID.get(tracker, (tracker,))[0]
            if joint.get("status") != "tracked" or name not in character.names:
                continue
            x, y = joint["x"], joint["y"]
            if 0 <= x < raw["width"] and 0 <= y < raw["height"]:
                out[t, character.names.index(name)] = np.multiply((x, y), ratio)
    return out


def match_raw(characters, raws, width, height):
    """Pair each raw file with the character it sits closest to, one to one."""
    costs = []
    for r, raw in enumerate(raws):
        for character in characters:
            points = raw_points(raw, character, width, height)
            gap = np.linalg.norm(points - character.xy, axis=2) / character.size[:, None]
            valid = gap[np.isfinite(gap)]
            if len(valid):
                costs.append((float(np.median(valid)), r, character.index, points))
    paired, used = {}, set()
    for _cost, r, index, points in sorted(costs, key=lambda item: item[:3]):
        if r not in used and index not in paired:
            paired[index] = points
            used.add(r)
    return paired


def _off_own_mask(character, t, mask, picture, to_raw):
    """Share of the joints drawn in the picture that miss the person's mask."""
    points = character.xy[t] * to_raw
    points = points[np.all((points >= 0) & (points < picture), axis=1)]
    return 1 - float(np.mean(mask.covers(points, REACH))) if len(points) >= OFF_MIN_JOINTS else 0.


def _off_reading(character, raw, t):
    """The read joints of a rebuilt figure that are not where they were read,
    (J,) bool. They are pinned there (fixed_bones.place_rebuilt); only the
    root is placed by the others. With fixed bones nothing is pinned: the rig at
    its own lengths, turned as read and laid on the joints read, says what the
    lengths force."""
    read = np.isfinite(raw[t, :, 0]) & character.seen[t]
    ends = {b for _a, b in character.bones}
    roots = [i for i in range(len(read)) if i not in ends]
    wanted = np.nan_to_num(raw[t])
    limit = np.full(len(read), EXACT)
    limit[roots] = OFF_JOINT
    if character.fixed and read.any():
        at = character.xy[t]
        wanted, placed, left = at.copy(), set(roots), list(character.bones)
        while bone := next((bone for bone in left if bone[0] in placed), None):
            left.remove(bone)
            a, b = bone
            placed.add(b)
            usual = np.median(np.linalg.norm(character.xy[:, b] - character.xy[:, a], axis=1)
                              / np.maximum(character.scale, 1e-6))
            along = raw[t, b] - raw[t, a] if read[a] and read[b] else at[b] - at[a]
            length = float(np.linalg.norm(along))
            wanted[b] = wanted[a] + (along / length if length > 1e-6 else 0.) * usual * character.scale[t]
        wanted += (raw[t][read] - wanted[read]).mean(axis=0)
        limit[:] = EXACT
    return read & (np.linalg.norm(character.xy[t] - wanted, axis=1) / character.size[t] > limit)


def check_off_body(character, raw, shots, fps, source=None, size=None):
    """source: the rig.json of this person, with "masks"; size: of the document.
    With them a rebuilt figure is also held to the person's own mask."""
    measured = np.isfinite(raw[..., 0])
    gap = np.where(measured, np.linalg.norm(np.nan_to_num(raw) - character.xy, axis=2), np.nan)
    gap = gap / character.size[:, None]
    enough = measured.sum(1) >= OFF_MIN_JOINTS
    middle = np.zeros(len(gap))
    middle[enough] = np.nanmedian(gap[enough], axis=1)
    # A joint the figure only guesses (its reading was refused) may lie anywhere.
    worst = np.where(measured & (character.seen | ~character.rebuilt[:, None]), gap, 0).max(1)
    level = np.where(middle > OFF_HIGH, 3, np.where(middle > OFF_MEDIUM, 2, np.where(worst > OFF_JOINT, 1, 0)))
    # One frame whose neighbours both confirm most of the skeleton is a wild
    # reading that the cleanup rightly left out, not a skeleton off the body.
    vouches = (level == 0) & (measured.sum(1) >= measured.shape[1] / 2)
    between = np.zeros(len(gap), bool)
    between[1:-1] = vouches[:-2] & vouches[2:] & (shots[:-2] == shots[2:])
    level = np.where(between, 0, level)
    off, unmasked = np.zeros(len(gap)), np.zeros(len(gap), bool)
    wrong = np.zeros(measured.shape, bool)
    masks = (source or {}).get("masks") or {}
    for t in np.flatnonzero(character.rebuilt):
        wrong[t] = _off_reading(character, raw, t)
        if t in masks:
            picture = np.array([source["width"], source["height"]], float)
            off[t] = _off_own_mask(character, t, masks[t], picture, picture / size)
        else:
            unmasked[t] = character.shown[t]
    level = np.where((off > MOST) | wrong.any(1), np.maximum(level, 2), level)
    middle = np.maximum(middle, np.where(off > MOST, off, 0))
    who = character.id
    out = findings("off_body", who, character.shown & (level > 0), level, np.maximum(middle, worst), shots)
    for item in out:
        span = slice(item["start"], item["end"] + 1)
        far = OFF_JOINT if item["severity"] == "low" else OFF_MEDIUM
        away = (np.nan_to_num(gap[span]) > far) | wrong[span]
        item["fact"] = sorted(n for n, is_away in zip(character.names, away.any(0)) if is_away)
        if (off[span] > MOST).any():
            item["fact"].append("mask")
    if unmasked.any():
        stretches = ranges(unmasked, shots)
        out.append({"check": "mask_unmeasured", "person": who, "start": stretches[0][0], "end": stretches[-1][1],
                    "severity": "medium",
                    "note": "rebuilt skeleton has no person mask to compare with: film frames "
                            + ", ".join(f"{start + 1}-{end + 1}" for start, end in stretches)})
    unmeasured = np.zeros(len(gap), bool)
    for start, end in ranges(character.shown & ~measured.any(1), shots, bridge=0):
        unmeasured[start:end + 1] = end - start + 1 >= UNMEASURED_SECONDS * fps
    out += findings("unmeasured", who, unmeasured, "medium", shots=shots, bridge=0)
    # A reading too brief for the cleanup to show (someone leaving at the edge)
    # is not a skeleton that was lost.
    hidden = np.zeros(len(gap), bool)
    for start, end in ranges(~character.shown & (measured.sum(1) >= 2 * OFF_MIN_JOINTS), shots, bridge=0):
        hidden[start:end + 1] = end - start + 1 >= MIN_VISIBLE_SECONDS * fps
    return out + findings("lost_measured", who, hidden, "medium", shots=shots)


def _spike(steps, shots, window):
    """|step - typical step around it| per frame; steps[t] is frame t-1 -> t.
    Steps across a cut are ignored, so camera edits are never a jump."""
    inside = np.r_[False, shots[1:] == shots[:-1]]
    out = np.zeros(steps.shape[:-1])
    for t in np.flatnonzero(inside):
        near = [k for k in range(max(1, t - window), min(len(shots), t + window + 1))
                if k != t and inside[k] and shots[k] == shots[t]]
        if near:
            out[t] = np.linalg.norm(steps[t] - np.median(steps[near], axis=0), axis=-1)
    return out


def check_jumps(character, shots, fps=24.):
    xy, count = character.xy, len(character.xy)
    window = frames(WINDOW_SECONDS, fps)
    steps = np.zeros_like(xy)
    steps[1:] = xy[1:] - xy[:-1]
    both = np.r_[False, character.shown[1:] & character.shown[:-1]]
    size = character.size.copy()
    size[1:] = np.maximum(size[1:], size[:-1])
    root = 0
    moved = _spike(steps[:, root], shots, window) / size
    relative = steps - steps[:, root:root + 1]
    limbs = _spike(relative, shots, window) / size[:, None]
    # On a rebuilt figure every limb is a guess, and a jumping guess is on screen.
    around = character.rebuilt | np.r_[False, character.rebuilt[:-1]]
    each = np.where(character.seen | around[:, None], limbs, 0)
    limbs = each.max(1)
    ratio = np.ones(count)
    ratio[1:] = np.maximum(character.scale[1:] / character.scale[:-1], character.scale[:-1] / character.scale[1:])
    ratio[~np.r_[False, shots[1:] == shots[:-1]]] = 1
    who = character.id
    jumped = findings("limb_jump", who, both & (limbs > LIMB_SPIKE),
                      np.where(limbs > 1.6 * LIMB_SPIKE, 2, 1), limbs, shots)
    for item in jumped:
        span = slice(item["start"], item["end"] + 1)
        over = ((each[span] > LIMB_SPIKE) & both[span, None]).any(0)
        item["fact"] = sorted(n for n, wild in zip(character.names, over) if wild)
    return (findings("root_jump", who, both & (moved > ROOT_SPIKE),
                     np.where(moved > 2 * ROOT_SPIKE, 3, 2), moved, shots)
            + jumped
            + findings("size_jump", who, both & (ratio > SCALE_STEP),
                       np.where(ratio > SCALE_STEP ** 2, 3, 2), ratio, shots))


def check_flicker(character, shots, fps):
    """Short runs of shown or hidden inside a shot. A run that is bounded by a
    cut on both sides is the shot itself and is not flicker."""
    on, off = np.zeros(len(shots), bool), np.zeros(len(shots), bool)
    for shot in np.unique(shots):
        inside = np.flatnonzero(shots == shot)
        shown = character.shown[inside]
        edges = np.r_[0, np.flatnonzero(shown[1:] != shown[:-1]) + 1, len(shown)]
        for start, end in zip(edges[:-1], edges[1:]):
            inner = start > 0 and end < len(shown)
            if shown[start] and end - start < BLINK_ON_SECONDS * fps and (start > 0 or end < len(shown)):
                on[inside[start:end]] = True
            elif not shown[start] and inner and end - start < BLINK_OFF_SECONDS * fps:
                off[inside[start:end]] = True
    return (findings("flicker_on", character.id, on, "medium", shots=shots, bridge=0)
            + findings("flicker_off", character.id, off, "medium", shots=shots, bridge=0))


def check_swaps(character, shots):
    out = []
    for part, pair in (("arm", ("elbow", "wrist")), ("leg", ("knee", "ankle"))):
        left = character.column(*(f"{n}_L" for n in pair))
        right = character.column(*(f"{n}_R" for n in pair))
        if len(left) != 2 or len(right) != 2:
            continue
        l, r, size = character.xy[:, left], character.xy[:, right], character.size
        def cost(a, b):
            return np.linalg.norm(a[1:] - b[:-1], axis=2).mean(1)
        direct = np.r_[0, (cost(l, l) + cost(r, r)) / 2] / size
        crossed = np.r_[0, (cost(l, r) + cost(r, l)) / 2] / size
        apart = np.linalg.norm(l - r, axis=2).mean(1) / size
        mask = (np.r_[False, shots[1:] == shots[:-1]] & character.shown
                & (direct > SWAP_MIN_MOVE) & (apart > SWAP_MIN_APART) & (crossed < SWAP_RATIO * direct))
        out += [{**item, "fact": part}
                for item in findings("swap", character.id, mask, "medium", direct, shots, note=part, bridge=0)]
    return out


def _turn_vectors(rotations):
    """Rotation vector (degrees) from each frame to the next; steps[t] is t-1 -> t."""
    out = np.zeros((len(rotations), 3))
    matrices = [geometry.matrix_from_quat(q) for q in rotations]
    for t in range(1, len(matrices)):
        out[t] = np.degrees(cv2.Rodrigues(matrices[t - 1].T @ matrices[t])[0].ravel())
    return out


def check_camera(camera, count, active=None, fps=24.):
    """active: frames where a rig is shown; titles and black frames have no
    camera to measure and must not count against it."""
    if camera is None:
        return {"present": False}, []
    shots, found = [], []
    window = frames(WINDOW_SECONDS, fps)
    invalid = total = 0
    usable = np.zeros(count, bool)
    active = np.ones(count, bool) if active is None else active
    for shot in camera["shots"]:
        solved = shot["frames"]
        bad = sum(not f["valid"] for f in solved)
        for t, f in zip(range(shot["start"], shot["end"]), solved):
            usable[t] = f["valid"]
        invalid, total = invalid + bad, total + len(solved)
        shots.append({"index": shot["index"], "start": shot["start"], "end": shot["end"] - 1,
                      "kind": shot["kind"], "confidence": shot["confidence"], "invalid": bad,
                      "frames": len(solved)})
        if camera_schema.full_card(shot):
            whole = np.zeros(count, bool)
            whole[shot["start"]:shot["end"]] = True
            found += findings("camera_halved", "camera", whole, "medium",
                              note="Solved while the GPU was full (smaller depth window, or 3D not tried): solve the camera again.")
        parted = (shot.get("quality") or {}).get("rollParted")
        if parted is not None:          # medium: to be looked at, the camera is there
            whole = np.zeros(count, bool)
            whole[shot["start"]:shot["end"]] = True
            found += findings("camera_roll", "camera", whole, "medium",
                              note=f"The camera tilt changes {parted:.0f}° away from the horizon on the picture.")
        if len(solved) < 3:
            continue
        one = np.zeros(len(solved), int)
        turn = _spike(_turn_vectors([f["rotation"] for f in solved]), one, window)
        position = np.array([f["position"] for f in solved], float)
        move = _spike(np.diff(position, axis=0, prepend=position[:1]), one, window)
        move = move / max(1e-6, float(np.median(np.linalg.norm(position, axis=1))))
        fov = np.log([f["fovY"] for f in solved])
        zoom = _spike(np.diff(fov, prepend=fov[:1])[:, None], one, window)
        kinds = np.zeros((3, count))
        kinds[:, shot["start"]:shot["end"]] = [turn / CAMERA_TURN_DEG, move / CAMERA_MOVE, zoom / CAMERA_ZOOM]
        score = kinds.max(0)
        for item in findings("camera_jump", "camera", score > 1, np.where(score > 3, 3, 2), score):
            span = slice(item["start"], item["end"] + 1)
            item["fact"] = [n for n, k in zip(("turn", "move", "zoom"), kinds) if (k[span] > 1).any()]
            found.append(item)
    # Without rigs, every frame that shows a picture has a camera to measure.
    picture = np.ones(count, bool)
    for shot in camera["shots"]:
        if shot["kind"] == "blank":
            picture[shot["start"]:shot["end"]] = False
    alone = float((~usable & picture).sum() / picture.sum()) if picture.any() else 1.
    summary = {"present": True, "shots": shots, "frames_without_camera": int(count - total),
               "no_camera_share_all": round(alone, 3),
               "no_camera_share": round(float((~usable & active).sum() / max(1, active.sum())), 3),
               "invalid_share": round(invalid / max(1, total), 3),
               "by_kind": dict(Counter(f"{s['kind']}/{s['confidence']}" for s in shots))}
    return summary, found


def motion_checks(doc, characters, paired, cuts, raw_of=None):
    """Picture-only checks of the served skeletons; cuts are the confirmed ones."""
    shots = shot_ids(cuts, doc["frameCount"])
    found = check_duplicates(characters, shots, paired, doc["fps"])
    for character in characters:
        if character.index in paired:
            found += check_off_body(character, paired[character.index], shots, doc["fps"],
                                    (raw_of or {}).get(character.index), (doc["width"], doc["height"]))
        found += check_jumps(character, shots, doc["fps"]) + check_flicker(character, shots, doc["fps"])
        found += check_swaps(character, shots)
    active = np.zeros(doc["frameCount"], bool)
    for character in characters:
        active |= character.shown
    camera, jumps = check_camera(doc["camera"], doc["frameCount"], active, doc["fps"])
    return found + jumps, camera


def check_readers(characters, paired, raws_by_character, shots, fps=24.):
    """Frames where the two pose readers disagreed (rig.json source "disputed")."""
    out = []
    for character in characters:
        raw = raws_by_character.get(character.index)
        if raw is None:
            continue
        mask = np.zeros(len(shots), bool)
        disputed = [set() for _ in shots]
        for t, frame in enumerate(raw["frames"][:len(shots)]):
            disputed[t] = {name for name, j in frame["joints"].items() if j.get("source") == "disputed"}
            mask[t] = bool(disputed[t])
        places = sorted(findings("readers_disagree", character.id, mask & character.shown, "medium", shots=shots,
                                 bridge=frames(READERS_GAP_SECONDS, fps)),
                        key=lambda i: (i["start"] - i["end"], i["start"]))
        for part in places:
            part["fact"] = sorted(set().union(*disputed[part["start"]:part["end"] + 1]))
        if places:
            out.append(grouped("readers_disagree", character.id, places, "medium",
                               f"{len(places)} stretches, longest first"))
    return out
