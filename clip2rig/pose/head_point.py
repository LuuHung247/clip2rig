"""Where the middle of the head is, frame by frame.

The rig's "nose" joint is the tip of the face, so a head drawn around it sits
in front of the skull in profile. The readers also see the ears and eyes: the
point between the ears is the middle of the head from every side. When the
ears are not seen, the eyes and then the nose stand in, each corrected by how
far it sat from the ears on the frames around it, so the point does not jump.

The pose dicts carry the marks under the keys in MARKS until split() takes
them out; no joint list downstream sees them. Served frames carry
"headOffset", the head point relative to the neck in video pixels, so it
follows the neck in every bone mode.

"headRadius" is measured on the subject mask, to the sides of the head point: a
cartoon's head is not a share of its torso. Where too few frames of a shot show
it, the human share RADIUS stands in.
"""

from bisect import bisect_right
import gzip
import json
import logging
from pathlib import Path

import numpy as np

from clip2rig import atomic
from clip2rig.pose import head_mark

# COCO-17 and MHR70 share these indices.
MARKS = {"ears": (3, 4), "eyes": (1, 2)}
FILE = "head-marks.json"
# Same confidence the readers ask of a joint.
SEEN = .35
# In torso lengths: a mark farther from the neck belongs to nobody's head.
REACH = 1.2
# A stored reading whose nose is this far from the exported one saw someone else.
SAME_HEAD = .5
CUTOFF_HZ = 4.
# A run without any torso borrows this many of the ones nearest in time.
FEW_TORSOS = 5
# A torso this much shorter than the run's usual one is not to be trusted.
SHORT_TORSO = .5
# In torso lengths: a mark this close to the picture border, or past it, is
# squeezed against it, so it does not say where the head is.
EDGE = .1
# Seconds over which a frame without a reading goes from the head its
# neighbours show to the person's usual one.
RAMP = .25


def marks(points, good):
    """{name: (point, seen)} from one reader's keypoints; good is per index."""
    found = {}
    for name, pair in MARKS.items():
        seen = [i for i in pair if good[i]]
        found[name] = (np.mean([points[i] for i in (seen or pair)], axis=0), bool(seen))
    return found


def body(joints):
    """The joints of a pose dict without the head marks."""
    return {name: value for name, value in joints.items() if name not in MARKS}


def split(observations):
    """Take the marks out of the pose dicts, in place.
    Returns one {name: [x, y]} per frame."""
    found = []
    for reading in observations:
        entry = {}
        for name in MARKS:
            value = reading.pop(name, None) if reading is not None else None
            if value is not None and value[1]:
                entry[name] = [round(float(v), 2) for v in value[0]]
        found.append(entry)
    return found


def save(folder, observations):
    found = split(observations)
    path = Path(folder) / FILE
    try:
        if any(found):
            atomic.write_text(path, json.dumps(found, separators=(",", ":")))
        else:
            path.unlink(missing_ok=True)
    except OSError:
        logging.warning("Could not write %s", path, exc_info=True)


def _from_diag(folder):
    """{frame: marks and nose} from the RTMPose readings kept in diag/."""
    path = Path(folder) / "diag" / "frames.jsonl.gz"
    found = {}
    if not path.is_file():
        return found
    names = {"ears": ("left_ear", "right_ear"), "eyes": ("left_eye", "right_eye")}
    try:
        with gzip.open(path, "rt", encoding="utf-8") as rows:
            for line in rows:
                row = json.loads(line)
                if not row.get("rtmpose"):
                    continue
                reading, entry = row["rtmpose"][-1], {}
                for name, pair in names.items():
                    seen = [reading[n][:2] for n in pair if n in reading and reading[n][2] >= SEEN]
                    if seen:
                        entry[name] = np.mean(seen, axis=0).tolist()
                if entry:
                    nose = reading.get("nose")
                    if nose and nose[2] >= SEEN:
                        entry["nose"] = nose[:2]
                    found[row["frame"]] = entry
    except (OSError, ValueError, KeyError):
        logging.warning("Could not read head marks from %s", path, exc_info=True)
    return found


def _masks(folder):
    """{frame: Mask} from the job's newest mask cache, or {}."""
    from clip2rig.tracking.mask_pose import MaskStore

    found = sorted((Path(folder) / "cache").glob("masks-v*.json"), key=lambda path: path.stat().st_mtime)
    if not found:
        return {}
    try:
        return MaskStore.decode(json.loads(found[-1].read_text(encoding="utf-8"))).masks
    except (OSError, ValueError, KeyError):
        logging.warning("Could not read masks from %s", found[-1], exc_info=True)
        return {}


def _side_reach(mask, centre, up, cap, size):
    """How far the mask goes from centre to the sides of the neck-to-head line
    (SIDES), in pixels; None where the centre is off it or it runs on."""
    if not mask.covers([centre], 0)[0]:
        return None
    cell = (mask.box[2:] - mask.box[:2]) / mask.grid.shape[::-1]
    step = max(1., float(cell.min()) / 2)
    distance = np.arange(step, cap + step, step)
    angles = SIDES + np.arctan2(up[1], up[0])
    points = centre + distance[None, :, None] * np.column_stack((np.cos(angles), np.sin(angles)))[:, None]
    column, row = np.moveaxis(np.floor((points - mask.box[:2]) / cell).astype(int), 2, 0)
    on = (column >= 0) & (column < mask.grid.shape[1]) & (row >= 0) & (row < mask.grid.shape[0])
    on[on] = mask.grid[row[on], column[on]]
    first = np.argmin(on, axis=1)
    edge = points[np.arange(len(angles)), first]
    ends = ~on[np.arange(len(angles)), first] & (edge >= 0).all(axis=1) & (edge < size).all(axis=1)
    if ends.sum() < len(angles) / 2 + 1:
        return None
    return float(np.percentile(distance[first[ends]] - step / 2, 75))


def head_sizes(data, masks):
    """{frame: head radius in pixels} on the frames whose mask shows it."""
    found = offsets(data) if masks else None
    if found is None:
        return {}
    frames = data["frames"]
    units = _units(_torsos(frames), _keys(data))
    sizes = {}
    for i, (frame, offset) in enumerate(zip(frames, found)):
        joints = frame["joints"]
        neck = joints["neck"]
        if i not in masks or not frame.get("available", True) or neck["status"] == "missing":
            continue
        centre = np.array([neck["x"], neck["y"]]) + offset
        # A hand or an elbow at the head widens what the mask shows there.
        if any(np.hypot(joints[name]["x"] - centre[0], joints[name]["y"] - centre[1]) <= ARM_CLEAR * units[i]
               for name in ARMS if name in joints and joints[name]["status"] != "missing"):
            continue
        up = offset if np.hypot(*offset) > 1 else np.array([0., -1.])
        reach = _side_reach(masks[i], centre, up, REACH * units[i], (data["width"], data["height"]))
        if reach is not None:
            sizes[i] = reach
    return sizes


def read_raw(rig_path, said=None):
    """A job's rig.json with "headMarks" on the frames that have them: from
    head-marks.json, else from the stored diagnostics; their "size" from the
    masks, which a scene's copy of a job gets through head-marks.json instead;
    "headSize" the head size somebody said for this person, if anyone did (said:
    those marks as the caller read them).
    Nothing is written."""
    rig_path = Path(rig_path)
    data = json.loads(rig_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("frames"), list):
        raise ValueError(f"{rig_path.name} is not a rig: it has no list of frames.")
    stored = rig_path.parent / FILE
    saved = json.loads(stored.read_text(encoding="utf-8")) if stored.is_file() else []
    older = _from_diag(rig_path.parent)
    for i, frame in enumerate(data["frames"]):
        entry = (saved[i] if i < len(saved) else None) or older.get(i)
        if entry:
            frame["headMarks"] = entry
    for i, size in head_sizes(data, _masks(rig_path.parent)).items():
        data["frames"][i]["headMarks"] = {**data["frames"][i].get("headMarks", {}), "size": round(size, 2)}
    said = head_mark.load(rig_path.parent)["marks"] if said is None else said
    if said:
        data["headSize"] = said
    return data


def _torsos(frames):
    """Neck to pelvis in pixels, NaN where either is missing."""
    torso = np.full(len(frames), np.nan)
    for i, frame in enumerate(frames):
        neck, pelvis = (frame["joints"][n] for n in ("neck", "pelvis"))
        if neck["status"] != "missing" and pelvis["status"] != "missing":
            torso[i] = np.hypot(pelvis["x"] - neck["x"], pelvis["y"] - neck["y"])
    return torso


def _keys(data):
    """(section, shot) of every frame: the size on screen holds within one."""
    cuts = sorted(set(data.get("cuts", ())))
    return [(frame.get("section"), bisect_right(cuts, i)) for i, frame in enumerate(data["frames"])]


def _units(torso, keys):
    """The usual torso of each frame's (section, shot), not of the whole clip:
    a far shot would set a size that rejects every head of a close one. None
    when no frame has a torso."""
    known = np.flatnonzero(np.isfinite(torso))
    if not len(known):
        return None
    members = {}
    for i, key in enumerate(keys):
        members.setdefault(key, []).append(i)
    units = np.empty(len(torso))
    for frames in members.values():
        own = torso[frames][np.isfinite(torso[frames])]
        if not len(own):
            nearest = np.argsort(np.abs(known - np.median(frames)), kind="stable")[:FEW_TORSOS]
            own = torso[known[nearest]]
        units[frames] = np.median(own)
    return units


def _squeezed(point, picture, margin):
    """Is the point at or past the border of picture=(width, height)?"""
    return picture is not None and not all(margin <= value <= size - margin for value, size in zip(point, picture))


def _offsets(frames, keys, picture=None):
    """(offset from the neck in torso lengths per source, torso unit per frame)."""
    count = len(frames)
    torso = _torsos(frames)
    found = {name: np.full((count, 2), np.nan) for name in ("ears", "eyes", "nose")}
    read = []  # (frame, its marks, neck, exported nose)
    for i, frame in enumerate(frames):
        joints = frame["joints"]
        neck, nose = (joints[n] for n in ("neck", "nose"))
        if neck["status"] == "missing":
            continue
        at = np.array([neck["x"], neck["y"]])
        entry = frame.get("headMarks", {})
        seen = nose["status"] == "tracked"
        if seen:
            found["nose"][i] = np.array([nose["x"], nose["y"]]) - at
        read.append((i, entry, at, (nose["x"], nose["y"]) if seen else None))
    units = _units(torso, keys)
    if units is None or np.nanmedian(torso) < 4:
        return None, None
    # Without a torso that fits its run, a frame may be no body at all: there
    # the smaller of the run's and the clip's size bounds what is believed.
    trusted = torso >= SHORT_TORSO * units
    bound = np.where(trusted, units, np.minimum(units, np.nanmedian(torso)))
    bound = np.maximum(bound, 4.)
    units = np.maximum(units, 4.)
    for i, entry, at, nose in read:
        if nose is not None and "nose" in entry and np.hypot(*np.subtract(entry["nose"], nose)) > SAME_HEAD * bound[i]:
            continue
        if nose is not None and _squeezed(nose, picture, EDGE * units[i]):
            found["nose"][i] = np.nan
        for name in ("ears", "eyes"):
            if name in entry and not _squeezed(entry[name], picture, EDGE * units[i]):
                found[name][i] = np.subtract(entry[name], at)
    for values in found.values():
        values[np.hypot(*values.T) > REACH * bound] = np.nan
        values /= units[:, None]
    return found, units


def _merged(found):
    """One estimate of the ear midpoint per frame (NaN where nothing is seen)."""
    ears = found["ears"]
    result = ears.copy()
    for name in ("eyes", "nose"):
        values = found[name]
        both = np.flatnonzero(np.isfinite(values[:, 0]) & np.isfinite(ears[:, 0]))
        need = np.flatnonzero(np.isnan(result[:, 0]) & np.isfinite(values[:, 0]))
        if not len(need):
            continue
        shift = np.zeros((len(need), 2))
        if len(both):
            for axis in (0, 1):
                shift[:, axis] = np.interp(need, both, ears[both, axis] - values[both, axis])
        result[need] = values[need] + shift
    return result


def _torso_angles(frames):
    """Direction from the pelvis to the neck per frame, held or bridged where
    either is missing; straight up where no frame has both."""
    angles = np.full(len(frames), np.nan)
    for i, frame in enumerate(frames):
        neck, pelvis = (frame["joints"][n] for n in ("neck", "pelvis"))
        if neck["status"] != "missing" and pelvis["status"] != "missing":
            angles[i] = np.arctan2(neck["y"] - pelvis["y"], neck["x"] - pelvis["x"])
    known = np.flatnonzero(np.isfinite(angles))
    if not len(known):
        return np.full(len(frames), -np.pi / 2)
    return np.interp(np.arange(len(frames)), known, np.unwrap(angles[known]))


def _smoothed(merged, active, keys, fps):
    """merged, bridged and smoothed within each run; the median elsewhere."""
    from clip2rig.motion.readings import runs
    from clip2rig.motion.motion_filter import lowpass

    smooth = np.tile(np.nanmedian(merged, axis=0), (len(merged), 1))
    for begin, end in runs(active, keys):
        part = merged[begin:end]
        known = np.flatnonzero(np.isfinite(part[:, 0]))
        if not len(known):
            continue
        filled = np.column_stack([np.interp(np.arange(end - begin), known, part[known, axis])
                                  for axis in (0, 1)])
        # A median first: one swapped reading must not drag its neighbours.
        padded = np.pad(filled, ((2, 2), (0, 0)), mode="edge")
        filled = np.median(np.lib.stride_tricks.sliding_window_view(padded, 5, axis=0), axis=2)
        smooth[begin:end] = np.column_stack([lowpass(filled[:, axis], fps, CUTOFF_HZ) for axis in (0, 1)])
    return smooth


def track(data, figure=None):
    """(head point minus neck in pixels, whether the head was read) per frame,
    or None when the job has no head marks. data: rig.json frames with
    "headMarks" (see read_raw). figure: the size of the figure per frame, in any
    unit; the usual torso of the shot when not given.

    A read frame keeps what was read. Without a reading the length is the
    person's usual one at the figure's size on that frame, and only the
    direction comes from the neighbours, relative to the torso."""
    from clip2rig.motion.readings import runs

    frames = data["frames"]
    if not any(frame.get("headMarks") for frame in frames):
        return None
    keys = _keys(data)
    picture = (data["width"], data["height"]) if data.get("width") else None
    found, units = _offsets(frames, keys, picture)
    if found is None:
        return None
    # Frames with a reading keep the value it had with every mark counted: the
    # border rule below changes only what fills the frames without one.
    every = _merged(_offsets(frames, keys)[0])
    merged = _merged(found)
    read = np.isfinite(merged[:, 0])
    # A job whose marks are all pressed against the border still has a head: the
    # typical one, filled everywhere.
    squeezed_only = not read.any()
    if squeezed_only:
        merged, read = every, np.isfinite(every[:, 0])
    if not read.any():
        return None
    fps = float(data["fps"])
    active = np.array([frame.get("available", True) for frame in frames], dtype=bool)
    read &= active
    smooth = _smoothed(merged, active, keys, fps) * units[:, None]
    kept = _smoothed(every, active, keys, fps) * units[:, None]
    if not read.any():
        return smooth, read

    figure = units if figure is None else np.asarray(figure, float)
    usual = float(np.median(np.hypot(*(merged[read] * units[read, None]).T) / figure[read]))
    torso = _torso_angles(frames)
    turn = np.angle(np.exp(1j * (np.arctan2(smooth[:, 1], smooth[:, 0]) - torso)))
    rel = np.full(len(frames), np.median(turn[read]))
    far = np.ones(len(frames))
    for begin, end in runs(active, keys):
        known = np.flatnonzero(read[begin:end])
        if not len(known):
            continue
        steps = np.arange(end - begin)
        rel[begin:end] = np.interp(steps, known, np.unwrap(turn[begin:end][known]))
        away = np.min(np.abs(steps[:, None] - known[None]), axis=1)
        far[begin:end] = np.clip(away / max(RAMP * fps, 1.), 0., 1.)
    if squeezed_only:
        far, read = np.ones(len(frames)), np.zeros(len(frames), bool)
    length = (1 - far) * np.hypot(*smooth.T) + far * usual * figure
    angle = torso + rel
    made = length[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
    return np.where(read[:, None], kept, made), read


def offsets(data):
    """Per frame head point minus neck in pixels, or None (see track)."""
    found = track(data)
    return None if found is None else found[0]


# The bones the exported files add: neck to the middle of the head, and on top
# of it one of constant length that carries the head circle. A layer bound to a
# bone is squashed by that bone's scale, and the first one changes length.
BONE, TOP = "head_center", "head_top"
# The head's radius in torso lengths of a human, where the mask shows none.
RADIUS = .17
# The readers' ear midpoint lies below the middle of the head circle: the head
# point is lifted by this many radii along the neck-to-head line.
LIFT = .25
# Rays to the sides of the head, from the neck-to-head line.
SIDES = np.radians([-110, -90, -70, 70, 90, 110])
# A shot needs this many frames with a measured head.
SIZES_NEEDED = 8
ARMS = ("left_elbow", "right_elbow", "left_front_paw", "right_front_paw")
# In torso lengths: an arm joint this close to the head point hides its outline.
ARM_CLEAR = .45


def _radii(frames):
    """The head circle's radius per frame, in pixels: the one attach() gave,
    else a share of the usual torso following the fixed bones' "scale"."""
    if all("headRadius" in f for f in frames):
        return np.array([f["headRadius"] for f in frames], dtype=float)
    scale = np.array([frame.get("scale", 1.) for frame in frames], dtype=float)
    torso = [np.hypot(f["joints"]["neck"]["x"] - f["joints"]["pelvis"]["x"],
                      f["joints"]["neck"]["y"] - f["joints"]["pelvis"]["y"]) for f in frames]
    return RADIUS * float(np.median(torso / scale)) * scale


def attach(served, raw):
    """served motion with "headOffset", "headRadius" (pixels) and "headState" on
    every frame, when raw has head marks. headState: "tracked" the head was
    read, "inferred" it was filled, "missing" it is outside the picture.
    With "headSize" (head_mark) the radius is what was said, at the figure's
    size on each frame, with or without head marks of the readers."""
    from clip2rig.motion import guess

    scaled = any("scale" in frame for frame in served["frames"])
    figure = [frame.get("scale", 1.) for frame in served["frames"]] if scaled else None
    if figure is not None and len(figure) != len(raw["frames"]):
        return served
    said = raw.get("headSize")
    found = track(raw, figure)
    automatic = found is not None and len(found[0]) == len(served["frames"])
    if not automatic:
        if not said:
            return served
        found = _towards_face(served["frames"], head_mark.radii(served, said))
    picture = (raw["width"], raw["height"]) if raw.get("width") else None
    offsets, readings = found
    if not automatic:
        radii = head_mark.radii(served, said)
    elif any("scale" in frame for frame in served["frames"]):
        radii = _radii(served["frames"])
    else:
        torso = _torsos(served["frames"])
        keys = _keys(raw)
        units = _units(torso, keys)
        radii = RADIUS * (units if units is not None else np.zeros(len(served["frames"])))
        seen = {}
        for key, frame in zip(keys, raw["frames"]):
            # A scene's copy blanks the frames that show another member.
            if "size" in frame.get("headMarks", {}) and frame["joints"]["neck"]["status"] != "missing":
                seen.setdefault(key, []).append(frame["headMarks"]["size"])
        usual = {key: np.median(values) for key, values in seen.items() if len(values) >= SIZES_NEEDED}
        radii = np.array([usual.get(key, radius) for key, radius in zip(keys, radii)])
    radii = _never_nothing(radii, offsets)
    if said and automatic:
        radii = head_mark.radii(served, said, radii)
    offsets = offsets + LIFT * radii[:, None] * _directions(offsets)
    outside = np.array([_squeezed((f["joints"]["neck"]["x"] + offset[0], f["joints"]["neck"]["y"] + offset[1]),
                                  picture, 0) for f, offset in zip(served["frames"], offsets)], bool)
    # Settled like the guess marks: a head on the border must not flicker.
    present = np.array([f.get("available", True) for f in served["frames"]], bool)
    settled = guess.steady(outside[:, None], present, served.get("cuts", ()), float(raw["fps"]))[:, 0]
    outside = np.where(present, settled, outside)
    # A head without a reading too, and only ever towards the guess: a single
    # filled frame is stretched, a short reading between two is not claimed.
    unread = ~np.asarray(readings, bool)
    settled = guess.steady(unread[:, None], present, served.get("cuts", ()), float(raw["fps"]))[:, 0]
    unread = np.where(present, settled, unread)
    frames = [{**frame, "headOffset": [round(float(v), 2) for v in offset],
               "headState": "missing" if gone else "inferred" if guessed else "tracked"}
              for frame, offset, guessed, gone in zip(served["frames"], offsets, unread, outside)]
    return {**served, "frames": [{**frame, "headRadius": round(float(radius), 2)}
                                 for frame, radius in zip(frames, radii)]}


# A head's radius as a share of the neck-to-head line, where no torso says it.
OF_NECK_LINE = .55


def _never_nothing(radii, offsets):
    """A frame without a torso anywhere near has no share of it: the usual radius
    of the other frames, else a share of the neck-to-head line, else one pixel."""
    good = np.isfinite(radii) & (radii > 0)
    if good.all():
        return radii
    length = np.hypot(*offsets.T)
    length = length[np.isfinite(length) & (length > 0)]
    usual = (float(np.median(radii[good])) if good.any()
             else OF_NECK_LINE * float(np.median(length)) if len(length) else 1.)
    return np.where(good, radii, usual)


def _towards_face(frames, radii):
    """(head point minus neck per frame, whether it was read) for a rig without
    head marks: towards the nose, else straight up by a radius. A head with a
    nose to point at counts as read."""
    offsets = np.column_stack([np.zeros(len(frames)), -np.asarray(radii)])
    read = np.zeros(len(frames), bool)
    for i, frame in enumerate(frames):
        neck, nose = frame["joints"]["neck"], frame["joints"].get("nose")
        if nose and nose["status"] != "missing" and neck["status"] != "missing":
            offsets[i], read[i] = (nose["x"] - neck["x"], nose["y"] - neck["y"]), True
    return offsets, read


def _directions(offsets):
    """Unit vectors along the neck-to-head bone; straight up where it has no length."""
    length = np.hypot(*offsets.T)[:, None]
    return np.where(length > 1e-6, offsets / np.maximum(length, 1e-6), [0., -1.])


def with_bone(data):
    """Served motion with the head point as more joints, for the Moho export
    (BONE: neck to the middle of the head, TOP: on top of it, as long as the
    head's radius).
    Unchanged without "headOffset"."""
    frames = data["frames"]
    if "headOffset" not in frames[0]:
        return data
    offsets = np.array([frame["headOffset"] for frame in frames], dtype=float)
    scale = np.array([frame.get("scale", 1.) for frame in frames], dtype=float)
    tips = _directions(offsets) * _radii(frames)[:, None]
    read = np.array([f.get("available", True) and all(f["joints"][n]["status"] != "missing" for n in ("neck", "pelvis"))
                     for f in frames], dtype=bool)
    usual = _usual(np.hypot(*offsets.T) / scale, read)
    result = []
    for frame, offset, tip, size in zip(frames, offsets, tips, np.hypot(*offsets.T) / scale):
        neck = frame["joints"]["neck"]
        # The head is never surer than the neck, and says so where it was filled or is out of the picture.
        state = frame.get("headState", "tracked")
        neck = {**neck, "status": neck["status"] if "missing" == neck["status"] or state == "tracked" else state}
        centre = {**neck, "x": neck["x"] + float(offset[0]), "y": neck["y"] + float(offset[1])}
        top = {**neck, "x": centre["x"] + float(tip[0]), "y": centre["y"] + float(tip[1])}
        factors = ({"lengthFactors": {**frame["lengthFactors"], BONE: float(size / usual), TOP: 1.}}
                   if "lengthFactors" in frame else {})
        marked = frame.get("drawAsGuess", ())
        if "nose" in marked:
            factors["drawAsGuess"] = [*marked, BONE, TOP]
        result.append({**frame, "joints": {**frame["joints"], BONE: centre, TOP: top}, **factors})
    return {**data, "bones": [*data["bones"], ["neck", BONE], [BONE, TOP]], "frames": result}


def _usual(values, read):
    """The median over the frames whose torso was read: a guessed joint sets no size."""
    return max(float(np.median(values[read] if read.any() else values)), 1e-9)


def with_joint(character):
    """The same for a motion.json character with "headCenter"."""
    if "headCenter" not in character or any(j["name"] == BONE for j in character["joints"]):
        return character
    joints = {joint["name"]: joint for joint in character["joints"]}
    at = {name: np.asarray(character["positions"][name], float) for name in ("neck", "hips")}
    centre = np.asarray(character["headCenter"], float)
    scale = np.asarray(character["scale"], float)
    length = np.hypot(*(centre - at["neck"]).T) / scale
    read = np.all([np.asarray(character["states"][n]) != "missing" for n in ("neck", "hips")], axis=0)
    read &= np.asarray(character.get("present", read), bool)        # nor does a frame without the person
    torso = _usual(np.hypot(*(at["neck"] - at["hips"]).T) / scale, read)
    if not read.any() and "headRadius" in character:
        # No torso on any frame: its usual length is that of a human with this head.
        torso = _usual(np.asarray(character["headRadius"], float) / scale, np.ones(len(scale), bool)) / RADIUS
    spine = float(np.hypot(*np.subtract(joints["neck"]["rest"], joints["hips"]["rest"])))
    usual = _usual(length, read)
    rest = np.add(joints["neck"]["rest"], [0., max(spine * usual / torso, 1e-3)])
    radius = np.asarray(character.get("headRadius", RADIUS * torso * scale), float)
    top = centre + _directions(centre - at["neck"]) * radius[:, None]
    factors = character.get("lengthFactors")
    if factors is not None:
        factors = {**factors, BONE: (length / usual).tolist(), TOP: [1.] * len(length)}
    added = [(BONE, "neck", rest), (TOP, BONE, np.add(rest, [0., RADIUS * spine]))]
    states = character["states"]["neck"]
    if "headState" in character:
        states = [neck if neck == "missing" or head == "measured" else head
                  for neck, head in zip(states, character["headState"])]
    # The head's bones are a guess whenever the bone to the face is.
    face = next((j["name"] for j in character["joints"] if j["bone"] == "head"), "neck")
    marked = character.get("drawAsGuess", {})
    if face in marked:
        marked = {**marked, BONE: marked[face], TOP: marked[face]}
    return {**character, **({"drawAsGuess": marked} if marked else {}), **({"lengthFactors": factors} if factors is not None else {}),
            "joints": [*character["joints"],
                       *({"name": name, "parent": parent, "bone": name,
                          "rest": [round(float(v), 5) for v in at_rest]} for name, parent, at_rest in added)],
            "positions": {**character["positions"], BONE: character["headCenter"], TOP: top.tolist()},
            "states": {**character["states"], BONE: states, TOP: states}}
