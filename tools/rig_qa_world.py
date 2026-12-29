"""Checks that need the rig and the camera together, and who owns a finding.

rig: the skeleton is wrong in the picture itself. camera: the skeleton is right
but the camera does not explain the background. integration: both are right
alone and wrong together. unclear: the reason is in the note.
"""

import numpy as np

from clip2rig.camera import geometry
from clip2rig.camera.export import common as camera_common
from clip2rig.interchange import place
from tools.rig_qa_common import findings, frames
from tools.rig_qa_scene import CUT_STAYS

# Background residual (screen units over a few frames) above which the camera is wrong.
CAMERA_DRIFT, CAMERA_DRIFT_HIGH = .025, .08
UNSEEN_SECONDS = .5          # shorter gaps are a few frames between two measured ones
CUT_TOLERANCE = 2
# A planted foot: moves with the background around it, for long enough. Its
# speed against that background, and its creep, as shares of the body size.
PLANT_SECONDS, PLANT_SPEED, PLANT_TOTAL, NEAR_POINTS = .4, .29, .04, 30
# World movement, as a share of the person's height in the world.
SLIDE_MEDIUM, SLIDE_HIGH, WORLD_JUMP = .15, .35, .25
WINDOW_SECONDS = 1 / 6        # the neighbours that say what a usual step is
DRIFT_GAP_SECONDS = .08      # drift this close together is one stretch
# The served foot leaving the measured one by this share of the body is a rig fault.
RIG_DEPARTS = .08
REPROJECT_PIXELS = 2.
PICTURE_FAULTS = ("off_body", "wrong_person", "duplicate", "root_jump", "limb_jump", "size_jump", "swap",
                  "rig_without_person")


def finding(check, person, start, end, severity, owner, note="", value=None):
    item = {"check": check, "person": person, "start": int(start), "end": int(end), "severity": severity,
            "owner": owner}
    if value is not None:
        item["value"] = round(float(value), 3)
    if note:
        item["note"] = note
    return item


def _near(value, others):
    return any(abs(value - other) <= CUT_TOLERANCE for other in others)


def confirmed_cuts(doc_cuts, seen):
    """Cuts the checks may rely on: listed and visible in the video, so a list
    with extra cuts cannot switch the jump, swap and flicker checks off."""
    return [cut for cut in doc_cuts if _near(cut, seen)]


def title_card_cuts(camera):
    """Shot starts between two blank shots (title cards). No camera and no rig
    relies on them, and text on black is often missed by the video cut detector."""
    shots = camera["shots"] if camera else []
    return [shot["start"] for before, shot in zip(shots, shots[1:]) if before["kind"] == shot["kind"] == "blank"]


def fade_cuts(camera, thumbs):
    """Camera shot starts in the middle of a fade or wipe: no hard cut is expected
    there. The camera declares the mixed frames; the picture has to agree that it
    changed from one end of them to the other."""
    out = []
    for shot in camera["shots"][1:] if camera else []:
        mixed = (shot.get("transition") or {}).get("in", 0)
        first, last = shot["start"] - mixed, min(shot["start"] + mixed, len(thumbs) - 1)
        if mixed > 0 and first >= 0 and np.abs(thumbs[last].astype(int) - thumbs[first]).mean() > CUT_STAYS:
            out.append(shot["start"])
    return out


def camera_cut_list(camera, skip):
    return [shot["start"] for shot in camera["shots"][1:] if shot["start"] not in skip]


def check_cuts(seen, camera_cuts, rig_cuts, doc_cuts):
    out = []
    for owner, cuts in (("camera", camera_cuts), ("rig", rig_cuts)):
        if cuts is None:
            continue
        for cut in cuts:
            if not _near(cut, seen):
                out.append({**finding("cut_mismatch", owner, cut, cut, "medium", owner, "a cut the video does not have"), "fact": "extra"})
        for cut in seen:
            if not _near(cut, cuts):
                out.append({**finding("cut_mismatch", owner, cut, cut, "medium", owner, "a cut seen in the video is missing"), "fact": "missed"})
    known = [*(camera_cuts or []), *(rig_cuts or [])]
    for cut in doc_cuts:
        if not _near(cut, seen) and not _near(cut, known):
            out.append(finding("cut_mismatch", "motion.json", cut, cut, "medium", "integration",
                               "cut absent from rig, camera or video"))
    return out


def check_contract(doc, video, raws):
    """Frame count, size and fps must agree. video: ((w, h), count, fps)."""
    (width, height), count, fps = video
    camera = doc["camera"]
    sources = [("integration", "motion.json", doc["width"], doc["height"], doc["frameCount"], doc["fps"])]
    if camera:
        sources.append(("camera", "camera", camera["width"], camera["height"], camera["frameCount"], camera["fps"]))
    sources += [("rig", "rig.json", r["width"], r["height"], len(r["frames"]), r["fps"]) for r in raws]
    out = []
    for owner, name, w, h, n, rate in sources:
        wrong = [label for label, bad in (("picture aspect", abs(w / h - width / height) > .01),
                                          ("frame count", abs(n - count) > 1), ("fps", abs(rate - fps) > .05)) if bad]
        if wrong:
            out.append(finding("mismatch", name, 0, count - 1, "high", owner, f"differs from the video: {', '.join(wrong)}"))
    return out


def camera_arrays(camera, count):
    """Per-frame positions, rotations, fovY as the exporters hold them; known marks the solved frames."""
    keys = camera_common.camera_keys(camera)
    held = [keys[min(t, len(keys) - 1)] for t in range(count)]
    known = np.zeros(count, bool)
    for shot in camera["shots"]:
        for f in shot["frames"]:
            if f["frame"] < count:
                known[f["frame"]] = f["valid"]
    return (np.array([k.position for k in held], float), np.array([k.rotation for k in held], float),
            np.array([k.fov_y for k in held], float), known)


def check_projection(doc, data, world, arrays):
    """World joints must land on the video where the document says they are."""
    positions, rotations, fov, known = arrays
    screen, half = place.screen_points(data), doc["height"] / 2
    error = np.zeros(len(world))
    for t in np.flatnonzero(known):
        seen = geometry.project(world[t], positions[t], rotations[t], fov[t])
        gap = np.linalg.norm(seen - screen[t], axis=1) * half
        error[t] = np.inf if not np.isfinite(gap).all() else gap.max()
    bad = np.flatnonzero(error > REPROJECT_PIXELS)
    if not len(bad):
        return []
    return [finding("reprojection", data["id"], bad[0], bad[-1], "high", "integration",
                    f"{len(bad)} frames reproject off the video", min(1e6, error[bad].max()))]


def background_flow(steps, t, point):
    """Where the background around `point` of frame t-1 is in frame t."""
    if t not in steps or len(steps[t][0]) < NEAR_POINTS // 2:
        return None
    before, after = steps[t]
    near = np.argsort(np.linalg.norm(before - point, axis=1))[:NEAR_POINTS]
    return point + np.median(after[near] - before[near], axis=0)


def planted_runs(foot, size, steps, shots, fps):
    """[(start, end)] where the foot (T, 2 pixels, NaN unknown) rides the background."""
    out, start, carried = [], None, None
    for t in range(1, len(foot) + 1):
        still = False
        if t < len(foot) and shots[t] == shots[t - 1] and np.isfinite(foot[t - 1:t + 1]).all():
            here = background_flow(steps, t, foot[t - 1])
            if here is not None and np.linalg.norm(foot[t] - here) < PLANT_SPEED / fps * size[t]:
                # The same spot carried along since the start catches slow creep.
                carried = background_flow(steps, t, foot[t - 1] if start is None else carried)
                still = carried is not None and np.linalg.norm(foot[t] - carried) < PLANT_TOTAL * size[t]
        if still:
            start = t - 1 if start is None else start
        elif start is not None:
            if t - start >= PLANT_SECONDS * fps:
                out.append((start, t - 1))
            start = None
    return out


class Judge:
    """Decides who owns a world fault from what is known about rig and camera."""

    def __init__(self, picture, drift, camera_jumps):
        self.picture = [i for i in picture if i["check"] in PICTURE_FAULTS]
        self.drift, self.camera_jumps = drift, camera_jumps

    def rig_bad(self, person, start, end):
        return any(person in i["person"].split("+") and i["start"] <= end and i["end"] >= start
                   and i["severity"] != "low" for i in self.picture)

    def camera_state(self, start, end):
        """True wrong, False right, None not measurable."""
        if any(start - 1 <= t <= end + 1 for t in self.camera_jumps):
            return True
        values = self.drift[max(0, start):end + 1]
        if not np.isfinite(values).any():
            return None
        return bool(np.nanmax(values) > CAMERA_DRIFT)

    def owner(self, person, start, end, rig_departs=False):
        rig, camera = rig_departs or self.rig_bad(person, start, end), self.camera_state(start, end)
        if rig and camera:
            return "unclear", "both skeleton and camera are faulty in this stretch"
        if rig:
            return "rig", ""
        if camera:
            return "camera", ""
        if camera is None:
            return "unclear", "the background could not be measured to check the camera"
        return "integration", ""


def _height(world):
    return float(np.median(np.linalg.norm(np.ptp(world, axis=1), axis=1))) or 1.


def feet_unmeasured(character, steps, shots, fps):
    """Stretches with no background to follow (flat floor, drawn art): whether a
    foot stands on it cannot be known, so sliding was not checked there."""
    count = len(shots)
    lost = np.array([t > 0 and shots[t] == shots[t - 1] and t < count and bool(character.shown[t])
                     and (t not in steps or len(steps[t][0]) < NEAR_POINTS // 2) for t in range(count)])
    note = "the background could not be followed: whether a foot slides is not checked"
    return [{**item, "owner": "unclear"}
            for item in findings("foot_unmeasured", character.id, lost, "medium", shots=shots, note=note, bridge=0)
            if item["end"] - item["start"] + 1 >= UNSEEN_SECONDS * fps]


def check_feet(doc, data, character, world, raw, steps, shots, judge):
    """raw: measured joints (T, J, 2) in pixels with NaN, or None."""
    out, height = [], _height(world)
    for side in ("L", "R"):
        if f"ankle_{side}" not in character.names:
            continue
        j = character.names.index(f"ankle_{side}")
        served = character.xy[:, j] * character.to_video
        measured = None if raw is None else raw[:, j] * character.to_video
        foot = np.where(character.shown[:, None], served if measured is None else measured, np.nan)
        for start, end in planted_runs(foot, character.size * character.to_video[1], steps, shots, doc["fps"]):
            span = slice(start, end + 1)
            spot = world[span, j]
            slide = float(np.linalg.norm(spot - np.median(spot, axis=0), axis=1).max()) / height
            if slide <= SLIDE_MEDIUM:
                continue
            departs = False
            if measured is not None:
                gap = (served[span] - measured[span]) / (character.size[span, None] * character.to_video[1])
                departs = bool(np.linalg.norm(gap - np.median(gap, axis=0), axis=1).max() > RIG_DEPARTS)
            owner, note = judge.owner(character.id, start, end, departs)
            out.append(finding("foot_slide", character.id, start, end, "high" if slide > SLIDE_HIGH else "medium",
                               owner, f"foot {side} stands still on the picture but slides in space. {note}".strip(),
                               slide))
    return out


def check_world_jumps(data, character, world, shots, judge, camera_cuts, fps):
    """A step in the world that the neighbouring frames do not explain, at a
    frame where the picture shows no jump of this person."""
    height, root = _height(world), world[:, 0]
    steps = np.diff(root, axis=0, prepend=root[:1])
    inside = np.r_[False, (shots[1:] == shots[:-1]) & character.shown[1:] & character.shown[:-1]]
    out = []
    pictured = [i for i in judge.picture if i["check"] == "root_jump" and i["person"] == character.id]
    window = frames(WINDOW_SECONDS, fps)
    for t in np.flatnonzero(inside):
        near = [k for k in range(max(1, t - window), min(len(root), t + window + 1)) if k != t and inside[k]]
        if not near or any(i["start"] - 1 <= t <= i["end"] + 1 for i in pictured):
            continue
        jump = float(np.linalg.norm(steps[t] - np.median(steps[near], axis=0))) / height
        if jump <= WORLD_JUMP:
            continue
        if t in camera_cuts:
            owner, note = "camera", "the camera starts a new shot here on its own"
        else:
            owner, note = judge.owner(character.id, t, t)
        out.append(finding("world_jump", character.id, t, t, "high" if jump > 2 * WORLD_JUMP else "medium",
                           owner, note, jump))
    return out


def camera_unmeasured(drift, camera, shots, fps):
    """Ranges where nothing was compared with the background: the solver did not
    solve an end frame, or the picture kept too few points. Not the same as a
    camera that fits, so a person has to look; a shorter gap is only noted."""
    unseen = np.zeros(len(drift), bool)
    for shot in camera["shots"]:
        if shot["kind"] == "blank":
            continue
        for frame in shot["frames"]:
            unseen[frame["frame"]] = not np.isfinite(drift[frame["frame"]])
    note = "the camera could not be compared with the background: right or wrong is unknown"
    out = findings("camera_unmeasured", "camera", unseen, "medium", shots=shots, note=note, bridge=0)
    return [{**item, "owner": "camera",
             "severity": "medium" if item["end"] - item["start"] + 1 >= UNSEEN_SECONDS * fps else "low"}
            for item in out]


def camera_findings(drift, shots, fps):
    out = []
    bad = np.flatnonzero(np.nan_to_num(drift) > CAMERA_DRIFT)
    for t in bad:
        if out and t - out[-1]["end"] <= frames(DRIFT_GAP_SECONDS, fps) and shots[t] == shots[out[-1]["end"]]:
            out[-1]["end"] = int(t)
        else:
            out.append(finding("camera_drift", "camera", t, t, "medium", "camera"))
    for item in out:
        value = float(np.nanmax(drift[item["start"]:item["end"] + 1]))
        item["value"] = round(value, 3)
        item["severity"] = "high" if value > CAMERA_DRIFT_HIGH else "medium"
    return out
