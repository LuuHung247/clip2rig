"""Fill a motion document from served motion (cleaned rig.json) and camera.json."""

import numpy as np

from clip2rig.camera import geometry, schema as camera_schema
from clip2rig.interchange import place, schema
from clip2rig.interchange.names import HUMANOID
from clip2rig.motion import guess
from clip2rig.motion.motion_export import setup_pose, video_framing

STATES = {"tracked": "measured", "missing": "missing"}
DIGITS = 5


def _state(frame, joint):
    if joint in frame.get("outsidePicture", ()):
        return "missing"
    state = STATES.get(frame["joints"][joint]["status"], "inferred")
    doubted = joint in frame.get(guess.NOT_MEASURED, ()) and joint not in frame.get("reviewed", ()) \
        or joint in frame.get(guess.HIDDEN, ()) or joint in frame.get(guess.DRAWN_OUTSIDE, ())
    return "inferred" if doubted and state == "measured" else state


def _head_state(frame):
    state = STATES.get(frame["headState"], "inferred")
    return "inferred" if state == "measured" and _state(frame, "nose") != "measured" \
        and any("nose" in frame.get(key, ()) for key in (guess.NOT_MEASURED, guess.DRAWN_OUTSIDE)) else state


def _rounded(values):
    return np.round(np.asarray(values, float), DIGITS).tolist()


def character(data, name, label=None):
    """data: the served motion of one job, with fixed or measured bones."""
    root = data["bones"][0][0]
    parents = {root: None, **{end: start for start, end in data["bones"]}}
    neutral = {joint: HUMANOID.get(joint, (joint, None)) for joint in parents}
    frames, half = data["frames"], data["height"] / 2
    fixed = "referenceLengths" in data
    foreshortened = fixed and "lengthFactors" in data["frames"][0]
    plain = guess.unplaced(data)        # guesses set no proportion
    rest = setup_pose(plain, video_framing(plain)[0])
    pixels = np.array([[(f["joints"][j]["x"], f["joints"][j]["y"]) for j in parents] for f in frames], float)
    screen = geometry.pixels_to_screen(pixels, data["width"], data["height"])
    names = {joint: neutral[joint][0] for joint in parents}
    factors = {names[end]: _rounded([f["lengthFactors"][end] for f in frames])
               for end in parents if parents[end] is not None} if foreshortened else None
    heads = None
    if "headOffset" in frames[0]:
        points = pixels[:, list(parents).index("neck")] + [f["headOffset"] for f in frames]
        heads = _rounded(geometry.pixels_to_screen(points, data["width"], data["height"]))
    radii = None
    if heads and all(f.get("headRadius", 0) > 0 for f in frames):
        radii = _rounded([f["headRadius"] / half for f in frames])
    # Where a reviewer corrected a joint; its state alone cannot tell that from a model reading.
    reviewed = {names[joint]: found for joint in parents
                if (found := [i for i, f in enumerate(frames) if joint in f.get("reviewed", ())])}
    outside = [i for i, f in enumerate(frames) if f.get("torsoOutside")]
    held, absent = ([i for i, f in enumerate(frames) if f.get(key)] for key in (place.HELD, place.ABSENT))
    rebuilt = [i for i, f in enumerate(frames) if f.get(guess.REBUILT)]
    marked = {names[joint]: found for joint in parents
              if any(found := [joint in f.get(guess.FIELD, ()) for f in frames])}
    made = {
        **({guess.FIELD: marked} if marked else {}),
        **({"torsoOutside": outside} if outside else {}),
        **({place.HELD: held} if held else {}),
        **({place.ABSENT: absent} if absent else {}),
        **({guess.REBUILT: rebuilt} if rebuilt else {}),
        **({"reviewed": reviewed} if reviewed else {}),
        **({"headCenter": heads} if heads else {}),
        **({"headRadius": radii} if radii else {}),
        **({"headState": [_head_state(f) for f in frames]}
           if heads and "headState" in frames[0] else {}),
        **({"lengthFactors": factors} if foreshortened else {}),
        "id": name, "label": label or name,
        "boneLengths": "foreshortened" if foreshortened else "fixed" if fixed else "measured",
        "joints": [{"name": names[joint], "parent": names.get(parent), "bone": neutral[joint][1],
                    "rest": _rounded(np.subtract(rest[joint], rest[root]))} for joint, parent in parents.items()],
        "positions": {names[joint]: _rounded(screen[:, i]) for i, joint in enumerate(parents)},
        "states": {names[joint]: [_state(f, joint) for f in frames] for joint in parents},
        "present": [bool(f.get("available", True)) for f in frames],
        "scale": _rounded([f.get("scale", 1.) if fixed else 1. for f in frames]),
        "facing": [f.get("facing") for f in frames],
    }
    why = guess.reasons(made, data["width"], data["height"])
    for joint, name in names.items():       # a black bar is inside the frame and outside the picture
        for t, frame in enumerate(frames):
            if name in why and joint in frame.get("outsidePicture", ()):
                why[name][t] = "outside"
    return {**made, "missingReason": why} if why else made


def camera_boundaries(camera):
    """(cuts the camera's shots make, the document's optional range lists)."""
    shots = camera["shots"] if camera else []
    blends = [(shot["start"], camera_schema.blend(previous, shot)) for previous, shot in zip(shots, shots[1:])]
    extra = {"transitions": [{"frame": frame, "start": mixed[0], "end": mixed[1]} for frame, mixed in blends if mixed],
             "unsolved": [{"start": shot["start"], "end": shot["end"]} for shot in shots if shot["kind"] == "failed"]}
    return camera_schema.cut_starts(shots), {name: rows for name, rows in extra.items() if rows}


def document(members=(), camera=None, source=None, video=None):
    """members: [(id, label, served motion)] of one video; camera: camera.json document;
    video: digest of that video (service.file_digest), left out when unknown."""
    members = list(members)
    if not members and camera is None:
        raise schema.MotionError("At least one character or a camera is needed.")
    base = members[0][2] if members else camera
    count = camera["frameCount"] if camera else len(base["frames"])
    if any((len(data["frames"]), data["width"], data["height"]) != (count, base["width"], base["height"])
           for _id, _label, data in members):
        raise schema.MotionError("The characters and the camera must come from the same video.")
    # Members can break at different frames; none of these may be interpolated across.
    cuts = [cut for _id, _label, data in members for cut in data.get("cuts", ())]
    starts, ranges = camera_boundaries(camera)
    cuts += starts
    return schema.validate({
        "format": schema.FORMAT, "version": schema.VERSION, "source": source,
        **({"video": video} if video else {}),
        "width": base["width"], "height": base["height"], "fps": base["fps"], "frameCount": count,
        "cuts": sorted({int(cut) for cut in cuts if 0 < cut < count}), "camera": camera,
        **ranges,
        "characters": [character(data, name, label) for name, label, data in members]})
