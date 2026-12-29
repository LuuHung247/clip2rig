"""Which camera each shot gets: held, turning and zooming, or travelling."""

import numpy as np

from clip2rig.motion3d import choice, film, ground, travel


NOT_JUDGED = "film.npz missing: background not judged, held"

TOO_SHORT = "too short to judge: held"


def solve_state(document, first, count):
    """What the jobs' camera solve has for frames [first, first + count): solved, noFile, noSolvedFrame."""
    if document is None:
        return "noFile"
    return "solved" if ground.shots(document, first, count) else "noSolvedFrame"


def choose(raws, document, seen):
    """(shots whose solved camera is used, record per shot): the camera that
    puts the film's background where the film has it."""
    meta = next(iter(raws.values()))["meta"]
    count = len(next(iter(raws.values()))["status"])
    if document is None:
        return set(), []
    plain = 2 * np.degrees(np.arctan(meta["height"] / 2 / meta["focal"]))
    solved = {index for index, _ in ground.shots(document, meta["first"], count)}
    used, record = set(), []
    for index, shot in enumerate(document["shots"]):
        frames = range(max(shot["start"] - meta["first"], 0), min(shot["end"] - meta["first"], count))
        if not len(frames):
            continue
        errors = {}
        for name, use in (("held", set()), ("solved", {index} & solved)):
            if name == "solved" and not use:
                continue
            turns, fov, _ = ground.camera_turns(document, meta["first"], count, use)
            errors[name] = None if seen is None else film.residual(
                seen["background"], turns, np.where(np.isnan(fov), plain, fov), meta["width"], meta["height"],
                meta["fps"], frames)
        take, verdict = choice.judge(errors.get("held"), errors.get("solved"))
        if seen is None:
            verdict = NOT_JUDGED
        elif not film.long_enough(frames, meta["fps"]):
            verdict = TOO_SHORT
        travels = False
        if seen is not None and index in solved and shot.get("kind") == "full3d":
            errors["travel"], travels = travelling(document, meta, seen, index, frames, errors, take)
        if take or travels:
            used.add(index)
        record.append({"shot": index, "range": [frames[0], frames[-1]], "solveKind": shot.get("kind"),
                       "solveConfidence": shot.get("confidence"),
                       "chosen": "travelling" if travels else "solved" if take else "held",
                       **({"turned": take} if travels else {}), "verdict": verdict,
                       "backgroundOffPx": {k: None if v is None else round(v, 1) for k, v in errors.items()}})
    return used, record


def travelling(document, meta, seen, index, frames, errors, turned):
    """(background error with the camera's path, whether that explains the background clearly better than turning
    or staying) of one solved shot. How long the path is, is not asked here."""
    count = len(seen["background"])
    plain = 2 * np.degrees(np.arctan(meta["height"] / 2 / meta["focal"]))
    turns, fov, _ = ground.camera_turns(document, meta["first"], count, {index})
    path = ground.camera_path(document, meta["first"], count, {index})
    off = travel.background_off(seen["background"], turns, path, np.where(np.isnan(fov), plain, fov), meta["width"],
                                meta["height"], meta["fps"], frames)
    now = errors.get("solved" if turned else "held")
    return off, off is not None and choice.judge(now, off)[0] and choice.judge(errors.get("held"), off)[1] != choice.LOST


def solves(record):
    """{shot: what is known of the solve it uses}: whether its camera travels, whether its turns hold without the
    path (turned), and the part of the background's motion that is left unexplained (left)."""
    found = {}
    for entry in record:
        if entry["chosen"] != "held":
            travels, off = entry["chosen"] == "travelling", entry["backgroundOffPx"]
            left = off.get("travel" if travels else "solved")
            found[entry["shot"]] = {"travels": travels, "turned": entry.get("turned", True),
                                    "left": left / off["held"] if left is not None and off.get("held") else None}
    return found


def told(record, travel):
    """The record with what the fit found of each path; a path of unknown length is not followed."""
    out = []
    for entry in record:
        found = travel.get(entry["shot"])
        if found:
            follow = "cmPerUnit" in found
            entry = {**entry, "travel": found, "verdict": f"travelling, followed: {found['how']}" if follow else found["how"],
                     "chosen": "travelling" if follow else "solved" if entry["turned"] else "held"}
        out.append({key: value for key, value in entry.items() if key != "turned" or entry["chosen"] == "travelling"})
    return out
