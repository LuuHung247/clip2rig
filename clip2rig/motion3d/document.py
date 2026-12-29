"""What `<name>-camera.json` says: each person's frames by kind, and the words that explain the fields."""

import numpy as np

from clip2rig.motion3d import fit, jolts, marks, maths, scene, skeleton, stage, verdict
from clip2rig.motion3d.picture import GUESSED, NOT_READ

NO_FRAME = "no frame of this person could be read"

NOTES = {
    "noFilm": "No film.npz for these readings (tools/motion3d_film.py was not run): the camera was not checked "
              "against the background and no foot is held.",
    "noFile": "No camera solve for these readings (no camera.json in any of the jobs: the solve failed or the job "
              "was deleted): the camera is held still at one focal length, nothing says whether the film camera "
              "moved, and cuts in the film are not known, so the clip is treated as one shot.",
    "noSolvedFrame": "The job's camera solve (camera.json) has no 3D camera for any of these frames (its shots "
                     "there are planar or failed): the camera is held still, and whether the film camera moved is "
                     "not taken from the solve.",
    "camera": "Per shot the camera turns and zooms as the job's camera solve measured, or is held still, whichever "
              "puts the film's background where the film has it: cameraChoice has how far off each leaves it (pixels "
              "of a 1080-line picture after half a second). chosen = travelling: the camera also moves along the "
              "solve's path, which explains the background; travel says how long one unit of that path is and how sure "
              "that is. The view angle, the floor, that length and everybody's size and distance come from one fit of "
              "all evidence; floor.shots unsure has how far each may be off. 'travelling, not "
              "followed' and the other 'travelling: ... held' verdicts mean the film camera moves in a way this file "
              "does not have, and that shows as movement of the people.",
    "persons": "resting (per person): frames where the film shows a foot or its ball still against the ground; there "
               "it is held on one spot and the leg is solved from the hip with bone lengths kept. restingByReading: "
               "the picture patch under the foot could not be followed, so that the foot moved as little as the "
               "ground was taken from the reading of the body itself, not from the film. restingGuessed: held the "
               "same way, but the film shows nothing there (not read, out of the picture). Elsewhere feet are as "
               "read and may slide or float.",
    "kinds": "read: a 3D reading of this person. fitted: no full reading; the pose was fitted to the joints still "
             "read (support = how many, per frame). interpolated: a very short dropout, blended. absent: the job "
             "has this person out of the picture: hide them. blendedLimbs: fitted frames on which a joint that places that "
             "part was not seen, so it is partly or wholly a blend there (the head always, it has none of its own). needsPose: unknown. The BVH holds a placeholder there: pose the "
             "keyFrames by hand, or hide the person. sharedBody: the job and the reading put two persons on one "
             "body; the owner keeps it for the whole stretch and the other needs a pose. told = null: who is who "
             "could not be told, the choice is a steady guess. doubtful (in status): the reading there looked like "
             "somebody else's and was not used.",
    "verdict": "persons verdict, per shot. A reader must honour BOTH: usable = false says the whole shot of this "
               "version is not to be loaded (why); badFrames lists frames that are wrong even where usable is true "
               "(bad says why per range): pose them, hide the person, or take other frames. In the stage file the "
               "film version is the other choice. persons unseen: the job sees neither knee nor ankle there, so "
               "those legs are guessed, which is not to say wrong.",
    "film": "version film: true to the picture. write --stage also writes the stage version, true to the floor.",
    "stage": "version stage: true to the floor. The body's height was changed slowly, per shot, so that nobody is "
             "under the floor and a standing foot is on it. A foot or hand that still dipped under it was bent up at the knee "
             "or elbow. The film camera is kept, so the picture moved: see "
             "stage.persons.movedFromFilmTorso (torso lengths). liftCm: median, lowest and highest per shot. levels: "
             "stands on something higher than the floor; known = false where too short to say how high. stands: every "
             "stand, the height it was read at and what was done with it; anything under 40 cm is taken for the floor "
             "misread, so a real low step is lowered too, and a stand too short to know its height moves by a "
             "correction taken from the stands around it. standFrames: frames of the stands that were used. verdict: "
             "per shot, usable = false says take the film version there (why says what is wrong).",
}


def camera_spans(views, measured, filled):
    """[{range, source}] saying where the camera of the file comes from."""
    return [{"range": [a, b], "source": source} for flags, source in
            ((measured, "measured turn and zoom"), (filled, "filled between measured frames, held at the ends"),
             (~(measured | filled), "held"))
            for a, b in maths.ranges(flags)]


def needs_pose(body, masks, fps):
    """The stretches to pose by hand, with the reason where it is that another person holds the body."""
    found = []
    for owner in sorted(set(body["taken"])):
        for a, b in maths.ranges((body["kind"] == "needsPose") & (body["taken"] == owner)):
            why = {"why": f"same body as {owner}"} if owner else {}
            found.append({"range": [a, b], "keyFrames": fit.keyframes(masks, a, b, fps), **why})
    return sorted(found, key=lambda entry: entry["range"])


def why_missing(who, shared_body):
    owners = sorted({s["owner"] for s in shared_body if s["other"] == who})
    return f"same body as {', '.join(owners)}" if owners else NO_FRAME


def held_note(views, record):
    """A line for the file when a travelling camera stands still on repeated pictures of the film."""
    found = []
    for entry in record:
        if entry.get("chosen") != "travelling":
            continue
        a, b = entry["range"]
        step = np.linalg.norm(np.diff([v["position"] for v in views[a:b + 1]], axis=0), axis=1)
        still = int((step < .1 * np.percentile(step, 90)).sum())
        if still > len(step) / 4:
            found.append(f"frames {a}-{b}: the camera holds on {still} of {len(step)} steps")
    return (f"{'; '.join(found)}: the video repeats pictures there (a lower frame rate inside this one). "
            "The camera follows the video and is not smoothed.") if found else None


def staged(bodies, views, size, fps, cuts, torso):
    """(bodies true to the floor, record per person): the film camera is kept, so the picture moves."""
    moved, record, lifts, positions, drifts, reasons = {}, {}, {}, {}, {}, {}
    for who, body in bodies.items():
        at = scene.positions(body)
        posed = ~np.isin(body["kind"], ["needsPose", "absent"])
        anchors = body["contact"]
        rests = [(skeleton.NAMES.index(side + joint), flags) for (side, joint), flags in body["rests"].items()]
        if rests:       # what the film shows at rest says more than what the pose does: the lower joint wins
            joints = np.array([joint for joint, _ in rests])
            heights = np.where(np.stack([flags for _, flags in rests], 1), at[:, joints, 1], np.inf)
            anchors = np.where(np.isfinite(heights.min(1)), joints[heights.argmin(1)], anchors)
        moved[who], lift, levels, stands = stage.apply(body, anchors, posed, cuts, fps)
        lifts[who], positions[who] = lift, np.where(posed[:, None, None], at, np.nan)
        new = scene.positions(moved[who])
        stepped = jolts.steps(at, new, posed, fps)
        reasons[who] = body.get("bad", []) + marks.jumps(moved[who]["root"], body["kind"], cuts, fps)
        if stepped.any():
            reasons[who].append(("a joint moves faster than in the film version", stepped))
        apart = np.linalg.norm(np.stack([scene.project(p, v, *size) - scene.project(q, v, *size)
                                         for p, q, v in zip(at, new, views)]), axis=2) / torso[who]
        drifts[who] = np.where(posed[:, None], apart, np.nan)
        apart = apart[posed] if posed.any() else np.zeros((1, 1))
        record[who] = {"movedFromFilmTorso": {"median": round(float(np.median(apart)), 3),
                                              "p95": round(float(np.percentile(apart, 95)), 3),
                                              "max": round(float(apart.max()), 3)},
                       "liftCm": [[round(float(np.median(lift[a:b])), 1), round(float(lift[a:b].min()), 1),
                                   round(float(lift[a:b].max()), 1)] for a, b in cuts],
                       "standFrames": sum(b - a + 1 for a, b in
                                          (s["range"] for s in stands if s["done"] != stage.UNKNOWN)),
                       "levels": levels, "stands": stands}
    stands = {who: entry["stands"] for who, entry in record.items()}
    for who, found in verdict.judge(positions, lifts, drifts, reasons, stands, cuts, fps).items():
        record[who]["verdict"] = found
    return moved, record


def film_verdict(body, cuts, fps):
    return verdict.film(body.get("bad", []) + marks.jumps(body["root"], body["kind"], cuts, fps),
                        ~np.isin(body["kind"], jolts.NOBODY), cuts)


def person(who, body, raw, name, fps):
    """The entry of one written person; name: its BVH file."""
    kind = body["kind"]
    return {
        "file": name, "person": who, "job": raw["meta"]["job"],
        "read": maths.ranges(kind == "read"), "fitted": maths.ranges(kind == "fitted"),
        "interpolated": maths.ranges(kind == "interpolated"),
        "needsPose": needs_pose(body, raw["masks"], fps),
        "absent": maths.ranges(kind == "absent"),
        "blendedLimbs": {limb: maths.ranges(flags) for limb, flags in body["blended"].items() if flags.any()},
        "support": body["support"].tolist(),
        "unseen": body.get("unseen", []),
        "legsSwappedBack": maths.ranges(body["swapped"]),
        "resting": {f"{side}{joint}": maths.ranges(flags & ~body["guessed"][side, joint] & ~body["by_reading"][side, joint])
                    for (side, joint), flags in body["rests"].items()},
        "restingByReading": {f"{side}{joint}": maths.ranges(flags)
                             for (side, joint), flags in body["by_reading"].items()},
        "restingGuessed": {f"{side}{joint}": maths.ranges(flags) for (side, joint), flags in body["guessed"].items()},
        "status": {"notRead": maths.ranges(raw["status"] == NOT_READ),
                   "guessed": maths.ranges(raw["status"] == GUESSED),
                   "doubtful": maths.ranges(raw["doubt"])}}
