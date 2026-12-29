"""3D skeleton (BVH) and film camera (JSON) of tracked jobs.

    python -m tools.motion3d read  --raw DIR --jobs P1=<job>,P2=<job> [--frames 90:300]
    python -m tools.motion3d write --raw DIR --name clip --out DIR

read needs the GPU: it re-reads the frames of each job's own video with FAB at
the box the pipeline used, and goes on where a run of the same call was cut off. write needs numpy only. Jobs are only read.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clip2rig.motion3d import (bvh, check, document as words, film, fit, floor as floors, ground, jolts, marks,  # noqa: E402
                                 pin, readings, scene, shared, shot_camera, skeleton, world)
from clip2rig.motion3d.document import NO_FRAME, needs_pose, why_missing  # noqa: E402,F401
from clip2rig.motion3d.picture import (cut_raw, cut_seen, exchange_legs, torso_pixels,  # noqa: E402,F401
                                         GUESSED, NOT_READ, READ)
from clip2rig.motion3d.shot_camera import NOT_JUDGED, TOO_SHORT, solves  # noqa: E402,F401
from tools.motion3d_read import (MAIN, clear_readings, one_footage, read,  # noqa: E402,F401
                                 replacing_readings, same_picture, states)


def load(path):
    data = dict(np.load(path))
    data["meta"] = json.loads(str(data["meta"]))
    data["meta"]["film"] = str(Path(path).parent / "film.npz")
    count = len(data["status"])
    for key, value in (("doubt", np.zeros(count, bool)), ("first_why", np.full(count, "")),
                       ("masks", np.zeros((count, 1, 1), bool))):       # readings taken before these were kept
        data.setdefault(key, value)
    return readings.usable(Path(path), data)


def load_all(folder):
    """{person: reading} of a folder that read wrote."""
    found = {path.stem: load(path) for path in sorted(Path(folder).glob("*.npz")) if path.stem != "film"}
    if not found:
        raise SystemExit(f"no readings (P1.npz, ...) in {folder}: run  python -m tools.motion3d read  first")
    readings.one_length(found)
    return found


# choose: by evidence per shot; any: every solved shot; still: none
CAMERA = ("choose", "any", "still")
# the served joints the written skeleton is compared with
FILM = {"left_shoulder": "LeftArm", "right_shoulder": "RightArm", "left_elbow": "LeftForeArm",
        "right_elbow": "RightForeArm", "left_front_paw": "LeftHand", "right_front_paw": "RightHand",
        "left_hip": "LeftUpLeg", "right_hip": "RightUpLeg", "left_knee": "LeftLeg", "right_knee": "RightLeg",
        "left_hind_paw": "LeftFoot", "right_hind_paw": "RightFoot"}


_FILMS = {}


def out_of_view(raw):
    """(T,) the frames on which the job says this person is not in the picture."""
    meta, count = raw["meta"], len(raw["status"])
    path = MAIN / ".runtime/jobs" / meta["job"] / "rig.json"
    if not path.is_file():
        return np.zeros(count, bool)
    frames = json.loads(path.read_text())["frames"][meta["first"]:meta["first"] + count]
    found = np.array([f.get("subjectPresence") == "out_of_view" for f in frames], bool)
    return np.pad(found, (0, count - len(found)))


def film_of(raws):
    """What tools/motion3d_film.py wrote for these readings; None when there is none. A file made from other
    readings is refused."""
    path = next(iter(raws.values()))["meta"].get("film")
    if not path or not Path(path).is_file():
        return None
    now = film.stamp(raws)
    key = (path, json.dumps(now))
    if key not in _FILMS:
        seen = dict(np.load(path))
        made = json.loads(str(seen["stamp"])) if "stamp" in seen else {}
        other = [name for name, value in now.items() if made.get(name) != value]
        if other:
            raise SystemExit(f"{path} was not made from these readings ({', '.join(other)} differ): "
                             f"run  python -m tools.motion3d_film --raw {Path(path).parent}  again")
        meta = next(iter(raws.values()))["meta"]
        seen["background"] = film.without_lettering(seen["background"], meta["fps"], min(meta["width"], meta["height"]))
        _FILMS[key] = seen
    return _FILMS[key]


def solved_camera(raws):
    """The camera.json of the first of the jobs that has one."""
    for raw in raws.values():
        path = MAIN / ".runtime/jobs" / raw["meta"]["job"] / "camera.json"
        if path.is_file():
            return json.loads(path.read_text())
    return None


def choose(raws, clean=True):
    """(shots whose solved camera is used, record per shot)."""
    return shot_camera.choose(raws, solved_camera(raws), film_of(raws))


def build(raws, clean=True, fill=True, camera="choose", record=None, pinned=True, solve=None):
    """(bodies in the world by person, camera frames, floor note, measured (T,)) from loaded raw readings.

    Every body gets `kind`, `support` and `contact` per frame. fill=False leaves every gap as the blend.
    solve: shot_camera.solves() of the record that came with `camera`."""
    meta = next(iter(raws.values()))["meta"]
    count = len(next(iter(raws.values()))["status"])
    document = solved_camera(raws)
    if camera == "choose":
        camera, found = choose(raws, clean)
        solve = solves(found)
    elif camera == "any":
        camera = {index for index, _ in ground.shots(document, meta["first"], count)}
    elif camera == "still":
        camera = set()
    turns, fov, measured = ground.camera_turns(document, meta["first"], count, camera)
    plain = 2 * np.degrees(np.arctan(meta["height"] / 2 / meta["focal"]))
    filled = ~np.isnan(fov) & ~measured
    fov = np.where(np.isnan(fov), plain, fov)
    parts = floors.segments(document, meta["first"], count)
    cuts = [(a, b) for a, b, _ in parts]
    settled, taken, shared_record = shared.settle(raws, cuts, meta["fps"])
    if record is not None:
        record["shared"] = shared_record
    bodies = {}
    for who, raw in settled.items():
        read_flags = raw["fab"] & (raw["status"] == READ) & ~raw["doubt"]
        read_flags &= ~marks.strangers(raw, read_flags)
        if read_flags.any():
            bodies[who] = scene.person({**raw, "read": read_flags, "fps": meta["fps"]}, raw["names"].tolist(), clean, cuts)
    if not bodies:
        raise SystemExit(f"nothing to write, {NO_FRAME}: {', '.join(raws)}")
    solve = {index: {**one, "path": ground.camera_path(document, meta["first"], count, {index}) if one["travels"] else None}
             for index, one in (solve or {}).items()}
    bodies, fitted, shots = world.stand(raws, bodies, document, parts, {
        "turns": turns, "fov": fov, "measured": measured, "filled": filled, "plain": plain}, solve, film_of(raws))
    rotation, origin, path, measured = (fitted[key] for key in ("rotation", "origin", "path", "measured"))
    if record is not None:
        record.update(shots, filled=fitted["filled"])
    note = "; ".join(f"frames {s['range'][0]}-{s['range'][1]} up from {s['upFrom']}" for s in shots["shots"])
    eye = np.einsum("tij,tj->ti", rotation, path - origin)
    bodies = {w: scene.place_in_world(b, rotation, origin) for w, b in bodies.items()}
    depth = float(np.median([np.linalg.norm(b["root"] - eye, axis=1) for b in bodies.values()]))
    views = scene.camera(rotation, origin, depth, fitted["fov"], count, fitted["turns"], path)
    size = (meta["width"], meta["height"])
    everyone = np.logical_or.reduce([raw["masks"] for raw in raws.values()])
    scale = everyone.shape[2] / meta["width"]
    for who, body in bodies.items():
        raw = raws[who]
        asked = raw["asked"].tolist()
        evidence = []
        for t in range(count):
            here = {n: raw["served"][t, i] for i, n in enumerate(asked) if raw["ok"][t, i] and n in fit.EVIDENCE}
            if here and raw["masks"][t].any():      # a joint off its own mask is somebody else's
                on = check.on_mask(np.array(list(here.values())), raw["masks"][t], scale)[0]
                here = {n: p for (n, p), good in zip(here.items(), on) if good}
            evidence.append({} if taken[who][t] else here)
        middle = lambda part: (raw["served"][:, asked.index(f"left_{part}")]
                               + raw["served"][:, asked.index(f"right_{part}")]) / 2
        torso = float(np.median(np.linalg.norm(middle("shoulder") - middle("hip"), axis=1)[body["read"]]))
        if fill:
            body["root"], body["turns"], body["kind"], body["support"] = fit.gaps(
                body, evidence, views, size, meta["fps"], torso, everyone, scale, cuts)
        else:
            body["kind"] = np.where(body["read"], "read", "interpolated").astype(object)
            body["support"] = np.array([len(e) for e in evidence])
        body["taken"] = taken[who]
        body["kind"][taken[who] != ""] = "needsPose"
        body["kind"][out_of_view(raw) & ~body["read"]] = "absent"
        body["blended"] = fit.blended(body["kind"], evidence)
        if fill:        # a jump of one frame on a guessed frame is the guess's, not the body's
            body["root"] = jolts.reconcile(body["root"], body["kind"], cuts, meta["fps"])
        posed = ~np.isin(body["kind"], ["needsPose", "absent"])
        at = scene.positions(body)
        length = float(np.median(np.linalg.norm(at[:, skeleton.NAMES.index("Neck")] - at[:, 0], axis=1)))
        body["contact"] = ground.contacts(at, posed, eye, length, meta["fps"], cuts)
        body["rests"], body["guessed"], body["by_reading"] = {}, {}, {}
        seen = film_of(raws)
        if pinned and seen is not None:
            names = seen["people"].tolist()
            torso_px = float(np.median(np.linalg.norm(middle("shoulder") - middle("hip"), axis=1)[body["read"]]))
            positions = np.array([v["position"] for v in views])
            body["rests"], body["guessed"], body["by_reading"] = (
                {(s, j): np.zeros(count, bool) for s in pin.SIDES for j in pin.POINTS} for _ in range(3))
            legs_raw, legs_seen = exchange_legs(raw, seen, names.index(who), body["swapped"])
            for a, b in cuts:       # a rest, its easing and the picture behind it end at a cut
                piece = {**body, "root": body["root"][a:b], "turns": body["turns"][a:b]}
                speed, gone, filmed = pin.foot_speed(cut_raw(legs_raw, a, b), cut_seen(legs_seen, a, b), names.index(who),
                                             meta["fps"], torso_px, body["kind"][a:b] == "read", size)
                at = scene.positions(piece)
                pixels = np.stack([scene.project(p, views[a + t], *size) for t, p in enumerate(at)]) / torso_px
                against = {(name, joint): pixels[:, skeleton.NAMES.index(name + joint)] - gone[:, side]
                           for side, name in enumerate(pin.SIDES) for joint in pin.POINTS}
                found, guessed = pin.rests(at, speed, posed[a:b], meta["fps"], length, against)
                for key, flags in found.items():
                    body["rests"][key][a:b], body["guessed"][key][a:b] = flags, guessed[key]
                    side, points = pin.SIDES.index(key[0]), list(pin.POINTS[key[1]])
                    body["by_reading"][key][a:b] = flags & ~guessed[key] & ~filmed[:, side][:, points].all(1)
                done = pin.solve(piece, found, positions[a:b], meta["fps"], length)
                body["root"][a:b], body["turns"][a:b] = done["root"], done["turns"]
        body["bad"], body["unseen"] = judged(raw, body, evidence, views, size, torso, meta["fps"])
        lost = np.zeros(count, bool)
        for shot in shots["shots"]:
            lost[shot["range"][0]:shot["range"][1] + 1] = not shot["settled"]
        if lost.any():
            body["bad"].append((world.UNSETTLED, lost))
    return bodies, views, note, measured


def judged(raw, body, evidence, views, size, torso, fps):
    """(what single frames of the finished pose have wrong, where its legs are a guess)."""
    asked, kind = raw["asked"].tolist(), body["kind"]
    posed = ~np.isin(kind, jolts.NOBODY)
    at = scene.positions(body)
    pixels = np.stack([scene.project(p, v, *size) for p, v in zip(at, views)])
    column = lambda name: asked.index(name)
    job = {name: raw["served"][:, column(name)] for name in marks.JOB}
    sure = {name: np.array([name in here for here in evidence]) for name in marks.JOB}
    found = [("the legs change sides and back", marks.exchanged(at, posed, fps)),
             *marks.picture(pixels, job, sure, posed, torso)]
    return ([(why, flags) for why, flags in found if flags.any()],
            marks.unseen({name: raw["ok"][:, column(name)] for name in marks.JOB}, posed))


def write(args):
    raws = load_all(args.raw)
    used, record = choose(raws, not args.no_clean) if args.camera == "choose" else (args.camera, [])
    floor_record = {}
    bodies, views, note, measured = build(raws, not args.no_clean, camera=used, record=floor_record,
                                          solve=solves(record))
    filled, shared_body = floor_record.pop("filled"), floor_record.pop("shared")
    record = shot_camera.told(record, floor_record.pop("travel"))
    meta = next(iter(raws.values()))["meta"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    missing = [{"person": who, "job": raw["meta"]["job"], "why": why_missing(who, shared_body)}
               for who, raw in raws.items() if who not in bodies]
    for one in missing:
        print("MISSING", one["person"], "of job", one["job"], "-", one["why"])
    seen = film_of(raws)
    noted = [] if seen is not None else [words.NOTES["noFilm"]]
    repeated = words.held_note(views, record)
    solve = shot_camera.solve_state(solved_camera(raws), meta["first"], len(views))
    if solve != "solved":
        noted.append(words.NOTES[solve])

    cuts = [(shot["range"][0], shot["range"][1] + 1) for shot in floor_record["shots"]]

    def save(name, version, moved, extra):
        persons = []
        for who, body in moved.items():
            file = f"{name}-{who}.bvh"
            (out / file).write_text(bvh.write(skeleton.NAMES, skeleton.PARENTS, body["offsets"], body["root"],
                                              body["turns"], meta["fps"]))
            entry = words.person(who, body, raws[who], file, meta["fps"])
            report = extra.get("stage", {}).get("persons", {})
            entry["verdict"] = report[who]["verdict"] if report else words.film_verdict(body, cuts, meta["fps"])
            persons.append(entry)
        written = {
            "version": version, "fps": meta["fps"], "width": meta["width"], "height": meta["height"], "unit": "cm",
            "frames": views, "persons": persons, "missingPersons": missing, "sharedBody": shared_body,
            "options": {"clean": not args.no_clean, "camera": args.camera},
            "camera": words.camera_spans(views, measured, filled),
            "cameraChoice": record, "cameraSolve": solve,
            "floor": floor_record, **extra,
            "notes": noted + [words.NOTES[version], words.NOTES["camera"], *([repeated] if repeated else []),
                              "floor.shots levelFrom says what set the floor's height in a shot.",
                              f"Y up, floor near y=0 ({note}). The readings were made with a focal length from "
                              f"{meta['focalFrom']}; the one of frames is fitted, as are the distances.",
                              f"Frame 0 is frame {meta['first']} of the job's video. Frames in persons are "
                              "numbered from 0, ends included.",
                              words.NOTES["persons"], words.NOTES["kinds"], words.NOTES["verdict"]]}
        (out / f"{name}-camera.json").write_text(json.dumps(written))
        return persons

    persons = save(args.name, "film", bodies, {})
    if getattr(args, "stage", False):
        torso = {who: torso_pixels(raws[who], body["read"]) for who, body in bodies.items()}
        moved, report = words.staged(bodies, views, (meta["width"], meta["height"]), meta["fps"], cuts, torso)
        save(f"{args.name}-stage", "stage", moved, {"stage": {"persons": report}})
        for who, row in report.items():
            print("stage", who, "picture moved (torso lengths)", row["movedFromFilmTorso"],
                  "levels", row["levels"])
    if seen is None:
        print("WARNING: no film.npz beside the readings: camera not judged, no foot held")
    if solve != "solved":
        print("WARNING:", words.NOTES[solve])
    for one in floor_record["shots"]:
        for doubt in one["doubts"]:
            print("WARNING: frames", *one["range"], doubt)
    for e in record:
        print("shot", e["shot"], e["solveKind"], e["solveConfidence"], "->", e["chosen"], "|", e["verdict"],
              "|", e["backgroundOffPx"])
    print("wrote", [p["file"] for p in persons], note, "focal", round(meta["focal"]), "camera measured on",
          int(measured.sum()), "of", len(measured))
    for p in persons:
        print(p["person"], {k: sum(b - a + 1 for a, b in p[k]) for k in ("read", "fitted", "interpolated")},
              "needsPose", [(e["range"], e["keyFrames"]) for e in p["needsPose"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("read")
    one.add_argument("--raw", required=True)
    one.add_argument("--jobs", required=True)
    one.add_argument("--frames", help="first:end (end not included); without it the whole film")
    one.add_argument("--progress", action="store_true", help="print PROGRESS lines for the app")
    two = commands.add_parser("write")
    two.add_argument("--raw", required=True)
    two.add_argument("--name", required=True)
    two.add_argument("--out", required=True)
    two.add_argument("--no-clean", action="store_true")
    two.add_argument("--camera", choices=CAMERA, default="choose")
    two.add_argument("--stage", action="store_true", help="also write <name>-stage: true to the floor")
    args = parser.parse_args()
    read(args) if args.command == "read" else write(args)


if __name__ == "__main__":
    main()
