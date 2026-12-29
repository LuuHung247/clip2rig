"""`tools.motion3d read`: the frames of tracked jobs read again with FAB (GPU)."""

import contextlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

from clip2rig.camera import gravity
from clip2rig.motion3d import check, ground, scene
from clip2rig.motion3d.picture import GUESSED, NOT_READ, READ
from clip2rig.motion3d.readings import finite

MAIN = Path(__file__).resolve().parents[1]
if MAIN.parent.name == "worktrees":
    MAIN = MAIN.parents[2]
TORSO = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")


def states(rig, first, last):
    """Per frame of [first, last): status from the served motion, its 2D joints and which of them are read."""
    from clip2rig import shown
    from clip2rig.motion import guess

    now = shown.served(rig)
    status, points, ok = [], [], []
    for t in range(first, last):
        joints = now["frames"][t]["joints"]
        marked = now["frames"][t].get(guess.FIELD, ())
        seen = [joints[n].get("status") != "missing" and n not in marked for n in shown.ASKED]
        here = shown.available(rig, now, t) and \
            rig["frames"][t].get("subjectPresence", "tracked") in ("tracked", "recovered")
        torso = sum(seen[shown.ASKED.index(n)] for n in TORSO)
        status.append(NOT_READ if not here else READ if torso >= 3 else GUESSED)
        points.append([(joints[n]["x"], joints[n]["y"]) for n in shown.ASKED])
        ok.append([s and here for s in seen])
    return np.array(status), np.array(points, float), np.array(ok), list(shown.ASKED)


def boxes(job, first, last):
    """The box each frame was read with, else the tracker's box."""
    found = {}
    for pattern in ("track-*.json", "poses-mask-*.json"):
        for path in sorted((job / "cache").glob(pattern), key=lambda p: p.stat().st_mtime):
            data = json.loads(path.read_text())
            items = data.get("boxes", {}) if pattern.startswith("track") else \
                {k: v.get("box") for k, v in data.items() if isinstance(v, dict)}
            found.update({int(k): v for k, v in items.items() if v is not None and first <= int(k) < last})
    return found


LOOKS = 5       # pictures that say the view angle where no solve measured it


def focal(jobs, first, last, width, height):
    """(focal length in pixels the frames are to be read with, where it is from)."""
    pixels = lambda fov: float(height / 2 / np.tan(np.radians(np.median(fov)) / 2))
    for job in jobs:
        path = job / "camera.json"
        if not path.is_file():
            continue
        # a planar solve takes travel for zoom, a static one has a constant for its angle
        fov = [f["fovY"] for shot in json.loads(path.read_text())["shots"] if shot.get("kind") in ground.SOLVED
               for f in shot.get("frames", []) if first <= f["frame"] < last and f.get("fovY")]
        if fov:
            return pixels(fov), "the job's solved camera"
    frames = np.unique(np.linspace(first, last - 1, LOOKS).round().astype(int)).tolist()
    seen = gravity.looks(jobs[0] / "preview.mp4", frames)
    if seen:
        return pixels([reading.fov_y for reading in seen.values()]), "GeoCalib on single pictures (no solved camera)"
    return float(np.hypot(width, height)), "image diagonal (no solved camera)"


def one_footage(rigs):
    """Jobs of one clip share its pictures: the same size, rate and number of frames."""
    found = {who: (r["width"], r["height"], round(float(r["fps"]), 3), len(r["frames"])) for who, r in rigs.items()}
    if len(set(found.values())) > 1:
        raise SystemExit(f"the jobs are not of the same footage (width, height, fps, frames): {found}")


# grey levels a point may differ between two encodings, share of points that may differ more, and the spread
# of grey below which a frame (black, a fade) says nothing
ENCODING, ELSEWHERE, FLAT = 24, .005, 10.


def same_picture(frames):
    """The jobs' own videos show one film: [{person: the same frame of each}] over several frames."""
    told = 0
    for pictures in frames:
        small = {who: p[::max(p.shape[0] // 90, 1), ::max(p.shape[1] // 160, 1)].mean(-1)
                 for who, p in pictures.items()}
        one = next(iter(small.values()))
        for who, other in small.items():
            if other.shape != one.shape or (np.abs(other - one) > ENCODING).mean() > ELSEWHERE:
                raise SystemExit(f"the jobs are not of the same footage: the picture of {who} is another one")
        told += bool(one.std() > FLAT)
    if not told:
        raise SystemExit("cannot tell whether the jobs are of the same footage: every compared frame is flat")


@contextlib.contextmanager
def replacing_readings(folder):
    """A place for new readings. Only when all of them are written do they take the place of the old ones."""
    aside = folder / ".new"
    shutil.rmtree(aside, ignore_errors=True)
    aside.mkdir(parents=True)
    try:
        yield aside
        clear_readings(folder)
        for path in aside.glob("*.npz"):
            path.rename(folder / path.name)
    finally:
        shutil.rmtree(aside, ignore_errors=True)


def clear_readings(folder):
    """Readings and film evidence of an earlier run, so that none of them passes for this one's."""
    for path in folder.glob("*.npz"):
        with np.load(path) as data:
            ours = path.name == "film.npz" or {"status", "kp2d"} <= set(data.files)
        if ours:
            path.unlink()


GRID_WIDTH = 160        # width of the whole-picture mask grids kept for checking and fitting


def masks_of(job):
    """The job's stored subject masks."""
    from clip2rig.tracking.mask_pose import MaskStore

    found = sorted((job / "cache").glob("masks-*.json"), key=lambda p: p.stat().st_mtime)
    return MaskStore.decode(json.loads(found[-1].read_text()) if found else {})


def full_mask(store, index, box, width, height):
    """A stored mask drawn on the whole picture, or None."""
    import cv2

    mask = store.get(index, box) if box is not None else None
    if mask is None:
        return None
    x1, y1, x2, y2 = (int(round(v)) for v in mask.box)
    drawn = cv2.resize(mask.grid.astype(np.uint8), (max(x2 - x1, 1), max(y2 - y1, 1)), interpolation=cv2.INTER_NEAREST)
    full = np.zeros((height, width), np.uint8)
    top, left = max(y1, 0), max(x1, 0)
    part = drawn[top - y1:height - y1, left - x1:width - x1]
    full[top:top + part.shape[0], left:left + part.shape[1]] = part
    return full.astype(bool)


SAVE_SECONDS = 30       # between two saves of a read under way
SOURCES = ("rig.json", "camera.json", "preview.mp4", "cache/track-*.json", "cache/poses-mask-*.json", "cache/masks-*.json")


def source_key(members, frames):
    """What readings are made from: the frames, and of each job the rig, camera, film, boxes and masks as they are now."""
    def files(job):
        folder = MAIN / ".runtime/jobs" / job
        found = [path for pattern in SOURCES for path in sorted(folder.glob(pattern))]
        return [[path.name, path.stat().st_mtime_ns, path.stat().st_size] for path in found]

    return json.dumps([frames, {who: [job, files(job)] for who, job in members.items()}])


def already_read(folder, members, key):
    """The folder holds the readings `key` asks for, complete."""
    for who in members:
        path = folder / f"{who}.npz"
        if not path.is_file():
            return False
        with np.load(path) as data:
            if json.loads(str(data["meta"])).get("key") != key:
                return False
    return True


def arrays_of(person):
    """The per-frame arrays of a read under way; why and first_why are lists and kept apart."""
    return {**person["kept"], **{name: person[name] for name in ("masks", "fab", "doubt")}}


def save_partial(path, key, focal_from, people, done):
    """The first `done` frames, so that a read cut off goes on from there."""
    found = {f"{who}/{name}": values[:done] for who, person in people.items() for name, values in arrays_of(person).items()}
    words = {who: [person["why"][:done], person["first_why"][:done]] for who, person in people.items()}
    aside = path.with_name(f"{path.name}.new")
    with aside.open("wb") as file:
        np.savez_compressed(file, state=json.dumps({"key": key, "done": done, "focal": focal_from, "words": words}), **found)
    aside.replace(path)


def partial_state(path, key):
    """What save_partial() left for the same source, or None."""
    if not path.is_file():
        return None
    with np.load(path) as data:
        state = json.loads(str(data["state"]))
        return {**state, "arrays": {name: data[name] for name in data.files if name != "state"}} \
            if state["key"] == key else None


def take_partial(state, people):
    """Fill the arrays of `people` with a saved state; how many frames are done."""
    done = state["done"]
    for who, person in people.items():
        for name, values in arrays_of(person).items():
            values[:done] = state["arrays"][f"{who}/{name}"]
        person["why"][:done], person["first_why"][:done] = state["words"][who]
    return done


def pictures_of(videos, last):
    """(index, {person: picture}) of frames [0, last). A preview that ends before that is an error: what
    was read before stays as it is."""
    for index in range(last):
        found = {who: video.read() for who, video in videos.items()}
        short = [who for who, (good, _) in found.items() if not good]
        if short:
            raise SystemExit(f"the preview video of {', '.join(short)} ends at frame {index}, "
                             f"{last} were asked for; nothing written")
        yield index, {who: picture for who, (_, picture) in found.items()}


def own_forward():
    """(predictor, predict): predict(frame, picture, k, box) gives FAB's people and the outputs of the one
    forward they came from. A reading whose forward the hook did not see once stops the run: the outputs
    held would be another frame's."""
    from clip2rig.pose import fab_reader

    predictor = fab_reader.unreplayed()
    runs = []
    predictor.model.register_forward_hook(lambda _m, _a, result: runs.append(result))

    def predict(frame, picture, k, box):
        runs.clear()
        found = predictor.predict(picture, K=k, boxes=box)
        if len(runs) != 1:
            raise SystemExit(f"FAB's forward was seen {len(runs)} times, not once, for frame {frame}: "
                             "its 3D outputs cannot be taken; nothing written")
        return found, runs[0]

    return predictor, predict


def read(args):
    members = dict(item.split("=") for item in args.jobs.split(","))
    jobs = {who: MAIN / ".runtime/jobs" / job for who, job in members.items()}
    out, origin = Path(args.raw), source_key(members, args.frames)
    if already_read(out, members, origin):
        print("these frames are read already")
        return
    import cv2
    import torch

    from clip2rig.pose import fab_body, fab_reader

    cv2.setNumThreads(2)
    rigs = {who: json.loads((job / "rig.json").read_text()) for who, job in jobs.items()}
    one_footage(rigs)
    first, last = map(int, args.frames.split(":")) if args.frames else (0, len(next(iter(rigs.values()))["frames"]))
    n = last - first
    any_rig = next(iter(rigs.values()))
    width, height, fps = any_rig["width"], any_rig["height"], any_rig["fps"]
    out.mkdir(parents=True, exist_ok=True)
    partial = out / ".partial"
    before = partial_state(partial, origin)
    f, source = before["focal"] if before else focal(list(jobs.values()), first, last, width, height)
    k = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], np.float32)
    scale = GRID_WIDTH / width
    small = (GRID_WIDTH, int(round(height * scale)))

    predictor, forward = own_forward()
    head = predictor.model.body.head_pose
    names = fab_body.joint_names(predictor)

    people = {}
    for who, job in jobs.items():
        status, served, ok, asked = states(rigs[who], first, last)
        middle = lambda part: (served[:, asked.index(f"left_{part}")] + served[:, asked.index(f"right_{part}")]) / 2
        here = status != NOT_READ
        people[who] = {"status": status, "served": served, "ok": ok, "asked": asked, "boxes": boxes(job, first, last),
                       "store": masks_of(job), "torso": float(np.median(np.linalg.norm(
                           middle("shoulder") - middle("hip"), axis=1)[here])) if here.any() else 1.,
                       "picks": [fab_reader.MHR_INDEX[name] for name in asked],
                       "kept": {"points": np.zeros((n, 127, 3), np.float32),
                                "turns": np.zeros((n, 127, 3, 3), np.float32),
                                "cam_t": np.zeros((n, 3), np.float32), "shape": np.zeros((n, 45), np.float32),
                                "scale": np.zeros((n, 28), np.float32), "kp2d": np.zeros((n, 70, 2), np.float32)},
                       "masks": np.zeros((n, small[1], small[0]), bool),
                       "fab": np.zeros(n, bool), "doubt": np.zeros(n, bool), "why": [""] * n,
                       "first_why": [""] * n}

    def predict(frame, picture, box):
        """The reading of one box; None when it is not numbers, which leaves the frame unread."""
        found, got = forward(frame, cv2.cvtColor(picture, cv2.COLOR_BGR2RGB), k, np.asarray(box, np.float32)[None])
        host = lambda key: got[key][0].float().cpu().numpy()
        reading = {"points": host("pred_joint_coords") * scene.FLIP, "turns": host("joint_global_rots"),
                   "cam_t": found[0]["cam_t"], "shape": host("shape"), "scale": host("scale"),
                   "kp2d": found[0]["keypoints2d_projected"]}
        return reading if finite(reading) else None

    def judge(who, t, reading, full):
        person = people[who]
        row = check.measure(reading["kp2d"][person["picks"]], person["masks"][t],
                            [other["masks"][t] for name, other in people.items() if name != who], scale,
                            person["served"][t], person["ok"][t], person["torso"])
        return row, check.doubts(row)

    def retry(who, t, picture, full):
        """A second reading with the others blanked out, from the same box or the mask's own; None if none passes."""
        mine = full[who]
        others = np.zeros(picture.shape[:2], bool)
        for name, mask in full.items():
            if name != who and mask is not None:
                others |= mask
        blanked = picture.copy()
        if mine is not None:
            others &= ~mine
        blanked[others] = 127
        tries = [people[who]["boxes"][first + t]]
        if mine is not None and mine.any():
            rows, columns = np.nonzero(mine)
            tries.append([columns.min(), rows.min(), columns.max() + 1, rows.max() + 1])
        best = None
        for box in tries:
            reading = predict(first + t, blanked, box)
            if reading is None:
                continue
            row, why = judge(who, t, reading, full)
            if not why and (best is None or (row["own"] or 0) > best[1]):
                best = (reading, row["own"] or 0)
        return best and best[0]

    done = take_partial(before, people) if before else 0
    if done:
        print(f"going on from frame {first + done}", flush=True)
    saved = time.monotonic()
    videos = {who: cv2.VideoCapture(str(job / "preview.mp4")) for who, job in jobs.items()}
    compared, sample = set(np.linspace(first, last - 1, 5).astype(int).tolist()), []
    for index, pictures in pictures_of(videos, last):
        if index in compared:
            sample.append(pictures)
        t = index - first
        if t < done:
            continue
        if time.monotonic() - saved > SAVE_SECONDS:
            save_partial(partial, origin, (f, source), people, t)
            saved = time.monotonic()
        if args.progress:
            print(f"PROGRESS {t / n:.3f} reading the poses in 3D, frame {t} of {n}", flush=True)
        full, readings, rows = {}, {}, {}
        for who, person in people.items():
            full[who] = full_mask(person["store"], index, person["boxes"].get(index), width, height)
            if full[who] is not None:
                person["masks"][t] = cv2.resize(full[who].astype(np.uint8) * 255, small,
                                                interpolation=cv2.INTER_AREA) > 96
        for who, person in people.items():
            if person["status"][t] == NOT_READ or index not in person["boxes"]:
                continue
            reading = predict(index, pictures[who], person["boxes"][index])
            if reading is None:
                person["first_why"][t] = person["why"][t] = "the reading is not numbers"
                continue
            readings[who] = reading
            rows[who], why = judge(who, t, readings[who], full)
            person["first_why"][t] = person["why"][t] = ", ".join(why)
        # one body read for two persons
        asked_for = list(readings)
        for i, one in enumerate(asked_for):
            for two in asked_for[i + 1:]:
                if check.same_body(readings[one]["kp2d"][people[one]["picks"]],
                                   readings[two]["kp2d"][people[two]["picks"]],
                                   min(people[one]["torso"], people[two]["torso"])):
                    lost = check.loser(rows[one], rows[two])
                    for who in ([one, two] if lost is None else [(one, two)[lost]]):
                        reason = ", ".join(filter(None, [people[who]["why"][t], "the same body as the other person"]))
                        people[who]["why"][t] = reason
                        people[who]["first_why"][t] = reason
        for who, reading in readings.items():
            person = people[who]
            if person["why"][t]:
                again = retry(who, t, pictures[who], full)
                duplicate = again is not None and any(
                    check.same_body(again["kp2d"][person["picks"]], other["kp2d"][people[name]["picks"]],
                                    person["torso"]) for name, other in readings.items() if name != who)
                if again is not None and not duplicate:
                    reading = readings[who] = again
                    person["why"][t] = ""
                else:
                    person["doubt"][t] = True
            for key, values in person["kept"].items():
                values[t] = reading[key]
            person["fab"][t] = True
    for video in videos.values():
        video.release()
    same_picture(sample)

    like = lambda values: torch.tensor(values, dtype=torch.float32, device="cuda")[None]
    zero = lambda width_: torch.zeros(1, width_, device="cuda")
    with replacing_readings(out) as aside:
        for who, person in people.items():
            read_flags, status, kept = person["fab"], person["status"], person["kept"]
            # the rest body with this person's own size; a person never read keeps the mean one
            usable = read_flags & (status == READ) & ~person["doubt"]
            usable = usable if usable.any() else read_flags if read_flags.any() else slice(None)
            with torch.no_grad():
                _, rest_points, rest_turns = head.mhr_forward(
                    global_trans=zero(3), global_rot=zero(3), body_pose_params=zero(133), hand_pose_params=None,
                    scale_params=like(np.median(kept["scale"][usable], 0)),
                    shape_params=like(np.median(kept["shape"][usable], 0)), expr_params=zero(head.num_face_comps),
                    return_joint_coords=True, return_joint_rotations=True)
            np.savez_compressed(
                aside / f"{who}.npz", status=status, fab=read_flags, doubt=person["doubt"], why=person["why"],
                first_why=person["first_why"], masks=person["masks"], served=person["served"], ok=person["ok"],
                asked=person["asked"], names=names, rest_points=rest_points[0].float().cpu().numpy(),
                rest_turns=rest_turns[0].float().cpu().numpy(),
                meta=json.dumps({"job": members[who], "video": str(jobs[who] / "preview.mp4"), "first": first,
                                 "fps": fps, "width": width, "height": height, "focal": f, "focalFrom": source, "key": origin}), **kept)
            print(who, "read", int(read_flags.sum()), "of", n, "status", np.bincount(status, minlength=3).tolist(),
                  "doubted first", sum(map(bool, person["first_why"])), "still", int(person["doubt"].sum()), flush=True)
    partial.unlink(missing_ok=True)
