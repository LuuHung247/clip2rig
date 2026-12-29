"""Numbers and a check video (film | rig over film | side view with the floor) for written motion3d files (numpy, PIL, ffmpeg).

    python -m tools.motion3d_check --raw DIR --name clip --out DIR [--video-root OLD=NEW]
"""

import argparse
import contextlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clip2rig.motion3d import bvh, ground, maths, scene, skeleton  # noqa: E402
from tools import motion3d  # noqa: E402

FILM = motion3d.FILM
COLOURS = [((255, 90, 200), (90, 220, 255)), ((255, 200, 40), (120, 255, 120))]
FLIP_DEGREES = 45


def jitter(at, read, cuts=None):
    """Mean second difference of the joints over frames read three in a row within a shot (cm per frame squared)."""
    found = []
    for a, b in maths.shots(cuts, len(read)):
        three = read[a:b][:-2] & read[a:b][1:-1] & read[a:b][2:]
        found.extend(np.linalg.norm(np.diff(at[a:b], 2, axis=0), axis=2)[three])
    return float(np.mean(found)) if found else float("nan")


def frame_turns(rotations, read, cuts=None):
    """((T - 1, J) degrees each joint turns to the next frame, (T - 1,) pairs of read frames of one shot)."""
    both = read[1:] & read[:-1]
    for a, _ in maths.shots(cuts, len(read)):
        if a:
            both[a - 1] = False
    return maths.turn(rotations[1:], rotations[:-1]), both


def floor_figures(at, read, document, entry, posed, cuts):
    """Foot height and sliding of joint positions (T, J, 3) cm, as they are."""
    fps, count = document["fps"], len(at)
    eye = np.array([view["position"] for view in document["frames"]])
    length = float(np.median(np.linalg.norm(at[:, skeleton.NAMES.index("Neck")] - at[:, 0], axis=1)))
    touching = ground.contacts(at, posed, eye, length, fps, cuts)
    low = at[read][:, scene.FEET, 1].min(1)
    held = np.flatnonzero(touching >= 0)
    height = np.abs(at[held, touching[held], 1]) if len(held) else np.array([np.nan])
    # the joints the file says are held, over the frames it says so (flat foot: the ankle; else the toe)
    moved = []
    for name, ranges in entry["resting"].items():
        flags = np.zeros(count, bool)
        for a, b in ranges:
            flags[a:b + 1] = True
        if name.endswith("ToeBase"):
            for a, b in entry["resting"][name.replace("ToeBase", "Foot")]:
                flags[a:b + 1] = False
        joint = skeleton.NAMES.index(name)
        for a, b in maths.shots(cuts, count):
            pairs = np.flatnonzero(flags[a:b - 1] & flags[a + 1:b]) + a
            moved.extend(np.linalg.norm((at[pairs + 1, joint] - at[pairs, joint])[:, [0, 2]], axis=1) * fps)
    number = lambda value: round(float(value), 1)
    return {"footMedian": number(np.median(low)), "footP95": number(np.percentile(low, 95)),
            "contactOffFloorMedian": number(np.median(height)), "contactFrames": int((touching >= 0).sum()),
            "slideCmS": number(ground.sliding(at, touching, fps, cuts)),
            "restSlideCmS": {"median": number(np.median(moved)), "p95": number(np.percentile(moved, 95)),
                             "pairs": len(moved)} if moved else None}


def figures(args):
    out, raws = Path(args.out), motion3d.load_all(args.raw)
    document = json.loads((out / f"{args.name}-camera.json").read_text())
    # everything is rebuilt as the file was written
    clean, camera = document["options"]["clean"], document["options"]["camera"]
    solve = {}
    if camera == "choose":
        camera = {e["shot"] for e in document["cameraChoice"] if e["chosen"] in ("solved", "travelling")}
        solve = motion3d.solves(document["cameraChoice"])
    cuts = [(s["range"][0], s["range"][1] + 1) for s in document["floor"]["shots"]]
    before, *_ = motion3d.build(raws, clean=False, fill=False, camera=camera, solve=solve)
    after, *_ = motion3d.build(raws, clean=clean, fill=False, camera=camera, solve=solve)
    # for comparison only: the camera held still and no foot held. What is written is measured in the files.
    plain, *_ = motion3d.build(raws, clean=clean, camera="still", pinned=False)
    people, report = {}, {}
    for entry in document["persons"]:
        who, raw = entry["person"], raws[entry["person"]]
        file = bvh.read((out / entry["file"]).read_text())
        at, _ = bvh.forward(file["parents"], file["offsets"], file["root"], file["rotations"])
        read = after[who]["read"]
        kinds = {p: np.zeros(len(read), bool) for p in ("fitted", "interpolated", "needsPose", "absent")}
        for part in ("fitted", "interpolated", "absent"):
            for a, b in entry[part]:
                kinds[part][a:b + 1] = True
        for gap in entry["needsPose"]:
            kinds["needsPose"][gap["range"][0]:gap["range"][1] + 1] = True
        # the file lists joints depth first: put them in the skeleton's order
        order = [file["names"].index(n) for n in skeleton.NAMES]
        at = at[:, order]
        file = {**file, "names": skeleton.NAMES, "parents": skeleton.PARENTS, "rotations": file["rotations"][:, order]}
        width, height = document["width"], document["height"]
        pixels = np.stack([scene.project(at[t], view, width, height) for t, view in enumerate(document["frames"])])
        asked = raw["asked"].tolist()
        served, ok = raw["served"], raw["ok"] & read[:, None]
        middle = lambda part: (served[:, asked.index(f"left_{part}")] + served[:, asked.index(f"right_{part}")]) / 2
        torso = float(np.median(np.linalg.norm(middle("shoulder") - middle("hip"), axis=1)[read]))
        columns = [asked.index(n) for n in FILM]
        joints = [file["names"].index(n) for n in FILM.values()]
        error = (np.linalg.norm(pixels[:, joints] - served[:, columns], axis=2) / torso)[ok[:, columns]]
        bones = skeleton.lengths(at[:1])
        turns, both = frame_turns(file["rotations"], read, cuts)
        flips = [(int(t) + 1, file["names"][int(np.argmax(turns[t]))], int(turns[t].max()))
                 for t in np.flatnonzero(both & (turns.max(1) > FLIP_DEGREES))]
        low = at[read][:, scene.FEET, 1].min(1)
        posed = ~(kinds["needsPose"] | kinds["absent"])
        measured = {"written": floor_figures(at, read, document, entry, posed, cuts),
                    "still": floor_figures(scene.positions(plain[who]), read, document, {**entry, "resting": {}},
                                           posed, cuts)}
        swung = before[who]["swung"]
        place = lambda bodies: scene.positions(bodies[who])
        report[who] = {
            "frames": len(read), "read": int(read.sum()), **{k: int(v.sum()) for k, v in kinds.items()},
            "doubtfulFirst": int(sum(map(bool, raw["first_why"]))), "doubtful": int(raw["doubt"].sum()), "torsoPx": round(torso, 1),
            "reprojectionTorso": {"median": round(float(np.median(error)), 3),
                                  "p95": round(float(np.percentile(error, 95)), 3), "joints": int(error.size)},
            "boneCm": {n: round(float(v), 1) for n, v in zip(file["names"], bones[0]) if v},
            "jitterCm": {"before": round(jitter(place(before), read, cuts), 2), "after": round(jitter(at, read, cuts), 2)},
            "floor": measured,
            "contactFrames": measured["written"]["contactFrames"],
            "lowestFootCm": {p: round(float(np.percentile(low, q)), 1) for p, q in
                             (("p5", 5), ("median", 50), ("p95", 95))},
            "maxTurnDeg": {"median": round(float(np.median(turns.max(1)[both])), 1),
                           "p95": round(float(np.percentile(turns.max(1)[both], 95)), 1)},
            "turnsOver45": flips,
            "swingDeg": {"median": round(float(np.median(swung[swung > 0])), 2),
                         "p95": round(float(np.percentile(swung[swung > 0], 95)), 2)}}
        label = np.where(read, "read", "unknown").astype(object)
        for part, flags in kinds.items():
            label[flags] = part if part != "needsPose" else "NEEDS POSE"
        people[who] = {"label": label, "at": at, "pixels": pixels, "read": read, "parents": file["parents"], "names": file["names"]}
    return document, raws, people, report


def draw(canvas, points, person, colours, scale=1.):
    pen = ImageDraw.Draw(canvas)
    for j, p in enumerate(person["parents"]):
        if p >= 0:
            left = person["names"][j].startswith("Left")
            pen.line([tuple(points[p] * scale), tuple(points[j] * scale)], fill=colours[0 if left else 1], width=3)


def video(args, document, raws, people):
    meta = next(iter(raws.values()))["meta"]
    path = meta["video"]
    if args.video_root:
        path = path.replace(*args.video_root.split("=", 1))
    width, height = document["width"], document["height"]
    w, h = 426, round(426 * height / width / 2) * 2
    scale = w / width
    every = np.concatenate([p["at"][p["read"]].reshape(-1, 3) for p in people.values()]
                           + [[np.array(document["frames"][0]["position"]) * [0, 0, 0]]])
    low, high = every[:, [2, 1]].min(0) - 20, every[:, [2, 1]].max(0) + 20
    size = min(w / (high[0] - low[0]), h / (high[1] - low[1]))
    mid = (low + high) / 2

    def side(points):        # looking along -x: the camera is off to the left
        return np.stack([w / 2 - (points[:, 0 + 2] - mid[0]) * size, h / 2 - (points[:, 1] - mid[1]) * size], 1)

    decode = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                              stdout=subprocess.PIPE)
    encode = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                               f"{3 * w}x{h}", "-r", str(document["fps"]), "-i", "-", "-c:v", "libx264", "-preset",
                               "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", "-threads", "2",
                               str(Path(args.out) / f"{args.name}.mp4")], stdin=subprocess.PIPE)
    count, made = len(document["frames"]), 0
    for index in range(meta["first"] + count):
        data = decode.stdout.read(width * height * 3)
        t = index - meta["first"]
        if len(data) < width * height * 3:
            break
        if t < 0:
            continue
        film = Image.frombytes("RGB", (width, height), data).resize((w, h))
        clean = film.copy()
        other = Image.new("RGB", (w, h), (24, 26, 30))
        floor = h / 2 + mid[1] * size
        ImageDraw.Draw(other).line([(0, floor), (w, floor)], fill=(110, 110, 110), width=1)
        note = []
        for n, (who, person) in enumerate(people.items()):
            colours = COLOURS[n % 2] if person["label"][t] != "NEEDS POSE" else ((120, 120, 120), (90, 90, 90))
            draw(film, person["pixels"][t], person, colours, scale)
            draw(other, side(person["at"][t]), person, colours)
            note.append(f"{who} {person['label'][t]}")
        ImageDraw.Draw(film).text((6, 4), f"frame {t}  " + "  ".join(note), fill=(255, 255, 0))
        ImageDraw.Draw(other).text((6, 4), "side view (camera to the left), line = floor", fill=(200, 200, 200))
        both = Image.new("RGB", (3 * w, h))
        for n, panel in enumerate((clean, film, other)):
            both.paste(panel, (n * w, 0))
        try:
            encode.stdin.write(both.tobytes())
        except BrokenPipeError:
            break
        made += 1
    decode.kill()
    decode.wait()
    decode.stdout.close()
    with contextlib.suppress(BrokenPipeError):
        encode.stdin.close()
    if encode.wait() or made < count:
        raise SystemExit(f"ffmpeg made {made} of {count} frames of the check video from {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--video-root", help="container path=host path")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    document, raws, people, report = figures(args)
    (Path(args.out) / f"{args.name}-check.json").write_text(json.dumps(report, indent=1))
    for who, row in report.items():
        print(who, json.dumps({k: v for k, v in row.items() if k != "boneCm"}))
    if not args.no_video:
        video(args, document, raws, people)


if __name__ == "__main__":
    main()
