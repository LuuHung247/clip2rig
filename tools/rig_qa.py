"""Check every frame of a motion.json against its video.

  python -m tools.rig_qa motion.json VIDEO --out DIR [--raw rig.json ...]
      [--cast cast.json] [--camera camera.json] [--review review.json]

Writes report.json, report.md, contact sheets sheet_XX.jpg and frame strips
strip_XX.jpg. Verdict FAIL / LOOK / PASS, see rig_qa_verdict.py; exit code
0 = PASS, 2 = LOOK, 1 = FAIL. Every check
runs on every frame, except the person detector, which samples about four
frames a second. All distances are relative to the size of the body, so the
thresholds do not depend on the resolution or on one clip.
"""

import argparse
import copy
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

# The machine is shared: one maths thread per process, set before numpy loads.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from clip2rig import picture, transitions
from clip2rig.camera import geometry
from clip2rig.camera import schema as camera_schema
from clip2rig.interchange import place, schema
from clip2rig.interchange.build import camera_boundaries
from tools import rig_qa_cast, rig_qa_detect, rig_qa_flow, rig_qa_scene, rig_qa_verdict, rig_qa_world
from tools.rig_qa_common import frames, shot_ids
from tools.rig_qa_body import check_bodies, masks_of
from tools.rig_qa_identity import check_identity, clothing
from tools.rig_qa_people import check_cast, check_held, check_people, match_people  # noqa: F401
from tools.rig_qa_report import (COLUMNS, ROWS, TILE_WIDTH, decode, pick_strips, pick_tiles, sheet_job,
                                 strip_job, write_markdown)
from tools import rig_qa_motion

# The picture is read in stretches of this length, whatever the number of
# workers, so that the report does not depend on it.
CHUNK_SECONDS = 4
# Detector. People smaller than this share of the picture height are background.
DETECT_PER_SECOND, ANY_SCORE = 4, .1
# Gate: share of detected people that have a rig, and of frames without a
# measured camera. Low findings are reported but never fail a clip.
MIN_COVERAGE, MAX_NO_CAMERA = .9, .25
MAX_STRIPS = 24
MAX_WORKERS = 4
LOW_FPS = 20                 # under it a real move per frame looks like a jump
# gate check -> (finding codes, pass condition shown to the reader)
GATE = {
    "readers_disagree": (("readers_disagree",), "The two joint readers do not disagree (catches very few joint faults)."),
    "cast": (("missing_character", "cast"), "Everyone on the list has a skeleton."),
    "contract": (("mismatch",), "Video, rig and camera have the same frame count, aspect and fps."),
    "cuts": (("cut_mismatch",), "The cuts of rig and camera match the cuts seen in the video."),
    "world": (("foot_slide", "world_jump", "reprojection", "foot_unmeasured"),
              "A standing foot does not slide, nobody jumps in space, joints reproject onto the picture."),
    "drift": (("camera_drift", "camera_unmeasured"), "The camera explains the motion of the background."),
    "identity": (("wrong_person", "identity_unsure"),
                 "The clothing colour under a skeleton is that person's; people dressed alike do not cross, or pass "
                 "a cut, without being looked at."),
    "duplicate": (("duplicate", "two_on_body", "body_unmeasured"),
                  "No stretch has two skeletons overlapping or on one person (medium/high)."),
    "off_body": (("off_body", "unmeasured", "lost_measured", "mask_unmeasured"),
                 f"Everyone has a rig.json that pairs; no skeleton is off by more than {rig_qa_motion.OFF_MEDIUM:.0%} of the person's size, "
                 f"none is shown over {rig_qa_motion.UNMEASURED_SECONDS:g}s without measurement, none is hidden while measured."),
    "jumps": (("root_jump", "limb_jump", "size_jump", "flow_mismatch", "flow_unmeasured"),
              "No medium/high jump of body, limbs or size; limbs move with the picture under them."),
    "flicker": (("flicker_on", "flicker_off"), "No skeleton flickers on or off."),
    "swap": (("swap",), "No left/right swapped stretch."),
    "person_without_rig": (("person_without_rig", "extra_people", "people_unmatched", "detector_blind"), "No sample shows a clear person without a skeleton."),
    "rig_without_person": (("rig_without_person", "people_unmatched", "detector_blind", "held_over"),
                           "No skeleton stands where there is nobody."),
    "coverage": ((), f"At least {MIN_COVERAGE:.0%} of the people detected have a skeleton (hiding all skeletons fails)."),
    "camera": (("camera_jump", "camera_halved", "camera_roll"), f"The camera does not jerk within a shot; frames with a skeleton where the camera is unmeasured <= {MAX_NO_CAMERA:.0%}.")}


# The camera check as it reads when nobody has to be rigged.
CAMERA_ALONE = f"The camera does not jerk within a shot; frames with a picture where the camera is unmeasured <= {MAX_NO_CAMERA:.0%}."


class Character:
    """One served skeleton in video pixels: xy (T, J, 2), seen (T, J), shown (T,)."""

    def __init__(self, doc, data, index):
        self.id, self.label, self.index = data["id"], data["label"], index
        self.names = [joint["name"] for joint in data["joints"]]
        screen = place.screen_points(data)
        self.xy = geometry.screen_to_pixels(screen, doc["width"], doc["height"])
        self.seen = np.stack([np.asarray(data["states"][n]) != "missing" for n in self.names], 1)
        self.shown = place.visible(doc, data)
        self.present = np.asarray(data["present"], bool)     # False: held through a gap
        # Frames left without a rig on purpose: in view, torso outside the picture.
        self.outside = set(data.get("torsoOutside", ()))
        # A figure built for someone cut off by the picture edge: a declared guess.
        self.rebuilt = np.zeros(len(self.present), bool)
        self.rebuilt[list(data.get("rebuilt", ()))] = True
        self.to_video = np.ones(2)     # set when the video has another size
        self.scale = np.asarray(data["scale"], float)
        self.size = np.maximum(np.ptp(self.xy, axis=1).max(axis=1), 1.)
        self.fixed = data.get("boneLengths") == "fixed"
        parent = {j["name"]: j["parent"] for j in data["joints"]}
        self.bones = [(self.names.index(p), i) for i, n in enumerate(self.names) if (p := parent[n])]

    def column(self, *names):
        return [self.names.index(n) for n in names if n in self.names]


def scene_chunk(job):
    """One decoding pass for everything that needs every frame: thumbnails for
    the cuts, background tracks, limb chains and, with several people, clothing
    colours. Frames from `end` on are read only to finish what started before."""
    video, wanted, characters, step, painted, end, fps, area = job
    tracker, thumbs, colours, samples = rig_qa_scene.Tracker(fps), [], [], []
    nothing = np.full((2, 3), np.nan)
    limbs = rig_qa_flow.Follow(characters, fps)
    for t, frame in decode(video, wanted[0], wanted):
        boxes = []
        for c in characters:
            if c.shown[t]:
                points = c.xy[t] * c.to_video
                margin = .15 * np.ptp(points, axis=0).max()
                boxes.append(np.r_[points.min(0) - margin, points.max(0) + margin])
        boxes += rig_qa_scene.painted_between(painted, t, t + tracker.length)
        tracker.add(t, frame, np.array(boxes))
        limbs.add(t, *rig_qa_flow.gray_of(frame), wanted=lambda _c, s: s < end)
        if t >= end:
            continue
        thumbs.append((t, rig_qa_scene.thumbnail(frame)))
        if step and t % step == 0:
            samples.append(rig_qa_detect.sample_of(t, frame, area))
        if len(characters) > 1:
            # A rebuilt torso is a guess: the colour under it may be anyone's.
            colours.append((t, [clothing(frame, c, t) if c.shown[t] and not c.rebuilt[t] else nothing
                                for c in characters]))
    steps = {t: v for t, v in tracker.steps.items() if t <= end}
    return thumbs, colours, steps, [p for p in tracker.pairs if p[0] < end], samples, limbs.out


def _init_worker():
    """Every worker uses one thread for maths and decoding."""
    cv2.setNumThreads(1)


def chunks(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]


def video_info(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Could not open the video: {path}")
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    count, fps = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    return size, count, fps


def load_raws(paths):
    """(readable raw rigs, messages for the unreadable ones)."""
    raws, errors = [], []
    for path in paths:
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            if not (raw["frames"] and raw["width"] > 0 and raw["height"] > 0 and "joints" in raw["frames"][0]):
                raise ValueError("data is missing")
            raws.append({**raw, "masks": masks_of(path)})
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(f"Could not read {path}: {error}")
    return raws, errors


def load_document(motion, camera_path=None):
    """The motion document, optionally with another camera.json attached."""
    doc = schema.load(motion)
    if camera_path:
        camera = json.loads(Path(camera_path).read_text(encoding="utf-8"))
        camera_schema.validate(camera)
        starts, ranges = camera_boundaries(camera)
        kept = {name: value for name, value in doc.items() if name not in ("transitions", "unsolved")}
        cuts = sorted(c for c in {*doc["cuts"], *starts} if 0 < c < doc["frameCount"])
        doc = {**kept, **ranges, "camera": camera, "cuts": cuts}
    return doc


def pair_raws(doc, characters, raws):
    """({character index: measured joints}, {character index: raw rig})."""
    paired = rig_qa_motion.match_raw(characters, raws, doc["width"], doc["height"])
    by_character = {}
    for index, points in paired.items():
        for raw in raws:
            again = rig_qa_motion.raw_points(raw, characters[index], doc["width"], doc["height"])
            if np.array_equal(again, points, equal_nan=True):
                by_character[index] = raw
    return paired, by_character


def graphics_chunk(job):
    return rig_qa_scene.graphics(*job)


def look_at_video(pool, doc, video, characters, wanted, step):
    """(cuts seen, background steps, background pairs, colours (C, T, 2, 3), thumbnails, detector samples every `step` frames, on-screen graphics)."""
    (width, height), count, fps = video_info(video)
    info = {"width": width, "height": height, "fps": fps}
    total = min(count, len(wanted))
    edges = [0, *(c for c in doc["cuts"] if 0 < c < total), total]
    painted = [item for part in pool.map(graphics_chunk, [(str(video), info, a, b) for a, b in zip(edges, edges[1:])])
               for item in part]
    rate = doc["fps"]
    # A stretch holds a whole number of background pairs, so each starts where one
    # would have started in a single pass; the tail finishes what runs over it.
    pair = frames(rig_qa_scene.PAIR_SECONDS, rate)
    size, tail = pair * frames(CHUNK_SECONDS / rig_qa_scene.PAIR_SECONDS, 1), 2 * pair
    area = picture.area(video)
    jobs = [(str(video), wanted[a:a + size + tail], characters, step, painted, a + size, rate, area)
            for a in range(0, len(wanted), size)]
    thumbs = np.zeros((len(wanted), rig_qa_scene.THUMB[1], rig_qa_scene.THUMB[0], 3), np.uint8)
    colours = np.full((len(characters), doc["frameCount"], 2, 3), np.nan)
    steps, pairs, samples, apart = {}, [], [], {}
    for small, clothes, part_steps, part_pairs, part_samples, part_apart in pool.map(scene_chunk, jobs):
        for t, image in small:
            thumbs[t] = image
        for t, values in clothes:
            colours[:, t] = values
        steps.update(part_steps)
        pairs += part_pairs
        samples += part_samples
        for key, values in part_apart.items():
            apart.setdefault(key, {}).update(values)
    # The one list of the video, so a rig or camera left from an earlier finder shows.
    seen = transitions.shot_starts(video, {**info, "frameCount": count})[1:-1]
    return [cut for cut in seen if cut < total], steps, pairs, colours, thumbs, samples, painted, apart


def world_checks(doc, characters, paired, steps, pairs, cuts, picture, size, detections=None):
    """Rig and camera together. Returns findings."""
    count, camera = doc["frameCount"], doc["camera"]
    shots = shot_ids(cuts, count)
    drift = rig_qa_scene.drift(camera, pairs, cuts, size, count, None if characters else detections)
    arrays = rig_qa_world.camera_arrays(camera, count)
    jumps = [t for i in picture if i["check"] == "camera_jump" for t in range(i["start"], i["end"] + 1)]
    judge = rig_qa_world.Judge(picture, drift, jumps)
    camera_cuts = [shot["start"] for shot in camera["shots"][1:]]
    # World positions restart with every camera shot, confirmed or not.
    own = [c for c in camera_cuts if any(abs(c - seen) <= rig_qa_world.CUT_TOLERANCE for seen in cuts)]
    found = rig_qa_world.camera_findings(drift, shots, doc["fps"])
    found += rig_qa_world.camera_unmeasured(drift, camera, shots, doc["fps"])
    for character, data in zip(characters, doc["characters"]):
        world = place.world_points(doc, data, *arrays[:3])
        found += rig_qa_world.check_projection(doc, data, world, arrays)
        known = arrays[3]
        hidden = copy.copy(character)
        hidden.shown = character.shown & known
        found += rig_qa_world.check_feet(doc, data, hidden, world, paired.get(character.index), steps, shots, judge)
        found += rig_qa_world.feet_unmeasured(hidden, steps, shots, doc["fps"])
        found += rig_qa_world.check_world_jumps(data, hidden, world, shot_ids(own, count), judge,
                                                set(camera_cuts) - set(own), doc["fps"])
    return found


def drift_pin(doc, item, size, fixed, painted=()):
    """(camera shot, video size, overlay cells) of a drift finding, to draw pinned points."""
    if item["check"] != "camera_drift":
        return None
    shot = next((s for s in doc["camera"]["shots"] if s["start"] <= item["start"] < s["end"]), None)
    if not shot or not shot.get("points"):
        return None
    # A pin on a caption would follow the caption, not the background.
    under = rig_qa_scene.painted_between(painted, item["start"], item["end"])
    return shot, size, fixed | rig_qa_scene.cells_of(under)


def add_owners(found):
    owners = {"camera_jump": "camera", "camera_halved": "camera", "camera_roll": "camera", "cut_mismatch": "rig"}
    for item in found:
        item.setdefault("owner", owners.get(item["check"], "rig"))


def judge(doc, characters, paired, raw_of, raws, cast, info, seen):
    """Everything that decides, from what was read of the video: no decoding, so
    tools/rig_qa_faults.py can ask again about an altered document.
    info: ((width, height), frame count, fps) of the video. seen: "cuts",
    "steps", "pairs", "colours", "thumbs", "painted", "detections" (None with
    "why" the detector did not run), "step", "flow" and "not_run".
    Returns (findings, camera summary, coverage, {check: why it did not run})."""
    size, count, not_run = info[0], doc["frameCount"], dict(seen["not_run"])
    cuts = rig_qa_world.confirmed_cuts(doc["cuts"], seen["cuts"])
    shots = shot_ids(cuts, count)
    coverage = {"sampled_people": 0, "with_rig": 0, "share": None, "decides": cast is not None}
    contract = rig_qa_world.check_contract(doc, info, raws)
    found, camera = rig_qa_motion.motion_checks(doc, characters, paired, cuts, raw_of)
    found += rig_qa_motion.check_readers(characters, paired, raw_of, shots, doc["fps"]) + check_cast(cast, characters, count) + contract
    limbs = (seen["flow"], shots, doc["fps"], info[0])
    found += rig_qa_flow.check_flow(characters, *limbs)
    found += check_held(characters, shots, doc["fps"])
    thumbs = seen["thumbs"]
    skip = set(rig_qa_world.title_card_cuts(doc["camera"])) | set(rig_qa_world.fade_cuts(doc["camera"], thumbs))
    camera_cuts = rig_qa_world.camera_cut_list(doc["camera"], skip) if doc["camera"] else None
    if "rules" in (seen.get("cut_finder"), *(r.get("cutFinder") for r in raws or ())):
        coverage["rules_cuts"] = True
    rig_cuts = sorted({int(c) for r in raws for c in r.get("cuts", []) if 0 < c < count}) if raws else None
    found += rig_qa_world.check_cuts(seen["cuts"], camera_cuts, rig_cuts, [c for c in doc["cuts"] if c not in skip])
    blind = []
    if len(characters) > 1:
        extra, blind = check_identity(characters, seen["colours"], shots, doc["fps"], paired)
        found += extra
        found += check_bodies(characters, raw_of, shots, doc["fps"], (doc["width"], doc["height"]))
    why = seen["why"]
    if seen["detections"] is not None:
        extra, coverage = check_people(doc, characters, seen["detections"], seen["step"], size, cuts, cast)
        found += extra
    if why:
        not_run.update(dict.fromkeys(("person_without_rig", "rig_without_person", "coverage"), why))
    elif not coverage["sampled_people"] and "coverage" not in coverage.get("not_applicable", ()):
        not_run["coverage"] = "The detector sees nobody."
    if contract:
        for name in GATE:
            not_run.setdefault(name, "Video, rig and camera differ in frame count, aspect or fps.")
    if doc["camera"]:
        found += world_checks(doc, characters, paired, seen["steps"], seen["pairs"], cuts, found, size,
                              seen["detections"])
    add_owners(found)
    found.sort(key=lambda i: (i["start"], i["check"], i["person"]))
    if len(characters) == 1:
        coverage["not_applicable"] = [*coverage.get("not_applicable", []), "identity"]
    if blind:
        coverage["alike"] = blind
    if doc["fps"] < LOW_FPS:
        coverage["low_fps"] = round(doc["fps"], 2)
    followed, possible = rig_qa_flow.limbs_followed(characters, *limbs)
    if possible:
        coverage["limbs_followed"] = round(followed / possible, 3)
    return found, camera, coverage, not_run


def judged_checks(found, camera, coverage, not_run):
    """(checks, the camera check as judged without any rig)."""
    limits = (MIN_COVERAGE, MAX_NO_CAMERA)
    _verdict, checks = rig_qa_verdict.gate(GATE, found, coverage, camera, not_run, limits)
    _verdict, alone = rig_qa_verdict.gate(
        {"camera": (GATE["camera"][0], CAMERA_ALONE)}, found, {},
        {**camera, "no_camera_share": camera.get("no_camera_share_all")}, not_run, limits)
    if coverage.get("alike"):
        note = f"Dressed alike, judged by their paths: {', '.join(coverage['alike'])}"
        checks["identity"]["detail"] = "; ".join(filter(None, [checks["identity"]["detail"], note]))
    if "limbs_followed" in coverage:
        note = f"{coverage['limbs_followed']:.0%} of arms/legs compared with the picture"
        checks["jumps"]["detail"] = "; ".join(filter(None, [checks["jumps"]["detail"], note]))
    if coverage.get("rules_cuts"):
        note = "the TransNetV2 network is missing: cuts are found by rules and some transitions may be missed"
        checks["cuts"]["detail"] = "; ".join(filter(None, [checks["cuts"]["detail"], note]))
    if "low_fps" in coverage:
        note = f"video at {coverage['low_fps']:g} fps (under {LOW_FPS}): jump faults are less reliable"
        checks["jumps"]["detail"] = "; ".join(filter(None, [checks["jumps"]["detail"], note]))
    return checks, alone["camera"]


def run(motion, video, out, raw_paths=(), model_dir=None, workers=None, cast_path=None, camera_path=None,
        review_path=None, progress=lambda ratio, detail: None):
    """Return the report dict. model_dir None skips the person detector."""
    progress(.02, "Reading the data")
    started = time.time()
    doc = load_document(motion, camera_path)
    cast = rig_qa_cast.load(cast_path) if cast_path else None
    stamp = rig_qa_verdict.stamp(cast_path)         # of the cast as it was read
    characters = [Character(doc, data, i) for i, data in enumerate(doc["characters"])]
    raws, raw_errors = load_raws(raw_paths)
    size, video_frames, video_fps = video_info(video)
    count = doc["frameCount"]
    paired, raw_of = pair_raws(doc, characters, raws)
    unpaired = [c.id for c in characters if c.index not in paired]
    not_run = {}
    if raw_errors or not raws or unpaired:
        why = "; ".join(raw_errors + [f"No rig.json pairs with {n}." for n in unpaired])
        not_run.update(dict.fromkeys(("off_body", "readers_disagree"), why or "Nobody has a rig.json."))
    if doc["camera"] is None:
        not_run.update(dict.fromkeys(("camera", "world", "drift"), "The document has no camera."))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cores = len(os.sched_getaffinity(0))
    workers = max(1, min(workers or cores // 2, MAX_WORKERS))
    step = max(1, round(doc["fps"] / DETECT_PER_SECOND))
    ratio = np.array([size[0] / doc["width"], size[1] / doc["height"]])
    for character in characters:
        character.to_video = ratio
    frames_wanted = list(range(min(video_frames, count)))
    saved, store = None, None
    if model_dir:
        store = rig_qa_detect.cache_path(video, model_dir, ANY_SCORE, step)
        saved = rig_qa_detect.of_samples(rig_qa_detect.load_cache(store), range(0, len(frames_wanted), step))
    context = mp.get_context("spawn")
    with context.Pool(workers, _init_worker) as pool:
        progress(.1, "Reading the video")
        cuts, steps, pairs, colours, thumbs, samples, painted, apart = look_at_video(
            pool, doc, video, characters, frames_wanted, step if model_dir and saved is None else 0)
        why, device, detections = "The person detector was not run.", None, None
        progress(.4, "Detecting people")
        if model_dir:
            detections, device, why = (saved, "saved", None) if saved is not None else rig_qa_detect.run_detector(
                pool, model_dir, samples, ANY_SCORE, workers)
            expected = len(range(0, len(frames_wanted), step))
            if not why and len(detections) < expected:
                why = f"Only {len(detections)}/{expected} sample frames could be read."
            elif not why and saved is None:
                rig_qa_detect.save_cache(store, detections)
        progress(.75, "Comparing skeletons with the camera")
        seen = {"cuts": cuts, "steps": steps, "pairs": pairs, "colours": colours, "thumbs": thumbs, "flow": apart,
                "painted": painted, "detections": detections, "why": why, "step": step, "not_run": not_run,
                "cut_finder": transitions.made_by()}
        found, camera, coverage, not_run = judge(doc, characters, paired, raw_of, raws, cast,
                                                 (size, video_frames, video_fps), seen)
        checks, alone = judged_checks(found, camera, coverage, not_run)
        motion_hash = rig_qa_verdict.digest(motion)
        decisions, review_note = rig_qa_verdict.load_review(review_path, motion_hash)
        verdict, reviewed = rig_qa_verdict.review(found, checks, decisions)
        progress(.85, "Drawing check pictures")
        tiles = pick_tiles(found, len(frames_wanted), doc["fps"])
        jobs = [(str(video), str(out), n + 1, part, characters, ratio, found)
                for n, part in enumerate(chunks(tiles, COLUMNS * ROWS))]
        sheet_work = pool.map_async(sheet_job, jobs)
        fixed = rig_qa_scene.overlay_cells(pairs)
        jobs = [(str(video), str(out), n + 1, item, characters, ratio, len(frames_wanted),
                 drift_pin(doc, item, size, fixed, painted))
                for n, item in enumerate(pick_strips(found, MAX_STRIPS))]
        strips = pool.map(strip_job, jobs)
        sheets = sheet_work.get()
    said = rig_qa_verdict.unchecked_line(verdict, found, rig_qa_verdict.settle(checks, reviewed["settled"]))
    report = {"verdict": verdict, "unchecked": said, "review": {**reviewed, "note": review_note}, "checks": checks,
              "coverage": coverage, "cast": str(cast_path) if cast_path else None, "motion": str(motion),
              "motion_sha256": motion_hash, "video": str(video), "frames": count, "fps": doc["fps"],
              "characters": {c.id: c.label for c in characters}, "cuts_seen": cuts, "findings": found,
              "camera": camera, "camera_only": alone, "sheets": sheets, "strips": strips, "tiles": tiles, "detector_device": device,
              "seconds": round(time.time() - started, 1), **stamp}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    write_markdown(report, out / "report.md")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("motion")
    parser.add_argument("video")
    parser.add_argument("--out", required=True)
    parser.add_argument("--raw", nargs="*", default=[], help="raw rig.json of each person")
    parser.add_argument("--cast", help="who must be rigged, see tools/rig_qa_cast.py")
    parser.add_argument("--camera", help="camera.json to use instead of the document's")
    parser.add_argument("--review", help="decisions on LOOK items, see tools/rig_qa_verdict.py")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--no-detector", action="store_true")
    parser.add_argument("--progress", action="store_true", help="print PROGRESS lines for the app")
    args = parser.parse_args(argv)
    model_dir = None
    if not args.no_detector:
        from clip2rig.pipeline import MODELS
        model_dir = MODELS
    try:
        report = run(args.motion, args.video, args.out, args.raw, model_dir, args.workers, args.cast, args.camera,
                     args.review, **({"progress": lambda ratio, detail: print(f"PROGRESS {ratio} {detail}", flush=True)}
                                     if args.progress else {}))
    except (OSError, ValueError) as error:
        sys.exit(str(error))
    for name, check in report["checks"].items():
        print(f"{check['status']:14s} {name:20s} {check['detail']}")
    if report["unchecked"]:
        print(report["unchecked"])
    print(f"VERDICT: {report['verdict']}, {report['review']['open']} items left to look at "
          f"(done in {report['seconds']} s, see {args.out}/report.md)")
    sys.exit({"PASS": 0, "LOOK": 2}.get(report["verdict"], 1))


if __name__ == "__main__":
    main()
