"""The files a run leaves and the motion made of them (owns the per-file cache locks)."""

import hashlib
import json
import os
from pathlib import Path
from threading import Lock
from zipfile import ZipFile

from flask import abort, request, send_file

from clip2rig import atomic
from clip2rig import job_cache
from demo.export_moho import PROJECT_ENTRY
from clip2rig.pose import head_mark, head_point
from clip2rig.motion.guess import GUESSED_AT
from clip2rig.interchange import quality
from clip2rig.interchange import service as motion_service
from clip2rig.motion.motion_filter import DEFAULT_SMOOTH, parse_level
from clip2rig.tracking.subject_tracking import tracker_name
from clip2rig.pose import corrections
from clip2rig import scenes as scene_store
from clip2rig.job_cache import AGENT, trust
from clip2rig.pipeline import fixed_rig, served_motion, write_motion_project
from clip2rig.web import webapp, job_records, request_book


rig_cache_lock = Lock()
path_locks = {}


def cache_lock(path):
    """One lock per cached file, so building one smoothing level never blocks
    other jobs or levels."""
    with rig_cache_lock:
        return path_locks.setdefault(str(path), Lock())


# below these a rig change does not show: share of picture height, degrees
SAME_JOINT, SAME_FACING = .001, 1.
# compare with what the movie was made from, so small changes cannot add up
MOVIE_RIG, MOVIE_MARKS = "puppet.rig.json", "puppet.head-marks.json"
# which movie they are of, by content: a copied file can carry any time
MOVIE_ID = "puppet.sha256"


def made_by():
    """Everything of this server that decides what a run makes of a video and its marks."""
    switches = {name: os.environ.get(name, default) for name, default in job_cache.SWITCHES.items()}
    return {"motion": MOTION_VERSION, "cache": job_cache.CACHE_VERSION, "tracker": tracker_name(),
            "switches": switches}


def warm_motion(folder, stages):
    """Build the default preview and downloads now, so the first view is instant
    and the clean-up and export steps show up in the pipeline timeline."""
    raw = folder / "rig.json"
    cache = folder / MOTION_VERSION
    stages.start("clean")
    diag = None
    try:
        from clip2rig.diagnostics import MotionDiagnostics, enabled
        if enabled():
            diag = MotionDiagnostics(folder, json.loads(raw.read_text(encoding="utf-8")), DEFAULT_SMOOTH)
    except Exception:
        webapp.app.logger.exception("Could not initialize motion diagnostics")
    # "fixed" before "foreshortened": the diagnostics follow the constant rig.
    for bones in ("measured", "fixed", "foreshortened"):
        motion_file(raw, cache, bones, "rig", DEFAULT_SMOOTH, diag=None if bones == "foreshortened" else diag)
    if diag is not None:
        try:
            diag.write()
        except Exception:
            webapp.app.logger.exception("Could not write motion diagnostics")
    stages.done("clean", "Foreshortening, fixed and stretching bones, filter level Medium")
    stages.start("moho")
    for bones in ("measured", "foreshortened"):
        motion_file(raw, cache, bones, "moho", DEFAULT_SMOOTH)
    stages.done("moho", "2 .moho files (foreshortened and stretching) with vector art, FK checked")


def note_movie_rig(folder):
    """Before a run changes a rig that has a new movie: keep what the movie shows.
    A movie met for the first time beside a newer rig was made from a rig that
    is gone: nothing is kept for it, so it counts as showing another."""
    movie, rig, known = folder / job_records.PUPPET_FILE, folder / "rig.json", folder / MOVIE_ID
    try:
        if not movie.is_file() or not rig.is_file():
            return
        with movie.open("rb") as content:
            found = hashlib.file_digest(content, "sha256").hexdigest()
        seen = known.read_text(encoding="utf-8") if known.is_file() else None
        if found == seen:
            return
        usable = seen is not None or rig.stat().st_mtime_ns <= movie.stat().st_mtime_ns
        for source, copy in ((folder / head_point.FILE, folder / MOVIE_MARKS), (rig, folder / MOVIE_RIG)):
            if usable and source.is_file():
                corrections.place(source, copy)
            else:
                copy.unlink(missing_ok=True)
        atomic.write_text(known, found)
    except OSError:
        webapp.app.logger.warning("Could not keep the rig of the movie in %s", folder, exc_info=True)


def keep_replaced(folder):
    """The rig that another is about to replace, and its movie: kept, not deleted."""
    reading = corrections.reading_hash(folder)
    if reading is None:
        return
    kept = folder / "replaced" / reading
    kept.mkdir(parents=True, exist_ok=True)
    for name in ("rig.json", "skeleton.moho", "meta.json"):
        if (folder / name).is_file():
            corrections.place(folder / name, kept / name)
    if (folder / job_records.PUPPET_FILE).is_file():
        (folder / job_records.PUPPET_FILE).replace(kept / job_records.PUPPET_FILE)
        for name in (MOVIE_RIG, MOVIE_MARKS, MOVIE_ID):
            if (folder / name).is_file():
                (folder / name).replace(kept / name)
        # rigs are small and all stay; of the movies only the last one does
        for older in folder.glob(f"replaced/*/{job_records.PUPPET_FILE}"):
            if older.parent != kept:
                older.unlink()


def same_rig(old, new):
    """Do the two rig.json files show the same movement? The bytes differ between
    two readings of one input, so what would be drawn is compared. What cannot be
    read as a rig is a different one: this never stops a run."""
    try:
        first, second = (json.loads(path.read_text(encoding="utf-8")) for path in (old, new))
        if any(first.get(key) != second.get(key) for key in ("fps", "width", "height", "cuts", "bones")) \
                or not first["frames"] or len(first["frames"]) != len(second["frames"]):
            return False
        near = SAME_JOINT * (first.get("height") or 1080)
        for a, b in zip(first["frames"], second["frames"]):
            turns = a.get("facing"), b.get("facing")
            if a.get("available") != b.get("available") or a["joints"].keys() != b["joints"].keys() \
                    or (None in turns and turns[0] != turns[1]) \
                    or (None not in turns and not abs((turns[0] - turns[1] + 180) % 360 - 180) <= SAME_FACING):
                return False
            for name, joint in a["joints"].items():
                other = b["joints"][name]
                if joint.get("status") != other.get("status") or not abs(joint["x"] - other["x"]) <= near \
                        or not abs(joint["y"] - other["y"]) <= near:
                    return False
        return True
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def close(first, second, near):
    """Equal, numbers within near of each other. NaN is close to nothing."""
    if isinstance(first, dict) and isinstance(second, dict):
        return first.keys() == second.keys() and all(close(first[key], second[key], near) for key in first)
    if isinstance(first, list) and isinstance(second, list):
        return len(first) == len(second) and all(close(a, b, near) for a, b in zip(first, second))
    if type(first) in (int, float) and type(second) in (int, float):
        return abs(first - second) <= near
    return first == second


def same_marks(old, new, near):
    """The head marks are drawn too. A rig without any has no file."""
    if not old.is_file() and not new.is_file():
        return True
    try:
        return close(*(json.loads(path.read_text(encoding="utf-8")) for path in (old, new)), near)
    except (OSError, ValueError, RecursionError):
        return False


# Bump when cleanup or export changes so cached motion is rebuilt from rig.json.
MOTION_VERSION = "motion-v36"
MOHO_SUFFIX = {"measured": "-bones.moho", "fixed": "-fixed-bones.moho", "foreshortened": "-foreshortened-bones.moho"}


def fresh(path, source):
    return path.is_file() and path.stat().st_mtime_ns >= source.stat().st_mtime_ns


def write_json(path, data):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    staged.replace(path)


def cached(path, source, build):
    with cache_lock(path):
        if not fresh(path, source):
            build(path)
    return path


def motion_file(raw_path, cache, bones, kind, smooth, vector=True, framing="video", diag=None, said=None):
    if not raw_path.is_file():
        abort(404)
    said = head_mark.load(raw_path.parent)["marks"] if said is None else said
    if sized := head_mark.key(said):
        cache = cache / f"head-{sized}"     # without a mark: the files as they always were
    cache.mkdir(parents=True, exist_ok=True)
    read = lambda path: json.loads(path.read_text(encoding="utf-8"))  # noqa: E731
    stretch_built = [False]
    def build_stretch(target):
        stretch_built[0] = True
        write_json(target, served_motion(head_point.read_raw(raw_path, said), smooth, diag=diag))
    path = cached(cache / f"stretch-s{smooth}.json", raw_path, build_stretch)
    if diag is not None and bones == "measured":
        diag.capture('stretch', read(path), cache_hit=not stretch_built[0])
    if bones != "measured":
        clean_path = path
        fixed_built = [False]
        def build_fixed(target):
            fixed_built[0] = True
            # the reading behind an answered clip's fixed rig (motion.reach)
            write_json(target, fixed_rig(read(clean_path), smooth, raw=head_point.read_raw(raw_path, said),
                                         diag=diag, mode=bones))
        path = cached(cache / f"{bones}-s{smooth}.json", clean_path, build_fixed)
        if diag is not None:
            diag.capture('fixed', read(path), cache_hit=not fixed_built[0])
    if kind == "rig":
        return path
    source = path
    tag = ("" if vector else "-bones-only") + ("-stage" if bones != "measured" and framing == "stage" else "")
    output = path.with_name(path.stem + tag + ".moho")
    return cached(output, source, lambda target: write_motion_project(read(source), target,
                                                                      fixed=bones != "measured",
                                                                      vector=vector, framing=framing))


def bones_arg(default):
    """`bones`, else the older `fixed=0/1`, else the default."""
    asked = request.args.get("bones")
    if asked:
        if asked not in motion_service.BONE_MODES:
            abort(400, description=f"bones must be one of {', '.join(motion_service.BONE_MODES)}.")
        return asked
    return {"1": "fixed", "0": "measured"}.get(request.args.get("fixed"), default)


def motion_options():
    framing = "stage" if request.args.get("framing") == "stage" else "video"
    return (bones_arg("foreshortened"), parse_level(request.args.get("smooth")),
            request.args.get("vector") != "0", framing)


def guesses_not_shown(folder):
    """Frames with a guessed joint and no rig to draw it on."""
    path = motion_file(folder / "rig.json", folder / MOTION_VERSION, "measured", "rig", DEFAULT_SMOOTH)
    frames = json.loads(path.read_text(encoding="utf-8"))["frames"]
    return [i for i, frame in enumerate(frames) if GUESSED_AT in frame and not frame.get("available", True)]


head_writing = Lock()


def tracked_by(job):
    """Names whom a job tracks: the anchors somebody set, else the app's own.
    Head size marks are of that person."""
    anchors = job.get("subjectAnchors") or []
    stated = [anchor for anchor in anchors if trust(anchor) >= AGENT]
    return request_book.anchors_version(stated or anchors, job.get("opponentAnchors") or [])


def forget_head_size(job, folder):
    """After a run: head size marks said of somebody else do not pass to who is tracked now."""
    with head_writing:
        store = head_mark.load(folder)
        left = head_mark.forget(store, tracked_by(job))
        if left is not store:
            head_mark.save(folder, left)


def head_motion(folder, said=None):
    """The served motion of a job or scene copy; said=[]: without any head size mark."""
    path = motion_file(folder / "rig.json", folder / MOTION_VERSION, "measured", "rig", DEFAULT_SMOOTH, said=said)
    return json.loads(path.read_text(encoding="utf-8"))


def send_rig(job, folder, kind, target):
    """The cleaned rig or .moho of the rig.json in folder. target() is what the
    quality check of this download looks at."""
    bones, smooth, vector, framing = motion_options()
    path = motion_file(folder / "rig.json", folder / MOTION_VERSION, bones, kind, smooth, vector, framing)
    if not path.is_file():
        abort(404)
    stem = Path(job.get("name") or "video").stem or "video"
    if kind != "moho":
        return send_file(path, conditional=True)
    found = quality.state(target(), smooth, bones, MOTION_VERSION, "characters")   # a .moho rig has no camera
    response = send_file(path, conditional=True, as_attachment=True,
                         download_name=quality.labelled(f"{stem}{MOHO_SUFFIX[bones]}", found))
    response.headers.update(quality.headers(found))
    words = "" if vector else moho_comment(path).partition(". ")[2]     # bones only: nothing shows a guess
    job_records.warn(response, words, scene_store.damage_warning(webapp.SCENES))
    return response


def moho_comment(path):
    with ZipFile(path) as archive:
        return json.loads(archive.read(PROJECT_ENTRY))["comment"]


def served_for_export(folder, smooth, fixed):
    """The same cached motion the preview and the .moho download use."""
    path = motion_file(folder / "rig.json", folder / MOTION_VERSION,
                       "fixed" if fixed else "measured", "rig", smooth)
    return json.loads(path.read_text(encoding="utf-8"))


def export_options():
    """(smooth, bones) as an export and its quality check read them from the URL."""
    return (parse_level(request.args.get("smooth")),
            request.args.get("bones") and bones_arg(None) or request.args.get("fixed") != "0")
