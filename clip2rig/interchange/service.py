"""Motion exports of job folders, shared by the API and the CLI.

A member is (id, label, job folder). camera_dir is the folder whose camera.json
the members share. Characters are read as the web and the .moho download show
them: cleaned, and by default with fixed bones.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from contextlib import suppress
from functools import lru_cache
from pathlib import Path

import numpy as np

from clip2rig.camera import schema as camera_schema
from clip2rig import atomic
from clip2rig.camera import service as camera_service
from clip2rig.camera.export import common as camera_common
from clip2rig.interchange import build, quality_store, readback, schema
from clip2rig.interchange.export import figure, registry
from clip2rig.motion import guess
from clip2rig.motion.motion_filter import DEFAULT_SMOOTH
from clip2rig.pose import head_mark

# What makes a document of the files of a job and hashes it, apart from quality.MOTION_CODE.
# tests/test_outputs.py follows the code from quality.current() and names a file that is missing here.
DOCUMENT_CODE = (
    "clip2rig/interchange/build.py", "clip2rig/interchange/names.py", "clip2rig/interchange/place.py", "clip2rig/interchange/quality.py",
    "clip2rig/interchange/schema.py", "clip2rig/interchange/service.py", "clip2rig/camera/export/common.py",
    "clip2rig/camera/geometry.py", "clip2rig/camera/schema.py", "clip2rig/camera/service.py",
    "clip2rig/camera/world_place.py", "clip2rig/tracking/mask_pose.py", "demo/export_moho.py",
    "clip2rig/reading.py")

log = logging.getLogger(__name__)
EXPORT_DIR = "motion-exports"
# What the cached exports of all jobs may take together.
EXPORT_BYTES = 300 * 1024 ** 2
STILL_KINDS = ("blank", "failed")
# Beside the done/ folder of one cached export.
WARNING_FILE = "warning.txt"
# The video a job was made from, beside its rig.json.
VIDEO_FILE = "preview.mp4"
# A stored job is a person's own when, on the frames both have, the head centres are within SAME_HEAD
# head radii on SAME_SHARE of them, and it has SAME_OVERLAP of the person's frames and a second of them.
SAME_HEAD, SAME_SHARE, SAME_OVERLAP = .5, .8, .9


BONE_MODES = ("fixed", "foreshortened", "measured")


def bone_mode(fixed):
    """The `fixed` option: True is the default (constant true lengths that
    foreshorten), False the measured joints, a mode name itself."""
    return fixed if isinstance(fixed, str) else "foreshortened" if fixed else "measured"


def load_motion(folder, smooth, fixed):
    from clip2rig.pose import head_point
    return motion_of(head_point.read_raw(Path(folder) / "rig.json"), smooth, fixed)


def motion_of(raw, smooth, fixed):
    """The motion delivered for a rig, also one that is only in memory."""
    from clip2rig.motion.readings import label_edge_blips
    from clip2rig.pipeline import fixed_rig, served_motion
    data, mode = served_motion(raw, smooth), bone_mode(fixed)
    if mode != "measured":
        data = fixed_rig(data, smooth, raw=raw, mode=mode)
    # Last, so that only the labels change and no pose.
    return label_edge_blips(data, raw)


def same_person(person, made, fps):
    """(share of the common frames with the head in the same place, median gap in head radii) when the
    job's character `made` is this person for certain, else None."""
    from clip2rig.pose import head_point
    radius = np.asarray(made["headRadius"], float)
    asked = np.asarray(person["present"], bool)
    here = asked & np.asarray(made["present"], bool)
    if here.sum() < max(SAME_OVERLAP * asked.sum(), min(fps, asked.sum()), 1):
        return None
    # The asked document has no head size, so it is from before the head point
    # was lifted: compare with the job's point where it lay then.
    centre = np.asarray(made["headCenter"], float)
    up = centre - np.asarray(made["positions"]["neck"], float)
    up = up / np.maximum(np.linalg.norm(up, axis=1), 1e-9)[:, None]
    gap = np.linalg.norm(np.subtract(person["headCenter"], centre - head_point.LIFT * radius[:, None] * up),
                         axis=1)[here] / radius[here]
    share = float(np.mean(gap <= SAME_HEAD))
    return (share, float(np.median(gap))) if share >= SAME_SHARE else None


def measured_heads(doc, folders):
    """A stored motion.json without head sizes takes them from the job it was made from.
    folders: [(folder with rig.json, its video)]. A document that names its video takes them only
    from jobs of that video. Without a certain match the person keeps the guess and its warning."""
    from clip2rig.pose import head_point
    lacking = [c for c in doc["characters"] if "headCenter" in c and "headRadius" not in c]
    if not lacking:
        return doc
    found, size = {}, (doc["frameCount"], doc["width"], doc["height"])
    for folder, video in folders:
        if doc.get("video") and file_digest(video) != doc["video"]:
            continue
        try:
            raw = head_point.read_raw(Path(folder) / "rig.json")
            if (len(raw["frames"]), raw.get("width"), raw.get("height")) != size:
                continue
            made = build.document([("P1", "P1", load_motion(folder, DEFAULT_SMOOTH, True))], None)["characters"][0]
        except Exception as error:
            # Whatever is wrong with another job's data must not stop the export of this file.
            log.warning("Skipping %s while looking for head sizes: the job data is damaged or too old (%s: %s)",
                        folder, type(error).__name__, error, exc_info=True)
            continue
        if "headRadius" not in made:
            continue
        for person in lacking:
            match = same_person(person, made, doc["fps"])
            if match is None:
                continue
            rank = (-match[0], match[1])
            if person["id"] not in found or rank < found[person["id"]][0]:
                found[person["id"]] = (rank, made["headRadius"])
    return {**doc, "characters": [{**c, "headRadius": found[c["id"]][1]} if c["id"] in found else c
                                  for c in doc["characters"]]}


def export_warning(path):
    """What cached_export() has to tell about the file it returned, else ""."""
    note = Path(path).parent.parent / WARNING_FILE
    return note.read_text(encoding="utf-8") if note.is_file() else ""
def job_label(name):
    """What the one character of a job's own export is called: from the video's name."""
    return Path(name or "video").stem or "video"


def has_camera(camera_dir):
    return (Path(camera_dir) / camera_service.CAMERA_FILE).is_file()


def adapter_for(key):
    adapters = registry()
    if key not in adapters:
        raise ValueError(f"There is no format '{key}'. Choose one of: {', '.join(adapters)}.")
    return adapters[key]


def wants_camera(adapter, asked, solved):
    """asked: True, False or None (include it when there is one)."""
    label, carries = adapter.FORMAT["label"], adapter.FORMAT["carries"]
    if asked and "camera" not in carries:
        raise ValueError(f"The {label} format cannot hold a camera. Choose another format or leave the camera out.")
    if asked is False and "characters" not in carries:
        raise ValueError(f"The {label} format holds a camera only, it cannot be left out.")
    if not solved and (asked or "characters" not in carries):
        raise camera_service.NotSolved("The camera of this video has not been solved.")
    return solved and "camera" in carries if asked is None else asked


def still_shots(camera_dir):
    """Shots with no solve: the exported camera holds still there."""
    if not has_camera(camera_dir):
        return []
    return [{"shot": s["index"], "kind": s["kind"], "start": s["start"], "end": s["end"]}
            for s in camera_service.load_camera(camera_dir)["shots"] if s["kind"] in STILL_KINDS]


def formats(camera_dir):
    return {"formats": [a.FORMAT for a in registry().values()],
            "hasCamera": has_camera(camera_dir), "stillShots": still_shots(camera_dir)}


def document(members, camera_dir, include_camera, smooth=DEFAULT_SMOOTH, fixed=True, source=None,
             motion=load_motion):
    camera = camera_service.load_camera(camera_dir) if include_camera else None
    loaded = [(name, label, motion(folder, smooth, fixed)) for name, label, folder in members]
    return build.document(loaded, camera, source, file_digest(Path(camera_dir) / VIDEO_FILE))


# The server puts its own here, which keeps a job's preview digest on disk: the same value, so no
# part of what the document's version covers.
stored_digest = None


def file_digest(path):
    """The file's SHA-256, or None without it."""
    path = Path(path)
    if not path.is_file():
        return None
    if stored_digest is not None and path.name == VIDEO_FILE:
        return stored_digest(path)
    found = path.stat()
    return _cached_digest(str(path), found.st_mtime_ns, found.st_size)


@lru_cache(maxsize=512)
def _cached_digest(path, _mtime, _size):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_document(members, camera_dir, include_camera, smooth, fixed, source=None, motion=load_motion):
    """The document an export with these options writes. `motion` is a caller's
    cached loader; it knows the two older bone modes only."""
    mode = bone_mode(fixed)
    if mode == "foreshortened":
        motion = load_motion
    asked = mode if motion is load_motion else mode == "fixed"
    return document(members, camera_dir, include_camera, smooth, asked, source, motion)


def convert(doc, key, output, camera=None, on_report=None):
    """Write a document with one adapter; camera as in wants_camera.

    The file is written aside, read back and compared with the document. Only a
    file that holds the motion gets the asked name; otherwise readback's
    ReadbackError says what is wrong and nothing is written."""
    adapter = adapter_for(key)
    if not wants_camera(adapter, camera, doc["camera"] is not None):
        doc = schema.validate({**doc, "camera": None})
    path, found = readback.write_checked(output, adapter.FORMAT["label"], lambda to: adapter.export(doc, to),
                                         lambda made: readback.verify(doc, key, made))
    if on_report:
        on_report(found)
    return path


BVH_ADVICE = ("Nothing to repair: guesses.txt in the .zip lists them all, and the other formats mark them. "
              "Tell whoever uses the BVH.")


def export_notes(doc, key):
    """What the file cannot say or gets wrong, for the person who downloads it."""
    notes = [figure.head_warning(doc) if key in figure.DRAWS_HEAD else "",
             guess.summary(guess.spells(doc), file="The BVH file", advice=BVH_ADVICE) if key in figure.DROPS_GUESSES else "",
             camera_schema.halved_note(doc["camera"]) if doc["camera"] else "",
             camera_common.unmeasured_note(doc["camera"]) if doc["camera"] else ""]
    return " ".join(filter(None, notes))


@lru_cache(maxsize=1)
def document_version():
    """Changes when DOCUMENT_CODE does. Adapters, readback and the rules of the check are not in it."""
    root = Path(__file__).resolve().parents[2]
    return camera_service.code_version([root / name for name in DOCUMENT_CODE])


def _stamp(members, camera_dir, version, code=None):
    """code: the version of what is made of the files; without it, of every exporter."""
    files = [Path(folder) / "rig.json" for _n, _l, folder in members]
    files.append(Path(camera_dir) / camera_service.CAMERA_FILE)
    # A head size somebody said; listed only where there is one.
    files += [said for said in (Path(folder) / head_mark.FILE for _n, _l, folder in members) if said.is_file()]
    state = [version, code or camera_service.exporter_version(), [(name, label) for name, label, _f in members],
             [(str(p), p.stat().st_mtime_ns if p.is_file() else None) for p in files]]
    return hashlib.sha256(json.dumps(state).encode()).hexdigest()[:20]


def cached_export(root, members, camera_dir, key, lock_for, version, camera=None, smooth=DEFAULT_SMOOTH,
                  fixed=True, source=None, motion=load_motion, held=None):
    """The export of the current rig.json and camera.json files, built once per options.

    held: a list that gets a hold on the file's folder, for the caller to end (__exit__) once it has
    opened what it serves; until then no other request removes it."""
    include = wants_camera(adapter_for(key), camera, has_camera(camera_dir))
    root, stamp = Path(root), _stamp(members, camera_dir, version)
    mode = bone_mode(fixed)
    name = f"{key}-c{int(include)}-s{smooth}-{mode}"
    cache = root / stamp / name
    with lock_for(cache):
        for attempt in range(5):
            try:        # the sweep of another export of this data may remove the empty folder above it
                cache.mkdir(parents=True, exist_ok=True)
                break
            except FileNotFoundError:
                if attempt == 4:
                    raise
        hold = quality_store.hold(cache)        # other processes remove nothing while it is written or opened
        hold.__enter__()
        try:
            made = _made(cache, members, camera_dir, key, include, camera, smooth, fixed, source, motion)
            os.utime(cache)         # its last use
        except BaseException:
            hold.__exit__(None, None, None)
            raise
        if held is None:
            hold.__exit__(None, None, None)
        else:
            held.append(hold)
    try:
        _sweep_exports(root, stamp, lock_for)
        if root.parent.name == EXPORT_DIR:
            trim_exports(root.parents[2], lock_for, keep=cache)
    except OSError:         # what was just made stands
        log.warning("Could not sweep the exports of %s", root, exc_info=True)
    return made


def _made(cache, members, camera_dir, key, include, camera, smooth, fixed, source, motion):
    """The file of this cache folder, built unless it is there."""
    done = cache / "done"
    made = next(done.iterdir(), None) if done.is_dir() else None
    if made is None:
        build_dir = cache / "build"
        shutil.rmtree(build_dir, ignore_errors=True)
        build_dir.mkdir(parents=True)
        doc = export_document(members, camera_dir, include, smooth, fixed, source, motion)
        written = convert(doc, key, build_dir / f"motion{adapter_for(key).FORMAT['extension']}", camera)
        # Written before the file appears in done/, so a served file never loses its warning.
        warning = export_notes(doc, key)
        if warning:
            atomic.write_text(cache / WARNING_FILE, warning)
        done.mkdir(exist_ok=True)
        made = written.replace(done / written.name)
    return made


def _drop(cache, lock_for):
    """Remove one cached export unless somebody is writing or serving it."""
    lock = lock_for(cache)
    if not lock.acquire(blocking=False):
        return False
    try:
        with quality_store.unused(cache):
            shutil.rmtree(cache)
    except BlockingIOError:
        return False
    except FileNotFoundError:
        pass
    finally:
        lock.release()
    with suppress(OSError):     # other options still have theirs
        cache.parent.rmdir()
    return True


def _sweep_exports(root, stamp, lock_for):
    """An export was finished at stamp: what this root holds of other data or an older version goes."""
    for folder in root.iterdir():
        if folder.name != stamp:
            for cache in list(folder.iterdir()):
                _drop(cache, lock_for)


def trim_exports(jobs, lock_for, keep=None):
    """Bring the cached exports of all jobs within EXPORT_BYTES, the one used longest ago first."""
    found, total = [], 0
    everywhere = (f"*/{EXPORT_DIR}/*/*/*", f"*/{camera_service.EXPORT_DIR}/*/*")
    for cache in (path for pattern in everywhere for path in Path(jobs).glob(pattern)):
        with suppress(OSError):     # removed since it was found
            used = cache.stat().st_mtime
            size = sum(path.stat().st_size for path in cache.rglob("*") if path.is_file())
            found.append((used, size, cache))
            total += size
    for _used, size, cache in sorted(found, key=lambda entry: entry[0]):
        if total <= EXPORT_BYTES:
            return
        if cache != keep and _drop(cache, lock_for):
            total -= size
