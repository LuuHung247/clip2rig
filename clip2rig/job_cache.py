"""Per-job cache so a re-run only recomputes what its anchors changed.

An agent fixing a few shots re-runs tracking with more anchors. Without a
cache that repeats shot detection, SAM 2 propagation for every shot and pose
reading for every frame. Entries are keyed by the prepared video's content
plus CACHE_VERSION, so another preview or a change to the tracking code
invalidates them, while a preview that was linked, copied, restored or touched
keeps them.
"""

from fnmatch import fnmatchcase
from functools import lru_cache
from contextlib import contextmanager
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import threading
from uuid import uuid4

import numpy as np

from clip2rig import atomic, reading

log = logging.getLogger(__name__)

# Bump when shot detection, seeding, SAM 2 settings or pose reading change.
CACHE_VERSION = 16
# Switches that change what is cached, with their defaults: one set otherwise
# becomes part of the stamp. Named here, not imported, so reading a cache needs
# none of the model code.
SWITCHES = {
    "CLIP2RIG_AFTERIMAGE_GUARD": "0", "CLIP2RIG_CLIPPED_POSE_GUARD": "0", "CLIP2RIG_FAB": "1", "CLIP2RIG_FAB_ALL": "1",
    "CLIP2RIG_FAB_ENGINE": "0", "CLIP2RIG_FAB_GRAPH": "1",
    "CLIP2RIG_FAB_MODEL": "fab-l", "CLIP2RIG_FAB_RETRY": "1",
    "CLIP2RIG_SAM_COMPILE": "1", "CLIP2RIG_TRACKER": "auto",
}
# An anchor within this distance in the same frame is the same anchor.
SAME_ANCHOR_PIXELS = 2.
POSE_BOX_TOLERANCE = 1.  # pixels: a pose is reused when its crop barely moved


PREVIEW = "preview.mp4"
# Kept beside a preview, so that a restart does not read the whole video again.
# Its own file: meta.json is written by the server from the job it holds.
DIGEST_FILE = "preview.digest.json"
# Files of the time the key was the preview's size and modification time.
OLD_NAME = re.compile(r"(?P<head>.+)-(?P<size>\d+)-(?P<mtime>\d+)\.json")


@lru_cache(maxsize=512)
def _digest(path, _mtime_ns, _size):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


# Digests that could not be written beside their preview: known until a restart.
_unkept = {}


def preview_mark(video):
    """What meta.json keeps of a preview: its content, and the file it was read from."""
    found = Path(video).stat()
    return {"sha256": _digest(str(video), found.st_mtime_ns, found.st_size),
            "size": found.st_size, "mtimeNs": found.st_mtime_ns}


def noted_digest(video):
    """The stored digest of this file as it is now, else None. Never reads the video."""
    video = Path(video)
    try:
        found = video.stat()
    except OSError as error:
        reading.failed(error)
        return None
    for name in ("meta.json", DIGEST_FILE):
        try:
            mark = json.loads((video.parent / name).read_text(encoding="utf-8"))
            mark = mark["preview"] if name == "meta.json" else mark
            if (mark["size"], mark["mtimeNs"]) == (found.st_size, found.st_mtime_ns):
                return mark["sha256"]
        except OSError as error:
            reading.failed(error)
        except (ValueError, KeyError, TypeError):
            continue
    return _unkept.get((str(video), found.st_size, found.st_mtime_ns))


def content_digest(video, keep=True):
    """SHA-256 of a job's preview: the stored one, else worked out and, with keep, stored."""
    video = Path(video)
    noted = noted_digest(video)
    if noted:
        return noted
    mark = preview_mark(video)
    if not keep:
        return mark["sha256"]
    try:
        atomic.write_text(video.parent / DIGEST_FILE, json.dumps(mark))
    except OSError:
        log.warning("Cannot keep the digest of %s", video, exc_info=True)
        _unkept[str(video), mark["size"], mark["mtimeNs"]] = mark["sha256"]
    return mark["sha256"]


def video_key(video, keep=True):
    """What the caches of this preview are named by: its size and content."""
    video = Path(video)
    return f"{video.stat().st_size}-c{content_digest(video, keep)[:16]}"


def old_caches(video):
    """The caches named by size and time that sit beside this preview and were
    made for a file of its size: (those that carry its modification time and so
    are its own, those that carry another and cannot be told)."""
    folder, found = Path(video).parent / "cache", Path(video).stat()
    own, other = [], []
    for path in sorted(folder.glob("*.json")):
        match = OLD_NAME.fullmatch(path.name)
        if match and int(match["size"]) == found.st_size:
            (own if int(match["mtime"]) == found.st_mtime_ns else other).append(path)
    return own, other


def content_name(path, key):
    return path.with_name(f"{OLD_NAME.fullmatch(path.name)['head']}-{key}.json")


def _whole(path, source):
    """False for a copy that stopped half way."""
    if os.path.samefile(path, source) or path.stat().st_size == source.stat().st_size:
        return True
    try:
        json.loads(path.read_bytes())
    except ValueError:
        return False
    return True         # written again since, under the content name


def link_once(source, target):
    """Give `source` the name `target` too, unless that holds something already.
    Whether it was done."""
    if target.exists() and _whole(target, source):
        return False
    staged = target.with_name(f".{target.name}-{uuid4().hex}")
    try:
        try:
            os.link(source, staged)
        except OSError:     # no hard links here
            shutil.copy2(source, staged)
        os.replace(staged, target)
    finally:
        staged.unlink(missing_ok=True)
    return True


def adopt(video, key):
    """Give the old caches of this preview their content name, as hard links:
    older code still finds them. Only those that carry its modification time;
    tools/link_caches.py gives every stored job its links while that holds."""
    for path in old_caches(video)[0]:
        link_once(path, content_name(path, key))


# What a run found out about its video: read as the job's result by the next run,
# the other members and the scene, so it must go with the rig.json and anchors
# of the same run.
RESULTS = {"track", "masks", "poses-mask-v1", "disputed", "facing", "off-subject", "other-reading"}
_running = threading.local()


@contextmanager
def one_run():
    """Inside, what a run finds out is held in memory, read back by this thread
    only, and written by keep_run. A run that fails, is stopped or is killed
    before that leaves the last finished run's files as they were."""
    before = getattr(_running, "held", None)
    _running.held = {}
    try:
        yield
    finally:
        _running.held = before


def keep_run():
    """The run's result is being written: so is what it found out."""
    held = getattr(_running, "held", None) or {}
    _running.held = None        # anything found after this is written at once
    for path, value in held.items():
        JobCache._write(path, value)


class JobCache:
    def __init__(self, video, opponent_marks=None):
        video = Path(video)
        self.folder = video.parent / "cache"
        changed = {name: os.environ.get(name, default) for name, default in SWITCHES.items()
                   if os.environ.get(name, default) != default}
        variant = ""
        if changed:
            # Under the names the switches had before the rename, so that what was read then is found.
            former = sorted((name.replace("CLIP2RIG_", "RIG_WEB_"), value) for name, value in changed.items())
            raw = json.dumps(former, separators=(",", ":"))
            variant = "-env-" + hashlib.sha256(raw.encode()).hexdigest()[:12]
        if opponent_marks:
            raw = json.dumps(sorted(opponent_marks.items()), separators=(",", ":"))
            variant += "-opponent-" + hashlib.sha256(raw.encode()).hexdigest()[:16]
        self.of_video = video_key(video)
        self.stamp = f"v{CACHE_VERSION}{variant}-{self.of_video}"
        self.folder.mkdir(exist_ok=True)
        adopt(video, self.of_video)
        self.hits = {"tracks": 0, "poses": 0}

    def _path(self, name):
        return self.folder / f"{name}-{self.stamp}.json"

    def _load(self, name):
        path = self._path(name)
        if path in (getattr(_running, "held", None) or {}):
            return json.loads(_running.held[path])
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            return None

    def _save(self, name, value):
        held = getattr(_running, "held", None)
        if held is not None and name in RESULTS:
            held[self._path(name)] = json.dumps(value, separators=(",", ":"))
        else:
            self._write(self._path(name), json.dumps(value, separators=(",", ":")))

    @staticmethod
    def _write(path, value):
        staged = path.with_suffix(".tmp")
        staged.write_text(value, encoding="utf-8")
        staged.replace(path)

    def _load_any_version(self, name):
        """This run's file, else the newest one another version or setting of
        the tracker wrote for the same video."""
        found = self._load(name)
        if found is not None:
            return found
        stored = [self.folder / entry for entry in reading.names(self.folder)
                  if fnmatchcase(entry, f"{name}-v*-{self.of_video}.json")]
        for path in sorted(stored, key=lambda p: p.stat().st_mtime_ns, reverse=True):
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                continue
        return None

    # Shot boundaries and the automatically chosen main subject.
    def cuts(self, any_version=False):
        return (self._load_any_version if any_version else self._load)("cuts")

    def save_cuts(self, cuts):
        self._save("cuts", [int(c) for c in cuts])

    def main_subject(self, any_version=False):
        found = self._load_any_version("main") if any_version else self._load("main")
        return None if found is None else (found["frame"], np.array(found["box"], float))

    def save_main_subject(self, frame, box):
        self._save("main", {"frame": int(frame), "box": [float(v) for v in box]})

    # Boxes of one tracked section.
    @staticmethod
    def section_key(anchor, point, start, end, settings):
        raw = json.dumps([int(anchor), [round(float(v)) for v in point], int(start), int(end), settings])
        return hashlib.sha1(raw.encode()).hexdigest()[:16]

    def section(self, key):
        found = self._load(f"section-{key}")
        if found is None:
            return None
        self.hits["tracks"] += 1
        return {int(frame): np.array(box, float) for frame, box in found.items()}

    def save_section(self, key, boxes):
        self._save(f"section-{key}", {str(frame): [float(v) for v in box] for frame, box in boxes.items()})

    # One anchor's propagation in one direction. SAM 2 runs causally from the
    # anchor, so a run that reached further covers any shorter request: when
    # new anchors split a long shot, the old anchors' tracks are cut, not redone.
    # Its masks are stored with it: a run that reuses the track has them, however
    # the run that made it ended.
    def direction(self, key, start, end, step, masks=None):
        """{frame: box}, or None. masks: {frame: Mask} to fill with its masks; a
        track whose masks are nowhere is then not a hit."""
        found = self._load(f"direction-{key}-{step}")
        if found is None:
            return None
        if (step > 0 and found["end"] < end) or (step < 0 and found["start"] > start):
            return None
        boxes = {int(frame): np.array(box, float) for frame, box in found["boxes"].items()
                 if start <= int(frame) < end}
        if masks is not None:
            own = self._masks_of(found, boxes)
            if own is None:
                return None
            masks.update(own)
        self.hits["tracks"] += 1
        return boxes

    def _masks_of(self, found, boxes):
        from clip2rig.tracking.mask_pose import SAME_BOX, Mask, box_overlap

        if "masks" in found:
            return {int(frame): Mask.decode(entry) for frame, entry in found["masks"].items() if int(frame) in boxes}
        # stored before the masks went with it: the finished run's may hold every one of them
        stored = self.masks().masks
        if not all(frame in stored and box_overlap(stored[frame].box, box) >= SAME_BOX for frame, box in boxes.items()):
            return None
        return {frame: stored[frame] for frame in boxes}

    def save_direction(self, key, start, end, step, boxes, masks=None):
        previous = self._load(f"direction-{key}-{step}")
        if previous is not None and (masks is None or "masks" in previous) and (
                (step > 0 and previous["end"] >= end) or (step < 0 and previous["start"] <= start)):
            return
        self._save(f"direction-{key}-{step}", {
            "start": int(start), "end": int(end), "boxes": {str(f): [float(v) for v in b] for f, b in boxes.items()},
            **({} if masks is None else {"masks": {str(f): masks[f].encode() for f in boxes if f in masks}})})

    # The subject boxes the previous run ended with, for new anchors to
    # splice onto instead of re-tracking whole shots. Only offered while every
    # anchor of that run is still in place: an anchor removed because it
    # followed the wrong person must not bring its path back.
    def last_track(self, marks):
        """The previous run's boxes, if every anchor it used is still here at
        the same place: then its track is still trusted. An anchor moved in
        the same frame (a corrected subject) invalidates it."""
        found = self._load("track")
        if not found or "points" not in found:
            return {}
        current = {int(frame): point for frame, point in marks.items()}
        for frame, point in found["points"].items():
            mark = current.get(int(frame))
            if mark is None or np.hypot(mark[0] - point[0], mark[1] - point[1]) > SAME_ANCHOR_PIXELS:
                return {}
        return {int(frame): np.array(box, float) for frame, box in found["boxes"].items()}

    def tracked_boxes(self, any_version=False):
        """The boxes of the last run, whatever its anchors."""
        found = (self._load_any_version if any_version else self._load)("track") or {}
        return {int(frame): np.array(box, float) for frame, box in found.get("boxes", {}).items()}

    def save_track(self, marks, boxes):
        self._save("track", {"points": {str(int(frame)): [float(point[0]), float(point[1])]
                                        for frame, point in marks.items()},
                             "boxes": {str(frame): [round(float(v), 2) for v in box] for frame, box in boxes.items()}})

    # Joints read on each frame, with the crop they were read from.
    def poses(self):
        found = self._load("poses-mask-v1") or {}
        return {int(frame): entry for frame, entry in found.items()}

    def disputed(self):
        """Frames where the two pose readers disagreed when last read."""
        return set(self._load("disputed") or [])

    def save_disputed(self, frames):
        self._save("disputed", sorted(int(frame) for frame in frames))

    def facing(self):
        """Body yaw (degrees) per frame from the last FAB reading."""
        return {int(frame): float(yaw) for frame, yaw in (self._load("facing") or {}).items()}

    def save_facing(self, yaws):
        self._save("facing", {str(int(frame)): round(float(yaw), 1) for frame, yaw in yaws.items()})

    def others(self):
        """The pose reading not kept on each frame where both readers saw the
        same body, as {frame: {joint: (point, good)}}."""
        return {int(frame): {name: (np.array(value[:2], float), bool(value[2])) for name, value in reading.items()}
                for frame, reading in (self._load("other-reading") or {}).items()}

    def save_others(self, readings):
        self._save("other-reading", {
            str(int(frame)): {name: [round(float(point[0]), 1), round(float(point[1]), 1), bool(good)]
                              for name, (point, good) in reading.items()}
            for frame, reading in readings.items()})

    def masks(self, any_version=False):
        """Subject masks from tracking, so the pose step can run without it."""
        from clip2rig.tracking.mask_pose import MaskStore

        return MaskStore.decode((self._load_any_version if any_version else self._load)("masks"))

    def save_masks(self, store):
        self._save("masks", store.encode())

    def off_subject(self):
        """Frames where no pose reading sat on the subject."""
        return set(self._load("off-subject") or [])

    def save_off_subject(self, frames):
        self._save("off-subject", sorted(int(frame) for frame in frames))

    def save_poses(self, entries):
        self._save("poses-mask-v1", {str(frame): entry for frame, entry in entries.items()})

    def reusable_pose(self, cached, frame, box):
        entry = cached.get(frame)
        if entry is None or np.max(np.abs(np.array(entry["box"]) - box)) > POSE_BOX_TOLERANCE:
            return None
        self.hits["poses"] += 1
        return {name: (np.array(point, float), good) for name, (point, good) in entry["joints"].items()}


def pose_entry(box, joints):
    return {"box": [float(v) for v in box],
            "joints": {name: [[float(point[0]), float(point[1])], "inferred" if good == "inferred" else bool(good)]
                       for name, (point, good) in joints.items()}}


# Whose word an anchor is. Where two disagree about a body, the higher one wins.
AUTOMATIC, AGENT, PERSON = range(3)


def trust(anchor):
    """AUTOMATIC: the app chose it. AGENT: an AI agent placed it, or answered
    "ok" to the app's. PERSON: anything else, stored anchors without a mark too."""
    if anchor.get("auto"):
        return AUTOMATIC
    return AGENT if anchor.get("confirmed") == "agent" else PERSON


def restore_main(folder, anchors, wait=True):
    """Anchors saved before re-runs kept their mark lost it. The app's main
    anchor can still be told exactly: the centre of the box the cache holds for
    the main subject, on its frame, with no box of its own. Nothing else is
    guessed. wait=False: left as they are while the video's digest is not yet
    stored, for a list that must not wait for a video to be read."""
    video = Path(folder) / PREVIEW
    if not video.is_file() or not (video.parent / "cache").is_dir() or not wait and noted_digest(video) is None:
        return anchors
    try:
        found = JobCache(video).main_subject(any_version=True)
    except OSError as error:        # left without its mark, an anchor counts as a person's
        reading.failed(error)
        return anchors
    if found is None:
        return anchors
    frame, box = found
    centre = [float(v) for v in (box[:2] + box[2:]) / 2]
    return [{**a, "auto": True, "main": True}
            if a.get("frame") == frame and a.get("points") == [centre]
            and not {"box", "auto", "confirmed"} & a.keys() else a for a in anchors]
