"""Which scene member a body belongs to, so two skeletons never sit on one person.

Every member of a scene is tracked alone, so one job can drift onto a person who
already belongs to another job. Frames where two members read the same body are
found, one owner is chosen for each stretch, and the other member's frames are
hidden in a copy of its rig.json kept next to the scene. A stretch that nothing
tells apart is undecided: it is hidden for both, with the reason, until a mark
on one of them settles it. Job folders are only read.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

import cv2

from clip2rig.job_cache import AUTOMATIC, restore_main, trust, video_key
from clip2rig.motion.motion_export import still_joints
from clip2rig.pose import head_mark, head_point
from clip2rig.tracking.ownership_looks import KeptLooks, head_marks_inputs, head_marks_made_of
from clip2rig.tracking import ownership_turns, ownership_rules

log = logging.getLogger(__name__)
# Bump when the rule changes, so cached decisions are made again.
VERSION = "ownership-v12"
CACHE_FILE = "ownership.json"

# Larger videos are shrunk to this width. Frames this close are decoded to in
# one pass: a seek costs about as much as decoding this many frames.
FRAME_WIDTH = 1920
_lock = threading.Lock()
# One per scene: deciding one reads its video and holds up no other scene.
_deciding, _deciding_guard = {}, threading.Lock()


def _lock_of(owned):
    with _deciding_guard:
        return _deciding.setdefault(str(owned), threading.Lock())


# {folder: (stamp, result)} of decisions that were not stored.
_unstored = {}


class VideoFrames:
    """read(indices) over a video file, shrunk to FRAME_WIDTH."""

    def __init__(self, path):
        self.path, self.size, self.count = path, None, 0
        capture = cv2.VideoCapture(str(path)) if path.is_file() else None
        if capture is not None and capture.isOpened():
            self.width, self.height = (int(capture.get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH,
                                                                     cv2.CAP_PROP_FRAME_HEIGHT))
            shrink = min(1., FRAME_WIDTH / self.width)
            self.size = round(self.width * shrink), max(2, round(self.height * shrink))
            self.count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            capture.release()

    def __call__(self, indices):
        """(index, frame) of the sorted indices: one seek, then decoding forward.
        OpenCV beat an ffmpeg process per pass by 2 to 20 times here."""
        if self.size is None:
            return
        capture = cv2.VideoCapture(str(self.path))
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, indices[0])
            position = indices[0]
            for index in indices:
                while position < index and capture.grab():
                    position += 1
                ok, frame = capture.read()
                position += 1
                if not ok:
                    log.warning("Cannot read %s at frame %s: decided without its appearance", self.path, index)
                    return
                shrunk = self.size != (self.width, self.height)
                yield index, cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA) if shrunk else frame
        finally:
            capture.release()


def user_anchors(folder):
    path = folder / "meta.json"
    if not path.is_file():
        log.warning("No %s: the member has no anchors", path)
        return []
    meta = json.loads(path.read_text(encoding="utf-8"))
    anchors = restore_main(folder, meta.get("subjectAnchors") or [])
    return [(int(mark["frame"]), point, trust(mark)) for mark in anchors if trust(mark) > AUTOMATIC
            for point in (mark.get("points") or [None])[:1]]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    staged.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    staged.replace(path)


def copy_head_marks(job, copy):
    """The head marks of the job beside its masked rig, from whichever file
    holds them: head_point.read_raw looks next to the rig it reads."""
    target, noted = copy / head_point.FILE, copy / "head-marks.from"
    before = head_marks_inputs(job)
    if target.is_file() and noted.is_file() and noted.read_text(encoding="utf-8") == head_marks_made_of(before, target):
        return          # reading them takes seconds on a long film
    frames = head_point.read_raw(job / "rig.json")["frames"]
    write_json(target, [frame.get("headMarks", {}) for frame in frames])
    if before == head_marks_inputs(job):        # else read from files that changed meanwhile: not noted
        noted.write_text(head_marks_made_of(before, target), encoding="utf-8")


def scene_video(folders, frames=1):
    """The video of the scene from any member that has one that reads, one with
    all the frames first, else None."""
    short = None
    for folder in folders:
        video = VideoFrames(folder / "preview.mp4")
        if video.size is None or next(iter(video([0])), None) is None:
            continue
        if video.count >= frames:
            return video
        short = short or video
    return short


def stamp(jobs):
    def changed(path):
        return path.stat().st_mtime_ns if path.is_file() else None
    def video(path):
        return video_key(path) if path.is_file() else None
    return [VERSION, [[pid, str(folder), changed(folder / "rig.json"), changed(folder / "meta.json"),
                       video(folder / "preview.mp4")] for pid, folder in jobs.items()]]


def _placed(stamp):
    """A stamp wherever the checkout is: a job is told by the name of its folder."""
    return [stamp[0], [[pid, Path(folder).name, *rest] for pid, folder, *rest in stamp[1]]]


def cached_removed(owned, key):
    path = owned / CACHE_FILE
    if not path.is_file():
        return None
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        removed = saved["removed"]
        if _placed(saved["stamp"]) != _placed(key) or any(not (owned / pid / "rig.json").is_file() for pid in removed):
            return None
        return removed
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        log.warning("Unreadable %s, deciding again", path, exc_info=True)
        return None


def stored_for(owned, key, marks):
    """The stored ranges, when they were decided with the video in view and the
    rigs and marks they were made from are still the same, else None."""
    try:
        saved = json.loads((owned / CACHE_FILE).read_text(encoding="utf-8"))
        same = ([entry[:3] for entry in _placed(saved["stamp"])[1]] == [entry[:3] for entry in _placed(key)[1]]
                and saved["marks"] == json.loads(json.dumps(marks)))
        removed = saved["removed"]
        usable = saved["sighted"] is True and same and all((owned / pid / "rig.json").is_file() for pid in removed)
        return removed if usable else None
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def hide(data, pid, ranges, undecided):
    """data with the frames of member pid hidden, the undecided ones saying so."""
    copy = ownership_rules.masked(data, ranges)
    for *who, start, end in undecided:
        if pid in who:
            copy = ownership_rules.masked(copy, [(start, end)], ownership_rules.UNDECIDED.format(who=" hay ".join(who)))
    return copy


def decide(owned, jobs, key):
    """Write the masked rigs; returns ({member id: folder of its copy}, was the
    decision stored).

    When the video, or frames the decision asked of it, cannot be read, nothing
    is stored and a stored decision is left as it is."""
    loaded = {pid: json.loads((folder / "rig.json").read_text(encoding="utf-8"))
              for pid, folder in jobs.items() if (folder / "rig.json").is_file()}
    present = {pid: jobs[pid] for pid, rig in loaded.items() if "frames" in rig}
    for pid in jobs.keys() - present.keys():
        log.warning("Member %s has no rig with frames, left out of the comparison", pid)
    removed, undecided, marks, target, sighted = {}, [], [], owned, True
    if len(present) >= 2:
        rigs = [loaded[pid] for pid in present]
        marks = [user_anchors(folder) for folder in present.values()]
        video = scene_video(present.values(), max(len(rig["frames"]) for rig in rigs))
        kept = KeptLooks(owned, video) if video else None
        found, left, sighted = ownership_rules.decisions(rigs, marks, video, kept)
        if kept:
            kept.save()
        if not sighted:
            stored = stored_for(owned, key, marks)
            if stored is not None:
                log.warning("Scene %s: the video cannot be read, its stored decision is kept", owned.name)
                return {pid: owned / pid for pid in stored}, False
            target = owned / "unstored"     # not where a stored decision keeps its copies
        ids = list(present)
        removed = {pid: ranges for pid, ranges in zip(ids, found) if ranges}
        undecided = [[ids[a], ids[b], start, end] for a, b, start, end in left]
        for pid, data in zip(ids, rigs):
            if pid in removed:
                write_json(target / pid / "rig.json", hide(data, pid, removed[pid], undecided))
                copy_head_marks(present[pid], target / pid)
    if undecided:
        log.warning("Scene %s: cannot decide whose these shared stretches are, hidden for both: %s%s",
                    owned.name, undecided, "" if sighted else " (no video)")
    if sighted:
        write_json(owned / CACHE_FILE, {"stamp": key, "removed": removed, "undecided": undecided,
                                        "marks": marks, "sighted": True})
    log.info("Scene ownership %s: %s", owned.name, removed or "no conflicts")
    return {pid: target / pid for pid in removed}, sighted


def nobody(data):
    """Does the rig show no joint on any frame?"""
    return all(joint.get("status") == "missing" for frame in data["frames"] for joint in frame["joints"].values())


def out_of_date(anchors):
    """{"reason", "frames"} while a job's rig still follows someone who was given
    to another member since it was made, else None. anchors: the job's."""
    taken = [a for a in anchors if a.get("overruled")]
    if not taken:
        return None
    who = ", ".join(sorted({a["overruled"] for a in taken}))
    return {"frames": [a["frame"] for a in taken],
            "reason": f"The person this skeleton follows was given to {who}. That stretch is hidden. "
                      "Run tracking again to update."}


def shown_folder(job, anchors=None):
    """Where the output for a user reads a job's rig from: its folder or, while it
    is out of date, a copy that hides the shots given to another member. anchors:
    the job's, else those it has stored."""
    if anchors is None:
        path = job / "meta.json"
        anchors = json.loads(path.read_text(encoding="utf-8")).get("subjectAnchors") or [] if path.is_file() else []
    stale = out_of_date(anchors)
    return hidden_copy(job, job / "overruled", stale["frames"], stale["reason"]) if stale else job


def hidden_copy(job, copy, anchored, reason):
    """The folder copy, holding the rig of the folder job without the shots that
    have one of the anchored frames. Written only when its content changes."""
    with _lock:     # read inside: an older request must not replace a newer copy
        _write_hidden(job, copy, anchored, reason)
        head_mark.mirror(job, copy)
    return copy


def _write_hidden(job, copy, anchored, reason):
    data = json.loads((job / "rig.json").read_text(encoding="utf-8"))
    count = len(data["frames"])
    bounds = sorted({0, count, *(int(c) for c in data.get("cuts", ()) if 0 < c < count)})
    hidden = ownership_rules.masked(data, [(start, end) for start, end in zip(bounds, bounds[1:])
                           if any(start <= frame < end for frame in anchored)], reason)
    if nobody(hidden):
        # Nothing is left to hold a pose from, so the file must not keep theirs.
        still = still_joints(data["width"], data["height"])
        hidden["frames"] = [{**frame, "joints": {name: still[name] for name in frame["joints"]}}
                            for frame in hidden["frames"]]
    text = json.dumps(hidden, separators=(",", ":"))
    target = copy / "rig.json"
    if not target.is_file() or target.read_text(encoding="utf-8") != text:
        write_json(target, hidden)
        copy_head_marks(job, copy)


def member_folders(scenes_dir, jobs_dir, scene):
    """{member id: folder to serve its rig.json from}: the job folder, or the
    scene's masked copy when some frames belong to another member."""
    jobs = {m["id"]: Path(jobs_dir) / m["job"] for m in scene["members"]}
    if len(jobs) < 2:
        return jobs
    owned = Path(scenes_dir) / f"{scene['id']}.owned"
    try:
        with ownership_turns._asking(owned), _lock_of(owned):
            ownership_turns._here.owned = str(owned)
            key = stamp(jobs)
            removed = cached_removed(owned, key)
            if removed is not None:
                copies = {pid: owned / pid for pid in removed}
            else:
                known = _unstored.get(owned)
                if known and known[0] == key and all((c / "rig.json").is_file() for c in known[1].values()):
                    copies = known[1]
                else:
                    copies, stored = decide(owned, jobs, key)
                    if not stored:     # decided once per state, not once per request
                        _unstored[owned] = (key, copies)
    except Exception as error:
        log.exception("Scene %s: cannot tell its members apart", scene["id"])
        raise ownership_rules.OwnershipError("Could not check which character owns the frames of the scene.") from error
    for pid, copy in copies.items():
        head_mark.mirror(jobs[pid], copy)
    return {pid: copies.get(pid, folder) for pid, folder in jobs.items()}
