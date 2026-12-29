"""Scenes: several subject jobs of one video shown together, one ID per person.

clip2rig follows one subject per job, so a fight with three people is three
jobs on the same video. A scene groups them: members keep their job and get a
short ID (P1, P2, ...) in the order given, so every skeleton can be told apart
on the video, in the rig panel and in exports.

Scenes are small JSON files in .runtime/scenes. All members must be finished
jobs of the same video (same frame count and size).
"""

from __future__ import annotations

import json
import logging
import threading
import re
import time
import uuid
from pathlib import Path

from clip2rig import atomic, reading

log = logging.getLogger(__name__)
PROJECT = Path(__file__).resolve().parents[1]

MAX_MEMBERS = 8
MAX_LABEL = 40
MAX_NAME = 120
SAFE_SCENE = re.compile(r"[a-f0-9]{32}\Z")
SAFE_MEMBER = re.compile(r"P[0-9]{1,6}\Z")
SAFE_JOB = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")


class SceneError(ValueError):
    pass


class SceneCorrupt(SceneError):
    """A stored scene file that cannot be read; .file is its name."""

    def __init__(self, path, error):
        self.file = path.name
        super().__init__(f"Scene file {path.name} is damaged and cannot be read ({type(error).__name__}).")


def _media_key(job):
    media = job.get("media") or {}
    return media.get("frameCount"), media.get("width"), media.get("height")


def create_scene(folder: Path, name, members, lookup, scene_id=None, by=None):
    """lookup(job_id) -> job dict or None. by: who named the members ("user", "agent"; None:
    not known). Returns the stored scene."""
    if not isinstance(name, str) or not name.strip() or len(name) > MAX_NAME:
        raise SceneError("The scene name is not valid.")
    scene = {"id": scene_id or uuid.uuid4().hex, "name": name.strip(), "createdAt": time.time(),
             "members": _members(members, lookup, {}, by)}
    return _save(folder, scene)


def change_members(folder: Path, scene, members, lookup, by=None):
    """The same scene with other people. Who stays keeps the ID, which answers and exports know them by,
    and who named them unless the name changes."""
    before = {member["job"]: member for member in scene["members"]}
    return _save(folder, {**scene, "members": _members(members, lookup, before, by)})


def _save(folder, scene):
    folder.mkdir(parents=True, exist_ok=True)
    atomic.write_text(folder / f"{scene['id']}.json", json.dumps(scene, ensure_ascii=False))
    return scene


def _members(members, lookup, before, by):
    """The list to store. before: {job: member} of those who were in the scene."""
    if not isinstance(members, list) or not 1 <= len(members) <= MAX_MEMBERS:
        raise SceneError(f"A scene needs 1 to {MAX_MEMBERS} characters.")
    stored, media, seen = [], None, set()
    last = max((int(known["id"][1:]) for known in before.values()), default=0)
    for member in members:
        if not isinstance(member, dict) or not isinstance(member.get("job"), str):
            raise SceneError("Each character needs a job.")
        job = lookup(member["job"])
        if job is None or job.get("status") not in ("ready", "complete"):
            raise SceneError(f"Job {member['job']} is not finished or does not exist.")
        # uploaded and never tracked: somebody must have said who it is, by a mark
        if job["status"] == "ready" and not (job.get("subjectAnchors") or member.get("marks")):
            raise SceneError(f"Job {member['job']} is not tracked, so it needs \"marks\": a box around the character on 1-4 frames.")
        if member["job"] in seen:
            raise SceneError("A job can only be added once.")
        seen.add(member["job"])
        if media is None:
            media = _media_key(job)
        elif _media_key(job) != media:
            raise SceneError("The jobs of a scene must come from the same video.")
        label = member.get("label") or job.get("name") or member["job"]
        if not isinstance(label, str) or len(label) > MAX_LABEL:
            raise SceneError("A character label is not valid.")
        old = before.get(member["job"])
        if old is None:
            last += 1
        named = old.get("namedBy") if old and old["label"] == label else by
        stored.append({"id": old["id"] if old else f"P{last}", "job": member["job"], "label": label,
                       **({"namedBy": named} if named else {})})
    return stored


def _read(path):
    try:
        scene = json.loads(reading.retried(lambda: path.read_text(encoding="utf-8"), path))
        scene["id"], scene["name"], scene["members"][0]
        # they become paths and addresses: a file copied in by hand does not choose them
        if scene["id"] != path.stem or not all(SAFE_MEMBER.match(member["id"]) and SAFE_JOB.match(member["job"])
                                               for member in scene["members"]):
            raise ValueError("ids")
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        raise SceneCorrupt(path, error) from error
    return scene


def load_scene(folder: Path, scene_id):
    """The stored scene, None when there is none; SceneCorrupt when its file cannot be read."""
    if not isinstance(scene_id, str) or not SAFE_SCENE.match(scene_id):
        return None
    path = folder / f"{scene_id}.json"
    return _read(path) if path.is_file() else None


def _scan(folder: Path):
    """(scenes, [SceneCorrupt] of the files that cannot be read)."""
    scenes, broken = [], []
    for path in [folder / name for name in reading.names(folder) if name.endswith(".json")]:
        try:
            scenes.append(_read(path))
        except SceneCorrupt as error:
            if isinstance(error.__cause__, OSError):
                reading.failed(error.__cause__)
            log.warning("Skipping: %s", error)
            broken.append(error)
    return scenes, broken


def _removed(folder: Path, scene):
    """In the bin (clip2rig/outputs/catalog.py): its file stays, no job is its member any more."""
    return (folder / f"{scene['id']}.removed").is_file()


def _newest_first(scenes):
    return sorted(scenes, key=lambda scene: scene.get("createdAt", 0), reverse=True)


_listing = threading.local()


def list_once(on):
    """While on, this thread lists each folder's scenes once. For a request that writes none."""
    _listing.found = {} if on else None


def list_scenes(folder: Path):
    found = getattr(_listing, "found", None)
    if found is None:
        return _list(folder)
    if folder not in found:
        found[folder] = _list(folder)
    return list(found[folder])


def _list(folder: Path):
    return _newest_first(scene for scene in _scan(folder)[0] if not _removed(folder, scene))


def every_scene(folder: Path):
    """list_scenes for a decision: Unreadable when a scene file cannot be read, for that one
    may be the one that counts. A damaged one is left out as in the lists."""
    scenes, broken = _scan(folder)
    for error in broken:
        cause = error.__cause__
        if isinstance(cause, OSError) and not isinstance(cause, reading.ABSENT):
            raise reading.Unreadable(error.file, cause)
    return _newest_first(scene for scene in scenes if not _removed(folder, scene))


def removed_scenes(folder: Path):
    return _newest_first(scene for scene in _scan(folder)[0] if _removed(folder, scene))


def rename_scene(folder: Path, scene, name):
    if not isinstance(name, str) or not name.strip() or len(name) > MAX_NAME:
        raise SceneError("The scene name is not valid.")
    renamed = {**scene, "name": name.strip()}
    atomic.write_text(folder / f"{scene['id']}.json", json.dumps(renamed, ensure_ascii=False))
    return renamed


def broken_files(folder: Path):
    return [error.file for error in _scan(folder)[1]]


def damage_warning(folder: Path):
    """What to tell before anything is exported or run again while a scene file cannot
    be read, else "". Such a file does not say for sure whose it is, so every job is told."""
    files = broken_files(folder)
    if not files:
        return ""
    # As the user finds it: the server may run in a container, under another root.
    where = folder.relative_to(PROJECT) if folder.is_relative_to(PROJECT) else folder
    return (f"Scene file {', '.join(files)} in {where} is damaged and cannot be read: if this video is in that scene, "
            "the exported file may lack the scene's camera and a new run does not avoid the other characters' areas. "
            "Repair or delete that file.")


def scene_view(scene, info_for, lookup):
    """What the UI needs: the shared video and one rig URL per member."""
    members, video = [], None
    for member in scene["members"]:
        job = lookup(member["job"])
        if job is None:
            continue
        info = info_for(job)
        video = video or info["videoUrl"]
        # Served per scene: frames that belong to another member are hidden there.
        base = f"/api/scenes/{scene['id']}/members/{member['id']}"
        note = {"headSizeNote": info["headSizeNote"]} if "headSizeNote" in info else {}
        members.append({**member, "rigUrl": base + "/rig", "mohoUrl": base + "/moho", **note})
    return {"id": scene["id"], "name": scene["name"], "videoUrl": video, "members": members}
