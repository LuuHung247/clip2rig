"""Camera solves and exports of job folders, shared by the API and the CLI.

A job folder holds camera.json (the last good solve) and, only while a solve
runs or after it failed, camera-state.json. A state file saying "running" that
no live solve owns means the server died, so it reads as an error.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from functools import lru_cache
from pathlib import Path
from threading import Lock

from clip2rig import card, stop
from clip2rig import scenes as scene_store
from clip2rig.camera import schema
from clip2rig.interchange import quality_store
from clip2rig.job_cache import video_key
from clip2rig.tracking.memory import give_back

log = logging.getLogger(__name__)

CAMERA_FILE = "camera.json"
STATE_FILE = "camera-state.json"
EXPORT_DIR = "camera-exports"
RESTARTED = "The server restarted while solving the camera. Run it again."
PACKAGE = Path(__file__).resolve().parents[1]
EXPORTER_CODE = (PACKAGE / "camera" / "export", PACKAGE / "camera" / "geometry.py",
                 PACKAGE / "camera" / "world_place.py", PACKAGE / "interchange")
FAILED = "The camera solve failed. Try again."
NO_ROOM = "The graphics card was busy too long; the camera was not solved"
KEPT = "; the earlier camera is kept"
UNFIT_KEPT = "This card does not have enough memory for the 3D solve of this video; the earlier camera is better and is kept."
# How much a solved shot tells of the camera: by its kind, then by how sure the solve is of it.
KIND_RANK = {"static": 1, "planar": 1, "rotation": 2, "full3d": 3}
BUSY = "busy"         # what a solve answers when the card never had room


class CameraBusy(RuntimeError):
    pass


class NotSolved(RuntimeError):
    pass


def _extract(*args, **kwargs):
    from clip2rig.camera.extract import extract_camera
    return extract_camera(*args, **kwargs)


def _worth(shot):
    return KIND_RANK.get(shot["kind"], 0), -schema.CONFIDENCE.index(shot["confidence"])


def solved_from(video, rigs, mode):
    """What a solve was made of, besides its shot changes: the picture, the members' masks and the mode."""
    masks = [[(row["frame"], row["joints"]) for row in rig.get("frames", ())] for rig in rigs]
    return {"video": video_key(video) if Path(video).is_file() else None, "mode": mode,
            "masks": hashlib.sha256(json.dumps(masks, sort_keys=True).encode()).hexdigest()}


def better_before(doc, path):
    """Whether the camera kept in `path` is of the same video and says more than `doc` of a shot whose
    3D solve did not fit the card. Same video: same input, masks and mode, and the same shot changes.
    A file that does not say what it was made of is not known to be."""
    unfit = any((shot.get("depthWindow") or {}).get("noRoom") for shot in doc["shots"])
    if not unfit or not path.is_file():
        return False
    try:
        kept = schema.validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError):
        return False        # a damaged one is no camera to keep
    spans = [[(shot["start"], shot["end"]) for shot in camera["shots"]] for camera in (kept, doc)]
    if kept.get("solvedFrom") != doc.get("solvedFrom") or spans[0] != spans[1]:
        return False
    return any((new.get("depthWindow") or {}).get("noRoom") and _worth(old) > _worth(new)
               for old, new in zip(kept["shots"], doc["shots"]))


def load_rigs(folders):
    """rig.json of each folder that has one; they only serve as character masks."""
    rigs = []
    for folder in folders:
        path = Path(folder) / "rig.json"
        if not path.is_file():
            continue
        try:
            rigs.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            log.warning("Unreadable rig %s, solving without it", path, exc_info=True)
    return rigs


def scene_mates(scenes_dir, job_id):
    """The job and everyone sharing a scene with it, scene member order kept."""
    found = []
    for scene in scene_store.list_scenes(Path(scenes_dir)):
        members = [member["job"] for member in scene["members"]]
        if job_id in members:
            found += [job for job in members if job not in found]
    return found or [job_id]


def camera_owner(jobs_dir, scenes_dir, job_id):
    """Whose camera this job shows: its own if it has one (or is solving), else
    the first scene member's, else that of the member whose solve is under way."""
    jobs_dir = Path(jobs_dir)
    if any((jobs_dir / job_id / name).is_file() for name in (CAMERA_FILE, STATE_FILE)):
        return job_id
    mates = scene_mates(scenes_dir, job_id)
    return next((mate for name in (CAMERA_FILE, STATE_FILE) for mate in mates
                 if (jobs_dir / mate / name).is_file()), job_id)


class CameraJobs:
    """Running solves of this process and the files they leave behind."""

    def __init__(self, extract=_extract):
        self.extract = extract
        self.lock = Lock()
        self.running = {}
        self.tickets = {}       # folder: what calls its solve off

    def cancel(self, folder):
        """Call off the solve of folder, waiting or under way; False without one."""
        folder = Path(folder)
        with self.lock:
            ticket = self.tickets.pop(str(folder), None)
            if ticket is None:
                return False
            ticket.set()
            self.running.pop(str(folder), None)
            (folder / STATE_FILE).unlink(missing_ok=True)
        return True

    def _write_state(self, folder, state):
        staged = folder / (STATE_FILE + ".tmp")
        staged.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        staged.replace(folder / STATE_FILE)

    def start(self, folder, video, info, rigs, mode, executor, done=None):
        """rigs() is read when the solve starts, after any queued tracking run.
        done() is called once a new camera.json is saved."""
        folder = Path(folder)
        with self.lock:
            if str(folder) in self.running:
                raise CameraBusy("The camera of this video is being solved.")
            state = {"status": "running", "progress": 0., "detail": "Waiting for a turn", "error": None}
            self.running[str(folder)] = state
            ticket = self.tickets[str(folder)] = stop.Ticket()
        try:
            self._write_state(folder, state)
            executor.submit(self._solve, folder, Path(video), info, rigs, mode, done, ticket)
        except Exception:
            with self.lock:
                self.running.pop(str(folder), None)
                self.tickets.pop(str(folder), None)
            raise

    def _report(self, folder, ratio, detail=None):
        with self.lock:
            state = self.running.get(str(folder))
            if state:
                state["progress"] = round(min(.99, max(state["progress"], float(ratio))), 4)
                state["detail"] = detail or state["detail"]

    def _solve(self, folder, video, info, rigs, mode, done=None, ticket=None):
        """All or nothing: camera.json is replaced by a finished solve and by nothing else.
        card.GiveWay comes out of here with the solve still running: the caller queues it again.
        Returns BUSY when the card never had room."""
        ticket = ticket or stop.Ticket()
        gave_way = False
        try:
            if ticket.is_set():
                return
            with card.telling(lambda text: text and self._report(folder, 0., text)), stop.watching(ticket):
                def solve():
                    members = rigs()
                    made = solved_from(video, members, mode)        # of the files as this try read them
                    return {**self.extract(video, info, rigs=members, mode=mode,
                                           progress=lambda ratio, detail=None: self._report(folder, ratio, detail)),
                            "solvedFrom": made}

                doc = card.again("depth", solve)
            with self.lock:     # no cancel between the last look and the save
                if ticket.is_set():
                    return
                if better_before(doc, folder / CAMERA_FILE):
                    self._write_state(folder, {"status": "error", "progress": 0., "detail": None, "error": UNFIT_KEPT})
                    return
                schema.save(doc, folder / CAMERA_FILE)
                (folder / STATE_FILE).unlink(missing_ok=True)
                self.tickets.pop(str(folder), None)
                self.running.pop(str(folder), None)
        except stop.Stopped:
            return
        except card.GiveWay:
            gave_way = True
            with self.lock:
                state = self.running.get(str(folder))
                if state:
                    state.update(progress=0., detail="Waiting for a turn")
            raise
        except (Exception, card.CardBusy) as error:
            log.exception("Camera solve failed in %s", folder)
            busy = isinstance(error, card.CardBusy) or card.taken(error)
            if busy:
                message = NO_ROOM + (KEPT if (folder / CAMERA_FILE).is_file() else "") + "."
            elif card.unfit(error):
                message = card.TOO_BIG + (KEPT if (folder / CAMERA_FILE).is_file() else "") + "."
            else:
                message = str(error) if isinstance(error, schema.CameraError) else FAILED
            self._write_state(folder, {"status": "error", "progress": 0., "detail": None, "error": message})
            return BUSY if busy else None
        else:
            if done:
                done()
        finally:
            with self.lock:     # one called off leaves alone what a newer solve has put there
                if not gave_way and self.tickets.get(str(folder)) is ticket:
                    self.tickets.pop(str(folder))
                    self.running.pop(str(folder), None)
            # A solve's frames and depth maps are freed blocks glibc would keep.
            give_back()

    def _state(self, folder):
        with self.lock:
            live = self.running.get(str(folder))
            if live:
                return dict(live)
        try:
            state = json.loads((folder / STATE_FILE).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            log.warning("Unreadable camera state in %s", folder, exc_info=True)
            return {"status": "error", "progress": 0., "detail": None, "error": FAILED}
        if state.get("status") == "running":
            return {"status": "error", "progress": 0., "detail": None, "error": RESTARTED}
        return state

    def status(self, folder):
        folder = Path(folder)
        state = self._state(folder)
        try:
            doc = load_camera(folder)
        except NotSolved:
            doc = None
        except (ValueError, KeyError, TypeError):
            log.warning("Invalid camera.json in %s", folder, exc_info=True)
            doc, state = None, state or {"error": "camera.json is damaged. Solve again.", "status": "error"}
        if state is None:
            state = {"status": "complete", "progress": 1.} if doc else {"status": "none", "progress": 0.}
        return {"detail": None, "error": None, "progress": 0., **state, "camera": doc,
                "resolveShots": schema.halved_shots(doc) if doc else []}


def load_camera(folder):
    path = Path(folder) / CAMERA_FILE
    if not path.is_file():
        raise NotSolved("This video has no solved camera yet.")
    return schema.load(path)


# ---- exports ---------------------------------------------------------------

def registry():
    """Formats by key, in the registry's order."""
    from clip2rig.camera.export import FORMATS
    return {item["key"]: item for item in FORMATS}


def format_list(formats):
    return [{"key": key, "label": item["label"], "extension": item["extension"],
             "description": item["description"]} for key, item in formats.items()]


def export_document(doc, key, output, shot, formats):
    """Run one exporter. ValueError for an unknown format or shot."""
    if key not in formats:
        raise ValueError(f"No format '{key}'. Choose: {', '.join(formats)}.")
    if shot is not None and not 0 <= shot < len(doc["shots"]):
        raise ValueError(f"The shot must be from 0 to {len(doc['shots']) - 1}.")
    return Path(formats[key]["export"](doc, Path(output), shot))


def export_name(key, shot, formats):
    suffix = "" if shot is None else f"-shot{shot}"
    return f"camera-{key}{suffix}{formats[key]['extension']}"


def code_version(paths):
    """A digest of Python sources: files, or folders read recursively."""
    digest = hashlib.sha256()
    for path in paths:
        for source in sorted(path.rglob("*.py")) if path.is_dir() else [path]:
            digest.update(source.name.encode() + b"\0" + source.read_bytes())
    return digest.hexdigest()[:12]


@lru_cache(maxsize=1)
def exporter_version():
    """Changes when an exporter does, so files made by older code are not served.
    Read once: a running process keeps the code it loaded."""
    return code_version(EXPORTER_CODE)


def cached_export(folder, key, shot, formats, lock_for, held=None):
    """The export of the current camera.json, built once per format and shot.
    lock_for(path) serialises builders of the same file. held: a list that gets a hold on the file's folder,
    for the caller to end once it has opened what it serves."""
    folder = Path(folder)
    doc = load_camera(folder)
    stamp = f"{(folder / CAMERA_FILE).stat().st_mtime_ns}-{exporter_version()}"
    if key not in formats or (shot is not None and not 0 <= shot < len(doc["shots"])):
        export_document(doc, key, folder, shot, formats)   # raises the right message
    name = export_name(key, shot, formats)
    cache = folder / EXPORT_DIR / stamp / name
    with lock_for(cache):
        for attempt in range(5):
            try:        # the sweep of another export may remove the empty folder above it
                cache.mkdir(parents=True, exist_ok=True)
                break
            except FileNotFoundError:
                if attempt == 4:
                    raise
        hold = quality_store.hold(cache)        # nothing removes it while it is written or opened
        hold.__enter__()
        try:
            made = _made(cache, doc, key, folder, stamp, name, shot, formats)
            os.utime(cache)         # its last use
        except BaseException:
            hold.__exit__(None, None, None)
            raise
        if held is None:
            hold.__exit__(None, None, None)
        else:
            held.append(hold)
        return made


def _made(cache, doc, key, folder, stamp, name, shot, formats):
    done = cache / "done"
    if done.is_dir() and any(done.iterdir()):
        return next(done.iterdir())
    _drop_stale(folder / EXPORT_DIR, stamp)
    build = cache / "build"
    shutil.rmtree(build, ignore_errors=True)
    build.mkdir(parents=True)
    made = export_document(doc, key, build / name, shot, formats)
    done.mkdir(exist_ok=True)
    return made.replace(done / made.name)


def _drop_stale(root, stamp):
    """Exports of earlier camera.json versions are never served again."""
    if not root.is_dir():
        return
    for old in root.iterdir():
        if old.name != stamp:
            shutil.rmtree(old, ignore_errors=True)
