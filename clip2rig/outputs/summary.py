"""What the list says about a product beyond its name: camera, quality, film and
pictures. Finding that out reads the rigs and may build the whole document, so it
is done on a thread of its own and kept:

  .runtime/outputs/<kind>-<id>/summary.json
  .runtime/outputs/<kind>-<id>/<stamp>/poster.jpg, sheet.jpg

A request compares a few file times. When something changed it answers with what
was known, marked as being read again, and the thread catches up: first the words
of every product, newest first, then the pictures, which take longest.
"""

from functools import lru_cache
import hashlib
import json
import logging
import os
from contextlib import suppress
from pathlib import Path
import shutil
from threading import Lock
import time

from werkzeug.exceptions import HTTPException

from clip2rig import atomic
from clip2rig.camera.service import CAMERA_FILE, code_version
from clip2rig.pose import head_mark
from clip2rig.interchange import quality, service, quality_film
from clip2rig.interchange.auto_check import CheckThread, Later
from clip2rig.motion.motion_filter import DEFAULT_SMOOTH
from clip2rig.outputs import pictures, words
from tools import rig_qa_verdict
from tools.scene_film_world import Scene

log = logging.getLogger(__name__)

CODE = Path(__file__).resolve().parents[2]
# Beside the document: how a report becomes a verdict, and what is kept and said of it.
WORDS_CODE = "tools/rig_qa_verdict.py", "tools/rig_qa_report.py", "clip2rig/outputs/summary.py", "clip2rig/outputs/words.py"
FILE = "summary.json"
POSTER, SHEET = "poster.jpg", "sheet.jpg"
# A film nobody asked for is drawn only for a clip of this length at most, and while
# the disk has room: a film weighs about half a megabyte a second.
FILM_SECONDS, FREE_BYTES = 180, 5 << 30
NOTHING = {"quality": {"verdict": quality.UNCHECKED, "count": 0, "places": [], "blockers": [], "unchecked": None,
                       "state": "unchecked", "mark": words.NOT_YET, "text": words.NOT_YET}, "sha": None, "film": None,
           "pictures": None}


def _times(*paths):
    found = []
    for path in paths:
        try:
            state = path.stat()
            found.append((path.name, state.st_mtime_ns, state.st_size))
        except OSError:
            found.append((path.name, None))
    return found


@lru_cache(maxsize=1)
def words_version():
    return code_version([CODE / name for name in WORDS_CODE])


class _GivesWay:
    """The Event of an automatic run, also set while a video is being worked on."""

    def __init__(self, stop, busy):
        self.stop, self.busy = stop, busy

    def is_set(self):
        if getattr(self.stop, "kept", False):     # asked for while it was drawn
            return False
        return bool(self.stop and self.stop.is_set()) or self.busy()


class Summaries:
    def __init__(self, host, start=True):
        self.host = host
        self.thread = CheckThread(lambda: False, start)
        self.lock = Lock()
        self.kept, self.asked = {}, set()
        self.films = {}         # path of a film: (times of it and its mark, would it be drawn the same now)

    def folder(self, entry):
        return self.host.JOBS.parent / "outputs" / f"{entry['kind']}-{entry['id']}"

    def store(self, entry):
        if entry["kind"] == "scene":
            return self.host.SCENES / f"{entry['id']}.quality" / "all"
        return self.host.JOBS / entry["id"] / "quality"

    def signature(self, entry):
        """Changes when an answer could: the rigs, the camera, a check, a decision, a film, or the code that
        makes the exported motion, the verdict, the words or the pictures. Other code is left out: reading
        every product again takes minutes when its document has to be built for it."""
        code = [self.host.MOTION_VERSION, pictures.VERSION, words_version(), rig_qa_verdict.QA_VERSION,
                service.document_version(), quality._motion_code()]
        jobs, store = self.host.JOBS, self.store(entry)
        seen = [code, [member["id"] for member in entry["members"]], entry["cameraJob"],
                _times(jobs / entry["cameraJob"] / CAMERA_FILE, store / "cast.json")]
        for member in entry["members"]:
            folder = jobs / member["job"]["id"]
            seen.append([member["job"]["status"] == "complete", _times(folder / "rig.json", folder / "meta.json",
                                                              *[said for said in [folder / head_mark.FILE] if said.is_file()])])
        for report in sorted(store.iterdir()) if store.is_dir() else ():
            if report.is_dir():
                seen.append([report.name, _times(report / "qa" / "report.json", report / "review.json",
                                                 report / quality.FILM), self._film_current(report / quality.FILM)])
        return hashlib.sha256(json.dumps(seen).encode()).hexdigest()[:20]

    def _film_current(self, film):
        """quality_film.film_current, asked once for each film: the code of a running server stays the same."""
        times = _times(film, quality_film.mark_of(film))
        kept = self.films.get(film)
        if kept is None or kept[0] != times:
            kept = self.films[film] = times, quality_film.film_current(film)
        return kept[1]

    def _stored(self, entry):
        key = entry["kind"], entry["id"]
        with self.lock:
            if key in self.kept:
                return self.kept[key]
        try:
            found = json.loads((self.folder(entry) / FILE).read_text(encoding="utf-8"))
            found["signature"], found["quality"]["mark"], found["film"], found["pictures"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if "error" in found:
            found = {**found, "signature": None}    # it may have been for want of memory: once more
        self.thread.submit(self.finish, entry)      # the server may have stopped before all was drawn
        with self.lock:
            return self.kept.setdefault(key, found)

    def of(self, entry):
        """The summary, at once. "updating": something changed and it is being read again."""
        kept, signature = self._stored(entry), self.signature(entry)
        if kept and kept["signature"] == signature:
            return {**kept, "updating": False}
        self.ask(entry)
        return {**(kept or NOTHING), "updating": True}

    def ask(self, entry):
        key = entry["kind"], entry["id"]
        with self.lock:
            if key in self.asked:
                return
            self.asked.add(key)
        self.thread.submit(self.refresh, entry)

    def refresh(self, entry):
        key = entry["kind"], entry["id"]
        with self.lock:
            self.asked.discard(key)     # a change from here on is asked for again
        signature = self.signature(entry)
        try:
            with self.host.app.app_context():
                found = self._read(entry)
        except Exception as error:
            log.exception("Cannot read %s %s", *key)
            # What was known is of other data: the picture may stand, a verdict or a film as current may not.
            before = self._stored(entry) or NOTHING
            found = {**NOTHING, "quality": {**NOTHING["quality"], "state": "failed", "mark": words.UNREADABLE,
                                             "text": words.UNREADABLE}, "pictures": before["pictures"],
                     "film": before["film"] and words.earlier(before["film"]),
                     "error": f"{words.UNREADABLE} ({type(error).__name__})."}
        self._keep(entry, {**found, "signature": signature})
        self.thread.submit(self.finish, entry)

    def _keep(self, entry, found):
        with self.lock:
            self.kept[entry["kind"], entry["id"]] = found
        folder = self.folder(entry)
        try:
            folder.mkdir(parents=True, exist_ok=True)
            atomic.write_text(folder / FILE, json.dumps(found, ensure_ascii=False))
        except OSError:     # a full disk: known until the server stops
            log.exception("Cannot keep the summary of %s %s", entry["kind"], entry["id"])

    def finish(self, entry):
        """What takes long and changes no word: the pictures, and asking for a film."""
        with self.host.app.app_context():
            kept, target = self._stored(entry), self._target(entry)
            if kept is None or kept["signature"] != self.signature(entry) or "error" in kept:
                return              # it is read again, or cannot be read
            if target is not None and (kept["film"] is None or kept["film"]["state"] == "old"):
                self._draw_film(entry, target, behind=kept["film"] is not None)
            # Being tracked again: the old picture stands until there is a new one.
            if target is not None or not kept["pictures"]:
                self._draw_pictures(entry, target, kept)

    def _target(self, entry):
        """What an export of it holds, or None while it is worked on or was never run."""
        if any(member["job"]["status"] != "complete" for member in entry["members"]):
            return None
        try:
            return (self.host.scene_motion if entry["kind"] == "scene" else self.host.job_motion)(entry["id"])
        except HTTPException:
            return None

    def _read(self, entry):
        target, before = self._target(entry), self._stored(entry) or NOTHING
        if target is None:
            return {**before, "badge": None, "updatedAt": time.time()}
        version, camera = self.host.MOTION_VERSION, service.has_camera(target["camera_dir"])
        # Without a camera the rig is judged by itself: a camera nobody asked for is no fault.
        scope = "all" if camera else "characters"
        found = quality.state(target, version=version, scope=scope)
        sha = found["motionSha256"]
        fps = found.get("fps") or entry["media"]["fps"]
        badge = self._badge(found) if entry["kind"] == "scene" else None
        return {"quality": words.quality(found, fps), "badge": badge, "sha": sha,
                "film": self._film(Path(target["store"]), sha),
                "pictures": before["pictures"], "updatedAt": time.time()}

    @staticmethod
    def _badge(found):
        """What GET /api/scenes says of a scene: everything, and the rig alone."""
        scopes = found.get("scopes") or {}
        whole, rig = scopes.get("all") or {}, scopes.get("characters") or {}
        return {"verdict": whole.get("verdict", quality.UNCHECKED), "rigVerdict": rig.get("verdict", quality.UNCHECKED),
                "unchecked": whole.get("unchecked"), "rigUnchecked": rig.get("unchecked")}

    def _film(self, store, sha):
        """The film of the data as it is, else the newest one there is."""
        films = {}
        for film in store.glob(f"*/{quality.FILM}"):
            with suppress(OSError):     # swept since it was found
                films[film] = film.stat()
        path = store / (sha or "-") / quality.FILM
        if path in films:
            state = "current" if self._film_current(path) else "redraw"
        elif films:
            path, state = max(films, key=lambda film: films[film].st_mtime), "old"
        else:
            return None
        return {"state": state, "text": words.FILMS[state], "sha": path.parent.name, "bytes": films[path].st_size,
                "madeAt": films[path].st_mtime}

    def _draw_film(self, entry, target, behind):
        """Queue the film of a product that has none of its data: one at a time, while no video is being worked
        on. A job that starts meanwhile stops it, and it is drawn later. behind: the product has a film to
        show, so this redraw waits behind the checks and films of what has none."""
        media = entry["media"]
        if (not self.host.auto_checks.enabled or media["frameCount"] / media["fps"] > FILM_SECONDS
                or shutil.disk_usage(self.host.JOBS).free < FREE_BYTES):
            return
        version = self.host.MOTION_VERSION
        self.host.films.queue(str(target["store"]), lambda progress, stop=None: quality_film.run_film(
            target, version=version, progress=progress, low=True, stop=_GivesWay(stop, self.host.processing)),
            Later(self.host.check_thread) if behind else self.host.check_thread)

    def _draw_pictures(self, entry, target, kept):
        """{"stamp", "tile", "columns", "frames", "poster"}: made when the motion or the drawing changed."""
        jobs, media, folder = self.host.JOBS, entry["media"], self.folder(entry)
        sha, before = target and kept["sha"] or "plain", kept["pictures"]
        video = jobs / entry["members"][0]["job"]["id"] / "preview.mp4"
        if not media or not video.is_file():
            return
        stamp = hashlib.sha256(json.dumps([pictures.VERSION, sha]).encode()).hexdigest()[:16]
        if before and before["stamp"] == stamp and (folder / stamp / SHEET).is_file():
            return
        scene = None
        if target is not None and sha != "plain":
            scene = Scene(service.export_document(
                target["members"], target["camera_dir"], service.has_camera(target["camera_dir"]),
                DEFAULT_SMOOTH, True, None, target["motion"]))
        build = folder / f"build.{os.getpid()}"
        shutil.rmtree(build, ignore_errors=True)
        build.mkdir(parents=True)
        try:
            made = pictures.make(video, media, scene, build)
        except Exception:
            shutil.rmtree(build, ignore_errors=True)
            raise
        shutil.rmtree(folder / stamp, ignore_errors=True)
        build.replace(folder / stamp)
        self._keep(entry, {**kept, "pictures": {
            "stamp": stamp, "columns": pictures.COLUMNS, "tile": made["tile"],
            "frames": [frame + 1 for frame in made["frames"]], "poster": made["frame"] + 1}})
        for old in folder.iterdir():        # one set is kept, and the old one until the new one is known
            if old.is_dir() and old.name != stamp:
                shutil.rmtree(old, ignore_errors=True)

    def picture(self, entry, name):
        """The file, or None while there is none."""
        kept = self._stored(entry)
        path = self.folder(entry) / kept["pictures"]["stamp"] / name if kept and kept["pictures"] else None
        return path if path and path.is_file() else None

    def film(self, entry):
        kept = self._stored(entry)
        if not (kept and kept["film"]):
            return None
        store = self.store(entry)
        path = store / kept["film"]["sha"] / quality.FILM
        if not path.is_file():      # swept since the list was read: what there is now
            now = self._film(store, kept["sha"])
            path = now and store / now["sha"] / quality.FILM
        return path if path and path.is_file() else None
