"""A scene asked for before its people are tracked.

The plan (who, where they were clicked, in which order) is kept beside the
scenes, and the scene is made from it when the runs end, whether or not a page
is open and after a restart. Runs go on the server's one queue; this module
only says which and follows them.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid

from clip2rig import atomic, ledger, scene_guard
from clip2rig import scenes as scene_store

log = logging.getLogger(__name__)
SAFE = re.compile(r"[a-f0-9]{32}\Z")


# How the error of a click that cannot be told apart begins. The same click again would end the same way:
# only choosing again is offered for it.
SHARED_BODY = "Cannot separate"


class Refused(ValueError):
    def __init__(self, message, code=400, build=None):
        super().__init__(message)
        self.code, self.build = code, build


class SceneBuilds:
    """host: scenes() -> the scenes folder; find_job(id); copy(video job, name) -> job id;
    track(job id, frame, point, by) -> (why it was refused or None, the queued run's ticket or None);
    made(scene id, a member's job); check(scene id); camera_wanted(job id); discard(job id): off the list, files kept;
    reuse(job id, frame, point, name or None) -> whether it holds exactly that click's run, now back on the list;
    waiting(job id) -> {place, note, stage, count, left} of its run."""

    def __init__(self, host):
        self.host = host
        self.lock = threading.RLock()
        self.tickets = {}           # job id: the ticket of the run queued here; set it and the run is not made

    def folder(self):
        return self.host.scenes() / "builds"

    def load(self, build_id):
        if not isinstance(build_id, str) or not SAFE.match(build_id):
            return None
        try:
            build = json.loads((self.folder() / f"{build_id}.json").read_text(encoding="utf-8"))
            build["id"], build["video"], build["createdAt"] + 0
            [(p["job"], p["name"], p["frame"], p["point"]) for p in build["people"]]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return build

    def every(self):
        folder = self.folder()
        found = [self.load(path.stem) for path in folder.glob("*.json")] if folder.is_dir() else []
        return sorted((build for build in found if build), key=lambda build: build["createdAt"])

    def active(self):
        return [build for build in self.every() if not build.get("finished")]

    def _save(self, build):
        self.folder().mkdir(parents=True, exist_ok=True)
        atomic.write_text(self.folder() / f"{build['id']}.json", json.dumps(build, ensure_ascii=False))

    def view(self, build):
        people = []
        for person in build["people"]:
            job = self.host.find_job(person["job"])
            status = job.get("status") if job else None
            if person.get("joined"):
                state = "done"
            elif person.get("error"):
                state = "failed"
            elif status == "running":
                state = "running" if job.get("progress") else "waiting"
            else:
                state = "done" if _tracked(job) else "waiting"
            where = self.host.waiting(person["job"]) if state in ("waiting", "running") else {}
            people.append({**{key: person[key] for key in ("job", "name", "frame", "point")}, "state": state,
                           **dict.fromkeys(("place", "behind", "note", "stage", "count", "left")), **where,
                           "chooseAgain": (person.get("error") or "").startswith(SHARED_BODY),
                           "progress": 1 if state == "done" else (job or {}).get("progress", 0) if state == "running" else 0,
                           "error": person.get("error")})
        return {**{key: build.get(key) for key in ("id", "video", "scene", "name", "by")},
                "finished": bool(build.get("finished")), "people": people,
                # somebody is still to be run or to be put in the scene
                "pending": not build.get("finished") and any(not p.get("joined") and not p.get("error")
                                                             for p in build["people"])}

    def start(self, video, people, scene_id, by):
        """(build, True when it is new). video: a prepared job; by: whose marks these are."""
        people = _checked(people, video["media"])
        with self.lock:
            scene = scene_store.load_scene(self.host.scenes(), scene_id) if scene_id else None
            if scene_id and scene is None:
                raise Refused("This scene is gone.", 404)
            for build in self.active():
                if (build.get("scene") == scene_id if scene_id else build["video"] == video["id"]):
                    asked = [(p["name"], p["frame"], p["point"]) for p in people]
                    if [(p["name"], p["frame"], p["point"]) for p in build["people"]] == asked:
                        return build, False
                    raise Refused("This scene is already being built (maybe from another tab).", 409, build["id"])
            there = len(scene["members"]) if scene else 0
            if there + len(people) > scene_store.MAX_MEMBERS:
                raise Refused(f"A scene holds at most {scene_store.MAX_MEMBERS} people.")
            done = self._reused(video, people, by)
            # the video itself serves the first person if nothing was ever run or planned on it
            free = (not scene and video.get("status") == "ready" and not video.get("error")
                    and not any(p["job"] == video["id"] for b in self.every() for p in b["people"]))
            for number, person in enumerate(people):
                person["job"] = done.get(number) or (
                    video["id"] if free and number == 0
                    else self.host.copy(video, f"{video['name']} · {person['name']}"))
            build = {"id": uuid.uuid4().hex, "video": video["id"], "scene": scene_id,
                     "name": re.sub(r"\.[^.]+$", "", video["name"])[:120] or "Scene", "createdAt": time.time(),
                     "by": by, "people": people}
            self._save(build)
            for person in people:
                self._queue(build, person)
            self._save(build)
        self.advance(build["id"])
        return self.load(build["id"]), True

    def _spare(self, video_id):
        return self.folder() / "spare" / f"{video_id}.json"

    def _spares(self, video_id):
        try:
            found = json.loads(self._spare(video_id).read_text(encoding="utf-8"))
            return [dict(item) for item in found]
        except (OSError, ValueError, TypeError):
            return []

    def _reused(self, video, people, by):
        """{number: job}: who was already tracked, from the same click by the same kind of caller, in a
        build of this video that was cancelled."""
        found, spares = {}, self._spares(video["id"])
        for number, person in enumerate(people):
            for spare in spares:
                if ((spare.get("frame"), spare.get("point"), spare.get("by")) == (person["frame"], person["point"], by)
                        and spare.get("job") not in found.values()
                        and self.host.reuse(spare["job"], person["frame"], person["point"],
                                            None if spare["job"] == video["id"]
                                            else f"{video['name']} · {person['name']}")):
                    found[number] = spare["job"]
                    break
        return found

    def _queue(self, build, person):
        if _tracked(self.host.find_job(person["job"])):     # reused: there is nothing to run
            person["error"] = None
            return
        person["error"], ticket = self.host.track(person["job"], person["frame"], person["point"],
                                                  build.get("by") or "agent")
        if ticket is not None:
            self.tickets[person["job"]] = ticket

    def _drop(self, job_id):
        ticket = self.tickets.pop(job_id, None)
        if ticket is not None:
            ticket.set()

    def busy(self):
        """A run queued here has not ended, or the scene it completes is being made and followed."""
        return bool(self.tickets)

    def advance(self, build_id):
        """Note who failed and, once nobody is still running, put the others in the scene."""
        with self.lock:
            build = self.load(build_id)
            if build is None or build.get("finished"):
                return
            waiting = False
            for person in build["people"]:
                if person.get("joined"):
                    continue
                job = self.host.find_job(person["job"])
                if _tracked(job):
                    person["error"] = None
                elif not person.get("error"):
                    if job is None:
                        person["error"] = "This person's video is gone."
                    elif job.get("status") in ("ready", "error") and job.get("error"):
                        person["error"] = job["error"]
                    else:
                        waiting = True
            new = [p for p in build["people"] if not p.get("joined") and not p.get("error")]
            joined = None
            if new and not waiting:
                joined = self._join(build, new)
            build["finished"] = all(p.get("joined") for p in build["people"])
            self._save(build)
        if joined:
            self.host.made(*joined)

    def _join(self, build, new):
        scenes = self.host.scenes()
        members = [{"job": p["job"], "label": p["name"]} for p in new]
        if not build["scene"] and not build.get("planned"):
            # named before it is written: after a crash in between, it is found and not made again
            build["planned"] = uuid.uuid4().hex
            self._save(build)
        wanted = build["scene"] or build["planned"]
        scene = scene_store.load_scene(scenes, wanted)
        try:
            if scene:
                kept = [{"job": m["job"], "label": m["label"]} for m in scene["members"]]
                inside = {m["job"] for m in kept}
                added = [m for m in members if m["job"] not in inside]
                if added:
                    scene = scene_store.change_members(scenes, scene, kept + added, self.host.find_job, build.get("by"))
            else:
                scene = scene_store.create_scene(scenes, build["name"], members, self.host.find_job, wanted,
                                                 build.get("by"))
        except scene_store.SceneError as error:
            log.warning("Cannot make the scene of build %s: %s", build["id"], error)
            for person in new:
                person["error"] = str(error)
            return None
        build["scene"] = scene["id"]
        build["follow"] = scene["members"][0]["job"]     # until a start finds its camera solved
        for person in new:
            person["joined"] = True
        return scene["id"], scene["members"][0]["job"]

    def job_done(self, job_id, ticket):
        try:
            for build in self.active():
                if any(p["job"] == job_id for p in build["people"]):
                    self.advance(build["id"])
        finally:        # only now: until the camera solve is queued, this is what says the build is at work
            with self.lock:
                if self.tickets.get(job_id) is ticket:
                    del self.tickets[job_id]

    def retry(self, build_id, job_id):
        """The marks stay those of whoever started the build."""
        with self.lock:
            build, person = self._person(build_id, job_id)
            if person.get("joined") or not person.get("error"):
                raise Refused("This person does not need another run.", 409)
            if person["error"].startswith(SHARED_BODY):
                raise Refused("Running the same click again fails the same way. Remove this person and pick again.", 409)
            self.host.forget(job_id)
            build["finished"] = False
            self._queue(build, person)
            self._save(build)

    def remove(self, build_id, job_id, by="agent"):
        with self.lock:
            build, person = self._person(build_id, job_id)
            _may_drop(build, by)
            if person.get("joined"):
                raise Refused("This person is already in the scene: remove them from the scene.", 409)
            self._leave_out(build, job_id)
            build["people"] = [p for p in build["people"] if p is not person]
            if not build["people"]:
                (self.folder() / f"{build_id}.json").unlink(missing_ok=True)
                return
            self._save(build)
        self.advance(build_id)

    def cancel(self, build_id, by="agent"):
        with self.lock:
            build = self.load(build_id)
            if build is None:
                raise Refused("This scene build is gone.", 404)
            _may_drop(build, by)
            left = [p for p in build["people"] if not p.get("joined")]
            for person in left:
                self._leave_out(build, person["job"])
            if left:        # a build asked for again takes up those who are done
                gone = {p["job"] for p in left}
                spares = [s for s in self._spares(build["video"]) if s.get("job") not in gone] + [
                    {"job": p["job"], "frame": p["frame"], "point": p["point"], "by": build.get("by")} for p in left]
                self._spare(build["video"]).parent.mkdir(parents=True, exist_ok=True)
                atomic.write_text(self._spare(build["video"]), json.dumps(spares))
            (self.folder() / f"{build_id}.json").unlink(missing_ok=True)

    def _leave_out(self, build, job_id):
        self._drop(job_id)
        self.host.forget(job_id)
        if job_id != build["video"]:        # a copy made for this person; the upload stays
            self.host.discard(job_id)

    def _person(self, build_id, job_id):
        build = self.load(build_id)
        person = next((p for p in build["people"] if p["job"] == job_id), None) if build else None
        if person is None:
            raise Refused("This person is no longer in the scene build.", 404)
        return build, person

    def resume(self):
        """At start-up: nothing is queued any more, so queue again what had not ended."""
        self._drop_old_spares()
        for build in self.every():
            try:
                if not build.get("finished"):
                    self._resume(build["id"])
                self._resume_camera(build["id"])
            except Exception:
                log.exception("Cannot take up the scene build %s", build["id"])

    def _drop_old_spares(self):
        """Runs kept for reuse that another version, tracker or model made are never used again."""
        for path in (self.folder() / "spare").glob("*.json"):
            try:
                spares = self._spares(path.stem)
                kept = [spare for spare in spares if self.host.current(spare.get("job") or "")]
                if not kept:
                    path.unlink()
                elif len(kept) != len(spares):
                    atomic.write_text(path, json.dumps(kept))
            except Exception:
                log.exception("Cannot check the spare runs %s", path.name)

    def _resume(self, build_id):
        with self.lock:
            build = self.load(build_id)
            for person in build["people"]:
                job = self.host.find_job(person["job"])
                if person.get("joined") or person.get("error") or job is None or _tracked(job):
                    continue
                left = self.host.left(person["job"])
                if left is None:
                    self._queue(build, person)
                elif left[0] is not None:       # its request was taken up: follow it
                    self.tickets[person["job"]] = left[0]
                else:
                    person["error"] = left[1]
            self._save(build)
        self.advance(build_id)

    def camera_began(self, job_id):
        """A solve that follows a scene is under way: only these count against asking for it again."""
        with self.lock:
            for build in self.every():
                if build.get("follow") == job_id:
                    build["cameraTries"] = build.get("cameraTries", 0) + 1
                    self._save(build)

    def camera_gave_way(self, job_id):
        """The solve left the line before it was done: that was no try."""
        with self.lock:
            for build in self.every():
                if build.get("follow") == job_id and build.get("cameraTries"):
                    build["cameraTries"] -= 1
                    self._save(build)

    def camera_cancelled(self, job_id):
        """A person called the solve off: the scene does not ask for it again."""
        with self.lock:
            for build in self.every():
                if build.get("follow") == job_id:
                    build.pop("follow")
                    build.pop("cameraTries", None)
                    self._save(build)

    def _resume_camera(self, build_id):
        """What follows a scene is only queued when it is made: ask again if a restart lost it."""
        with self.lock:
            build = self.load(build_id)
            job_id = build.get("follow") if build else None
            if not job_id:
                return
            tries = build.get("cameraTries", 0)
            there = scene_store.load_scene(self.host.scenes(), build["scene"]) is not None
            wanted = there and tries < ledger.TRIES and self.host.camera_wanted(job_id)
            if not wanted:
                del build["follow"]
                self._save(build)
        if wanted:
            self.host.made(build["scene"], job_id)
        elif there:     # its check may not have been asked for before the restart
            self.host.check(build["scene"])


def _may_drop(build, by):
    if why := scene_guard.drop_refusal(build, by):
        raise Refused(why, 403)


def _tracked(job):
    return bool(job and job.get("status") == "complete" and job.get("subjectAnchors"))


def _checked(people, media):
    if not isinstance(people, list) or not 1 <= len(people) <= scene_store.MAX_MEMBERS:
        raise Refused(f"Choose 1 to {scene_store.MAX_MEMBERS} people.")
    checked = []
    for person in people:
        if not isinstance(person, dict):
            raise Refused("The list of people is not valid.")
        name, frame, point = person.get("name"), person.get("frame"), person.get("point")
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > scene_store.MAX_LABEL:
            raise Refused("Each person needs a name of at most 40 characters.")
        if type(frame) is not int or not 0 <= frame < media["frameCount"]:
            raise Refused("The frame is not valid.")
        if (not isinstance(point, list) or len(point) != 2 or any(type(v) not in (int, float) for v in point)
                or not (0 <= point[0] < media["width"] and 0 <= point[1] < media["height"])):
            raise Refused("The chosen point is outside the video.")
        checked.append({"name": name.strip(), "frame": frame, "point": point})
    return checked
