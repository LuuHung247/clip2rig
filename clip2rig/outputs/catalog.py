"""Which products there are. Only small files are read here, and only when they
changed: the list is asked for often and may hold a hundred clips.

A product is a clip. A person's job that is in a scene is shown inside the scene.
Scenes and videos of the same clip are one product, its newest scene in front and
the rest under "versions".

A removed product keeps every file. It has a mark, and restoring takes it away:

  jobs/<id>/removed       scenes/<id>.removed
"""

import json
from threading import Lock
import time

from clip2rig import atomic
from clip2rig import scenes as scene_store
from clip2rig.camera.service import CAMERA_FILE, STATE_FILE

KINDS = ("scene", "video")
BUSY = ("uploading", "preparing", "running")
MARK = "removed"
# What the mark ends with when a build put it there, not a person.
GIVEN_UP = " build"


class Refused(ValueError):
    """What was asked cannot be done now; the message says why."""


def _stamp(path):
    try:
        found = path.stat()
    except OSError:
        return None
    return found.st_mtime_ns, found.st_size


class Catalog:
    """host: the server module; its folders are read at each call."""

    def __init__(self, host):
        self.host = host
        self.lock = Lock()
        self.metas = {}         # job id: (stamp of meta.json, what the list needs of it)

    # ---- jobs --------------------------------------------------------------

    def _meta(self, folder):
        stamp = _stamp(folder / "meta.json")
        if stamp is None:
            return None
        with self.lock:
            kept = self.metas.get(folder.name)
        if kept and kept[0] == stamp:
            return kept[1]
        try:
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        media = meta.get("media")
        if not media and (folder / "preview.mp4").is_file():
            media = self.host.video_info(folder / "preview.mp4")
        found = {"id": folder.name, "name": meta.get("name") or folder.name, "media": media,
                 "createdAt": meta.get("createdAt") or stamp[0] / 1e9}
        with self.lock:
            self.metas[folder.name] = stamp, found
        return found

    def jobs(self):
        """{id: job} of the jobs in memory and on disk, removed ones included."""
        with self.host.lock:
            live = {job_id: dict(job) for job_id, job in self.host.jobs.items()}
        found, places = {}, self.host.places()
        for folder in self.host.JOBS.iterdir():
            if not folder.is_dir():
                continue
            job = live.get(folder.name) or self._meta(folder)
            preview = _stamp(folder / "preview.mp4")
            if job is None or not (preview or folder.name in live):
                continue
            if job.get("status") == "error" and (folder / "original").is_file():
                continue        # an upload that was stopped: the list shows it with its buttons instead
            tracked = (folder / "rig.json").is_file() and (folder / "skeleton.moho").is_file()
            if not tracked and self._given_up(folder):
                continue        # a copy made for a build, with nothing in it: not something a person removed
            found[folder.name] = {
                "id": folder.name, "name": job["name"], "media": job.get("media"),
                "createdAt": job.get("createdAt") or time.time(),
                "status": job.get("status") or ("complete" if tracked else "ready"),
                "progress": job.get("progress", 1), "error": job.get("error"), "tracked": tracked,
                "previewSize": preview and preview[1], "removed": (folder / MARK).is_file(),
                "place": places.get(folder.name) if job.get("status") == "running" else None}
        return found

    @staticmethod
    def _given_up(folder):
        try:
            return (folder / MARK).read_text(encoding="utf-8").endswith(GIVEN_UP)
        except OSError:
            return False

    # ---- products ----------------------------------------------------------

    def _clip(self, job):
        """Two uploads of one file give the same preview."""
        media = job.get("media") or {}
        if not media or not job["previewSize"]:
            return job["id"]
        return media["frameCount"], media["width"], media["height"], job["previewSize"]

    def _scene(self, scene, jobs, removed):
        members = [{**member, "job": jobs[member["job"]]} for member in scene["members"] if member["job"] in jobs]
        if not members:
            return None
        return {"kind": "scene", "id": scene["id"], "name": scene["name"], "createdAt": scene.get("createdAt", 0),
                "members": members, "removed": removed, "media": members[0]["job"]["media"],
                "clip": self._clip(members[0]["job"])}

    def _video(self, job):
        label = {"id": "P1", "label": self.host.motion_service.job_label(job["name"]), "job": job}
        return {"kind": "video", "id": job["id"], "name": job["name"], "createdAt": job["createdAt"],
                "members": [label], "removed": job["removed"], "media": job["media"], "clip": self._clip(job)}

    def entries(self):
        """Every scene, and every video that is in none, as one flat list."""
        jobs, scenes = self.jobs(), self.host.SCENES
        kept, removed = scene_store.list_scenes(scenes), scene_store.removed_scenes(scenes)
        found = [entry for scenes_, gone in ((kept, False), (removed, True)) for scene in scenes_
                 if (entry := self._scene(scene, jobs, gone))]
        inside = {member["job"]["id"] for entry in found for member in entry["members"]}
        found, inside = self._building(found, inside, jobs)
        found += [self._video(job) for job in jobs.values() if job["id"] not in inside]
        mates = {}
        for entry in found:
            if not entry["removed"]:
                for member in entry["members"]:
                    mates.setdefault(member["job"]["id"], []).extend(m["job"]["id"] for m in entry["members"])
        for entry in found:
            entry["cameraJob"] = self._camera_job(entry["members"][0]["job"]["id"], mates)
        return found

    def _building(self, found, inside, jobs):
        """A scene still being made is one row with everybody in it, not a row for each person's job."""
        for build in self.host.scene_builds.active():
            view = self.host.scene_builds.view(build)
            waited = [{"id": person["name"], "label": person["name"], "job": jobs[person["job"]]}
                      for person in view["people"] if person["job"] in jobs
                      and not any(person["job"] == m["job"]["id"] for entry in found for m in entry["members"])]
            if not waited:
                continue
            inside = inside | {member["job"]["id"] for member in waited} | {view["video"]}
            scene = next((entry for entry in found if entry["kind"] == "scene" and entry["id"] == view["scene"]), None)
            if scene:
                scene["build"] = view
                continue
            source = jobs.get(view["video"], waited[0]["job"])
            found = [*found, {"kind": "video", "id": view["video"], "name": view["name"], "createdAt": build["createdAt"],
                              "members": waited, "removed": False, "media": source["media"],
                              "clip": self._clip(source), "build": view}]
        return found, inside

    def _camera_job(self, job_id, mates):
        """camera_service.camera_owner without reading every scene again."""
        folder = self.host.JOBS
        if any((folder / job_id / name).is_file() for name in (CAMERA_FILE, STATE_FILE)):
            return job_id
        return next((mate for mate in mates.get(job_id, ()) if (folder / mate / CAMERA_FILE).is_file()), job_id)

    def products(self, removed=False, entries=None):
        """The newest version of each clip, with the others in "versions"; removed: those in the bin.
        entries: what entries() gave, when it is already known."""
        entries = [entry for entry in entries or self.entries() if entry["removed"] == removed]
        newest = lambda entry: -entry["createdAt"]  # noqa: E731
        clips = {}
        for entry in sorted(entries, key=lambda entry: (self._rank(entry), newest(entry))):
            clips.setdefault(entry["clip"], []).append(entry)
        return sorted(({**first, "versions": rest} for first, *rest in clips.values()), key=newest)

    @staticmethod
    def _rank(entry):
        """A scene stands for its clip, then a video with a result, then one never run."""
        if entry["kind"] == "scene":
            return 0
        job = entry["members"][0]["job"]
        return 1 if job["tracked"] or job["status"] in BUSY else 2

    def find(self, kind, product_id):
        """One product, in the bin or not, or None."""
        for entry in self.entries():
            if (entry["kind"], entry["id"]) == (kind, product_id):
                return {**entry, "versions": []}
        return None

    # ---- the bin and names -------------------------------------------------

    def _mark(self, entry):
        if entry["kind"] == "scene":
            return self.host.SCENES / f"{entry['id']}.{MARK}"
        return self.host.JOBS / entry["id"] / MARK

    def _asked(self, kind, product_id, clip, removed):
        """The product, or with clip everything the list shows as this one: its older versions too."""
        if clip:
            for entry in self.products(removed):
                group = [entry, *entry["versions"]]
                if any((one["kind"], one["id"]) == (kind, product_id) for one in group):
                    return group
        entry = self.find(kind, product_id)
        return [entry] if entry else []

    def remove(self, kind, product_id, clip=False):
        """Put it in the bin. Never a job that a scene uses: find() has no product for one."""
        entries = self._asked(kind, product_id, clip, removed=False)
        if any(entry.get("build") for entry in entries):
            raise Refused("The scene is being built. Open it and press Cancel before deleting.")
        if not entries and kind == "video" and product_id in self.jobs():
            raise Refused("This person is in a scene, so they cannot be deleted alone.")
        if any(member["job"]["status"] in BUSY for entry in entries for member in entry["members"]):
            raise Refused("The product is being processed. Delete it after the run ends.")
        for entry in entries:
            atomic.write_text(self._mark(entry), str(time.time()))
        return entries

    def restore(self, kind, product_id, clip=False):
        entries = self._asked(kind, product_id, clip, removed=True)
        for entry in entries:
            self._mark(entry).unlink(missing_ok=True)
        return entries
