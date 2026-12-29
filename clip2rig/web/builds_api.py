"""Making a scene of several people from one video (routes); fills job_line.scene_builds."""

from threading import Thread
import time

from flask import abort, request
from werkzeug.exceptions import HTTPException

from clip2rig import atomic
from clip2rig import scene_build
from clip2rig import scene_guard
from clip2rig import ledger
from clip2rig.serving import serving_process
from clip2rig.camera import service as camera_service
from clip2rig.outputs import catalog
from clip2rig import scenes as scene_store
from clip2rig.job_cache import content_digest
from clip2rig.web import (
    webapp, job_records, job_line, request_book, job_views, anchor_rules, run_files, video_api, camera_jobs,
    check_runs, cast_scanning, camera_api, track_api, question_api, products_api,
)


class BuildHost:
    """What scene_build needs of this server."""

    def scenes(self):
        return webapp.SCENES

    def find_job(self, job_id):
        return job_records.find_job(job_id)

    def copy(self, video, name):
        return video_api.new_job_on(video, name[:180])["id"]

    def track(self, job_id, frame, point, by):
        try:
            result, code = track_api.start_track(job_id, {"mode": "subject", "by": by,
                                                "anchors": [{"frame": frame, "points": [point]}]})
        except ledger.Unavailable:
            return request_book.NOT_NOTED, None
        return (None, job_line.queued_runs.get(job_id)) if code == 202 else (result["error"], None)

    def waiting(self, job_id):
        """Where its run is: the place in the line, what it waits for, the step, its count and the seconds left."""
        job = job_records.jobs.get(job_id) or {}
        place = job_line.places().get(job_id)
        return {"place": place, "behind": job_line.behind() if place else None, "note": job.get("note"), **job_line.running_step(job)}

    def left(self, job_id):
        """What is already noted of this run: (ticket, None) when queued, (None, why) when stopped."""
        ticket = job_line.queued_runs.get(job_id)
        if ticket is not None and not (ticket.done or ticket.is_set()):
            return ticket, None
        for row in request_book.book().stopped(job_id):
            if row["kind"] == "run":
                return None, row["reason"]
        return None

    def forget(self, job_id):
        for row in request_book.book().stopped(job_id):
            request_book.book().cancel(row["id"])

    def discard(self, job_id):
        if job_records.location({"id": job_id}).is_dir():       # only moved to the bin
            atomic.write_text(job_records.location({"id": job_id}) / catalog.MARK, str(time.time()) + catalog.GIVEN_UP)

    def current(self, job_id):
        """Whether the run of this job is what this server would make now."""
        job = job_records.find_job(job_id) if webapp.SAFE_ID.match(job_id) else None
        return bool(job) and job.get("madeBy") == run_files.made_by()

    def reuse(self, job_id, frame, point, name):
        job = job_records.find_job(job_id) if webapp.SAFE_ID.match(job_id) else None
        if not job or job.get("status") != "complete" or job.get("opponentAnchors") or job_records.out_of_date(job) \
                or not self.current(job_id):
            return False
        marked = [(a.get("frame"), a.get("points")) for a in job.get("subjectAnchors") or [] if not a.get("auto")]
        if marked != [(frame, [point])]:
            return False
        folder = job_records.location(job)
        (folder / catalog.MARK).unlink(missing_ok=True)
        with job_records.lock:
            job = job_records.remember(job_records.jobs.get(job_id, job))
            if name:
                job["name"] = name[:180]
        job_records.save_meta(job)
        return True

    def camera_wanted(self, job_id):
        status = camera_jobs.cameras.status(camera_jobs.camera_folder(job_id))
        return status["status"] == "none" or status["error"] == camera_service.RESTARTED

    def check(self, scene_id):
        check_runs.check_scene(scene_id)

    def made(self, scene_id, job_id):
        """A new or larger scene: check it, solve its camera if it has none, find who is who."""
        check_runs.check_scene(scene_id)
        try:
            if self.camera_wanted(job_id):
                if camera_api.camera_after_names and len(camera_service.scene_mates(webapp.SCENES, job_id)) > 1:
                    camera_api.camera_names.follow(webapp.JOBS / job_id, scene_id)
                camera_api.solve_camera(job_id, camera_jobs.camera_job(job_id)[1], "auto", camera_api.background)
            with webapp.app.test_request_context():    # also called by a worker and at start, with no request
                question_api.cast_view(scene_id)
        except HTTPException as error:
            webapp.app.logger.warning("Scene %s is made, but not all that follows: %s", scene_id, error.description)


job_line.scene_builds = scene_build.SceneBuilds(BuildHost())


def note_digests():
    """Store the digest of every video that has none yet, newest first."""
    def made(path):
        try:
            return path.stat().st_mtime
        except OSError:
            return 0
    for video in sorted(webapp.JOBS.glob("*/preview.mp4"), key=made, reverse=True):
        try:
            content_digest(video)
        except OSError:
            webapp.app.logger.warning("Cannot read %s", video, exc_info=True)


def warm_lists():
    """At start, on a thread of its own: what the lists and checks read of each video, then every
    product whose kept words are out of date, so that the first visitor waits for neither. The
    thread, or None in a process that serves nothing."""
    if not serving_process():
        return None

    def warm():
        note_digests()
        try:
            job_views.list_products()         # kept from here on, job by job
            for entry in products_api.products.catalog.entries():
                if not entry["removed"]:
                    products_api.products.summaries.of(entry)        # asks for it when stale; returns at once
        except Exception:
            webapp.app.logger.exception("Cannot read the products ahead of the first visit")
        cast_scanning.fill_behind()

    thread = Thread(target=warm, name="warm", daemon=True)
    thread.start()
    return thread


def built(build_id):
    build = job_line.scene_builds.load(build_id)
    if build is None:
        abort(404)
    return job_line.scene_builds.view(build)


@webapp.app.get("/api/scene-builds")
def list_builds_route():
    """Scenes still being made, or missing somebody. ?video=<job>: all of that video's, finished too."""
    video = request.args.get("video")
    found = [b for b in job_line.scene_builds.every() if b["video"] == video] if video else job_line.scene_builds.active()
    return {"builds": [job_line.scene_builds.view(build) for build in found]}


@webapp.app.get("/api/scene-builds/<build_id>")
def show_build_route(build_id):
    return built(build_id)


@webapp.app.post("/api/scene-builds")
def start_build_route():
    """{"video": job, "people": [{"name", "frame", "point"}], "scene"?: id}: track them all and
    make the scene, or add them to it."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("video"), str):
        return {"error": "A video and a list of people are needed."}, 400
    if refused := anchor_rules.old_page(payload) or anchor_rules.bad_by(payload):
        return refused
    video = job_records.prepared_job(payload["video"])
    scene = scene_store.load_scene(webapp.SCENES, payload["scene"]) if isinstance(payload.get("scene"), str) else None
    if payload.get("by") != "user" and scene and isinstance(payload.get("people"), list):
        if reason := scene_guard.again_refusal(scene, payload["people"], cast_scanning.job_to_decide_on, anchor_rules.person_word_about):
            return {"error": reason}, 409
    try:
        build, new = job_line.scene_builds.start(video, payload.get("people"), payload.get("scene"),
                                        payload.get("by") or "agent")
    except scene_build.Refused as error:
        return {"error": str(error), **({"build": error.build} if error.build else {})}, error.code
    return job_line.scene_builds.view(build), 202 if new else 200


@webapp.app.post("/api/scene-builds/<build_id>/people/<job_id>")
def retry_person_route(build_id, job_id):
    payload = request.get_json(silent=True)
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        return webapp.NOT_AN_OBJECT
    if refused := anchor_rules.old_page(payload) or anchor_rules.bad_by(payload):
        return refused
    try:
        job_line.scene_builds.retry(build_id, job_id)
    except scene_build.Refused as error:
        return {"error": str(error)}, error.code
    return built(build_id), 202


@webapp.app.delete("/api/scene-builds/<build_id>/people/<job_id>")
def remove_person_route(build_id, job_id):
    payload = request.get_json(silent=True)
    payload = {} if payload is None else payload
    if not isinstance(payload, dict):
        return webapp.NOT_AN_OBJECT
    if refused := anchor_rules.old_page(payload) or anchor_rules.bad_by(payload):
        return refused
    try:
        job_line.scene_builds.remove(build_id, job_id, payload.get("by") or "agent")
    except scene_build.Refused as error:
        return {"error": str(error)}, error.code
    return {"removed": job_id}


@webapp.app.delete("/api/scene-builds/<build_id>")
def cancel_build_route(build_id):
    payload = request.get_json(silent=True)
    payload = {} if payload is None else payload
    if not isinstance(payload, dict):
        return webapp.NOT_AN_OBJECT
    if refused := anchor_rules.old_page(payload) or anchor_rules.bad_by(payload):
        return refused
    try:
        job_line.scene_builds.cancel(build_id, payload.get("by") or "agent")
    except scene_build.Refused as error:
        return {"error": str(error)}, error.code
    return {"cancelled": build_id}
