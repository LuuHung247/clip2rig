"""Quality checks and films: what runs them and when they are asked for (owns their queues)."""

from clip2rig.interchange import quality, quality_run
from clip2rig.interchange.auto_check import AutoCheck, CheckThread
from clip2rig.outputs import catalog
from clip2rig import scenes as scene_store
from clip2rig.web import webapp, job_records, job_line, run_files, camera_jobs, motion_docs


checks, films = quality_run.Jobs(), quality_run.Jobs()


# automatic checks: clip2rig/interchange/auto_check.py

camera_held = lambda _folder: False     # camera_api says which solves are parked until people are named


def processing():
    """A video is being taken in, prepared, tracked, scanned for people or cleaned, or a camera solved,
    or a scene is being built from several people. A run that waits for the card does not count."""
    waiting = job_line.card_waiting.is_set()     # the run only waits: what needs no card goes on
    if not waiting and job_line.scene_builds.busy():
        return True
    with job_records.lock:
        busy_states = ("uploading", "preparing") if waiting else catalog.BUSY
        if any(job.get("status") in busy_states for job in job_records.jobs.values()):
            return True
    if not waiting and job_line.scanning():
        return True
    with camera_jobs.cameras.lock:
        if any(not camera_held(folder) for folder in camera_jobs.cameras.running):
            return True
    with camera_jobs.cleans.lock:
        return bool(camera_jobs.cleans.running)


# Checks and films, asked for or automatic; tracking and camera solves stay on `executor`.
check_thread = CheckThread(processing, hold=motion_docs.exporting_now)
auto_checks = AutoCheck(check_thread, run_files.MOTION_VERSION)


def checkable(build):
    """build() as auto_checks calls it: outside a request, and None when the
    data cannot be exported (a member is being tracked again, or is gone)."""
    def target():
        with webapp.app.app_context():
            try:
                return build()
            except Exception:
                webapp.app.logger.info("Nothing to check", exc_info=True)
                return None
    return target


def check_scene(scene_id):
    auto_checks.request(checks, webapp.SCENES / f"{scene_id}.quality" / "all", checkable(lambda: motion_docs.scene_motion(scene_id)),
                        first=True)


def recheck(kind, item_id, later=False):
    """Check a scene or video again if it was checked and what an export holds now has no result: the rules,
    the cast or the data changed. The same test as the words shown for it."""
    if not auto_checks.enabled:
        return
    store = webapp.SCENES / f"{item_id}.quality" / "all" if kind == "scene" else webapp.JOBS / item_id / "quality"
    job = checks.status(str(store))
    # One under way or failed is left as it is; a waiting one may be moved ahead.
    if job["error"] or job["state"] == "running" and not job["waiting"] or not any(store.glob("*/qa/report.json")):
        return

    def target():
        if kind == "scene":
            return motion_docs.scene_motion(item_id)
        if (job_records.find_job(item_id) or {}).get("status") != "complete":
            return motion_docs.video_target(item_id, "camera")
        return motion_docs.job_motion(item_id)

    build = checkable(target)
    found = build()
    if found is not None and quality.state(found, version=run_files.MOTION_VERSION)["stale"]:
        auto_checks.request(checks, store, build, later=later, first=kind == "scene")


def check_outputs(job_id, camera=False):
    """The data of one video changed: check it and the scenes that use it.
    camera: it was its camera, which scenes may read without this member."""
    if not auto_checks.enabled:
        return
    try:
        job = job_records.find_job(job_id)
        if job and job.get("status") == "complete":
            auto_checks.request(checks, webapp.JOBS / job_id / "quality", checkable(lambda: motion_docs.job_motion(job_id)))
        elif camera:
            auto_checks.request(checks, webapp.JOBS / job_id / "quality", checkable(lambda: motion_docs.camera_only_motion(job_id)))
        for scene in scene_store.list_scenes(webapp.SCENES):
            members = [member["job"] for member in scene["members"]]
            if job_id in members or (camera and camera_jobs.camera_folder(members[0]) == webapp.JOBS / job_id):
                check_scene(scene["id"])
    except Exception:
        # The job itself succeeded: a check that cannot be queued does not undo it.
        webapp.app.logger.exception("Could not check the outputs of %s", job_id)
