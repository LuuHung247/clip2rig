"""The product list and the pages under /outputs: what clip2rig.outputs reads of the server."""

from flask import abort

from clip2rig.interchange import service as motion_service
from clip2rig.outputs import catalog, routes as output_routes
from clip2rig.pipeline import video_info
from clip2rig.web import (
    webapp, job_records, job_line, request_book, run_files, camera_jobs, motion_docs, check_runs, quality_api,
)


class Host:
    """What clip2rig.outputs reads of the server, looked up at each read."""

    @property
    def app(self):
        return webapp.app

    @property
    def lock(self):
        return job_records.lock

    @property
    def jobs(self):
        return job_records.jobs

    @property
    def JOBS(self):
        return webapp.JOBS

    @property
    def SCENES(self):
        return webapp.SCENES

    @property
    def places(self):
        return job_line.places

    @property
    def motion_service(self):
        return motion_service

    @property
    def scene_builds(self):
        return job_line.scene_builds

    @property
    def video_info(self):
        return video_info

    @property
    def cameras(self):
        return camera_jobs.cameras

    @property
    def films(self):
        return check_runs.films

    @property
    def checks(self):
        return check_runs.checks

    @property
    def recheck(self):
        return check_runs.recheck

    @property
    def NEWER_FILM(self):
        return quality_api.NEWER_FILM

    @property
    def rename_job(self):
        return rename_job

    @property
    def stopped_uploads(self):
        return request_book.stopped_uploads

    @property
    def book_notice(self):
        return request_book.book_notice

    @property
    def MOTION_VERSION(self):
        return run_files.MOTION_VERSION

    @property
    def auto_checks(self):
        return check_runs.auto_checks

    @property
    def processing(self):
        return check_runs.processing

    @property
    def check_thread(self):
        return check_runs.check_thread

    @property
    def scene_motion(self):
        return motion_docs.scene_motion

    @property
    def job_motion(self):
        return motion_docs.job_motion


HOST = Host()


def check_outdated():
    """The newest version of each clip, by itself, behind whatever has just been made:
    scenes first, newest first. Older versions wait until someone opens one. Looking
    which are out of date may mean building documents, so the check thread does it."""
    if not check_runs.auto_checks.enabled:
        return

    def look():
        for entry in sorted(products.catalog.products(), key=lambda entry: entry["kind"] != "scene"):
            check_runs.recheck(entry["kind"], entry["id"], later=True)

    check_runs.auto_checks.executor.submit_idle(look)


# product list and /outputs pages: clip2rig/outputs

def rename_job(job_id, name):
    """The label its exports and quality reports know the person by stays the first one:
    a new name does not put a finished check out of date."""
    job = job_records.get_job(job_id)
    if job["status"] in catalog.BUSY:
        abort(409, description="The product is being processed. Rename it after the run ends.")
    job_records.state(job, label=job.get("label") or motion_service.job_label(job["name"]), name=name)
    job_records.save_meta(job)


products = output_routes.register(webapp.app, HOST)
