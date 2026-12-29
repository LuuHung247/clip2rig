"""The camera solves and video cleanings of jobs (owns both job tables)."""

from flask import abort

from clip2rig.camera import service as camera_service
from clip2rig.clean import service as clean_service
from clip2rig.pipeline import video_info
from clip2rig.web import webapp, job_records


cameras = camera_service.CameraJobs()
cleans = clean_service.CleanJobs()


# the camera work itself is in clip2rig/camera/service.py (docs/camera/SPEC.md)

def camera_job(job_id):
    """(name, media) of a prepared video. Also serves one that was never
    tracked and that a server restart dropped from memory."""
    if not webapp.SAFE_ID.match(job_id):
        abort(404)
    job = job_records.find_job(job_id)
    preview = webapp.JOBS / job_id / "preview.mp4"
    if job:
        if job_id in job_records.rate_changes or not job.get("media") or not preview.is_file():
            abort(409, description="The video is not prepared yet.")
        return job.get("name") or job_id, job["media"]
    if not preview.is_file() or (preview.parent / "original").exists():
        abort(404)
    return job_id, video_info(preview)


def camera_folder(job_id):
    """The folder whose camera this video shows (scene members share one)."""
    return webapp.JOBS / camera_service.camera_owner(webapp.JOBS, webapp.SCENES, job_id)
