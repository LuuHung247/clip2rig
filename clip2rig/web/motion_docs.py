"""The motion of a video or scene, its export, and the download of a video's files (routes)."""

from functools import wraps
import json
from pathlib import Path

from flask import abort, make_response, request, send_file

from clip2rig.camera import service as camera_service
from clip2rig.interchange import quality
from clip2rig.interchange import service as motion_service
from clip2rig import scenes as scene_store
from clip2rig.tracking import ownership, ownership_rules
from clip2rig.tracking.facing import facing_document
from clip2rig.job_cache import content_digest
from clip2rig.web import webapp, job_records, run_files, camera_jobs


motion_service.stored_digest = content_digest      # a restart does not read every preview again


exports = []      # one entry per file being made for a download


def exporting_now():
    return bool(exports)


def exporting(view):
    """A route that makes a file for a download: no automatic check starts meanwhile."""
    @wraps(view)
    def run(*args, **kwargs):
        exports.append(view.__name__)
        try:
            return view(*args, **kwargs)
        finally:
            exports.pop()
    return run


def owned_folders(scene):
    """Where each member's rig is read from, without frames of another member."""
    try:
        return ownership.member_folders(webapp.SCENES, webapp.JOBS, scene)
    except ownership_rules.OwnershipError as error:
        abort(make_response({"error": str(error)}, 500))


# export itself is in clip2rig/interchange/service.py (docs/interchange)

def motion_member(job_id):
    """(name, folder) of a tracked video."""
    if not webapp.SAFE_ID.match(job_id):
        abort(404)
    job = job_records.get_job(job_id)
    if job["status"] != "complete":
        abort(409, description="The video is not tracked yet." + (job_records.blocked_scene(job) if job["status"] == "ready" else ""))
    return job.get("label") or motion_service.job_label(job.get("name")), webapp.JOBS / job_id


def job_motion(job_id):
    label, folder = motion_member(job_id)
    job = job_records.get_job(job_id)
    return {"members": [("P1", label, job_records.shown_folder(job))], "camera_dir": camera_jobs.camera_folder(job_id),
            "root": folder / motion_service.EXPORT_DIR / "job", "name": motion_service.job_label(job.get("name")),
            "video": folder / "preview.mp4", "store": folder / "quality", "motion": run_files.served_for_export,
            "jobs": {"P1": job_id, "camera": camera_jobs.camera_folder(job_id).name}}


def scene_motion(scene_id, person=None):
    """The whole scene, or one member of it by id."""
    scene = scene_store.load_scene(webapp.SCENES, scene_id)
    if scene is None:
        abort(404)
    chosen = [m for m in scene["members"] if person in (None, m["id"])]
    if not chosen:
        abort(404)
    jobs = [motion_member(m["job"])[1] for m in chosen]
    owned = owned_folders(scene)
    members = [(m["id"], m["label"], owned[m["id"]]) for m in chosen]
    folder = scene_id if person is None else f"{scene_id}-{person}"
    return {"members": members, "camera_dir": camera_jobs.camera_folder(scene["members"][0]["job"]),
            "root": jobs[0] / motion_service.EXPORT_DIR / folder,
            "name": scene["name"] if person is None else members[0][1],
            "video": webapp.JOBS / chosen[0]["job"] / "preview.mp4",
            "store": webapp.SCENES / f"{scene_id}.quality" / (person or "all"), "motion": run_files.served_for_export,
            "jobs": {**{m["id"]: m["job"] for m in chosen},
                     "camera": camera_jobs.camera_folder(scene["members"][0]["job"]).name}}


def camera_only_motion(job_id):
    """The camera of a video nobody has to be rigged in: no members, no cast."""
    name, _media = camera_jobs.camera_job(job_id)
    folder = webapp.JOBS / job_id
    return {"members": [], "camera_dir": camera_jobs.camera_folder(job_id), "root": folder / motion_service.EXPORT_DIR / "camera",
            "name": motion_service.job_label(name), "video": folder / "preview.mp4", "store": folder / "quality",
            "motion": run_files.served_for_export}


def video_target(job_id, scope):
    """What a quality check of this scope looks at. The camera of a tracked video
    is judged in the check of everything; one that is not tracked, by itself."""
    if scope == "camera":
        job = job_records.find_job(job_id) if webapp.SAFE_ID.match(job_id) else None
        if not job or job.get("status") != "complete":
            return camera_only_motion(job_id)
    return job_motion(job_id)


def send_motion(target):
    camera = request.args.get("camera", "")
    if camera not in ("", "0", "1"):
        return {"error": "camera must be 0 or 1."}, 400
    held = []       # no other export removes the file while this one opens it and reads its warning
    try:
        return _send_motion(target, camera, held)
    finally:
        for hold in reversed(held):
            hold.__exit__(None, None, None)


def _send_motion(target, camera, held):
    key = request.args.get("format", "")
    smooth, fixed = run_files.export_options()
    try:
        path = motion_service.cached_export(
            target["root"], target["members"], target["camera_dir"], key, run_files.cache_lock, run_files.MOTION_VERSION,
            camera=camera == "1" if camera else None, smooth=smooth, fixed=fixed, source=target["name"],
            motion=run_files.served_for_export, held=held)
    except camera_service.NotSolved as error:
        return {"error": str(error)}, 409
    except ValueError as error:
        return {"error": str(error)}, 400
    except Exception:
        webapp.app.logger.exception("Motion export %s failed for %s", key, target["name"])
        return {"error": "Exporting the motion file failed."}, 500
    stem = Path(target["name"]).name or "video"
    scope = quality.content_scope(key, camera == "1" if camera else None,
                                  motion_service.has_camera(target["camera_dir"]))
    found = quality.state(target, smooth, fixed, run_files.MOTION_VERSION, scope)
    filename = path.name
    if key == "moho" and fixed is not True:      # each bone mode its own name; one length is the default
        filename = path.stem + run_files.MOHO_SUFFIX[fixed or "measured"].replace(".moho", path.suffix)
    name = quality.labelled(f"{stem}-{filename}", found)
    body = quality.with_summary(path, found) if path.suffix == ".zip" else path
    response = send_file(body, as_attachment=True, download_name=name, max_age=0)
    response.headers.update(quality.headers(found))
    job_records.warn(response, motion_service.export_warning(path), scene_store.damage_warning(webapp.SCENES))
    return response


@webapp.app.get("/api/videos/<job_id>/motion/formats")
def motion_formats(job_id):
    return motion_service.formats(job_motion(job_id)["camera_dir"])


@webapp.app.get("/api/videos/<job_id>/motion/export")
@exporting
def export_motion(job_id):
    return send_motion(job_motion(job_id))


@webapp.app.get("/api/scenes/<scene_id>/motion/formats")
def scene_motion_formats(scene_id):
    return motion_service.formats(scene_motion(scene_id)["camera_dir"])


@webapp.app.get("/api/scenes/<scene_id>/motion/export")
@exporting
def export_scene_motion(scene_id):
    return send_motion(scene_motion(scene_id, request.args.get("member")))


@webapp.app.get("/api/videos/<job_id>/<kind>")
@exporting
def download(job_id, kind):
    job = job_records.get_job(job_id)
    choices = {"video": "preview.mp4", "rig": "rig.json", "moho": "skeleton.moho", "puppet": job_records.PUPPET_FILE,
               "facing": "rig.json"}
    if kind not in choices or (kind not in ("video", "puppet") and job["status"] != "complete"):
        abort(404)
    folder = job_records.shown_folder(job) if kind in ("rig", "moho", "facing") else job_records.location(job)
    if kind == "facing":
        # Which art view (front/right/back/left) a character shows on each frame.
        data = json.loads((folder / "rig.json").read_text(encoding="utf-8"))
        return facing_document(data["frames"], data["fps"], data.get("cuts", ()))
    if kind in ("rig", "moho"):
        return run_files.send_rig(job, folder, kind, lambda: job_motion(job_id))
    path = folder / choices[kind]
    if not path.is_file() or (kind == "puppet" and job_records.out_of_date(job)):
        abort(404)
    return send_file(path, conditional=True)
