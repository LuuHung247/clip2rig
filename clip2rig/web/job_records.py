"""The videos the server knows (owns `jobs`, its `lock` and meta.json)."""

import json
import os
from threading import Lock
import time
from urllib.parse import quote
from io import BytesIO

from flask import abort, request, send_file

from clip2rig import atomic
from clip2rig import reading
from clip2rig import review
from clip2rig.stages import snapshot
from clip2rig import scenes as scene_store
from clip2rig.tracking import ownership, pending
from clip2rig.job_cache import restore_main
from clip2rig.pipeline import video_info
from clip2rig.web import webapp


rate_changes = {}       # job id: the ticket of its change of frame rate, while one is under way
# the upload is kept for a rate change, within a week and FREE_BYTES of disk
SOURCE = "source.keep"
SOURCE_SECONDS = 7 * 86400
lock = Lock()


jobs = {}


def _made_by(stored):
    """What meta.json says made the job, its switches under today's names."""
    if not isinstance(stored, dict) or not isinstance(stored.get("switches"), dict):
        return stored
    return {**stored, "switches": {name.replace("RIG_WEB_", "CLIP2RIG_"): value
                                   for name, value in stored["switches"].items()}}


def state(job, **fields):
    with lock:
        job.update(fields)


def remember(job):
    """Holds job as what every request reads from now on. Called with `lock` held."""
    jobs[job["id"]] = job
    return job


def forget(job_id):
    """Called with `lock` held."""
    jobs.pop(job_id, None)


def location(job):
    return webapp.JOBS / job["id"]


# optional movie rendered from this job's rig, shown in the rig panel
PUPPET_FILE = "puppet.mp4"


def out_of_date(job):
    return ownership.out_of_date(job.get("subjectAnchors") or [])


def shown_folder(job):
    return ownership.shown_folder(location(job), job.get("subjectAnchors") or [])


def get_job(job_id):
    with lock:
        job = jobs.get(job_id)
        if job:
            return job
    saved = disk_job(job_id)
    if not saved:
        abort(404)
    return saved


def save_meta(job):
    folder = location(job)
    payload = {
        "id": job["id"],
        "name": job["name"],
        "label": job.get("label"),
        "method": job.get("method"),
        "subjectAnchors": job.get("subjectAnchors", []),
        "removedAnchors": job.get("removedAnchors", []),
        **({"personRemoved": job["personRemoved"]} if job.get("personRemoved") else {}),
        "personMarked": bool(job.get("personMarked")),
        **({"absentShots": job["absentShots"]} if job.get("absentShots") else {}),
        "opponentAnchors": job.get("opponentAnchors", []),
        "jointHints": job.get("jointHints", []),
        "anchoredShotsOnly": bool(job.get("anchoredShotsOnly")),
        **({"unfinished": job["unfinished"]} if job.get("unfinished") else {}),
        **({"declare": job["declare"]} if job.get("declare") else {}),
        "media": job.get("media"),
        "preview": job.get("preview"),
        **({"previewNext": True} if job.get("previewNext") else {}),
        "madeBy": job.get("madeBy"),
        "appliedSeq": job.get("appliedSeq"),
        "appliedPoints": job.get("appliedPoints"),
        "appliedPersonSeq": job.get("appliedPersonSeq"),
        **{name: job[name] for name in ("donePersonPoints", "pointsSetAside") if job.get(name)},
        "stages": snapshot(job.get("stages")),
        "createdAt": job.get("createdAt") or time.time(),
    }
    atomic.write_text(folder / "meta.json", json.dumps(payload, ensure_ascii=False))


def disk_job(job_id, wait=True):
    if not webapp.SAFE_ID.match(job_id):
        return None
    folder = webapp.JOBS / job_id
    meta_path = folder / "meta.json"
    if not (meta_path.is_file() and (folder / "preview.mp4").is_file()):
        return None
    # Uploaded and prepared but never run: listed, so that it can be opened again.
    run = (folder / "rig.json").is_file() and (folder / "skeleton.moho").is_file()
    try:
        written = meta_path.stat().st_mtime     # asked here: the folder may be deleted while the rest is read
        meta = json.loads(reading.retried(lambda: meta_path.read_text(encoding="utf-8"), meta_path))
    except OSError as error:
        reading.failed(error)
        return None
    except ValueError:
        return None
    if meta.get("previewNext"):     # a change of frame rate was cut off before the rename
        try:
            os.replace(folder / "preview-next.mp4", folder / "preview.mp4")
        except FileNotFoundError:
            pass                    # renamed already
    media = meta.get("media") or video_info(folder / "preview.mp4")
    return {
        "id": job_id,
        "name": meta.get("name") or job_id,
        "label": meta.get("label"),
        "status": "complete" if run else "ready",
        "progress": 1,
        "method": meta.get("method") or "LocoTrack-S" if run else meta.get("method"),
        "subjectAnchors": restore_main(folder, meta.get("subjectAnchors", []), wait),
        "removedAnchors": meta.get("removedAnchors", []),
        "personRemoved": meta.get("personRemoved", []),
        "personMarked": bool(meta.get("personMarked")),
        **({"absentShots": meta["absentShots"]} if meta.get("absentShots") else {}),
        "opponentAnchors": meta.get("opponentAnchors", []),
        "jointHints": meta.get("jointHints", []),
        "anchoredShotsOnly": bool(meta.get("anchoredShotsOnly")),
        "media": media,
        "preview": meta.get("preview"),
        "madeBy": _made_by(meta.get("madeBy")),
        **({"unfinished": meta["unfinished"]} if meta.get("unfinished") else {}),
        "appliedSeq": meta.get("appliedSeq"),
        "appliedPoints": meta.get("appliedPoints"),
        "appliedPersonSeq": meta.get("appliedPersonSeq"),
        **{name: meta[name] for name in ("donePersonPoints", "pointsSetAside") if meta.get(name)},
        "stages": meta.get("stages", []),
        "createdAt": meta.get("createdAt") or written,
    }


def old(source):
    try:
        return time.time() - source.stat().st_mtime > SOURCE_SECONDS      # written at upload
    except OSError:
        return True


def rate_open(job):
    """Whether the frame rate can still be changed: the upload is there, and nothing
    that counts frames was made of the job."""
    folder = location(job)
    return (job.get("status") == "ready" and any(key in (job.get("media") or {}) for key in ("filmRate", "cadence"))
            and not old(folder / SOURCE) and not (folder / "rig.json").is_file()
            and not any(job.get(key) for key in ("subjectAnchors", "opponentAnchors", "jointHints", "removedAnchors")))


def blocked_scene(job):
    """What a member that lost an anchor and is not tracked again holds up, else ""."""
    if not out_of_date(job):
        return ""
    return (f" The scene cannot be exported until a person places a mark for character {scene_member(job['id'])} "
            "and runs tracking again.")


def scene_member(job_id):
    """The name a scene gives the member of this job."""
    return next((m["id"] for scene in scene_store.list_scenes(webapp.SCENES) for m in scene["members"] if m["job"] == job_id),
                job_id)


def find_job(job_id, wait=True):
    """A job by id, from memory or disk, or None. wait=False: see disk_job's restore_main."""
    if not isinstance(job_id, str) or not webapp.SAFE_ID.match(job_id):
        return None
    with lock:
        job = jobs.get(job_id)
    return job or disk_job(job_id, wait)


def refuse_unread(job_id):
    """For a job that was not found: Unreadable when its files are there."""
    if webapp.SAFE_ID.match(job_id) and all((webapp.JOBS / job_id / name).is_file() for name in ("meta.json", "preview.mp4")):
        raise reading.Unreadable(webapp.JOBS / job_id / "meta.json", OSError("the file is damaged or failing"))


def shot_spans(job, frames):
    """[(start, end)] of the shots these frames are in; the frame alone while the cuts are not known."""
    return pending.shot_spans(location(job), job, frames)


def warn(response, *warnings):
    """What the file cannot say for itself goes in X-Export-Warning."""
    said = " ".join(filter(None, warnings))
    if said:
        response.headers["X-Export-Warning"] = quote(said)


# review endpoints: placing and checking anchors without the web UI

def frame_arg(name, job, required=True):
    raw = request.args.get(name)
    if raw is None and not required:
        return None
    try:
        frame = int(raw)
    except (TypeError, ValueError):
        abort(400, description=f"Parameter {name} is missing or wrong.")
    if not 0 <= frame < job["media"]["frameCount"]:
        abort(400, description="The frame is outside the video.")
    return frame


def frames_arg(job):
    try:
        frames = [int(v) for v in request.args.get("frames", "").split(",") if v.strip()]
    except ValueError:
        abort(400, description="The list of frames is not valid.")
    if not frames or len(frames) > review.MAX_SHEET_FRAMES:
        abort(400, description=f"1 to {review.MAX_SHEET_FRAMES} frames are needed.")
    if any(not 0 <= frame < job["media"]["frameCount"] for frame in frames):
        abort(400, description="A frame is outside the video.")
    return frames


def jpeg_response(image):
    return send_file(BytesIO(review.encode_jpeg(image)), mimetype="image/jpeg")


def prepared_job(job_id):
    job = get_job(job_id)
    if job_id in rate_changes or not job.get("media") or not (location(job) / "preview.mp4").is_file():
        abort(409, description="The video is not prepared yet.")
    return job


def has_rig(job):
    """Tracked, or a later run failed and left the rig it had."""
    return job["status"] == "complete" or job["status"] == "ready" and (location(job) / "rig.json").is_file()


def rigged_job(job_id):
    job = get_job(job_id)
    if not has_rig(job):
        abort(409, description="The job has no tracking result yet.")
    return job


def answered(kind, deck, question, by):
    """What the history keeps of an answer. question: {"job", "start", "end"}."""
    label = next(member["label"] for member, _ in deck.members if member["job"] == question["job"])
    return {"kind": kind, "job": question["job"], "label": label,
            "start": question["start"], "end": question["end"], "by": by}
