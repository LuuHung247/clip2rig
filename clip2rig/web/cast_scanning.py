"""Looking for who is who in the shots of a scene, behind whatever else runs."""

import os
import sys
from threading import Lock, Thread, get_native_id

from flask import abort

from clip2rig import card
from clip2rig.serving import serving_process
from clip2rig import scenes as scene_store
from clip2rig.tracking import cast, cast_scan, reid, ownership_turns
from clip2rig.tracking import memory
from clip2rig.pipeline import MODELS, give_back
from clip2rig.web import webapp, job_records, job_line, check_runs


def job_to_decide_on(job_id):
    """find_job for a decision: a job whose files cannot be read is not one that is not there."""
    job = job_records.find_job(job_id)
    if job is None:
        job_records.refuse_unread(job_id)
    return job


def cast_of(scene_id):
    if scene_store.load_scene(webapp.SCENES, scene_id) is None:
        abort(404)
    found = cast.Cast(webapp.SCENES, webapp.JOBS, scene_id, job_to_decide_on)
    if not found.members:
        abort(409, description="The scene has no characters left.")
    return found


def cast_cues():
    return ["histogram", *(["osnet"] if reid.wanted() and reid.weights(MODELS) is not None else [])]


def queue_scan(scene_id):
    """Put the scan of a scene at the end of the job queue, once."""
    with job_records.lock:
        if job_line.scanning(scene_id):
            return
        job_line.cast_scans[scene_id] = {"state": "queued", "progress": 0.}
    job_line.executor.submit(scan_cast, scene_id)


def work_waits():
    """Is anything but a scan waiting for the queue's one worker?"""
    with job_records.lock:
        scans = sum(state["state"] == "queued" for state in job_line.cast_scans.values())
    return job_line.executor._work_queue.qsize() > scans


def scan_cast(scene_id):
    with job_line.occupied("looking for people in a shot"):
        scan_scene(scene_id)


def scan_scene(scene_id):
    """Describe the shots still missing. It stands aside as soon as other work
    is queued: finished shots are kept and it goes to the back of the queue."""
    state = {"state": "running", "progress": 0.}
    job_line.cast_scans[scene_id] = state
    interrupted = False
    try:
        def describe():
            deck = cast.Cast(webapp.SCENES, webapp.JOBS, scene_id, job_records.find_job)
            cues = cast_cues()
            missing = deck.missing(cues)      # what an earlier try saved is not missing any more
            if not missing:
                return
            card.wait("follow")
            results = cast_scan.scan(deck.video(), [shot[:3] for shot in missing], MODELS,
                                     embed=reid.load(MODELS) if "osnet" in cues else None, stop=work_waits,
                                     progress=lambda done: state.update(progress=round(done, 3)))
            for (start, end, _, everybody), result in zip(missing, results):
                deck.save_shot(cues, start, end, everybody, result)

        # Nobody waits for a scan: it leaves the line, waiting for the card or not, to whoever does.
        with card.telling(lambda text: state.update(note=text) if text else state.pop("note", None)), \
                card.giving_way(work_waits, cast_scan.Interrupted):
            card.again("follow", describe, memory.release_card)
        job_line.cast_scans.pop(scene_id, None)
    except cast_scan.Interrupted:
        interrupted = True
    except card.CardBusy as error:
        job_line.cast_scans[scene_id] = {"state": "error", "error": str(error)}
    except Exception:
        webapp.app.logger.exception("Cast scan failed for scene %s", scene_id)
        job_line.cast_scans[scene_id] = {"state": "error", "error": "Could not scan for people in the video. Call again to retry."}
    finally:
        give_back()          # outside the except blocks: the models are no longer held
        if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
            sys.modules["torch"].cuda.empty_cache()
    if interrupted:
        job_line.cast_scans.pop(scene_id, None)
        queue_scan(scene_id)


def scan_after_tracking(job_id):
    """Scan the scenes of a job just tracked, so that nobody waits for it later."""
    try:
        for scene in scene_store.list_scenes(webapp.SCENES):
            members = [member["job"] for member in scene["members"]]
            if job_id in members and all((job_records.find_job(j) or {}).get("status") == "complete" for j in members):
                if cast.Cast(webapp.SCENES, webapp.JOBS, scene["id"], job_records.find_job).missing(cast_cues()):
                    queue_scan(scene["id"])
    except Exception:
        webapp.app.logger.warning("Cannot start the cast scan after job %s", job_id, exc_info=True)


# done behind a run and at start, so the next page only reads it
filling = Lock()        # one fill at a time
FILL_PAUSE_SECONDS = 5


def fill_shown(job_id=None, go_on=lambda: True):
    """Store `shown` of the scenes of job_id, or of every scene, whose members are all rigged."""
    try:
        for scene in scene_store.list_scenes(webapp.SCENES):
            members = [member["job"] for member in scene["members"]]
            if len(members) < 2 or job_id is not None and job_id not in members:
                continue
            if not go_on():
                return
            found = [job_records.find_job(j, wait=False) for j in members]
            if all(job and job["status"] != "running" and job_records.has_rig(job) for job in found):
                try:
                    cast.Cast(webapp.SCENES, webapp.JOBS, scene["id"], job_records.find_job).shown
                except Exception:
                    webapp.app.logger.warning("Cannot work out who is shown in scene %s", scene["id"], exc_info=True)
    except Exception:
        webapp.app.logger.warning("Cannot list the scenes to work out who is shown", exc_info=True)


def nothing_else_waits():
    """Waits while a video is worked on; False when the server is leaving."""
    while check_runs.processing():
        if job_line.leaving.wait(FILL_PAUSE_SECONDS):
            return False
    return not job_line.leaving.is_set()


def fill_behind(job_id=None):
    """fill_shown that gives way: at the lowest priority, between scenes only when no run is under way, and
    reading a video after whoever a request waits for."""
    try:        # Linux: affects this thread and the readers it starts
        os.setpriority(os.PRIO_PROCESS, get_native_id(), 19)
    except (AttributeError, OSError):
        webapp.app.logger.warning("Cannot lower the priority of the fill", exc_info=True)
    with filling, ownership_turns.behind():
        fill_shown(job_id, nothing_else_waits)


def fill_shown_later(job_id):
    if serving_process():
        Thread(target=fill_behind, args=(job_id,), name="shown", daemon=True).start()


def cast_entries(job_id):
    """For the worklist of a job: the scenes where its person has open shots."""
    found = []
    for scene in scene_store.list_scenes(webapp.SCENES):
        if any(member["job"] == job_id for member in scene["members"]):
            try:
                deck = cast.Cast(webapp.SCENES, webapp.JOBS, scene["id"], job_records.find_job)
                open_, cues = [q for q in deck.open_shots() if q["job"] == job_id], cast_cues()
                if open_ and not deck.missing(cues):
                    settled = deck.settled(deck.stored_scan(cues))
                    open_ = [q for q in open_ if (q["job"], q["start"]) not in settled]
            except (OSError, ValueError, KeyError, TypeError):
                webapp.app.logger.warning("Cannot list the cast of scene %s", scene["id"], exc_info=True)
                continue
            if open_:
                found.append({"scene": scene["id"], "member": open_[0]["member"], "open": len(open_),
                              "url": f"/api/scenes/{scene['id']}/cast"})
    return found
