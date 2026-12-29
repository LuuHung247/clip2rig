"""The line runs wait in and what is under way (owns the run queue and the intake queue)."""

from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from clip2rig import card
from clip2rig.stages import COUNTED
from clip2rig.tracking.memory import JobExecutor
from clip2rig.web import job_records


executor = JobExecutor(max_workers=1)
# Videos are taken in on a line of their own: they need no card and wait for no run.
intake = ThreadPoolExecutor(max_workers=1, thread_name_prefix="intake")
card_waiting = card.waiting


asked_runs = {}       # job id -> the anchors the run queued or under way was given


# Members run again by a "who is who" answer: they had a skeleton before the run.
answer_reruns = set()


def mark_answer_rerun(job_id):
    answer_reruns.add(job_id)


def unmark_answer_rerun(job_id):
    answer_reruns.discard(job_id)


# Job id: the ticket of its last queued run, which whoever queued it may set to call it off.
queued_runs = {}


def running_step(job):
    """{"stage", "count", "left"} of what a run is at now."""
    with job_records.lock:
        stage = next((s for s in job.get("stages") or () if s["status"] == "running"), None)
        if stage is None:
            return {"stage": None, "count": None, "left": None}
        done = stage.get("count")
        # name the pass, so a count that starts again is understood
        passed = COUNTED.search(stage.get("detail") or "") if stage.get("key") == "pose" else None
        named = stage["detail"][:passed.start()].strip(" ,") if passed else ""
        return {"stage": f"{stage['label']}: {named}" if named else stage["label"], "count": f"{done[0]}/{done[1]}" if done else None, "left": stage.get("left")}


def running_key(job):
    """The key of the stage a run is in, "" between stages."""
    with job_records.lock:
        return next((s["key"] for s in job.get("stages") or () if s["status"] == "running"), "")


def places():
    """Job id: its place among the runs that wait, 1 next."""
    waiting = [job_id for job_id, ticket in list(queued_runs.items()) if not (ticket.started or ticket.is_set())]
    return {job_id: place for place, job_id in enumerate(waiting, 1)}


# What the one thread of the line is doing, in words for whoever waits behind it.
under_way = None


@contextmanager
def occupied(work, job_id=None):
    """The line is at `work`, on the video of job_id, inside the block."""
    global under_way
    job = job_id and (job_records.jobs.get(job_id) or job_records.disk_job(job_id))
    under_way = f"{work} {job['name']}" if job else work
    try:
        yield
    finally:
        under_way = None


def behind():
    return under_way or "other work"


cast_scans = {}     # scene id -> {"state": "queued" | "running" | "error", "progress", "error"}


def scanning(scene_id=None):
    """Is a scan of people running, or queued to run: of this scene, or of any.
    It holds SAM 2, so nothing else of the card starts beside it. Reads a copy
    and takes no lock: it is asked with `lock` held too."""
    states = tuple(cast_scans.values()) if scene_id is None else (cast_scans.get(scene_id, {}),)
    return any(state.get("state") in ("queued", "running") for state in states)


leaving = Event()       # the process is ending: what is cut short now stays wanted


# filled by builds_api, which imports this module
scene_builds = None
