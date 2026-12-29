"""Putting runs in line, running them in turn and what follows one."""

from clip2rig import ledger
from clip2rig import stop
from clip2rig.tracking import pending
from clip2rig.web import (
    webapp, job_records, job_line, request_book, job_views, run_files, job_runs, run_planning,
)


def submit(job, planned, request_id):
    try:
        absent = job_views.said_absent()
        with job_records.lock:
            result = job_views.info_for(job, absent)
    finally:        # the job is shown as running: its run is queued whatever becomes of the answer
        queue_run(job["id"], job, request_id, planned)
    return result, 202


def queue_run(job_id, job, request_id, planned=None):
    """planned: None for a request taken up, which is read against the job when its turn comes."""
    ticket = stop.Ticket()
    job_line.queued_runs.pop(job_id, None)        # at the end of the line, in its order
    job_line.queued_runs[job_id] = ticket
    ticket.on_stop = lambda: call_off(ticket, job, request_id)
    ticket.future = job_line.executor.submit(run_request, ticket, job, request_id, planned)


CALLED_OFF = "The run was called off."


def call_off(ticket, job, request_id):
    """Given up by a person or agent: not to be taken up again, whatever becomes of the process."""
    request_book.book().cancel(request_id)
    leave_line(ticket, job)


def leave_line(ticket, job):
    """A run called off while it waits is out of the line at once; one under way stops itself."""
    if not ticket.started and (ticket.future is None or ticket.future.cancel()):
        job_line.unmark_answer_rerun(job["id"])
        stopped(job)
        job_runs.note_run(job, CALLED_OFF)


def stopped(job):
    """A run was called off or cannot be made: the job is what its files say it was before."""
    folder = job_records.location(job)
    run = (folder / "rig.json").is_file() and (folder / "skeleton.moho").is_file()
    job_records.state(job, status="complete" if run else "ready", progress=1 if run else 0, error=None)


def run_request(ticket, job, request_id, planned=None):
    """A queued request, and what waits for it: a scene being made from several."""
    with job_line.occupied("building the skeleton", job["id"]):
        do_run(ticket, job, request_id, planned)
    try:
        follow_run(job["id"])
    except Exception:
        webapp.app.logger.exception("Cannot compare the follows of the scenes of job %s", job["id"])


def do_run(ticket, job, request_id, planned):
    try:
        row = request_book.book().get(request_id)
        gone = not row or row["state"] not in ledger.OPEN
    except ledger.Unavailable:      # accepted and in hand: it is run; its row stays for the next start
        row, gone = None, planned is None
    if ticket.is_set() or gone:     # called off while it waited
        if not ticket.ending:
            stopped(job)
        return
    ticket.started, ticket.request = True, request_id
    refused = None
    cut = False         # by the server ending: the request stays open, to be taken up again
    try:
        request_book.book().start(request_id)
        if planned is None:
            planned, refused = plan_again(job, row)     # a refused one is left as its files say
        if refused:
            job_records.state(job, error=refused)
        else:
            job["applying"] = row["seq"] if row else None
            job["applyingPoints"] = bool(row) and ledger.points_only(row)
            job["applyingGave"] = row["body"].get("gave") if row else None
            job["applyingPerson"] = bool(row) and row["kind"] in ledger.MARKING and ledger.sender_of(row) == "user"
            if row and row["body"].get("answer"):
                job_line.mark_answer_rerun(job["id"])
            stages = job_runs.stages_of(job, planned["mode"], planned["refine"])
            if planned["store"] is not None:
                job_runs.refine_job(job, planned["store"], stages)
            else:
                with stop.watching(ticket):
                    job_runs.run_job(job, planned["mode"], planned["marks"], stages, planned["reviewed_boxes"],
                            planned["confirmations"], planned["by"])
        if planned and planned["store"] is None and job["status"] == "complete" and not job.get("error"):
            job["madeBy"] = run_files.made_by()
            job_records.save_meta(job)
        # a child killed on the way out may have failed the run before it looked for the stop
        cut = job_line.leaving.is_set() and bool(job.get("error"))
    except stop.Stopped:
        cut = ticket.ending
        if not cut:
            stages.fail("Cancelled.")
            stopped(job)
            job_runs.note_run(job, CALLED_OFF)
    except Exception as error:      # nothing else would take the job out of "running"
        webapp.app.logger.exception("The run of job %s could not go on", job["id"])
        if job["status"] == "running":
            stopped(job)
            job["again"] = job_runs.kept_words(error)
            job_records.state(job, error=job["again"])
            job_runs.note_run(job, job["again"])
    job.pop("applying", None)
    job.pop("applyingPoints", None)
    job.pop("applyingGave", None)
    job.pop("applyingPerson", None)
    ticket.done = True      # not reached when the process dies: the request then stays open
    if not cut:
        end_run(ticket, job, request_id, refused)


def plan_again(job, row):
    """(what to run, None) or (None, why not), for a request accepted by an earlier process."""
    body = row["body"]
    stopped(job)        # read against what its files say it is, not the "running" it was shown as
    with job_records.lock:
        if row["kind"] == "corrections":
            try:
                planned = run_planning.plan_corrections(job, body["payload"], body)
            except (ValueError, OSError, KeyError) as error:
                return None, str(error)
        else:
            planned, refused = run_planning.plan_run(job, pending.payload_now(row, job))
            if refused:
                return None, refused[0]["error"]
        job_records.jobs[job["id"]] = job
        run_planning.apply_run(job, planned)
    return planned, None


def end_run(ticket, job, request_id, refused=None):
    why, again = job.get("error"), job.pop("again", None)
    if why and job["id"] in job_line.answer_reruns:
        put_back(job, request_id)
    # what a retry can cure is kept with its body; what the video itself answered is the answer
    if refused or again or why and why.startswith((job_runs.CARD_FULL, job_runs.CARD_UNSURE)):
        request_book.book().stop(request_id, refused or why)
    else:
        request_book.book().done(request_id, why)
    if job["id"] in job_line.answer_reruns:
        job_line.unmark_answer_rerun(job["id"])
        # A failed run wrote nothing: the person keeps the skeleton the scene shows, with the reason.
        if job["status"] == "ready" and (job_records.location(job) / "rig.json").is_file():
            job_records.state(job, status="complete", progress=1)
    try:
        job_line.scene_builds.job_done(job["id"], ticket)
    except Exception:
        webapp.app.logger.exception("Cannot follow the run of job %s", job["id"])


def put_back(job, request_id):
    """A re-run that failed wrote no rig: the mode and the other one's marks it was sent with go too."""
    row = request_book.book().get(request_id)
    for key, value in ((row or {}).get("body", {}).get("was") or {}).items():
        if value is None:
            job.pop(key, None)
        else:
            job[key] = value
    job_records.save_meta(job)


# point_api fills it in: the modules up to here need not import it.
follow_run = None
