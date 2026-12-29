"""Stopping for a reload, and taking up again what was left (routes)."""

import atexit
import os
from pathlib import Path
import signal
from threading import Timer

from clip2rig import scene_guard
from clip2rig import ledger
from clip2rig.serving import serving_process
from clip2rig.interchange import quality_film
from clip2rig.interchange import service as motion_service
from clip2rig.pose import corrections
from clip2rig.tracking import pointing
from clip2rig.outputs import catalog
from clip2rig.tracking import pending
from clip2rig.web import (
    webapp, job_records, job_line, request_book, anchor_rules, run_files, video_api, job_runs, run_planning,
    run_queue, track_api,
)


# Seconds a run is given to reach a place where it stops, once the process is to end.
EXIT_GRACE = 4
WRITE_GRACE = 60


def stop_runs_for_exit():
    """The serving process ends (a reload): the run under way stops as if called off, but stays wanted,
    and nothing behind it starts. What had not ended is noted and taken up at the next start. A kill,
    `docker stop` included (the reloader's parent kills its child), does not come here and loses only time."""
    job_line.leaving.set()
    for ticket in list(job_records.rate_changes.values()):
        ticket.end()        # the old copy stays; the choice can be made again
    for line in (job_line.executor, job_line.intake):
        line.shutdown(wait=False, cancel_futures=True)
    for ticket in list(job_line.queued_runs.values()):
        if ticket.started and not ticket.done:
            request_book.book().wait(ticket.request)
        ticket.end()


def kill_children():
    """This process's children and theirs: a pool's workers have encoders of their own."""
    found, look = [], [os.getpid()]
    while look:
        for task in Path(f"/proc/{look.pop()}/task").glob("*/children"):
            try:
                children = [int(pid) for pid in task.read_text().split()]
            except OSError:
                continue
            found += children
            look += children
    for pid in found:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            continue


def exit_now(code):
    """A step that does not look for the stop (loading a model, solving a camera) is not waited for, but
    a rig being written with its meta.json is."""
    job_runs.writing.acquire(timeout=WRITE_GRACE)
    kill_children()
    os._exit(code)


def leave(code):
    atexit.register(kill_children)      # a check or a film under way has a child of its own
    stop_runs_for_exit()
    watchdog = Timer(EXIT_GRACE, exit_now, [code if isinstance(code, int) else 0])
    watchdog.daemon = True
    watchdog.start()


def take_up_what_was_left():
    """Do again, in the order they were accepted, the requests an earlier process left open; then the
    scene builds queue whoever has none."""
    if not serving_process():
        return
    for store in (*webapp.SCENES.glob("*.quality/*"), *webapp.JOBS.glob("*/quality")):
        quality_film.drop_left(store)
    motion_service.trim_exports(webapp.JOBS, run_files.cache_lock)       # a cache: whatever is over its size goes
    request_book.book().check()
    rows = request_book.book().open()
    last = {(row["kind"], row["owner"], row["subject"]): row["id"] for row in rows if row["subject"]}
    for row in rows:
        if row["subject"] and last[row["kind"], row["owner"], row["subject"]] != row["id"]:
            continue        # asked for again since: the newer one answers it too
        try:
            take_up(row)
        except Exception:
            webapp.app.logger.exception("Cannot take up the request %s", row["id"])
    for row in request_book.book().stopped():
        if row["kind"] == "prepare" and (webapp.JOBS / row["owner"] / "original").is_file():
            with job_records.lock:      # it has no meta.json: without this the page would not find it
                job_records.jobs[row["owner"]] = {"id": row["owner"], "name": row["body"]["name"], "status": "error",
                                      "progress": 0, "createdAt": row["body"]["createdAt"], "error": row["reason"]}
    job_line.scene_builds.resume()


def take_up(row):
    kind, owner = row["kind"], row["owner"]
    if request_book.overtaken(row):          # its result, or a newer one, is saved: only the closing of the row was lost
        request_book.book().done(row["id"])
    elif row["tries"] >= ledger.TRIES:
        request_book.book().stop(row["id"], ledger.CUT_SHORT)
    elif kind == "prepare":
        video_api.prepare_later(row)
    elif kind in ("run", "corrections"):
        job = job_records.find_job(owner)
        if not job:
            request_book.book().cancel(row["id"])        # its video is gone
        elif (webapp.JOBS / owner / catalog.MARK).is_file():
            request_book.book().stop(row["id"], "This product went to the trash before it finished.")
        else:
            with job_records.lock:
                job_records.remember(job)
                job.update(status="running", progress=0, error=None,
                           mode=row["body"].get("payload", {}).get("mode") or "subject")
            run_queue.queue_run(owner, job, row["id"])
    else:
        answer = request_book.replay(row)
        if answer.status_code >= 400:
            request_book.book().stop(row["id"], (answer.get_json(silent=True) or {}).get("error") or ledger.CUT_SHORT)


def replay_refusal(job, payload):
    """Why a stopped run may not be made again as it was written, else None: what
    it was built from has changed, or a person has since said no where it puts
    an anchor."""
    given = payload.get("anchors") or []
    why = None
    if "anchorsVersion" in payload and payload["anchorsVersion"] != request_book.version_of(job):
        why = "The marks of this video changed after the request was stopped"
    elif refused := scene_guard.place_refusal(job, given, pointing.open_spans(webapp.SCENES, job),
                                              pointing.person_absent(webapp.SCENES, job["id"]), job_records.shot_spans):
        why = refused
    return why and (f"{why}: the old one is not run again. Remove this request; answers that are only stored are run again with "
                    "rigctl point SCENE, then point-answer with {} and --run.")


@webapp.app.post("/api/requests/<request_id>")
def run_again_route(request_id):
    """The same body once more, for a request that was stopped."""
    row = request_book.book().get(request_id)
    if not row or row["state"] != "stopped":
        return {"error": "This request is gone."}, 404
    kind, owner, body = row["kind"], row["owner"], row["body"]
    if request_book.overtaken(row):
        return {"error": ledger.OUTDATED}, 409
    if kind == "prepare":
        new = request_book.book().add(kind, owner, body)
        request_book.book().cancel(request_id)
        video_api.prepare_later(request_book.book().get(new))
        return {"accepted": new}, 202
    person = request_book.from_person()
    if not person and kind in ledger.MARKING and ledger.sender_of(row) == "user":
        return {"error": request_book.their_run(row)}, 403
    if kind == "run":
        job = job_records.get_job(owner)
        written = pending.payload_now(row, job)
        payload = dict(written)
        caller = None
        if payload.get("by") == anchor_rules.AUTHORED:       # built from stored answers: no request may say it
            caller = "user" if person else "agent"
            del payload["by"]
        if caller or not person:
            # a person's is applied to the marks as they are now: only where a person said no since counts
            checked = written if ledger.sender_of(row) != "user" \
                else {key: value for key, value in written.items() if key != "anchorsVersion"}
            if why := replay_refusal(job, checked):
                return {"error": why}, 409
        if "anchorsVersion" in payload:     # the person has seen what is there and presses the button
            payload["anchorsVersion"] = request_book.version_of(job)
        if body.get("answer"):
            job_line.mark_answer_rerun(owner)
        result, code = track_api.start_track(owner, payload, caller)
        if code >= 400:
            job_line.unmark_answer_rerun(owner)
    elif kind == "corrections":
        job = job_records.get_job(owner)
        with job_records.lock:
            job = job_records.jobs.get(owner, job)
            if job["status"] != "complete":
                return {"error": "The video is being processed."}, 409
            store = corrections.load(job_records.location(job), job.get("jointHints", ()))
            if not person and body.get("base", store["points"]) != store["points"]:
                return {"error": "The joint points changed after the request was stopped, so the old one is not run again. "
                                 "Get a new worklist and answer again."}, 409
            # the button on the page does not make an agent's answers a person's
            by = body.get("by") or ("user" if person else "agent")
            try:
                planned = run_planning.plan_corrections(job, body["payload"], body, by=by)
            except scene_guard.Theirs as error:
                return {"error": str(error)}, 409
            except ValueError as error:
                return {"error": str(error)}, 400
            new = request_book.accept(kind, owner, {**body, "result": planned["store"]})
            job_records.remember(job)
            run_planning.apply_run(job, planned)
        result, code = run_queue.submit(job, planned, new)
    else:
        answer = webapp.app.test_client().post(body["path"], json=body["payload"])
        result, code = answer.get_json(silent=True) or {}, answer.status_code
    if code < 400:
        request_book.book().cancel(request_id)
    return result, code


@webapp.app.delete("/api/requests/<request_id>")
def discard_request_route(request_id):
    row = request_book.book().get(request_id)
    if not row or row["state"] != "stopped":
        return {"error": "This request is gone."}, 404
    if row["kind"] in ledger.MARKING and ledger.sender_of(row) == "user" and not request_book.from_person():
        return {"error": request_book.their_run(row)}, 403
    request_book.book().cancel(request_id)
    if row["kind"] == "prepare":
        (webapp.JOBS / row["owner"] / "original").unlink(missing_ok=True)
        with job_records.lock:
            job_records.forget(row["owner"])
    return {"discarded": request_id}
