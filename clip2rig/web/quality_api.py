"""Quality check and film routes, the same for a video and a scene."""

from pathlib import Path

import cv2
from flask import abort, request, send_file

from clip2rig import review
from clip2rig.interchange import quality, quality_store, quality_run, quality_film, quality_review
from clip2rig.interchange import service as motion_service
from clip2rig.motion.motion_filter import DEFAULT_SMOOTH
from clip2rig.outputs import words as output_words
from clip2rig.web import (
    webapp, job_records, job_line, request_book, job_views, anchor_rules, run_files, camera_jobs, motion_docs,
    check_runs, question_api,
)


# each route takes the export's options, so it speaks of the file a download gives

def quality_scope():
    """What is asked about: ?scope=, else what ?format= (and ?camera=) would
    download, else everything."""
    scope = request.args.get("scope", "")
    if scope:
        if scope not in quality.SCOPES:
            abort(400, description=f"scope must be one of: {', '.join(quality.SCOPES)}.")
        return scope
    return "all"


def quality_view(target):
    smooth, fixed = run_files.export_options()
    # Looking at its panel is opening it.
    store = Path(target["store"])
    check_runs.recheck(*(("scene", store.parent.name.removesuffix(".quality")) if store.parent.parent == webapp.SCENES
              else ("video", store.parent.name)))
    # The job first: one that ends between the two reads is then asked about again.
    job = asked_status(check_runs.checks, target["store"])
    scope = quality_scope()
    key, camera = request.args.get("format", ""), request.args.get("camera", "")
    if key and not request.args.get("scope"):
        try:
            scope = quality.content_scope(key, camera == "1" if camera else None,
                                          motion_service.has_camera(target["camera_dir"]))
        except ValueError as error:
            abort(400, description=str(error))
    found = quality.state(target, smooth, fixed, run_files.MOTION_VERSION, scope)
    if (smooth, motion_service.bone_mode(fixed)) == (DEFAULT_SMOOTH, motion_service.bone_mode(True)) \
            and (way := way_out(target, found)):
        found = {**found, "mend": way}
    previous = found.get("previous") if found["verdict"] == quality.UNCHECKED else None
    chosen = {"chosenText": output_words.chosen_text(found["chosen"])} if found.get("chosen") else {}
    return quality.named({**found, **chosen, "job": job,
                          "status": output_words.status(found["verdict"], 0, previous, job)})


def way_out(target, found):
    """quality_review.way_out, knowing how the camera's solve stands and, of each member, why it is not to be run
    again (a run would take corrected joints away, or is not an agent's to start) or why its last run failed."""
    held, failed, same = {}, {}, []
    for person, label, _folder in target["members"]:
        if job := job_records.find_job(target["jobs"][person]):
            if why := rerun_would_take(job, label):
                held[person] = why
            if job.get("status") == "complete" and job.get("error") and not job.get("noCard"):
                failed[person] = f"{label}: the new run failed: {job['error']}"
            if rerun_would_repeat(job, {"id": person, "label": label}):
                same.append(person)
    return quality_review.way_out(target, found, camera_jobs.cameras.status(target["camera_dir"]), held, failed, same)


def rerun_would_repeat(job, member):
    """Whether tracking job again reads what its last finished run read: same program, video, cuts and marks."""
    return bool(job.get("status") == "complete" and not job.get("error") and not job.get("noCard")
                and job.get("madeBy") == run_files.made_by()
                and not job_records.out_of_date(job) and not question_api.stale_members([(member, job)]))


def rerun_would_take(job, label):
    """Why a run of job is not to be advised, with the two honest choices, else None."""
    points = job_views.corrected_points(job)
    theirs = anchor_rules.handwork_refusal(job, "agent")
    if not points and not theirs:
        return None
    command = f"rigctl.py track {job['id']} --keep-auto"
    again = f"a person types {command} --person" if theirs else f"run again knowing they are lost: {command} (MCP rig_track)"
    loses = theirs or f"running again drops {points} fixed joints."
    if theirs and points:
        loses = f"running again drops {points} fixed joints. {theirs}"
    return f"{label}: {loses} Two ways: keep fixing joints (rigctl.py worklist {job['id']}, then correct), or {again}"


def start_job(jobs, run, target, changed=False):
    smooth, fixed = run_files.export_options()
    default = (smooth, motion_service.bone_mode(fixed)) == (DEFAULT_SMOOTH, motion_service.bone_mode(True))
    kind = "film" if jobs is check_runs.films else "check"

    request_id = request_book.taken_up() or request_book.accept(kind, request_book.asked_owner(), request_book.this_request(), str(target["store"]))

    def told(progress):
        request_book.book().start(request_id)
        try:
            run(target, smooth, fixed, run_files.MOTION_VERSION, progress)
        except Exception as error:
            if not job_line.leaving.is_set():
                request_book.book().done(request_id, str(error))
            raise
        answered()

    def answered(error=None):
        if not job_line.leaving.is_set():
            request_book.book().done_before(request_id)
            request_book.book().done(request_id, error)

    try:
        jobs.start(str(target["store"]), told, check_runs.check_thread, covers=default, changed=changed, covered=answered)
    except quality.Busy as error:
        request_book.refused(request_id)
        return {"error": str(error)}, 409
    request_book.replace_stopped(request_id)
    return None


def waits_for(jobs, key, automatic):
    """Why a check or film that has not begun has not."""
    if automatic and check_runs.processing():
        return f"Waiting for the machine to finish {job_line.under_way or 'what is running'}"
    if automatic and motion_docs.exporting_now():
        return "Waiting for the export to finish"
    if before := check_runs.check_thread.ahead(jobs.entry(key)):
        return f"Waiting for its turn · {before} checks or films are ahead"
    return "About to start"


def asked_status(jobs, store):
    """As jobs.status, and saying what was stopped before it could finish."""
    status = jobs.status(str(store))
    if status.get("queued"):
        status["detail"] = waits_for(jobs, str(store), status["waiting"])
    if status["state"] == "idle":
        kind = "film" if jobs is check_runs.films else "check"
        for row in request_book.book().stopped():
            if (row["kind"], row["subject"]) == (kind, str(store)):
                return {**status, "state": "error", "error": row["reason"]}
    return status


def start_check(target):
    if (request.content_length or 0) > 64 * 1024:
        return {"error": "The data is too large."}, 413
    payload = request.get_json(silent=True)
    changed = False
    if isinstance(payload, dict) and payload.get("cast") is not None:
        try:
            changed = quality_review.save_cast(target["store"], payload["cast"])
        except quality.QualityError as error:
            return {"error": str(error)}, 400
    return start_job(check_runs.checks, quality_run.run_check, target, changed) or (quality_view(target), 202)


def current_folder(target):
    smooth, fixed = run_files.export_options()
    found = quality.state(target, smooth, fixed, run_files.MOTION_VERSION)
    if not found["motionSha256"]:
        abort(409, description="Could not read the motion data.")
    return target["store"] / found["motionSha256"]


def review_check(target):
    if (request.content_length or 0) > 256 * 1024:
        return {"error": "The data is too large."}, 413
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        payload = {}
    folder = current_folder(target)
    if payload.get("by") != "person" and not payload.get("motionSha256"):
        return {"error": "An agent's answer must carry the motionSha256 of the data it looked at (from the read)."}, 400
    if payload.get("motionSha256") not in (None, folder.name):
        return {"error": "The motion data changed since you opened the list. Look again, then answer."}, 409
    try:
        answered = quality_review.decide(folder, payload.get("decisions"), payload.get("by"))["answered"]
    except quality.Refused as error:
        return {"error": str(error)}, 409
    except quality.QualityError as error:
        return {"error": str(error)}, 400
    return {**quality_view(target), "answered": answered}


def check_picture(target, name):
    if not quality.PICTURE.match(name):
        abort(404)
    path = current_folder(target) / "qa" / name
    if not path.is_file():
        abort(404)
    if width := request.args.get("width", 0, int):
        return job_records.jpeg_response(review.shrunk(cv2.imread(str(path)), [], max(320, width))[0])
    return send_file(path, mimetype="image/jpeg", max_age=0)


def film_view(target):
    folder = current_folder(target)
    return {"ready": quality_film.current_film(folder) is not None, "motionSha256": folder.name,
            "job": asked_status(check_runs.films, target["store"])}


NEWER_FILM = "There is newer data, so this film is gone. Reload the page to see the new one."


def film_file(target):
    """?v= names the data the asked film was drawn from: that one, or NEWER_FILM; never another."""
    folder = current_folder(target)
    asked = request.args.get("v")
    if asked and asked != folder.name:
        path = folder.parent / asked / quality.FILM
        if not quality_store.DOCUMENT.fullmatch(asked) or not path.is_file():
            return {"error": NEWER_FILM}, 409
    else:
        path = quality_film.current_film(folder)
    if path is None:
        abort(404)
    return send_file(path, mimetype="video/mp4", conditional=True, max_age=0)


def quality_routes(prefix, target_of, label):
    """The same routes for a video and for a scene (?member=P1: one person)."""
    def route(rule, method, view):
        def handler(**ids):
            name = ids.pop("name", None)
            target = target_of(ids["scene_id"], request.args.get("member")) if "scene_id" in ids \
                else motion_docs.video_target(ids["job_id"], quality_scope())
            return view(target) if name is None else view(target, name)
        webapp.app.add_url_rule(prefix + rule, f"{label}{rule}{method}", handler, methods=[method])

    route("/motion/quality", "GET", quality_view)
    route("/motion/quality", "POST", start_check)
    route("/motion/quality/review", "POST", review_check)
    route("/motion/quality/<name>", "GET", check_picture)
    route("/motion/film", "GET", film_view)
    route("/motion/film", "POST", lambda target: start_job(check_runs.films, quality_film.run_film, target) or (film_view(target), 202))
    route("/motion/film/video", "GET", film_file)


quality_routes("/api/videos/<job_id>", motion_docs.video_target, "job")
quality_routes("/api/scenes/<scene_id>", motion_docs.scene_motion, "scene")
