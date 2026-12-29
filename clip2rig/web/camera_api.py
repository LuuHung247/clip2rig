"""Camera solve, apply, export and video cleaning (routes and their queueing)."""

import os
from pathlib import Path
import tempfile
from io import BytesIO

from flask import abort, request, send_file
from werkzeug.exceptions import HTTPException

from clip2rig import card
from clip2rig import ledger
from clip2rig.camera import schema as camera_schema
from clip2rig.camera.export import common as camera_common
from clip2rig.camera import service as camera_service
from clip2rig.camera.export import moho_apply
from clip2rig.camera import names_first
from clip2rig.camera.extract import MODES as CAMERA_MODES
from clip2rig.clean import service as clean_service
from clip2rig.interchange import quality, readback
from clip2rig.interchange import service as motion_service
from clip2rig.tracking import pointing
from clip2rig import scenes as scene_store
from clip2rig.tracking import cast
from clip2rig.web import (
    webapp, job_records, job_line, request_book, run_files, camera_jobs, motion_docs, check_runs,
    cast_scanning,
)


def persons_work_waits():
    """Is anything somebody asked for waiting for the queue's one worker?"""
    if job_line.places():
        return True
    ahead = getattr(job_line.executor, "ahead", None)       # a stand-in line has no order
    return bool(ahead and ahead(lambda work, args: work not in (background.turn, cast_scanning.scan_cast)))


class Background:
    """The line, for work nobody asked for: it lets everything somebody asked for go first."""

    def __init__(self):
        self.asked_again = set()        # folders whose solve found the card busy and was queued once more
        self.uncounted = set()          # folders whose next solve is that one: no new try of their scene

    def submit(self, work, *args):
        if not camera_names.holds(args[0], self.line, work, args):
            self.line(work, *args)

    def line(self, work, *args):
        job_line.executor.submit(self.turn, work, *args)

    def turn(self, work, *args):
        if job_line.leaving.is_set():
            return          # its state file says it was running: the next start asks again
        if persons_work_waits():
            self.submit(work, *args)
            return
        folder = args[0]
        if camera_names.holds(folder, self.line, work, args):
            return          # somebody is to be named or tracked again since it was put in the line
        counted = work != self.once_more and folder not in self.uncounted
        self.uncounted.discard(folder)
        if counted:
            job_line.scene_builds.camera_began(folder.name)
        try:
            # Nobody waits for this solve: waiting for the card it leaves the line to whoever does.
            with job_line.occupied("solving the camera", args[0].name), card.giving_way(persons_work_waits, card.GiveWay):
                ended = work(*args)
        except card.GiveWay:
            if counted:
                job_line.scene_builds.camera_gave_way(folder.name)
            elif work != self.once_more:
                self.uncounted.add(folder)
            self.submit(work, *args)
            return
        if ended == camera_service.BUSY and folder not in self.asked_again:
            self.asked_again.add(folder)
            self.submit(self.once_more, folder)
        elif ended != camera_service.BUSY and work != self.once_more:
            self.asked_again.discard(folder)

    def once_more(self, folder):
        """Ask again for a solve that found the card busy, once the card is free. Once only."""
        try:
            card.wait("depth")
        except card.CardBusy:
            return
        if camera_jobs.cameras.status(folder)["status"] != "error":
            return      # somebody has solved it, or asked for it, meanwhile
        try:
            self.uncounted.add(folder)
            solve_camera(folder.name, camera_jobs.camera_job(folder.name)[1], "auto", self)
        except (camera_service.CameraBusy, HTTPException) as error:
            self.uncounted.discard(folder)
            webapp.app.logger.warning("The camera of %s is not asked for again: %s", folder.name, error)


background = Background()

camera_after_names = False      # on in the running app: a scene's solve waits until its people are named
# unanswered this long, the camera is solved with the rigs there are
CAMERA_QUIET_SECONDS = float(os.environ.get("CLIP2RIG_CAMERA_HOLD", 15 * 60))


def names_wait(scene_id):
    """What the naming of a scene still waits for: names_first.WORKING, ANSWERS or None."""
    scene = scene_store.load_scene(webapp.SCENES, scene_id)
    if scene is None or len(scene["members"]) < 2:
        return None
    deck = cast.Cast(webapp.SCENES, webapp.JOBS, scene_id, job_records.find_job)
    if busy(deck) or job_line.scanning(scene_id):
        return names_first.WORKING
    record = pointing.read(deck.folder)
    if not all(job_records.has_rig(job) for _, job in deck.members):
        return names_first.ANSWERS
    if len(deck.cuts()) <= 2:       # one shot: an open question there is about a gap, not a name
        return None
    if (deck.open_shots() or pointing.unchecked(record)
            or pointing.pending(record, [job["id"] for _, job in deck.members])):
        return names_first.ANSWERS
    return None


camera_names = names_first.NamesFirst(names_wait, CAMERA_QUIET_SECONDS)
check_runs.camera_held = lambda folder: camera_names.waiting(folder)


def busy(deck):
    """A member's anchors are stored when their run ends: nothing is changed before."""
    return any(job["status"] == "running" for _, job in deck.members)


@webapp.app.post("/api/videos/<job_id>/camera")
def start_camera(job_id):
    _name, media = camera_jobs.camera_job(job_id)
    if (request.content_length or 0) > 4096:
        return {"error": "The data is too large."}, 413
    payload = request.get_json(silent=True)
    mode = payload.get("mode", "auto") if isinstance(payload, dict) else "auto"
    if mode not in CAMERA_MODES:
        return {"error": f"The mode must be one of: {', '.join(CAMERA_MODES)}."}, 400
    # A scene has one solve: asked by any member, it is the one held, waiting or under way.
    job_id = next((mate for mate in camera_service.scene_mates(webapp.SCENES, job_id)
                   if camera_jobs.cameras.status(webapp.JOBS / mate)["status"] == "running"), job_id)
    # asked for by name: one the scene holds until its people are named waits no longer
    if camera_names.drop(webapp.JOBS / job_id):
        camera_jobs.cameras.cancel(webapp.JOBS / job_id)
    request_id = request_book.taken_up() or request_book.accept("camera", job_id, request_book.this_request(), "camera")
    try:
        status = solve_camera(job_id, media, mode, request_book.Noted(request_id))
        request_book.replace_stopped(request_id)
        return status, 202
    except camera_service.CameraBusy as error:
        request_book.refused(request_id)
        return {"error": str(error)}, 409


def solve_camera(job_id, media, mode, line=None):
    mates = camera_service.scene_mates(webapp.SCENES, job_id)
    folder = webapp.JOBS / job_id
    camera_jobs.cameras.start(folder, folder / "preview.mp4", media,
                  lambda: camera_service.load_rigs(webapp.JOBS / mate for mate in mates), mode, line or job_line.executor,
                  done=lambda: check_runs.check_outputs(job_id, camera=True))
    return camera_status(folder)


def camera_status(folder):
    """As cameras.status, and for a solve that has not begun its place in the line."""
    status = camera_jobs.cameras.status(folder)
    if status["status"] == "running" and camera_names.waiting(folder):
        return {**status, "held": True, "detail": names_first.HELD}
    if status["status"] == "running" and hasattr(job_line.executor, "ahead"):     # a stand-in line has no order
        found = job_line.executor.ahead(lambda work, args: camera_jobs.cameras._solve in (work, *args) and folder in args)
        if found:
            before, work = found
            place = before + 1
            if work == background.turn:     # it lets every waiting run go first
                place = max(place, len(job_line.places()) + 1)
            status.update(queuePlace=place, queueBehind=job_line.behind())
    return status


@webapp.app.delete("/api/videos/<job_id>/camera")
def cancel_camera(job_id):
    camera_jobs.camera_job(job_id)
    owner = camera_jobs.camera_folder(job_id).name
    videos = {owner, job_id, *camera_service.scene_mates(webapp.SCENES, job_id)}
    person = request_book.from_person()
    if not person and persons_solve(videos):
        return {"error": "A person asked for this camera solve (or it follows a scene a person built): only a person can cancel it. "
                         "Ask them to press Cancel on the page."}, 403
    for video in videos:
        camera_names.drop(webapp.JOBS / video)
    called_off = [video for video in videos if camera_jobs.cameras.cancel(webapp.JOBS / video)]
    if not called_off:
        return {"error": "No camera solve is running."}, 409
    request_book.close_requests("camera", videos, person)     # asked on any of them, it is this camera
    for video in called_off if person else ():    # an agent's leaves the scene to ask again
        job_line.scene_builds.camera_cancelled(video)
    return camera_status(camera_jobs.camera_folder(job_id))


def persons_solve(videos):
    """Is the solve there is of these videos a person's? Who asked for it by name; one nobody asked for
    that way is the scene's, and theirs who had it built."""
    if asked := [row for row in request_book.book().open() if row["kind"] == "camera" and row["owner"] in videos]:
        return any(ledger.sender_of(row) == "user" for row in asked)
    return any(build.get("follow") in videos and build.get("by") == "user" for build in job_line.scene_builds.every())


@webapp.app.get("/api/videos/<job_id>/camera")
def show_camera(job_id):
    camera_jobs.camera_job(job_id)
    return camera_status(camera_jobs.camera_folder(job_id))


@webapp.app.get("/api/videos/<job_id>/camera/formats")
def camera_formats(job_id):
    camera_jobs.camera_job(job_id)
    return camera_service.format_list(camera_service.registry())


def camera_label(job_id, filename):
    """(download name, headers) of a file that holds the camera and nobody."""
    try:
        target = motion_docs.job_motion(job_id) if (job_records.find_job(job_id) or {}).get("status") == "complete" else None
    except HTTPException:
        target = None
    found = quality.state(target or motion_docs.camera_only_motion(job_id), version=run_files.MOTION_VERSION, scope="camera")
    return quality.labelled(filename, found), quality.headers(found)


def apply_options(form):
    """The numbers of the apply form. ValueError with a message for the page."""
    def number(key, kind, default):
        raw = (form.get(key) or "").strip()
        try:
            return kind(raw) if raw else default
        except ValueError:
            raise ValueError(f"The value '{raw}' is not valid.") from None
    return number("shot", int, 0), {"at": number("at", int, 1), "frames": number("frames", int, None),
                                    "strength": number("strength", float, 1.), "mirror": form.get("mirror") == "1"}


@webapp.app.post("/api/videos/<job_id>/camera/apply")
@motion_docs.exporting
def apply_camera(job_id):
    """The uploaded .moho file with the move of one shot in it."""
    camera_jobs.camera_job(job_id)
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return {"error": "Choose your .moho file."}, 400
    try:
        shot, options = apply_options(request.form)
        doc = camera_service.load_camera(camera_jobs.camera_folder(job_id))
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / "source.moho", Path(folder) / "result.moho"
            upload.save(source)
            unmeasured = []
            moho_apply.apply_file(doc, shot, source, output, said=unmeasured, **options)
            made = BytesIO(output.read_bytes())
    except camera_service.NotSolved as error:
        return {"error": str(error)}, 409
    except ValueError as error:
        return {"error": str(error)}, 400
    stem = Path(upload.filename).stem or "animation"
    filename, extra = camera_label(job_id, f"{stem}-camera{shot + 1}.moho")
    response = send_file(made, as_attachment=True, download_name=filename, mimetype="application/octet-stream")
    response.headers.update(extra)
    job_records.warn(response, *unmeasured, camera_schema.halved_note(doc),
         scene_store.damage_warning(webapp.SCENES))
    return response


@webapp.app.get("/api/videos/<job_id>/camera/export")
@motion_docs.exporting
def export_camera(job_id):
    name, _media = camera_jobs.camera_job(job_id)
    raw = request.args.get("shot", "")
    if raw and not raw.isdigit():
        return {"error": "The shot number is not valid."}, 400
    shot = int(raw) if raw else None
    formats = readback.checked_cameras(camera_service.registry())
    key = request.args.get("format", "")
    if key not in formats:
        return {"error": f"There is no format '{key}'. Choose one of: {', '.join(formats)}."}, 400
    held = []       # not removed before it is opened for sending
    try:
        path = camera_service.cached_export(camera_jobs.camera_folder(job_id), key, shot, formats, run_files.cache_lock, held=held)
    except camera_service.NotSolved as error:
        return {"error": str(error)}, 409
    except ValueError as error:
        return {"error": str(error)}, 400
    except Exception:
        webapp.app.logger.exception("Camera export %s failed for job %s", key, job_id)
        return {"error": "Exporting the camera file failed."}, 500
    stem = Path(name).stem or "video"
    try:
        filename, extra = camera_label(job_id, f"{stem}-{path.name}")
        response = send_file(path, as_attachment=True, download_name=filename, max_age=0)
    finally:
        for hold in reversed(held):
            hold.__exit__(None, None, None)
    motion_service.trim_exports(webapp.JOBS, run_files.cache_lock, keep=path.parent.parent)
    response.headers.update(extra)
    solved = camera_service.load_camera(camera_jobs.camera_folder(job_id))
    job_records.warn(response, camera_common.unmeasured_note(solved, shot), camera_schema.halved_note(solved),
         scene_store.damage_warning(webapp.SCENES))
    return response


# video cleaning is optional output: clip2rig/clean, docs/clean.md

@webapp.app.delete("/api/videos/<job_id>/clean")
def cancel_clean(job_id):
    camera_jobs.camera_job(job_id)
    if not camera_jobs.cleans.cancel(webapp.JOBS / job_id):
        return {"error": "No clean-up is running."}, 409
    request_book.close_requests("clean", {job_id})
    return camera_jobs.cleans.status(webapp.JOBS / job_id)


@webapp.app.get("/api/videos/<job_id>/clean")
def show_clean(job_id):
    camera_jobs.camera_job(job_id)
    return camera_jobs.cleans.status(webapp.JOBS / job_id)


@webapp.app.post("/api/videos/<job_id>/clean")
def start_clean(job_id):
    camera_jobs.camera_job(job_id)
    if (request.content_length or 0) > 4096:
        return {"error": "The data is too large."}, 413
    payload = request.get_json(silent=True)
    step = payload.get("step") if isinstance(payload, dict) else None
    if step not in clean_service.STEPS:
        return {"error": f"The step must be one of: {', '.join(clean_service.STEPS)}."}, 400
    request_id = request_book.taken_up() or request_book.accept("clean", job_id, request_book.this_request(), "clean")
    try:
        camera_jobs.cleans.start(webapp.JOBS / job_id, webapp.JOBS / job_id / "preview.mp4", step, request_book.Noted(request_id))
    except (clean_service.CleanBusy, clean_service.NothingFound) as error:
        request_book.refused(request_id)
        return {"error": str(error)}, 409
    request_book.replace_stopped(request_id)
    return camera_jobs.cleans.status(webapp.JOBS / job_id), 202


@webapp.app.get("/api/videos/<job_id>/clean/picture")
def clean_picture(job_id):
    camera_jobs.camera_job(job_id)
    path = webapp.JOBS / job_id / clean_service.FOLDER / clean_service.PICTURE
    if not path.is_file():
        abort(404)
    return send_file(path, mimetype="image/jpeg", max_age=0)


@webapp.app.get("/api/videos/<job_id>/clean/video")
def clean_result(job_id):
    name, _media = camera_jobs.camera_job(job_id)
    path = webapp.JOBS / job_id / clean_service.FOLDER / clean_service.VIDEO
    if not path.is_file():
        abort(404)
    return send_file(path, mimetype="video/mp4", conditional=True, max_age=0,
                     as_attachment=request.args.get("download") == "1",
                     download_name=f"{Path(name).stem or 'video'}-sach.mp4")
