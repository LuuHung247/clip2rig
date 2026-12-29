"""Scenes of several videos (routes)."""

from functools import partial

from flask import abort, request

from clip2rig import single_flight
from clip2rig import scene_guard
from clip2rig import cast_history
from clip2rig.pose import head_mark, head_point
from clip2rig.interchange import place, quality
from clip2rig.interchange import service as motion_service
from clip2rig.motion.motion_filter import DEFAULT_SMOOTH
from clip2rig.tracking import point_pictures, pointing
from clip2rig import scenes as scene_store
from clip2rig.tracking import cast
from clip2rig.pipeline import served_motion
from clip2rig.web import (
    webapp, job_records, request_book, job_views, anchor_rules, run_files, camera_jobs, motion_docs,
    check_runs, cast_scanning, job_runs, question_api, products_api,
)


def source_key(scene):
    """What tells that two scenes show the same video: the same upload gives the
    same preview (frames, size and bytes)."""
    preview = webapp.JOBS / scene["members"][0]["job"] / "preview.mp4"
    job = job_records.find_job(scene["members"][0]["job"], wait=False)
    if job is None or not preview.is_file():
        return scene["id"]
    media = job.get("media") or {}
    return media.get("frameCount"), media.get("width"), media.get("height"), preview.stat().st_size


def scene_badge(scene, entry):
    """Verdicts of the scene's default export: everything, and the rig alone. A
    scene that was never checked costs nothing here, and no document is built
    here: the verdicts are those the list of products keeps (entry: the scene in
    it), "reading" while they are being worked out."""
    solved = motion_service.has_camera(camera_jobs.camera_folder(scene["members"][0]["job"]))
    badge = {"verdict": quality.UNCHECKED, "rigVerdict": quality.UNCHECKED, "cameraSolved": solved}
    store = webapp.SCENES / f"{scene['id']}.quality" / "all"
    job = check_runs.checks.status(str(store))
    checking = {"checking": "waiting" if job["waiting"] else "running"} if job.get("state") == "running" else {}
    checked = quality.has_reports(store)
    kept, reading = None, False
    if checked and entry:
        known = products_api.products.summaries.of(entry)
        kept, reading = known.get("badge"), known["updating"]
    if kept and not reading:
        badge = {**badge, **kept}
    if badge["verdict"] == quality.UNCHECKED:
        previous = quality.previous(store, "all")
        badge = {**badge, **checking, **({"previous": previous} if previous else {}),
                 **({"reading": True} if reading else {})}
    return badge


@webapp.app.get("/api/scenes")
def list_scene_route():
    seen, listed = set(), []
    entries = {entry["id"]: entry for entry in products_api.products.catalog.entries() if entry["kind"] == "scene"}
    for scene in scene_store.list_scenes(webapp.SCENES):     # newest first
        key = source_key(scene)
        listed.append({**scene, **scene_badge(scene, entries.get(scene["id"])), "older": key in seen})
        seen.add(key)
    return {"scenes": listed, "broken": scene_store.broken_files(webapp.SCENES)}


@webapp.app.post("/api/scenes")
def create_scene_route():
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return webapp.NOT_AN_OBJECT
    if refused := anchor_rules.bad_by(payload):
        return refused
    try:
        marks = declared_marks(payload)
        scene = scene_store.create_scene(webapp.SCENES, payload.get("name"), payload.get("members"), job_records.find_job,
                                         by=payload.get("by"))
    except scene_guard.Theirs as error:
        return {"error": str(error)}, 409
    except (scene_store.SceneError, ValueError) as error:
        return {"error": str(error)}, 400
    keep_marks(marks)
    check_runs.check_scene(scene["id"])
    cast_scanning.fill_shown_later(scene["members"][0]["job"])
    if job_runs.cast_after_tracking:
        for member in scene["members"][:1]:
            cast_scanning.scan_after_tracking(member["job"])
    return scene_store.scene_view(scene, job_views.info_for, job_records.find_job), 201


@webapp.app.get("/api/scenes/<scene_id>")
def get_scene_route(scene_id):
    scene = scene_store.load_scene(webapp.SCENES, scene_id)
    if scene is None:
        abort(404)
    view = scene_store.scene_view(scene, job_views.info_for, job_records.find_job)
    folder = webapp.SCENES / f"{scene_id}.cast"
    if (record := pointing.read(folder))["entries"]:
        deck = cast.Cast(webapp.SCENES, webapp.JOBS, scene_id, job_records.find_job)
        if asked := question_api.question_list(record, deck.members):
            view["questions"] = asked
        who = {job["id"]: member for member, job in deck.members}
        if waiting := [{"member": who[e["job"]]["id"], "label": who[e["job"]]["label"], "frames": e["span"]}
                       for e in record["entries"]
                       if e["by"] == "user" and e["state"] == "pending" and e["job"] in who]:
            view["waitingAnswers"] = waiting
        if record.get("cuts") and (unseen := pointing.unchecked(record)):
            view["toCheck"] = list(unseen)
    jobs_of = [(member, job_records.find_job(member["job"])) for member in scene["members"]]
    if stale := question_api.stale_members([(member, job) for member, job in jobs_of if job]):
        view["stale"] = stale
    if scene["members"] and (camera := question_api.stale_camera(scene["members"][0]["job"])):
        view["staleCamera"] = camera
    deck = cast_scanning.cast_of(scene["id"]) if any(request_book.book().stopped(m["job"]) for m in scene["members"]) else None
    told = [(pick["job"], pick["frame"]) for pick in question_api.failed_picks(deck, scene["id"])] if deck else []
    picked = [(entry["job"], entry.get("frame")) for entry in cast_history.read(folder)
              if entry["kind"] in ("pick", "hand")]
    if left := request_book.left_runs(scene["members"], told, picked):
        view["stopped"] = left
    return view


@webapp.app.put("/api/scenes/<scene_id>")
def change_scene_route(scene_id):
    scene = scene_store.load_scene(webapp.SCENES, scene_id)
    if scene is None:
        abort(404)
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return webapp.NOT_AN_OBJECT
    if refused := anchor_rules.old_page(payload) or anchor_rules.bad_by(payload):
        return refused
    by, members = payload.get("by") or "agent", payload.get("members")
    try:
        marks = declared_marks(payload)
        with cast.lock(webapp.SCENES / f"{scene_id}.cast"):     # not between an answer and its run
            scene = scene_store.load_scene(webapp.SCENES, scene_id)
            if by != "user" and isinstance(members, list):
                if reason := scene_guard.refusal(scene, members, cast_scanning.job_to_decide_on, anchor_rules.person_word_about):
                    return {"error": reason}, 403
            scene = scene_store.change_members(webapp.SCENES, scene, members, job_records.find_job, by)
            keep_marks(marks)
    except scene_guard.Theirs as error:
        return {"error": str(error)}, 409
    except (scene_store.SceneError, ValueError) as error:
        return {"error": str(error)}, 400
    check_runs.check_scene(scene_id)
    return scene_store.scene_view(scene, job_views.info_for, job_records.find_job)


def declared_marks(payload):
    """[(job, anchors)] of the members of a scene request that say who they are
    before being tracked: "marks": [{"frame", "box"}]. ValueError for marks that
    cannot be read, or on a job already tracked (track it again for that)."""
    by = payload.get("by")
    if by not in (None, *anchor_rules.CONFIRMERS):
        raise ValueError("by is \"user\" or \"agent\".")
    found = []
    members = payload.get("members")
    for member in members if isinstance(members, list) else ():
        marks = member.get("marks") if isinstance(member, dict) else None
        if marks is None or not isinstance(member.get("job"), str):
            continue
        job = job_records.find_job(member["job"])
        if job is None or job.get("status") != "ready":
            raise ValueError("\"marks\" is only for a job that is uploaded and not tracked.")
        # the frame numbers of the marks count one rate: say which, while there is another
        if request_book.counted_rate(job) and (job["media"].get("rateGeneration") or job_records.rate_open(job)) \
                and payload.get("fps") != job["media"]["fps"]:
            raise ValueError("This video's frame count can still change: send \"fps\" exactly as the video has it now.")
        if not isinstance(marks, list) or not 1 <= len(marks) <= point_pictures.MARKS:
            raise ValueError(f"Each character takes 1 to {point_pictures.MARKS} marks.")
        anchors = []
        for mark in marks:
            box = mark.get("box") if isinstance(mark, dict) else None
            if not isinstance(box, list) or len(box) != 4 or any(type(v) not in (int, float) for v in box):
                raise ValueError("Each mark is {\"frame\", \"box\": [x1, y1, x2, y2]}.")
            anchors.append({"frame": mark.get("frame"), "box": box,
                            "points": [[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]],
                            **({} if by == "user" else {"confirmed": "agent"})})
        anchor_rules.subject_marks(anchors, job["media"])
        if by != "user" and (why := anchor_rules.waits_for_a_person(job, {"anchors": anchors})):
            raise scene_guard.Theirs(why)
        found.append((member["job"], anchors))
    return found


def keep_marks(marks):
    """Write the declared marks on their jobs, beside any stored anchor."""
    for job_id, anchors in marks:
        found = job_records.find_job(job_id)
        with job_records.lock:
            job = job_records.remember(job_records.jobs.get(job_id, found))
            stored = {a["frame"]: a for a in job.get("subjectAnchors") or []}
            job["subjectAnchors"] = sorted({**{a["frame"]: a for a in anchors}, **stored}.values(),
                                           key=lambda a: a["frame"])
            job_records.save_meta(job)


@webapp.app.get("/api/scenes/<scene_id>/members/<person>/<any(rig, moho):kind>")
@motion_docs.exporting
def scene_member_file(scene_id, person, kind):
    scene = scene_store.load_scene(webapp.SCENES, scene_id)
    member = next((m for m in scene["members"] if m["id"] == person), None) if scene else None
    if member is None:
        abort(404)
    job = job_records.get_job(member["job"])
    if job["status"] != "complete":
        abort(404)
    return run_files.send_rig(job, motion_docs.owned_folders(scene)[person], kind, lambda: motion_docs.scene_motion(scene_id, person))


def rig_coverage(path):
    """The figures of scene_coverage for one rig.json."""
    data = served_motion(head_point.read_raw(path), DEFAULT_SMOOTH)
    shown = place.visible_frames(data)
    return {"frames": len(shown), "visible_ratio": round(float(shown.sum()) / max(1, len(shown)), 3),
            "held_by_other": sum(bool(f.get("heldByOther")) for f in data["frames"])}


@webapp.app.get("/api/scenes/<scene_id>/coverage")
def scene_coverage(scene_id):
    """How much of the video each member is drawn in, by the one rule of web, film and exports. A job's own
    report also counts the frames the scene gives to another member."""
    scene = scene_store.load_scene(webapp.SCENES, scene_id)
    if scene is None:
        abort(404)
    owned, members = motion_docs.owned_folders(scene), []
    for member in scene["members"]:
        if job_records.get_job(member["job"])["status"] != "complete":      # being tracked again: no figure yet
            members.append({"id": member["id"]})
            continue
        folder = owned[member["id"]]
        files = [folder / "rig.json", folder / head_mark.FILE]
        stamps = tuple((p.stat().st_mtime_ns, p.stat().st_size) for p in files if p.is_file())
        # The cleanup of a long rig takes seconds, and a reload or a second viewer asks while it runs.
        figures = single_flight.join(("coverage", str(folder), stamps), partial(rig_coverage, files[0]))
        members.append({"id": member["id"], **figures})
    return {"members": members}
