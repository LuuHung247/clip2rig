"""What a page or an agent is told about a video."""

import time

from flask import send_file

from clip2rig import product_list
from clip2rig import reading
from clip2rig.pose import head_mark
from clip2rig.stages import snapshot
from clip2rig.pose import corrections
from clip2rig.outputs import catalog
from clip2rig import scenes as scene_store
from clip2rig.pipeline import ROOT
from clip2rig.web import webapp, job_records, job_line, request_book


listed = product_list.Listing()


def picture_query(job):
    """Another address when the frames can be others, so that the page loads them."""
    media, preview = job.get("media") or {}, job.get("preview") or {}
    changeable = media.get("cadence") or media.get("filmRate")
    return f"?v={str(preview.get('sha256'))[:8]}" if changeable else ""


def offered(job):
    """The choice of frame rate, only while it can be made."""
    media = job.get("media") or {}
    if "filmRate" not in media and "cadence" not in media:
        return {}
    if job_records.rate_open(job):
        return {"rateOpen": True}
    return {"media": {key: value for key, value in media.items() if key != "filmRate"}}


def job_notes(folder):
    """What a job's answer says of the files beside its rig."""
    puppet, note = (folder / job_records.PUPPET_FILE).is_file(), None
    if (folder / head_mark.FILE).is_file():
        try:
            note = head_mark.load(folder).get("dropped")
        except reading.Unreadable:      # the list still answers; what reads the marks to decide refuses
            pass
    try:
        aside = not puppet and any((folder / "replaced" / name / job_records.PUPPET_FILE).is_file()
                                   for name in reading.names(folder / "replaced"))
    except reading.Unreadable:
        aside = False
    return {"puppet": puppet, "setAside": aside, "headNote": note}


def info_for(job, absent=None, stopped=None, notes=None):
    """What every answer about a job says of it. A list reads these once: absent: said_absent(),
    stopped: the job's rows of the requests that stopped, notes: job_notes() of its folder."""
    absent = said_absent() if absent is None else absent
    stopped = request_book.book().stopped(job["id"]) if stopped is None else stopped
    notes = job_notes(job_records.location(job)) if notes is None else notes
    base = "/api/videos/" + job["id"]
    stale = job_records.out_of_date(job)
    # no movie while its rig shows somebody else's frames
    extra = {"puppetUrl": base + "/puppet"} if notes["puppet"] and not stale else {}
    if notes["setAside"]:
        extra["puppetSetAside"] = True
    if stale:
        extra["outOfDate"] = stale
        if notes["puppet"]:
            extra["puppetHidden"] = True
    if job.get("status") == "running" and (place := job_line.places().get(job["id"])):
        extra.update(queuePlace=place, queueBehind=job_line.behind())
    if waiting := [request_book.stopped_view(row, job) for row in stopped]:
        extra["stopped"] = waiting
    if frames := job.get("pointsSetAside"):
        extra["pointsNote"] = (f"The joint points a person placed on frame {', '.join(map(str, frames))} (counted from 0) were set "
                               "aside by the new run, because it reads the skeleton again there. Place them again if needed.")
    if notes["headNote"]:
        extra["headSizeNote"] = notes["headNote"]
    if job.get("unfinished"):
        extra["sceneWarning"] = job["unfinished"]
    return {**job, "anchorsVersion": request_book.version_of(job),
            "stages": snapshot(job.get("stages")),
            "videoUrl": base + "/video" + picture_query(job),
            "rigUrl": base + "/rig", "mohoUrl": base + "/moho", **absent.get(job["id"], {}), **extra, **offered(job)}


@webapp.app.get("/")
def index():
    return send_file(ROOT / "ui" / "dist" / "index.html")


@webapp.app.get("/api/health")
def health():
    return {"status": "ok"}


def job_names():
    looked = product_list.seen(webapp.JOBS)
    return [folder.name for folder in webapp.JOBS.iterdir()], looked


def job_files(folder):
    """What the list reads of one entry of the job folder, and the stamps of what it read."""
    looked = product_list.seen(folder)
    if not folder.is_dir():
        return None, looked
    meta, preview = folder / "meta.json", folder / "preview.mp4"
    head, replaced, cache = folder / head_mark.FILE, folder / "replaced", folder / "cache"
    looked += product_list.seen(meta, preview)
    # stamped before reading: a new file changes the folder, a rewrite only its own stamp
    if head.is_file():
        looked += product_list.seen(head)
    if replaced.is_dir():
        looked += product_list.seen(replaced)       # before its folders are asked for
        try:
            looked += product_list.seen(*(replaced / name for name in reading.names(replaced)))
        except reading.Unreadable:
            pass        # counted: nothing of this pass is kept
    cached = product_list.seen(cache)
    removed = (folder / catalog.MARK).is_file()
    saved = None if removed else job_records.disk_job(folder.name, wait=False)
    # restore_main: an anchor of one point and no box gets its mark from the video's cache
    if saved and any(len(a.get("points") or ()) == 1 and not {"box", "confirmed"} & a.keys()
                     for a in saved["subjectAnchors"]):
        looked += cached
    return {"removed": removed, "saved": saved, "notes": job_notes(folder)}, looked


@webapp.app.get("/api/products")
def list_products():
    items, found, absent, stopped = {}, {}, said_absent(), {}
    for row in request_book.book().stopped():
        stopped.setdefault(row["owner"], []).append(row)
    names = listed.names.get(str(webapp.JOBS), job_names)
    for name in names:
        folder = webapp.JOBS / name
        files = listed.files.get(str(folder), lambda: job_files(folder))
        if files is None:
            continue
        found[name] = files
        if saved := files["saved"]:
            info = info_for(saved, absent, stopped.get(name, []), files["notes"])
            items[saved["id"]] = (saved.get("createdAt", 0), info)
    listed.files.only({str(webapp.JOBS / name) for name in names})
    with job_records.lock:
        for job_id, job in job_records.jobs.items():
            # unfinished jobs too, so a reloaded page can keep watching them
            files = found.get(job_id)
            if job.get("status") in ("complete", "ready", "preparing", "running") \
                    and not (files["removed"] if files else (webapp.JOBS / job_id / catalog.MARK).is_file()):
                info = info_for(job, absent, stopped.get(job_id, []), files and files["notes"])
                items[job_id] = (job.get("createdAt", time.time()), info)
    ordered = [entry for _ts, entry in sorted(items.values(), key=lambda pair: pair[0], reverse=True)]
    return {"products": ordered}


def corrections_store(job):
    """The corrections of a video, None when it has none or they cannot be read. The counts made of it are of
    the joints placed, hidden or guessed: one only marked "ok" is not a corrected joint."""
    folder = job_records.location(job)
    if not job.get("jointHints") and not (folder / corrections.FILE).is_file():
        return None
    try:
        return corrections.load(folder, job.get("jointHints", ()))
    except (OSError, ValueError):
        webapp.app.logger.warning("Cannot read the corrections of job %s", job["id"], exc_info=True)
        return None


def corrected_by(job):
    """(joints an agent, joints a person or an unknown writer) placed, hid or guessed on this video by hand."""
    store = corrections_store(job)
    placed = corrections.placed(store["points"]) if store else []
    agents = sum(point in store.get("agent", ()) for point in placed)
    return agents, len(placed) - agents


def corrected_points(job):
    return sum(corrected_by(job))


def set_aside_view(job):
    """What the run that made the last reading set aside, while nothing was corrected since: how many
    joints and whose, the step an undo names, and whether the undo can put them back."""
    store = corrections_store(job)
    step = store and corrections.aside_step(store)
    if not step:
        return None
    try:
        version = corrections.version(job_records.location(job), store)
    except OSError:
        return None
    return {**step["aside"], "joints": sum(step["aside"].values()), "step": step["id"],
            "by": "agent" if step.get("by") == "agent" else "user", "version": version,
            "restorable": step.get("reading", store["reading"]) == store["reading"]}


def corrected_joints(members):
    """{"correctedJoints": whose hand-corrected joints a new run would set aside, or the last one did}, empty
    when nobody's. members: [(member of a scene or None, job)]."""
    found = []
    for member, job in members:
        agent, person = corrected_by(job)
        taken = None if agent or person else set_aside_view(job)
        if agent or person or taken:
            found.append({**({"member": member["id"], "label": member["label"]} if member else {}), "job": job["id"],
                          "joints": agent + person, "agent": agent, "person": person,
                          **({"setAside": taken} if taken else {})})
    return {"correctedJoints": found} if found else {}


def said_absent():
    """{job: {"notHere": [[start, end]], "agentNotHere": [...]}}: the shots the cast
    answers say a job's person is not in, by a person and by an agent. For what is shown: read
    again only when a scene or an answer has changed, and without what cannot be read. A
    decision reads the files itself (person_word_about, pointing.person_absent)."""
    return listed.absent.get(str(webapp.SCENES), read_absent)


def read_absent():
    looked = product_list.seen(webapp.SCENES)      # a scene, or its mark of removal, added or gone
    found, scenes = {}, []
    try:
        for name in reading.names(webapp.SCENES):
            if name.endswith(".json"):
                looked += product_list.seen(webapp.SCENES / name, webapp.SCENES / f"{name[:-5]}.cast" / "not-here.json")
        scenes = scene_store.list_scenes(webapp.SCENES)
    except reading.Unreadable:
        pass        # counted: nothing of this pass is kept
    for scene in scenes:
        try:
            stored = reading.answers(webapp.SCENES / f"{scene['id']}.cast" / "not-here.json", {})
        except reading.Unreadable:
            continue
        for job_id in {member["job"] for member in scene["members"]}:
            for start, end, *who in stored.get(job_id, []):
                key = "agentNotHere" if who == ["agent"] else "notHere"
                found.setdefault(job_id, {}).setdefault(key, []).append([start, end])
    return {job_id: {key: sorted(shots) for key, shots in kinds.items()} for job_id, kinds in found.items()}, looked


def with_damage(info):
    """Job info, with what a broken scene file means."""
    warning = " ".join(filter(None, (info.get("sceneWarning"), scene_store.damage_warning(webapp.SCENES))))
    return {**info, "sceneWarning": warning} if warning else info
