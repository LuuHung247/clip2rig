"""The 3D files of a scene or a video for Blender: made in the line of the runs, one child process per step (routes)."""

from collections import deque
from functools import partial
from io import BytesIO
import json
import re
from threading import Lock
import zipfile

from flask import abort, send_file

from clip2rig import card
from clip2rig import scenes as scene_store
from clip2rig import stop
from clip2rig.interchange import quality, quality_run
from clip2rig.pose import fab_reader
from clip2rig.web import webapp, job_line, job_records, motion_docs

NO_FAB = ("3D needs the FAB weights and an NVIDIA graphics card, and one of them is missing here: docs/fab.md says how to get "
          "the weights (non-commercial use only).")
STATES = ("waiting", "running")
# (module, share of the time it begins at, whether it may use the card)
READ, FILM, WRITE = ("tools.motion3d", 0., True), ("tools.motion3d_film", .75, True), ("tools.motion3d_blender", .85, False)
SECONDS = 4 * 3600      # a child that stands still ends
runs = {}               # folder: what view() shows, with its ticket
asking = Lock()         # two requests at once make one run


def target_of(kind, item_id):
    """{"folder", "name", "jobs": {P1: job}, "people": {P1: name}} of a scene or a video that is tracked."""
    if kind == "scenes":
        scene = scene_store.load_scene(webapp.SCENES, item_id) or abort(404)
        folder, name = webapp.SCENES / f"{item_id}.motion3d", scene["name"]
        members = [(m["id"], m["job"], m["label"]) for m in scene["members"]]
    else:
        label, folder = motion_docs.motion_member(item_id)
        folder, name, members = folder / "motion3d", job_records.get_job(item_id)["name"], [("P1", item_id, label)]
    for _, job, _ in members:
        motion_docs.motion_member(job)
    name = re.sub(r"[^\w-]+", "-", re.sub(r"\.\w{2,4}$", "", name)).strip("-_") or "film"
    return {"folder": folder, "name": name, "jobs": {who: job for who, job, _ in members},
            "people": {who: label for who, _, label in members}}


def source(target):
    """What the files are made from, as it is now."""
    stat = lambda path: path.stat().st_mtime_ns if path.is_file() else None
    return [target["name"], target["people"], {job: [stat(webapp.JOBS / job / name) for name in ("rig.json", "camera.json")]
                               for job in target["jobs"].values()}]


def view(target):
    run = runs.get(target["folder"])
    if run is None or run["state"] == "done" and run["source"] != source(target):
        return {"state": "none"}
    place = {"place": 1, "behind": job_line.behind()} if run["state"] == "waiting" else {}
    return {**{key: run[key] for key in ("state", "progress", "detail", "error")}, **place, "name": target["name"],
            "video": next(iter(target["jobs"].values()))}


def step(target, run, which, args, until):
    """One child process; its last line is the reason when it fails."""
    module, begin, on_card = which
    tail = deque(maxlen=20)

    def said(ratio, detail):
        run.update(progress=begin + ratio * (until - begin), detail=detail)

    if on_card:
        said(0, "waiting for the graphics card")
        with card.telling(lambda text: said(0, text or "")):
            card.wait("fab" if which is READ else "gravity")
        said(0, "loading the models")
    if quality_run.run_child(module, args, said, SECONDS, stop=run["ticket"], card=on_card, tail=tail):
        raise quality.QualityError(next((line.strip() for line in reversed(tail) if line.strip()), f"{module} failed"))


def film_is_new(raw, jobs):
    """The evidence of the film was made after these readings and the camera solves."""
    film = raw / "film.npz"
    older = [*(raw / f"{who}.npz" for who in jobs), *(webapp.JOBS / job / "camera.json" for job in jobs.values())]
    return film.is_file() and all(path.stat().st_mtime_ns < film.stat().st_mtime_ns for path in older if path.is_file())


def make(target, run):
    """In the line of the runs, so that nothing else of ours is on the card. A run cut off leaves its readings:
    the next one goes on from them."""
    raw, out = target["folder"] / "raw", target["folder"] / "out"
    run.update(state="running", source=source(target))
    try:
        with job_line.occupied("reading in 3D", next(iter(target["jobs"].values()))), stop.watching(run["ticket"]):
            step(target, run, READ, ["read", f"--raw={raw}", "--jobs=" + ",".join(
                f"{who}={job}" for who, job in target["jobs"].items())], FILM[1])
            if not film_is_new(raw, target["jobs"]):
                step(target, run, FILM, [f"--raw={raw}"], WRITE[1])
            for left in out.glob("*"):
                left.unlink()
            step(target, run, WRITE, [f"--raw={raw}", f"--name={target['name']}", f"--out={out}",
                                      f"--people={json.dumps(target['people'])}"], 1)
        run.update(state="done", progress=1, detail="")
    except (quality.Stopped, stop.Stopped):
        run.update(state="error", error="The 3D run was called off.")
    except (Exception, card.CardBusy) as error:
        webapp.app.logger.warning("3D of %s failed: %s", target["name"], error)
        run.update(state="error", error=str(error))


def show(kind, item_id):
    return view(target_of(kind, item_id))


def begin(kind, item_id):
    target = target_of(kind, item_id)
    if not fab_reader.available():
        return {"error": NO_FAB}, 409
    with asking:
        run = runs.get(target["folder"])
        new = run is None or run["state"] not in STATES
        if new:
            run = runs[target["folder"]] = {"state": "waiting", "progress": 0, "detail": "", "error": None, "source": None,
                                            "ticket": stop.Ticket()}
    if new:
        job_line.executor.submit(make, target, run)
    return view(target), 202


def call_off(kind, item_id):
    run = runs.get(target_of(kind, item_id)["folder"])
    if run and run["state"] in STATES:
        run["ticket"].set()
    return {"cancelled": bool(run)}


def files(kind, item_id):
    target = target_of(kind, item_id)
    if view(target)["state"] != "done":
        abort(409, description="The 3D files are not made yet.")
    packed = BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((target["folder"] / "out").iterdir()):
            archive.write(path, path.name)
    packed.seek(0)
    return send_file(packed, mimetype="application/zip", as_attachment=True, download_name=f"{target['name']}-3d.zip")


for _kind in ("scenes", "videos"):
    for _method, _tail, _run in (("GET", "", show), ("POST", "", begin), ("DELETE", "", call_off), ("GET", "/files", files)):
        webapp.app.add_url_rule(f"/api/{_kind}/<item_id>/motion3d{_tail}", f"{_kind}_motion3d_{_run.__name__}",
                                partial(_run, _kind), methods=[_method])
