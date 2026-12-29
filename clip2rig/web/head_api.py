"""Head size of a video (routes)."""

import math
import shutil

from flask import abort, request

from clip2rig.pose import head_mark, head_sheet
from clip2rig.web import webapp, job_records, request_book, anchor_rules, run_files, check_runs


def head_job(job_id):
    job = job_records.get_job(job_id)
    if job["status"] != "complete" or not (job_records.location(job) / "rig.json").is_file():
        abort(409, description="The video must be tracked before choosing the head size.")
    return job, job_records.location(job)


def head_view(folder):
    store = head_mark.load(folder)
    return {"marks": store["marks"], "used": [mark["id"] for mark in head_mark.in_use(store["marks"])],
            "undo": len(store["history"]), **({"note": store["dropped"]} if "dropped" in store else {})}


# limits of a radius: share of picture height, and factor from the automatic one
HEAD_OF_PICTURE, HEAD_OF_AUTOMATIC = .75, 5.


class HeadlessFrame(ValueError):
    """No head to mark on this frame; `frame` is the nearest one with one."""

    def __init__(self, message, frame):
        super().__init__(message)
        self.frame = frame


def head_range(height, automatic):
    """[smallest, largest] radius a mark may have, in the tenths the page sends."""
    low, high = 2., HEAD_OF_PICTURE * height
    if automatic and automatic > 0:
        low, high = max(low, automatic / HEAD_OF_AUTOMATIC), min(high, automatic * HEAD_OF_AUTOMATIC)
    low = math.ceil(low * 10) / 10
    return [low, max(math.floor(high * 10) / 10, low)]


def head_mark_allowed(job, folder, frame, radius):
    """The cuts of the video, if this frame can take a mark of this radius."""
    count, height = job["media"]["frameCount"], job["media"]["height"]
    if type(frame) is not int or not 0 <= frame < count:
        raise ValueError(f"frame must be a whole number from 0 to {count - 1}.")
    served = run_files.head_motion(job_records.shown_folder(job), said=[])
    frames = served["frames"]
    if not head_mark.markable(frames[frame]):
        usable = [i for i, one in enumerate(frames) if head_mark.markable(one)]
        if not usable:
            raise ValueError("No frame of this video has a measurable head.")
        near = min(usable, key=lambda i: (abs(i - frame), i))
        raise HeadlessFrame(f"No head can be measured on frame {frame} (absent or only guessed). The nearest frame with a head: {near}.", near)
    low, high = head_range(height, frames[frame].get("headRadius"))
    if type(radius) not in (int, float) or not low <= radius <= high:
        raise ValueError(f"The radius must be {low:g} to {high:g} pixels on this frame (video height {height}).")
    return served.get("cuts", ())


def head_change(job, folder, store, payload, by):
    """The store after what this request asks; ValueError when it asks nothing possible."""
    if payload.get("undo") is True:
        return head_mark.undo(store, by)
    if payload.get("clear") is True:
        return head_mark.clear(store, by)
    if "remove" in payload:
        return head_mark.remove(store, payload["remove"], by)
    frame, radius, centre = payload.get("frame"), payload.get("radius"), payload.get("centre")
    number = lambda value: type(value) in (int, float) and abs(value) < 1e6
    if centre is not None and not (isinstance(centre, list) and len(centre) == 2 and all(map(number, centre))):
        raise ValueError("centre is [x, y] in video pixels.")
    cuts = head_mark_allowed(job, folder, frame, radius)
    return head_mark.put(store, frame, float(radius), by, centre, payload.get("everywhere") is True, cuts)


def head_shots(job, marks, frame=None):
    """What the marks do beyond their own shots, numbers from 1: "following"
    {"ratio", "shots"} of the mark that says everywhere; with a frame, the
    automatic radius there and the shots a new "everywhere" mark would reach."""
    served = run_files.head_motion(job_records.shown_folder(job), said=[])
    frames = served["frames"]
    shot = head_mark.shots(len(frames), served.get("cuts", ()))
    present = sorted({int(number) for number, one in zip(shot, frames) if one.get("available", True)})
    found = head_mark.sources(served, marks)
    own = {int(shot[mark["frame"]]): mark for mark in head_mark.in_use(marks) if 0 <= mark["frame"] < len(frames)}
    reached = [number for number in present if found[number] and number not in own]
    ratio = None
    if reached and (seen := frames[found[reached[0]]["frame"]].get("headRadius")):
        ratio = found[reached[0]]["radius"] / seen
    said = {"following": {"ratio": ratio, "shots": [number + 1 for number in reached] if ratio else []},
            "marked": [number + 1 for number in sorted(own)]}
    if frame is not None and 0 <= frame < len(frames):
        said["automatic"] = frames[frame].get("headRadius")
        said["range"] = head_range(job["media"]["height"], said["automatic"])
        said["others"] = [number + 1 for number in present if number != shot[frame] and number not in own]
        said["own"] = own.get(int(shot[frame]))
    return said


@webapp.app.get("/api/videos/<job_id>/head-size")
def show_head_size(job_id):
    """?frame=N adds what a new mark of that frame would be read against."""
    job, folder = head_job(job_id)
    view = head_view(folder)
    frame = request.args.get("frame", type=int)
    return {**view, **head_shots(job, view["marks"], frame)}


@webapp.app.post("/api/videos/<job_id>/head-size")
def change_head_size(job_id):
    """{"frame", "radius", "centre"?, "everywhere"?} says how large the head is in
    the shot of that frame (everywhere: true scales the shots without a mark by
    the same ratio), {"remove": id} takes a mark away, {"clear": true} all
    of them, {"undo": true} brings back the marks before the last change; each
    with "by". No tracking is run again."""
    payload = request.get_json(silent=True) if (request.content_length or 0) <= 4096 else None
    if not isinstance(payload, dict):
        return webapp.NOT_AN_OBJECT
    if refused := anchor_rules.old_page(payload) or anchor_rules.bad_by(payload):
        return refused
    by = payload.get("by") or "agent"
    payload = {**payload, "by": by}
    job, folder = head_job(job_id)
    request_id = request_book.taken_up() or request_book.accept("head-size", job_id, {"path": request.path, "payload": payload})
    with run_files.head_writing:
        store = head_mark.load(folder)
        before = store["marks"]
        if request_id not in store["requests"]:
            try:
                changed = head_change(job, folder, store, payload, by)
            except ValueError as error:
                request_book.book().forget(request_id)
                return {"error": str(error), **({"frame": error.frame} if isinstance(error, HeadlessFrame) else {})}, \
                    403 if isinstance(error, head_mark.Refused) else 400
            head_mark.save(folder, head_mark.noted(head_mark.bound(changed, run_files.tracked_by(job)), request_id))
    request_book.book().done(request_id)
    sized = head_mark.key(head_mark.load(folder)["marks"])
    for old in (folder / run_files.MOTION_VERSION).glob("head-*"):
        if old.name != f"head-{sized}":
            shutil.rmtree(old, ignore_errors=True)
    check_runs.check_outputs(job_id)
    view = head_view(folder)
    said = head_shots(job, view["marks"])
    if before:
        held = head_shots(job, before)["following"]["shots"]
        said["lost"] = sorted(set(held) - set(said["following"]["shots"]) - set(said["marked"]))
    return {**view, **said}


def head_shown(job_id):
    """The frames to judge the head size by, and their pictures."""
    job, _folder = head_job(job_id)
    return head_sheet.shots(run_files.head_motion(job_records.shown_folder(job)), job_records.location(job) / "preview.mp4")


@webapp.app.get("/api/videos/<job_id>/head-size/sheet")
def head_size_sheet(job_id):
    found, _pictures = head_shown(job_id)
    return {"shots": found, "picture": f"/api/videos/{job_id}/head-size/sheet.jpg", **head_view(head_job(job_id)[1])}


@webapp.app.get("/api/videos/<job_id>/head-size/sheet.jpg")
def head_size_picture(job_id):
    found, pictures = head_shown(job_id)
    if not found:
        abort(404)
    return job_records.jpeg_response(head_sheet.sheet(found, pictures))
