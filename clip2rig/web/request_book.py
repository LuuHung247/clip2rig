"""Requests accepted and not finished, as the ledger on disk keeps them."""

import hashlib
import json
import time

from flask import request

from clip2rig import ledger
from clip2rig.tracking import pending
from clip2rig.job_cache import PERSON, trust
from clip2rig.web import webapp, job_records, job_line


POINTS_KEPT = 200     # numbers of point requests a job remembers as done


def applied(job):
    """The result about to be saved is that of the request under way: its number goes into meta with it."""
    if number := job.get("applying"):
        for name in ("appliedPoints",) if job.get("applyingPoints") else ("appliedSeq", "appliedPoints"):
            job[name] = max(job.get(name) or 0, number)
        if job.get("applyingPerson"):      # a person's is replaced only by a person's: theirs are counted apart
            if job.get("applyingPoints"):
                gave = set(job.get("applyingGave") or ())
                points_done(job, [number, *(row["seq"] for row in persons_points(job, number)
                                            if gave & set(row["body"]["gave"]))])
                if left := sorted(set(job.get("pointsSetAside", ())) - gave):
                    job["pointsSetAside"] = left
                else:
                    job.pop("pointsSetAside", None)
            else:
                job["appliedPersonSeq"] = max(job.get("appliedPersonSeq") or 0, number)


def persons_points(job, before):
    """A person's stopped joint points of job, accepted before this request."""
    return [row for row in book().stopped(job["id"])
            if row["owner"] == job["id"] and row["seq"] < before and ledger.points_only(row)
            and pending.persons(row) and not pending.overtaken(row, job)]


def points_done(job, numbers):
    job["donePersonPoints"] = [*job.get("donePersonPoints", ()), *numbers][-POINTS_KEPT:]


def drawn_frames(folder):
    """[joints of each frame] as the run read them, before corrections; [] when there is no rig."""
    path = folder / "automatic-rig.json"
    try:
        data = json.loads((path if path.is_file() else folder / "rig.json").read_text(encoding="utf-8"))
        return [frame.get("joints") for frame in data["frames"]]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def set_aside_points(job, old, folder):
    """After a person's run: their stopped joint points on frames it tracked again no longer fit the
    skeleton. Those are dropped and said, without blocking; on frames read as before they wait on."""
    if not job.get("applyingPerson") or not (number := job.get("applying")):
        return
    rows, new = persons_points(job, number), drawn_frames(folder)
    again = lambda t: not (0 <= t < len(old) and t < len(new) and old[t] == new[t])      # noqa: E731
    gone = [row for row in rows if any(again(t) for t in row["body"]["gave"])]
    if gone:
        points_done(job, [row["seq"] for row in gone])
        job["pointsSetAside"] = sorted({*job.get("pointsSetAside", ()), *(t for row in gone
                                                                          for t in row["body"]["gave"])})


def overtaken(row, job=None):
    """Newer marks of the same thing are already in the result of this job: one rule for a row left open and a stopped one."""
    if row["kind"] not in ledger.MARKING:
        return False
    job = job or job_records.find_job(row["owner"], wait=False)       # pass it where the lock is held
    return bool(job) and pending.overtaken(row, job)


def stopped_view(row, job=None):
    old = overtaken(row, job)
    return {"id": row["id"], "kind": row["kind"],
            "reason": ledger.OUTDATED if old else row["reason"] + (newer_answer(row) if row["kind"] in ledger.MARKING
                                                                   else ""),
            **({"outdated": True} if old else {}),
            **({"name": row["body"]["name"]} if row["kind"] == "prepare" else {}),
            **(whose_run(row) if row["kind"] in ledger.MARKING and not old else {})}


THEIR_RUN = ("This answer is a person's, so only they can run it again: ask them to press Run again on the page (the product's "
             "stopped request), or to type rigctl.py run-again {job} {id} --person themselves")


def their_run(row):
    return THEIR_RUN.format(job=row["owner"], id=row["id"])


def whose_run(row):
    """Who gave what this stopped run holds, and how it is run again: by the command for an agent's, by
    themselves for a person's."""
    if ledger.sender_of(row) == "user":
        return {"by": "user", "ask": their_run(row)}
    return {"by": "agent", "repeat": f"run-again {row['owner']} {row['id']}"}


def newer_answer(row):
    """What to add to the reason of a stopped answer when another was sent since for a frame of it, else ""."""
    frames = set(row["body"].get("gave") or ())
    later = [new["seq"] for new in book().later(row) if frames & set(new["body"].get("gave") or ())] if frames else []
    if not later:
        return ""
    when = time.strftime("%H:%M:%S %d/%m UTC", time.gmtime(max(later) / 1000))
    return f" A newer answer for the same frame was given afterwards (at {when}): check it before running the old one."


def frames_given(payload, stored):
    """The frames a request says something about: marks it adds, moves or takes away."""
    anchors = payload.get("anchors")
    if not isinstance(anchors, list):
        return [hint.get("frame") for hint in payload.get("jointHints") or () if isinstance(hint, dict)]
    given = {a.get("frame"): a for a in anchors if isinstance(a, dict)}
    before = {a["frame"]: a for a in stored}
    # a request that leaves out every mark the app chose says nothing of those
    keeps_auto = any(before.get(frame, {}).get("auto") for frame in given)
    return sorted({frame for frame, a in given.items() if frame not in before or altered(a, before[frame])}
                  | {frame for frame, a in before.items() if frame not in given and (keeps_auto or not a.get("auto"))})


def left_runs(members, told=(), picked=()):
    """The runs of these members of a scene that were stopped and whose answers wait in their requests. Those
    of a "who is who" answer are told as failed picks, at the (job, frame) in told; an agent's, of a pick in
    picked, that is no longer listed there has been answered another way."""
    def said_elsewhere(row):
        if not row["body"].get("answer"):
            return False
        frames = {(row["owner"], frame) for frame in row["body"].get("gave") or ()}
        return bool(frames & set(told if ledger.sender_of(row) == "user" else picked))

    return [{"name": m["label"], "job": m["job"], **stopped_view(row)}
            for m in members for row in book().stopped(m["job"])
            if row["kind"] in ledger.MARKING and not overtaken(row) and not said_elsewhere(row)]


def stopped_uploads():
    """Uploads that could not be prepared: they are no product yet, so the list shows them by themselves."""
    return [stopped_view(row) for row in book().stopped() if row["kind"] == "prepare"]


def book():
    """The accepted requests (clip2rig/ledger.py), kept beside the job folders."""
    return ledger.Ledger(webapp.JOBS)


def anchors_version(anchors, opponents=(), rate=None):
    """The anchors a client has read, both people's: it sends this back with its own lists."""
    places, theirs = (sorted(([a.get("frame"), a.get("points"), a.get("box")] for a in marks), key=lambda a: a[0])
                      for marks in (anchors, opponents))
    # without the other person it is the version pages and tools already hold
    read = [places, theirs] if theirs else places
    # a frame number means a moment only at one frame rate
    return hashlib.sha256(json.dumps([read, {"rate": rate}] if rate else read).encode()).hexdigest()[:12]


def counted_rate(job):
    """What the frame numbers of a video count, where its rate can ever have been a choice; else None."""
    media = job.get("media") or {}
    if any(key in media for key in ("filmRate", "cadence", "rateGeneration")):
        return [media.get("fps"), media.get("rateGeneration", 0)]
    return None


def version_of(job):
    return anchors_version(job.get("subjectAnchors") or [], job.get("opponentAnchors") or [], counted_rate(job))


def mark_name(anchor):
    return f'{anchor["frame"] + 1} (tool: {anchor["frame"]})'


def altered(anchor, old):
    return any(anchor.get(key) != old.get(key) for key in ("points", "box"))


def persons_marks_lost(given, stored):
    """The names of a person's stored marks that the given list leaves out or alters."""
    given = {a.get("frame"): a for a in given if isinstance(a, dict)} if isinstance(given, list) else {}
    return [mark_name(old) for old in stored if trust(old) >= PERSON
            and (old["frame"] not in given or altered(given[old["frame"]], old))]


def anchor_conflict(payload, mode, stored, opponents=(), rate=None):
    """Why this run cannot be taken, else None. A run that says which anchors it
    read (anchorsVersion) may do anything to them, and an old version is refused.
    One that does not may only repeat the stored ones: a run that would remove
    or replace one might be working from a copy read earlier. A mode without
    subject anchors removes them all. A person's mark is changed, moved or
    removed only by a person: an agent's run holds each of them as it is, the
    opponent's too."""
    if payload.get("by") == "agent":
        lost = persons_marks_lost(payload.get("anchors") if mode == "subject" else None, stored)
        if payload.get("opponentAnchors") is not None:
            lost += persons_marks_lost(payload["opponentAnchors"], opponents)
        if lost:
            return (f"The mark at frame {', '.join(lost)} is a person's: only a person can drop, move or redraw it, "
                    "so nothing was run. An agent runs Lock person and sends back the stored point and box unchanged; "
                    "if a mark looks wrong, ask the person.")
    seen = payload.get("anchorsVersion")
    if seen is not None:
        return None if seen == anchors_version(stored, opponents, rate) else (
            "The marks changed after you read them, so nothing was run. Open the video again (read the marks), then fix again.")
    given = payload.get("anchors") if mode == "subject" else None
    given = [a for a in given if isinstance(a, dict)] if isinstance(given, list) else []
    lost = [mark_name(old) for old in stored
            if not any(all(a.get(key) == old.get(key) for key in ("frame", "points", "box")) for a in given)]
    if lost:
        return (f"This run would drop or change the mark at frame {', '.join(lost)}, so nothing was run. "
                "Read the video again and send anchorsVersion with it.")
    return None


NOT_NOTED = ("Could not save the request (the disk is full or the request book is damaged), so nothing was run. "
             "Free some space or restart the server, then try again.")


def accept(kind, owner, body, subject=""):
    """Write the request down before it is answered; one that cannot be is refused."""
    try:
        return book().add(kind, owner, body, subject)
    except ledger.Unavailable:
        job_line.unmark_answer_rerun(owner)
        raise


def replace_stopped(request_id):
    """Once it is under way: one stopped earlier that asked the same is this one run again."""
    def same(body):
        payload = dict(body.get("payload") or {})
        payload.pop("anchorsVersion", None)
        payload.pop("version", None)
        return payload
    ledger_ = book()
    try:
        new = ledger_.get(request_id)
    except ledger.Unavailable:      # only tidying: the run accepted must still be queued
        return
    for row in ledger_.stopped(new["owner"]) if new else ():
        # what a person sent is not taken over by another's request: theirs would become droppable
        if (row["kind"], row["subject"]) == (new["kind"], new["subject"]) and same(row["body"]) == same(new["body"]) \
                and (row["kind"] not in ledger.MARKING or ledger.sender_of(row) != "user" or ledger.sender_of(new) == "user"):
            ledger_.cancel(row["id"])


def refused(request_id):
    """Nothing was started for it. One taken up stays noted, for take_up to decide."""
    if not taken_up():
        book().forget(request_id)


def close_requests(kind, owners, persons=True):
    """What was called off is not made again at the next start. persons false: an agent's call, which
    leaves what a person asked for."""
    for row in book().open() + book().stopped():
        if row["kind"] == kind and row["owner"] in owners and (persons or ledger.sender_of(row) != "user"):
            book().cancel(row["id"])


def this_request():
    return {"path": request.full_path, "payload": request.get_json(silent=True)}


def asked_owner():
    args = request.view_args or {}
    return args.get("job_id") or args.get("scene_id") or ""


# The header of a request this server makes again: it goes on under its own id.
TAKEN_UP = "X-Taken-Up"


def taken_up():
    row = book().get(request.headers.get(TAKEN_UP, ""))
    return row["id"] if row and row["state"] in ledger.OPEN else None


NOTED_WORK = {"camera": "solving the camera", "clean": "cleaning the video"}


class Noted:
    """The card's line, for one noted request: it ends when its work returns."""

    def __init__(self, request_id):
        self.request_id = request_id

    def submit(self, work, *args):
        job_line.executor.submit(self.run, work, *args)

    def run(self, work, *args):
        book().start(self.request_id)
        row = book().get(self.request_id) or {}
        with job_line.occupied(NOTED_WORK.get(row.get("kind"), "other work"), row.get("owner")):
            work(*args)
        if not job_line.leaving.is_set():
            book().done_before(self.request_id)
            book().done(self.request_id)


def replay(row):
    """Make the check, film, camera solve or cleaning of a noted request again."""
    body = row["body"]
    return webapp.app.test_client().post(body["path"], json=body["payload"], headers={TAKEN_UP: row["id"]})


def book_notice():
    """What the list page says when requests may have been lost or cannot be taken."""
    if book().broken():
        return ("The server cannot write the request book (the disk is full or the file is damaged): no new request is accepted now, "
                "and waiting requests may be lost.")
    if when := book().lost():
        return (f"The request book was damaged and was started again on {time.strftime('%d/%m %H:%M', time.localtime(when))}. "
                "Requests waiting then may be lost: check and run them again if needed.")
    return None


def from_person():
    """A browser names its origin: the button on the page is pressed by a person."""
    sent = request.get_json(silent=True)
    return bool(request.headers.get("Origin")) or isinstance(sent, dict) and sent.get("by") == "user"
