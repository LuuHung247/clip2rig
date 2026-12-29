"""The questions of who is who in a scene: what is open, stale or already answered."""

import os
from pathlib import Path
import tempfile

from flask import abort, request
import cv2

from clip2rig import scene_guard
from clip2rig import cast_history
from clip2rig import transitions
from clip2rig import review
from clip2rig.camera import service as camera_service
from clip2rig.tracking.detectors import read_frame
from clip2rig.tracking import point_pictures, pointing
from clip2rig.tracking import cast, pending, reid
from clip2rig.job_cache import AGENT, PERSON, trust
from clip2rig.web import (
    webapp, job_records, job_line, job_views, anchor_rules, camera_jobs, cast_scanning, job_runs,
)


def absence_stands_for_the_shot(question):
    """The words for a member lost in a part of a shot: "not_here" still closes all of it."""
    gone = ", ".join(f"{start + 1}–{end}" for start, end in question["gone"])
    return (f"Skeleton lost on frames {gone}. Answering \"not here\" counts for the whole shot (frames "
            f"{question['start'] + 1}–{question['end']}): if this person is in another part of the shot, do not choose it.")


@webapp.app.get("/api/scenes/<scene_id>/cast")
def cast_view(scene_id):
    """Shots where a member has no anchor, each with its likeliest people.
    The first call of a video starts the scan; call again until it is ready."""
    deck = cast_scanning.cast_of(scene_id)
    latest = last_answer(deck)
    last = {} if latest is None else {"last": {key: latest[key] for key in ("kind", "job", "label", "start", "end", "by")}}
    held_joints = job_views.corrected_joints(deck.members)
    if failed := failed_picks(deck, scene_id):
        if latest is not None and any(all(pick[key] == latest[key] for key in ("job", "start", "end")) for pick in failed):
            last["last"]["failed"] = True
        last["failedPicks"] = failed
    record = pointing.read(deck.folder)
    if record["entries"] and (awaited := question_list(record, deck.members)):
        last["asked"] = [f"{q['shot']}:{q['member']}" for q in awaited]      # for a person: not asked here
    if running := [job for _, job in deck.members if job["status"] == "running"]:
        turn = job_line.places()
        waits = all(job["id"] in turn or job.get("queuePlace") or job.get("note") for job in running)
        return {"status": "running", "detail": "queued" if waits else "tracking", "questions": [], **last, **held_joints}
    if bare := [member["id"] for member, job in deck.members if not job_records.has_rig(job)]:
        return {"status": "ready", "questions": [], "notRigged": bare, **last, **held_joints,
                "markFrames": {member["id"]: mark_frame(job) for member, job in deck.members if member["id"] in bare}}
    cues = cast_scanning.cast_cues()
    result = {"status": "ready", "cues": cues, "questions": [], **last, **held_joints,
              **({"note": "The OSNet weights are missing, ranked by colour only."}
                 if reid.wanted() and "osnet" not in cues else {})}
    if said := deck.said_absent():
        result["notHere"] = said
    waiting = deck.open_shots()
    if still := deck.still_missing():
        result["stillMissing"] = still
    if not waiting:
        return result
    if deck.missing(cues):
        with job_records.lock:
            state = job_line.cast_scans.get(scene_id)
            if state and state["state"] == "error":
                job_line.cast_scans.pop(scene_id)
                return {**result, "status": "error", "error": state["error"]}
        cast_scanning.queue_scan(scene_id)
        state = job_line.cast_scans.get(scene_id, {"state": "running", "progress": 0.})
        return {**result, "status": "running", "detail": "scan" if state["state"] == "running" else "queued",
                "progress": state.get("progress", 0.), "open": len(waiting),
                **({"waiting": state["note"]} if "note" in state else {})}
    scan = deck.stored_scan(cues)
    questions, settled = deck.rank(scan), deck.settled(scan)
    waiting = [shot for shot in waiting if (shot["job"], shot["start"]) not in settled]
    for question in questions:
        if "gone" in question:
            question["note"] = absence_stands_for_the_shot(question)
        for candidate in question["candidates"]:
            candidate["picture"] = f"/api/scenes/{scene_id}/cast/{question['id']}/{candidate['n']}.jpg"
    # shots in which there is nobody to offer have nothing to ask about
    absent, unasked = cast.notices(waiting, questions), 0
    if request.args.get("for") != "agent":
        for question_id, reason in deck.passed_on(questions).items():
            next(q for q in questions if q["id"] == question_id)["unsure"] = {"by": "agent", "reason": reason}
    if request.args.get("for") == "agent" and (taken := [q for q in questions if "taken" in q and not any(
            pick["by"] == "user" and pick["job"] == q["job"] and pick["start"] < q["end"] and q["start"] < pick["end"]
            for pick in failed)]):
        questions = [q for q in questions if "taken" not in q]
        unasked = len(taken)
        result["taken"] = [{**{key: q[key] for key in ("id", "label", "job", "start", "end")}, "by": q["taken"],
                            "marks": holding_marks(deck, q)} for q in taken]
    if request.args.get("for") == "agent":
        if picked := [q for q in questions if "taken" in q]:
            questions = [q for q in questions if "taken" not in q]
            unasked += len(picked)
        # where a person said no, an agent's mark is refused, so the question is theirs
        jobs_of = {job["id"]: job for _, job in deck.members}
        absent_by = {job_id: pointing.person_absent(webapp.SCENES, job_id) for job_id in jobs_of}
        if theirs := [q for q in questions
                      if scene_guard.said_no(jobs_of[q["job"]], absent_by[q["job"]], q["start"], q["end"])]:
            questions = [q for q in questions if q not in theirs]
            unasked += len(theirs)
            result["saidNo"] = [{key: q[key] for key in ("id", "label", "job", "start", "end")} for q in theirs]
        if passed := deck.passed_on(questions):
            result["unsure"] = [{**{key: q[key] for key in ("id", "label", "job", "start", "end")},
                                 "seen": len(q["candidates"]), "reason": passed[q["id"]]}
                                for q in questions if q["id"] in passed]
            questions = [q for q in questions if q["id"] not in passed]
            unasked += len(passed)
        # where a point question waits for a person an agent's pick is refused: it is theirs ("asked"), not one of these
        held = {job["id"]: pointing.open_spans(webapp.SCENES, job) for _, job in deck.members}
        answered = {job_id: anchor_rules.persons_spans(job_id) for job_id in {q["job"] for q in questions}}   # read once a member
        open_to_agent = [q for q in questions if not anchor_rules.crosses(answered[q["job"]], q["start"], q["end"]) and not any(
            2 * (min(q["end"], end) - max(q["start"], start)) > q["end"] - q["start"] for start, end in held[q["job"]])]
        unasked += len(questions) - len(open_to_agent)
        questions = open_to_agent
    return {**result, "open": len(waiting) - unasked, "questions": questions, **({"notFound": absent} if absent else {})}


def holding_marks(deck, question):
    """The marks by which the others hold the bodies of an unasked shot: what would have to change."""
    return [{"member": member["id"], "label": member["label"], "job": member["job"], "frame": anchor["frame"],
             # a person's also where their answer waits: a run there is refused an agent
             "by": "user" if trust(anchor) >= PERSON or anchor_rules.persons_waiting(job, [anchor["frame"]]) else "agent",
             "only": len(job.get("subjectAnchors") or []) == 1}
            for member, job in deck.members if member["id"] in question["taken"]
            for anchor in job.get("subjectAnchors") or []
            if question["start"] <= anchor["frame"] < question["end"] and trust(anchor) >= AGENT]


@webapp.app.get("/api/scenes/<scene_id>/cast/<question_id>/<int:n>.jpg")
def cast_picture(scene_id, question_id, n):
    deck = cast_scanning.cast_of(scene_id)
    question = deck.stored(question_id)
    candidate = None if question is None else cast.offered_as(question, n)
    if candidate is None:
        abort(404)
    capture = cv2.VideoCapture(str(deck.video()))
    try:
        image = read_frame(capture, candidate["frame"])
    finally:
        capture.release()
    return job_records.jpeg_response(cast.crop_picture(image, candidate["box"]))


def mark_frame(job):
    """The first frame, of 0 and the ends of what is a person's, where an agent may put a mark of job; else None."""
    spans = [*pointing.open_spans(webapp.SCENES, job), *pointing.person_absent(webapp.SCENES, job["id"])]
    for frame in sorted({0, *(end for _, end in spans)}):
        if frame < job["media"]["frameCount"] and \
                not anchor_rules.waits_for_a_person(job, {"anchors": [{"frame": frame, "points": [[-1, -1]]}]}):
            return frame
    return None


def drop_pick(deck, what, by):
    """A person gives up what they had unfinished in a shot; what: "JOB:FRAME"."""
    job_id, _, frame = what.partition(":")
    job = next((job for _, job in deck.members if job["id"] == job_id), None)
    if job is None or not frame.isdigit():
        return {"error": "id must be JOB:FRAME of a person in the scene."}, 400
    if by != "user":
        return {"error": "This answer is a person's: only a person can drop it."}, 403
    pending.settle(webapp.SCENES, webapp.JOBS, job, job_records.shot_spans(job, [int(frame)]))
    return {"dropped": what}


def refused_now(deck, job, entry):
    """Would the pick of this history entry be refused if it were given now? Asked by what takes an answer."""
    level = AGENT if entry["by"] == "agent" else PERSON
    anchor = {"frame": entry["frame"], "points": [entry["point"]]}
    try:
        if "question" in entry and still_asked(deck, entry["question"]):
            deck.pick(entry["question"], entry["answer"], level)
        else:
            refuse_taken(deck, job["id"], anchor, entry["by"])
    except ValueError:
        return True
    return entry["by"] == "agent" and bool(anchor_rules.waits_for_a_person(job, {"anchors": [anchor]}))


def still_asked(deck, question_id):
    try:
        deck.question(question_id)
    except cast.Unknown:
        return False
    return True


def failed_picks(deck, scene_id):
    """The newest pick of each shot whose anchor no run has stored: it stays
    listed until it is repeated or withdrawn, an agent's with the command that
    repeats it, a person's with the request to repeat it."""
    members = {job["id"]: job for _, job in deck.members}
    said = {(item["job"], item["start"], item["end"]) for item in deck.said_absent()}
    found, seen = [], set()

    def listed(job, entry, scene, **more):
        frame = entry["frame"]
        found.append({**{name: entry[name] for name in ("job", "label", "start", "end", "by")}, "frame": frame,
                      "error": job.get("error") or "The run for this answer did not save the mark.",
                      **({"scene": scene} if scene != scene_id else {}), **more})

    def ran(job, frame, point):
        """(how many runs looked for this mark and brought nothing, why the last one could not look,
        whether the last two crashes on the input as it is now were the same one)"""
        runs = [run for run in job_runs.picked_runs(job) if run["mark"] == [frame, *point]]
        crashes = [run for run in runs if "crash" in run]
        if crashes:
            now = job_runs.run_input(job)
            crashes = [run["crash"] for run in crashes if run.get("state") == now]
        dead = len(crashes) >= 2 and crashes[-1] == crashes[-2]
        return sum(run["why"] is None for run in runs), runs[-1]["why"] if runs else None, dead

    # a person's blocks wherever the job is, so it is listed wherever the job is, naming where it was given
    for job in members.values():
        if job["status"] != "running":
            for scene, entry in reversed(pending.every_pick(webapp.SCENES, webapp.JOBS, job)):
                # theirs is theirs to repeat: no command here that would sign as them
                listed(job, entry, scene, ask="A person gave this answer: they pick again themselves (on the web page or "
                       f"with their own command), or drop it themselves: cast-answer {scene} {entry['job']}:{entry['frame']} drop. "
                       "An agent does not do it for them.")
    entries = cast_history.read(deck.folder)
    for entry in reversed(entries):
        job, key = members.get(entry["job"]), (entry["job"], entry["start"], entry["end"])
        if entry["kind"] not in ("pick", "hand") or key in seen or job is None:
            continue
        seen.add(key)
        frame = entry.get("frame")
        if frame is None or job["status"] == "running":
            continue
        # stored, or a mark given since has answered the shot another way; or given to somebody else since
        if entry["by"] == "user" or key in said or not pending.unstored(job_records.location(job), job, entry) \
                or refused_now(deck, job, entry):
            continue
        asked = [deck.stored(entry["question"])] if "question" in entry else deck.stored_at(job["id"], frame)
        if deck.passed_on([q for q in asked if q]):     # listed with what the agent could not tell
            continue
        tries, stopped_by, dead = ran(job, frame, entry["point"])
        why = stopped_by or job.get("error") or "The run did not finish (stopped, or the server restarted)."
        if tries >= MOST_TRIES:
            listed(job, entry, scene_id, error=why,
                   ask=f"An agent chose this; {tries} runs ended without saving the mark: a person picks on the "
                   "web page, or says this person is not here.")
            continue
        if dead:
            listed(job, entry, scene_id, error=why, stop=SAME_CRASH)
            continue
        x, y = entry["point"]
        # repeat the pick with its box; by point only once its question is gone
        how = (f"{entry['question']} {entry['answer']}" if "question" in entry and still_asked(deck, entry["question"])
               else f"{entry['job']} at --at {frame}:{x:g},{y:g}")
        listed(job, entry, scene_id, error=why, repeat=f"cast-answer {scene_id} {how}")
    return found


MOST_ANSWER_BYTES = 32768
MOST_TRIES = 2          # finished runs of an agent's mark that stored nothing, before it goes to a person
SAME_CRASH = ("The run failed the same way twice on the same input: do not run it again, tell the user this error. "
              "Try again only after the marks, the video or the software have changed.")
NOT_AN_ANSWER = ("answer is a candidate number, \"not_here\", \"unsure\", \"other\", \"undo\", \"at\", \"drop\" or "
                 "\"undo_last\".")
UNSURE_IS_AN_AGENTS = "\"unsure\" is for an agent: a person picks someone or says \"not_here\"."


SAID_CANNOT_TELL = ("You sent \"unsure\" for this question: a person answers it from now on. An agent does not answer again, unless "
                    "someone new is offered.")


def without_guesses(anchors, spans):
    return [a for a in anchors if not (a.get("auto") and any(start <= a["frame"] < end for start, end in spans))]


def refuse_taken(deck, job_id, anchor, by):
    """Raise where the person shown by hand is another member's by a word as good: two members are never
    given one body without somebody being asked."""
    member = next(member["id"] for member, _ in deck.members if member["job"] == job_id)
    holder = deck.holder_at(member, anchor["frame"], anchor["points"][0], AGENT if by == "agent" else PERSON,
                            cast_scanning.cast_cues())
    if holder:
        raise cast.Taken(f"This person is already the mark of {holder['id']} ({holder['label']}) in this shot.")


def absent_said(members):
    """{job: spans a person said it is not in}."""
    return {job["id"]: pointing.person_absent(webapp.SCENES, job["id"]) for _, job in members}


def question_list(record, members):
    """The open questions as the API gives them."""
    names = {job["id"]: member["id"] for member, job in members}
    return [{"shot": shot, "member": member["id"], "label": member["label"], "why": entry["why"],
             "seen": pointing.numbered(entry, record.get("fps")), **({"screen": True} if entry["screen"] else {}),
             **({"met": entry["met"]} if entry.get("met") else {}),
             **({"also": also} if (also := pointing.off_picture(entry, record.get("fps"))) else {}),
             **({"with": names[entry["with"]]} if entry.get("with") in names else {}),
             # the first frame the two are on one body, and whether given boxes or the follow made them meet
             **{key: entry[key] for key in ("frame", "metBy") if key in entry}}
            for shot, member, _job, entry in pointing.questions(record, members, absent_said(members))]


def write_picture(path, draw):
    """draw(folder) makes path.name in a folder of its own; it then takes path's place whole."""
    with tempfile.TemporaryDirectory(dir=path.parent) as staged:
        draw(Path(staged))
        made = Path(staged) / path.name
        if made.is_file():
            os.replace(made, path)


def question_pictures(deck, record, asked, base):
    """Draw one picture per shot with a question and put its address on each."""
    if not asked:
        return asked
    folder = deck.folder / "point" / record["version"]
    folder.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(deck.video()))
    try:
        for shot in sorted({q["shot"] for q in asked}):
            frames = point_pictures.shot_frames(record["cuts"][shot], record["cuts"][shot + 1], record.get("fps"))
            here = [q for q in asked if q["shot"] == shot]
            # where the follow put two on one body, on frames of its own
            met = [row for q in here for row in q.get("met", ())]
            every = sorted({*frames, *(row[0] for row in met), *(row[0] for q in here for row in q.get("also", ()))})
            boxes = {q["member"]: [[every.index(f) + 1, *rest] for f, *rest in (
                [frames[row[0] - 1], *row[1:]] for row in q["seen"])] + [
                [every.index(row[0]) + 1, *row[1:]] for row in q.get("also", ())] for q in here}
            if met:
                boxes["1 body"] = [[every.index(row[0]) + 1, *row[1:]] for row in met]
            frames = every
            write_picture(folder / f"ask_{shot:03d}.jpg", lambda out: point_pictures.question_picture(
                capture, frames, boxes, out / f"ask_{shot:03d}.jpg"))
    finally:
        capture.release()
    sizes = {shot: point_pictures.size(folder / f"ask_{shot:03d}.jpg") for shot in {q["shot"] for q in asked}}
    return [{**q, "picture": f"{base}/{record['version']}/ask_{q['shot']:03d}.jpg", "size": sizes[q["shot"]]}
            for q in asked]


def unknown_cuts(job):
    """Frames where the shot list was changed by hand and the stored rig of this job does not know it."""
    video = job_records.location(job) / "preview.mp4"
    added, gone = [frame for frame, _by in transitions.added(video)], transitions.removed(video)
    if not (added or gone) or not (job_records.location(job) / "rig.json").is_file():
        return []
    cuts = review.read_json(job_records.location(job) / "rig.json").get("cuts")
    if cuts is None:
        return []
    now = transitions.stored_starts(video, job["media"])     # a change inside a found dissolve is not one
    lacking = [f for f in added if f not in cuts and 0 < f < job["media"]["frameCount"] and (now is None or f in now)]
    return sorted([*lacking, *(f for f in gone if f in cuts and (now is None or f not in now))])


def stale_camera(job_id):
    """{"job", "frames"} when the camera of this video was solved before a shot change added or taken back."""
    folder = camera_jobs.camera_folder(job_id)
    video, job = folder / "preview.mp4", job_records.find_job(folder.name, wait=False)
    added, gone = [frame for frame, _by in transitions.added(video)], transitions.removed(video)
    if not (added or gone) or not (job and job.get("media")):
        return None
    try:
        starts = {shot["start"] for shot in camera_service.load_camera(folder)["shots"]}
    except (camera_service.NotSolved, ValueError, KeyError, TypeError):
        return None
    now = transitions.stored_starts(video, job["media"])
    frames = sorted([*(f for f in added if f not in starts and 0 < f < job["media"]["frameCount"]
                       and (now is None or f in now)),
                     *(f for f in gone if f in starts and (now is None or f not in now))])
    return {"job": folder.name, "frames": frames} if frames else None


def stale_members(members):
    """[{member, label, job, frames, ask?}] of the members whose rigs have to be tracked again for that."""
    found = []
    for member, job in members:
        if frames := unknown_cuts(job):
            refused = anchor_rules.handwork_refusal(job, "agent")
            found.append({"member": member["id"], "label": member["label"], "job": job["id"], "frames": frames,
                          **({"ask": refused} if refused else {})})
    return found


def said_words(entry, fps):
    if entry is None:
        return "no answer"
    if entry["state"] == "open":
        return "a question for a person"
    if not entry["rows"]:
        return "not here"
    return "; ".join(f"frame {row[0]} {[round(v) for v in row[1:5]]}" for row in pointing.numbered(entry, fps)) \
        + (" (only on a screen)" if entry["screen"] else "")


def last_answer(deck):
    jobs_of = {member["job"] for member, _ in deck.members}
    said = {(item["job"], item["start"], item["end"]) for item in deck.said_absent()}
    while entry := cast_history.last(deck.folder, jobs_of):
        if entry["kind"] != "not_here" or (entry["job"], entry["start"], entry["end"]) in said:
            return entry
        cast_history.drop(deck.folder, entry)       # already taken back another way
    return None
