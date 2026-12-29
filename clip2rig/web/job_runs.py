"""One tracking or refinement run, from its marks to the saved rig."""

import hashlib
import json
from functools import wraps
import re
import sys
from threading import Lock

import cv2

from clip2rig import atomic, card
from clip2rig import job_cache
from clip2rig import agent_queue
from clip2rig import scene_build
from clip2rig import stop
from clip2rig import reading
from clip2rig import review
from clip2rig.pose import head_point
from clip2rig.interchange import service as motion_service
from clip2rig.motion.motion_export import still_joints
from clip2rig.stages import PLANS, Stages
from clip2rig.tracking.subject_tracking import tracker_name
from clip2rig.tracking.pose_reading import decode_frames
from clip2rig.tracking.main_choice import NobodyLeft
from clip2rig.pose.joint_hints import apply_hints
from clip2rig.pose import corrections
from clip2rig.tracking import pointing
from clip2rig import scenes as scene_store
from clip2rig import worklist
from clip2rig.tracking import cast, claims, detectors
from clip2rig.job_cache import AGENT, PERSON, JobCache, trust
from clip2rig.tracking import memory
from clip2rig.pipeline import MODELS, export_rig, human_pose, subject_pose, track_creature
from clip2rig.web import (
    webapp, job_records, job_line, request_book, anchor_rules, run_files, check_runs, cast_scanning,
    camera_api,
)


def confirm_anchors(job, frames, by):
    """Someone looked at these automatic anchors of job and said they are right.
    Returns (the job as it is now, whether it could be written down): a run may
    have begun, or ended with other anchors, since job was read."""
    seen = {a["frame"]: a.get("points") for a in job.get("subjectAnchors") or []}
    with job_records.lock:
        current = job_records.jobs.get(job["id"], job)
        if current["status"] != "complete":
            return current, False
        job_records.jobs[job["id"]] = current
        current["subjectAnchors"] = [
            {**{k: v for k, v in a.items() if k not in ("auto", "match")}, "confirmed": by}
            if a.get("auto") and a["frame"] in frames and a.get("points") == seen.get(a["frame"]) else a
            for a in current.get("subjectAnchors") or []]
        job_records.save_meta(current)
    mark_overruled(job["id"])     # a higher word here can change who holds the body
    check_runs.check_outputs(job["id"])
    return current, True


def without_overruled(job, marks, reviewed_boxes, confirmations, by):
    """The marks without the stored ones on a body that is another member's by a
    higher word, and without an agent's that no track has followed yet on a body
    another has as well: the run does not follow that person, and may look for its
    own instead. A new or moved mark is not the body the old track was on. A person's stored mark is never left
    out: no word is higher, and where the old track was on somebody else it is what says where they are."""
    stored = {a["frame"]: a for a in job.get("subjectAnchors") or []}
    asked = anchor_rules.asked_anchors(job, marks, reviewed_boxes, confirmations, by)
    lost = claims.overruled(webapp.SCENES, webapp.JOBS, job["id"], asked)
    kept = [a for a in asked if a["frame"] in stored
            and all(a.get(key) == stored[a["frame"]].get(key) for key in ("points", "box"))]
    gone = {a["frame"] for a in kept if trust(a) < PERSON
            and any(start <= a["frame"] < end for start, end in lost)}
    others = anchor_rules.partners_anchors(job)
    gone |= {a["frame"] for a in claims.unfollowed(job_records.location(job), kept)
             if trust(a) == AGENT and anchor_rules.another_has(job, others, a)}
    return {frame: point for frame, point in marks.items() if frame not in gone}


def mark_overruled(job_id):
    """After a run: write on the anchors of this member and its partners which
    are overruled now, by whom. Decided afresh each time, never carried over."""
    for member in (job_id, *claims.partners(webapp.SCENES, job_id)):
        job = job_records.find_job(member)
        if job is None:
            continue
        anchors = job.get("subjectAnchors") or []
        lost = claims.overruled(webapp.SCENES, webapp.JOBS, member, anchors)
        by = {a["frame"]: other for a in anchors for (start, end), other in lost.items() if start <= a["frame"] < end}
        marked = [{**{k: v for k, v in a.items() if k != "overruled"},
                   **({"overruled": job_records.scene_member(job_id=by[a["frame"]])} if a["frame"] in by else {})}
                  for a in anchors]
        with job_records.lock:
            current = job_records.jobs.get(member, job)
            if marked == anchors or current["status"] != "complete" or current.get("subjectAnchors") != anchors:
                continue
            job_records.remember(current)
            current["subjectAnchors"] = marked
            job_records.save_meta(current)


def clear_not_here(job_id, anchors, before):
    """A mark in a shot takes back a "not_here" of that shot: a person's any, a new one of an agent only
    what an agent said. before: the anchors the job had, whose agent marks were there when it was said."""
    frames = [a["frame"] for a in anchors if trust(a) == PERSON]
    had = {anchor["frame"] for anchor in before}
    agents = [a["frame"] for a in anchors if trust(a) == AGENT and a["frame"] not in had]
    for scene in scene_store.list_scenes(webapp.SCENES):
        if any(member["job"] == job_id for member in scene["members"]):
            cast.clear_not_here(webapp.SCENES / f"{scene['id']}.cast", job_id, frames, agents)


CARD_FULL = card.FULL
TOO_BIG = "The graphics card does not have enough memory for this video. Try a shorter part or a lower resolution."
CARD_UNSURE = card.UNSURE
# What the card must hold for the step a run was in, by the key of the stage.
CARD_STAGES = {"pose": "fab"}


def card_free():
    """Whether nobody else holds the card; None where that cannot be told."""
    share = None if "torch" not in sys.modules else card.others()
    return None if share is None else share <= card.DESKTOP


def card_words(words):
    """words, and what was counted of the programs that hold the card."""
    counted = card.holders(card.programs())
    return f"{words} {counted}" if counted else words


card_full = card.out_of_memory


def card_note(job, text):
    """Why the run stands still, or nothing once it goes on."""
    if text:
        job_records.state(job, note=text)
        return
    with job_records.lock:
        job.pop("note", None)


def telling_about_the_card(run):
    @wraps(run)
    def told(job, *args, **kwargs):
        with card.telling(lambda text: card_note(job, text)):
            return run(job, *args, **kwargs)

    return told


@telling_about_the_card
@card.one_budget()
@job_cache.one_run()
def run_job(job, mode, marks, stages, reviewed_boxes=None, confirmations=None, by=None, full_at=None):
    """full_at: the step where the card ran out last with nobody else on it, in a run made again."""
    card.tell_missing()
    folder = job_records.location(job)
    video = folder / "preview.mp4"
    automatic = []
    absent = None       # why the finished rig has nobody in it
    try:
        run_files.note_movie_rig(folder)      # before the reading writes its new head marks
        asked = marks
        if mode == "subject":
            marks = without_overruled(job, marks, reviewed_boxes, confirmations, by)
        report = stages.report
        sections = cuts = presence = facing = None
        if mode == "human":
            poses, model = human_pose(video, job["media"], report), "MediaPipe Full"
        elif mode == "subject":
            opponent_boxes = {}
            opponent_marks = anchor_rules.subject_marks(job.get("opponentAnchors"), job["media"], opponent_boxes)
            # each of these closes a shot: nobody is looked for until it is marked
            closed = sorted({*pointing.closed_spans(webapp.SCENES, job["id"]), *pointing.said_absent(webapp.SCENES, job["id"]),
                             *map(tuple, anchor_rules.still_absent(job, marks, asked))})
            try:
                poses, sections, cuts, automatic, presence, facing = subject_pose(
                    video, job["media"], marks, report, reviewed_boxes, not job.get("anchoredShotsOnly", False),
                    opponent_marks=opponent_marks, opponent_boxes=opponent_boxes,
                    held=claims.claimed_boxes(webapp.SCENES, webapp.JOBS, job["id"]),
                    **({"closed": closed} if closed else {}))
            except NobodyLeft as error:
                # keep the empty rig, else the old one would stand; other failures fail the run
                absent, frames = str(error), job["media"]["frameCount"]
                poses = [still_joints(job["media"]["width"], job["media"]["height"])] * frames
                presence = ["unconfirmed"] * frames
                # inner cuts only, as the tracker returns them
                cuts = [c for c in JobCache(video).cuts(any_version=True) or () if 0 < c < frames]
            model = f"RTMPose-m + {tracker_name()}"
        else:
            poses, model = track_creature(video, job["media"], marks, report), "LocoTrack-S"
        def ready():
            # compared before set_aside, with the rig the movie was made from
            if (folder / job_records.PUPPET_FILE).is_file():
                near = run_files.SAME_JOINT * job["media"]["height"]
                same = run_files.same_rig(folder / run_files.MOVIE_RIG, folder / "rig.build") \
                    and run_files.same_marks(folder / run_files.MOVIE_MARKS, folder / head_point.FILE, near)
            else:
                same = run_files.same_rig(folder / "rig.json", folder / "rig.build")
            anchor_rules.set_aside(job, folder, by)
            # a movie of the replaced rig would show somebody else: set it aside
            if not same and (absent or job_records.out_of_date(job) or (folder / job_records.PUPPET_FILE).is_file()):
                run_files.keep_replaced(folder)
        stages.start("export")
        stop.finishing()
        with writing:       # the rig and what meta.json says of it: an ending server waits for both
            old = request_book.drawn_frames(folder)
            export_rig(folder, job["media"], poses, model, sections, cuts, presence, facing, ready=ready,
                       absent=absent)
            request_book.set_aside_points(job, old, folder)
            stages.done("export", "rig.json and skeleton.moho")
            anchors = anchor_rules.asked_anchors(job, marks, reviewed_boxes, confirmations, by) if mode == "subject" else []
            anchors = sorted(anchors + automatic, key=lambda anchor: anchor["frame"])
            lost = anchor_rules.removed_anchors(job, anchors, mode, by)
            removed = {"removedAnchors": lost} if lost or job.get("removedAnchors") else {}
            before = job.get("subjectAnchors") or []
            unsaved = dict(job)
            gone = anchor_rules.person_removed(job, anchors, by if mode == "subject" else None)
            if gone or job.get("personRemoved"):
                removed["personRemoved"] = gone
            # kept for good: a mark an agent moves in its frame is in neither list
            if any(trust(a) == PERSON for a in [*(job.get("subjectAnchors") or []), *lost, *anchors]):
                removed["personMarked"] = True
            if "absentShots" in job:
                removed["absentShots"] = anchor_rules.still_absent(job, marks, asked) if mode == "subject" else []
            try:
                job_records.state(job, method=model, subjectAnchors=anchors, **removed)
                job.pop("unfinished", None)
                request_book.applied(job)
                job_cache.keep_run()    # the tracks and readings of this run, only now that its rig is written
                job_records.save_meta(job)
            except OSError:
                with job_records.lock:          # not saved: the request is kept, and judged against what is stored
                    for key in job.keys() - unsaved.keys():
                        del job[key]
                    job.update(unsaved)
                raise
        finish_run(job, mode, stages, anchors, before, by)
    except ValueError as error:
        stop.check()
        # a stored file that does not parse says nothing about the pictures: a crash, not a look
        broken = isinstance(error, (json.JSONDecodeError, UnicodeDecodeError))
        words = f"A saved file is damaged ({error})." if broken else failure_words(job, error)
        run_failed(job, stages, words)
        note_run(job, words, crash_of(error)) if broken else note_run(job)
        return
    except card.CardBusy as error:
        job["noCard"] = True
        run_failed(job, stages, str(error))
        note_run(job, str(error))
        return
    except OSError as error:        # nothing is saved yet, and another try may well go through
        stop.check()
        webapp.app.logger.exception("Rig processing stopped for job %s", job["id"])
        job["again"] = kept_words(error)
        run_failed(job, stages, job["again"])
        note_run(job, job["again"], crash_of(error))
        return
    except Exception as error:
        stop.check()
        webapp.app.logger.exception("Rig processing failed for job %s", job["id"])
        step = job_line.running_key(job)
        crash = crash_of(error)     # kept: the failed try is let go of before the last word
        if not card_full(error):
            words = "Processing the skeleton failed. Try again with a shorter part of the video."
            job["noCard"] = False
            run_failed(job, stages, words)
            note_run(job, words, crash)
            return
        memory._let_go(error)      # they hold tensors on the card
    else:
        return
    # retry outside the handler so the failed attempt's tensors are freed
    memory.release_card()
    alone = card_free()
    if alone and full_at == step:       # waiting cannot help
        words = card_words(TOO_BIG)
        job["noCard"] = False
        run_failed(job, stages, words)
        note_run(job, words, crash)
        return
    try:
        if not card.retry(CARD_STAGES.get(step, "follow")):
            words = card_words(CARD_FULL if alone is False else CARD_UNSURE)
            job["noCard"] = True
            run_failed(job, stages, words)
            # out of memory beside another program is not this input's failure
            note_run(job, words)
            return
    except card.CardBusy as error:
        job["noCard"] = True
        run_failed(job, stages, str(error))
        note_run(job, str(error))
        return
    run_job(job, mode, marks, stages, reviewed_boxes, confirmations, by, step if alone else None)


def finish_run(job, mode, stages, anchors, before, by):
    """What follows a saved rig. The run has succeeded: each step runs by itself, and one that
    protects a person's word and fails is said of the job until it is run again."""
    missed = []

    def step(words, work, *args):
        try:
            work(*args)
        except Exception as error:
            webapp.app.logger.exception("After the run of job %s: %s failed", job["id"], work)
            if words:
                missed.append(f"{words} ({error})")

    folder = job_records.location(job)
    step("head size mark", run_files.forget_head_size, job, folder)
    step("answers pointed in the scene", pointing.ran, webapp.SCENES, job, before, anchors, by == "user")
    step(None, note_run, job)
    step(None, run_files.warm_motion, folder, stages)
    if job_line.running_key(job):
        stages.fail("Could not make the preview; the rig was saved.")
    job_records.state(job, status="complete", progress=1, error=None)
    step(None, job_records.save_meta, job)          # with the times of the last steps
    step("who holds a body in the scene", mark_overruled, job["id"])
    step('"not here" answers in the scene', clear_not_here, job["id"], anchors, before)
    if missed:
        job_records.state(job, unfinished="The rig was saved but not everything was written: " + "; ".join(missed) + ". Run this video again to write the rest.")
        step(None, job_records.save_meta, job)
    step(None, check_runs.check_outputs, job["id"])
    if mode == "subject":
        step(None, queue_after_run, job["id"])
    if cast_after_tracking and mode == "subject":
        step(None, cast_scanning.scan_after_tracking, job["id"])
    step(None, cast_scanning.fill_shown_later, job["id"])


def kept_words(error):
    """What is said of a run that is kept to be made again."""
    said = str(error) if isinstance(error, reading.Unreadable) else f"The server failed reading or writing ({error})."
    return f"{said} The request is kept: run it again."


def failure_words(job, error):
    """What the video or the marks answered, naming who and where for a click that must be made again."""
    frame = getattr(error, "frame", None)
    if frame is None:
        return str(error)
    return (f"{scene_build.SHARED_BODY} {person_name(job)} at the clicked point, frame {frame + 1}: the box around that point is already "
            "another character's. Drop this mark and pick again on that person's body, or on a frame that shows them better.")


def person_name(job):
    """Who the person at the page calls the one of this job."""
    named = next((p["name"] for build in job_line.scene_builds.active() for p in build["people"] if p["job"] == job["id"]), None)
    named = named or next((m["label"] for scene in scene_store.list_scenes(webapp.SCENES) for m in scene["members"]
                           if m["job"] == job["id"]), None)
    return named or motion_service.job_label(job["name"])


def run_failed(job, stages, message):
    message += job_records.blocked_scene(job)
    stages.fail(message)
    job_records.state(job, status="ready", progress=0, error=message)


def refine_job(job, store, stages):
    """Apply a set of corrections to the automatic reading again."""
    folder = job_records.location(job)
    original = folder / "automatic-rig.json"
    hints = store["points"]
    told = corrections.placed(hints)              # an "ok" statement gives the cleaning nothing
    try:
        run_files.note_movie_rig(folder)
        stages.start("refine")
        if not original.is_file():
            corrections.place(folder / "rig.json", original)
        data = review.read_json(original)
        video = folder / "preview.mp4"
        groups = worklist.drawings(folder, data)["drawings"] if told else None
        capture = cv2.VideoCapture(str(video))
        try:
            extended = apply_hints(data, told, lambda frames: decode_frames(capture, video, frames), groups)
        finally:
            capture.release()
        refined = f"{len(told)} fixes, which also changed joints on {extended} other frames"
        stages.done("refine", refined)
        # saved before the rig changes, so a later failure loses nothing
        with writing:
            corrections.save(folder, store)
            stages.start("export")
            frames = data["frames"]
            export_rig(folder, job["media"], [f["joints"] for f in frames], data["method"],
                       [f.get("section") for f in frames], data.get("cuts"),
                       [f.get("subjectPresence") for f in frames], [f.get("facing") for f in frames],
                       [f.get("reviewed") for f in frames], cut_finder=data.get("cutFinder", ""))
            if not told:                # nothing left: the automatic reading, byte for byte
                corrections.place(original, folder / "rig.json")
            stages.done("export")
            job_records.state(job, jointHints=hints if store["legacy"] else [])
            request_book.applied(job)
            job_records.save_meta(job)
        run_files.warm_motion(folder, stages)
        if any("guess" in hint for hint in hints) and (lost := run_files.guesses_not_shown(folder)):
            stages.done("refine", f"{refined}. No guess is shown on frame {', '.join(map(str, lost[:20]))}"
                        f"{'…' if len(lost) > 20 else ''}: the body could not be read there, so there is no box")
        job_records.state(job, status="complete", progress=1, error=None)
        job_records.save_meta(job)
        check_runs.check_outputs(job["id"])
        queue_after_run(job["id"])
    except Exception as error:
        if not isinstance(error, ValueError):
            webapp.app.logger.exception("Joint refinement failed for job %s", job["id"])
        message = str(error) if isinstance(error, ValueError) else "Could not apply the joint fixes."
        stages.fail(message)
        job_records.state(job, status="complete", progress=1, error=message)
    except card.CardBusy as error:
        stages.fail(str(error))
        job_records.state(job, status="complete", progress=1, error=str(error))


def stages_of(job, mode, refine):
    plan = "refine" if refine else mode
    return Stages(job, job_records.lock, PLANS[plan], keep=("upload", "prepare"))


queue_after_tracking = False    # make a job's agent queue once it is tracked; on in the running app


def queue_after_run(job_id):
    if queue_after_tracking:
        job_line.executor.submit(store_agent_queue, job_id)


def store_agent_queue(job_id):
    """What GET /agent answers, made by the queue worker while the card is its own, so that
    the request needs none."""
    try:
        job = job_records.find_job(job_id)
        if job and job.get("status") == "complete" and agent_queue.cached(job_records.location(job)) is None:
            # nobody waits for it: waiting for the card it leaves the line to whoever does
            with job_line.occupied("preparing question pictures for the agent"), card.giving_way(camera_api.persons_work_waits, card.GiveWay):
                card.again("follow", lambda: agent_queue.build(
                    job_records.location(job), job.get("subjectAnchors", []), detector=detectors.models(MODELS)[0]),
                    memory.release_card)
    except (Exception, card.CardBusy, card.GiveWay):
        # cached() stays empty, so GET /agent makes it
        webapp.app.logger.warning("The agent queue of job %s is left for the request", job_id, exc_info=True)


cast_after_tracking = False     # scan a scene as soon as its members are tracked; on in the running app


PICK_RUNS = "pick-runs.json"


def crash_of(error):
    """What makes two failures the same one: what was raised, addresses and counts aside."""
    return re.sub(r"0x[0-9a-fA-F]+|\d+", "#", f"{type(error).__name__}: {error}")[:300]


def run_input(job):
    """A mark of everything a run of this job reads: while it stands, the same crash comes again."""
    try:
        found = (job_records.location(job) / "preview.mp4").stat()
        video = [found.st_size, found.st_mtime_ns]
    except OSError:
        video = None
    read = [job.get("subjectAnchors") or [], job.get("opponentAnchors") or [], video, run_files.made_by()]
    return hashlib.sha256(json.dumps(read, sort_keys=True, default=str).encode()).hexdigest()[:16]


def picked_runs(job):
    """pick-runs.json of a job; reading.Damaged when it does not hold what note_run wrote."""
    path = job_records.location(job) / PICK_RUNS
    runs = reading.answers(path, [])
    if not all(isinstance(run, dict) and isinstance(run.get("mark"), list) and "why" in run for run in runs):
        raise reading.Damaged(path)
    return runs


def note_run(job, why=None, crash=None):
    """What a run that just ended says of the marks it was given and did not store: why None, it looked at
    the pictures and brought nothing; else what stopped it before it could tell, which is no answer."""
    stored = {(a["frame"], *a["points"][0]) for a in job.get("subjectAnchors") or [] if a.get("points")}
    missed = [(a["frame"], *a["points"][0]) for a in job_line.asked_runs.get(job["id"]) or [] if a.get("points")]
    if not (missed := [mark for mark in missed if mark not in stored]):
        return
    path = job_records.location(job) / PICK_RUNS
    try:
        kept = picked_runs(job)
        more = {"crash": crash, "state": run_input(job)} if crash else {}
        atomic.write_text(path, json.dumps([*kept, *({"mark": mark, "why": why, **more} for mark in missed)][-100:],
                                           ensure_ascii=False))
    except OSError:
        webapp.app.logger.exception("Cannot note how the run of job %s ended", job["id"])


writing = Lock()        # held while results and the meta.json that describes them are saved
