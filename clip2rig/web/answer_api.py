"""Applying an answer about who is who, and taking it back (routes)."""

from flask import request

from clip2rig import agent_queue
from clip2rig import scene_guard
from clip2rig import cast_history
from clip2rig.interchange import quality
from clip2rig.tracking import pointing
from clip2rig.tracking import cast, claims
from clip2rig.job_cache import AGENT, PERSON, trust
from clip2rig.web import (
    webapp, job_records, job_line, anchor_rules, cast_scanning, camera_api, run_planning, track_api,
    question_api,
)


@webapp.app.post("/api/scenes/<scene_id>/cast")
def cast_answer(scene_id):
    """{"id", "answer": candidate number | "not_here" | "other" | "undo" | "at" | "undo_last", "by"}.
    "undo" takes the id of an entry of notHere; "at" takes a member's job as id, with "frame" and
    "point": the person shown by hand; "undo_last" takes back the newest answer.
    {"answers": [{"id", "answer", ...}], "by"}: several at once, see answer_many."""
    # One answer at a time for a scene: the check of who holds whom and the start of the run are one step.
    with cast.lock(webapp.SCENES / f"{scene_id}.cast"):
        return answer_cast(scene_id)


def answer_cast(scene_id):
    camera_api.camera_names.touch(scene_id)
    deck = cast_scanning.cast_of(scene_id)
    payload = request.get_json(silent=True) if (request.content_length or 0) <= question_api.MOST_ANSWER_BYTES else None
    many = isinstance(payload, dict) and "answers" in payload
    if (request.content_length or 0) > (question_api.MOST_ANSWER_BYTES if many else 4096):
        return {"error": "The answer is too large."}, 413
    if not isinstance(payload, dict) or not (many or isinstance(payload.get("id"), str)):
        return {"error": "{\"id\", \"answer\"} is needed."}, 400
    answer = payload.get("answer")
    if not many and not is_answer(answer):
        return {"error": question_api.NOT_AN_ANSWER}, 400
    by = payload.get("by")
    if by not in (None, *anchor_rules.CONFIRMERS):
        return {"error": "by is \"user\" or \"agent\"."}, 400
    if refused := anchor_rules.old_page(payload):
        return refused
    by = by or "agent"
    if many:
        return answer_many(deck, payload["answers"], by)
    try:
        if answer == "undo_last":
            return undo_last(deck, by)
        if answer == "at":
            if type(payload.get("frame")) is int:
                refuse_said(deck, by, deck.stored_at(payload["id"], payload["frame"]))
            return shown_by_hand(deck, payload, by)
        if answer == "not_here":
            question = deck.question(payload["id"])
            refuse_said(deck, by, [deck.stored(payload["id"])])
            anchor_rules.keep_persons(question["job"], question["start"], question["end"], by)
            deck.not_here(payload["id"], by)
            cast_history.add(deck.folder, job_records.answered("not_here", deck, question, by))
            return {"recorded": "not_here"}
        if answer == "unsure":
            return cannot_tell(deck, payload["id"], by, payload.get("reason"))
        if answer == "drop":
            return question_api.drop_pick(deck, payload["id"], by)
        if answer == "undo":
            deck.undo_not_here(payload["id"], by)
            return {"undone": "not_here"}
        if answer == "other":
            question = deck.question(payload["id"])
            return {"manual": {"job": question["job"], "frames": [question["start"], question["end"] - 1],
                               "how": f"POST /api/videos/{question['job']}/track with a mark within these frames"}}
        question = deck.question(payload["id"])
        refuse_said(deck, by, [deck.stored(payload["id"])])
        if refused := while_tracking(deck, question["job"]):
            return refused
        anchor_rules.keep_persons(question["job"], question["start"], question["end"], by)
        picked = deck.pick(payload["id"], answer, AGENT if by == "agent" else PERSON)
    except (cast.Unknown, cast.Taken) as error:
        return {"error": str(error)}, 409
    except ValueError as error:
        return {"error": str(error)}, 400
    job = job_records.rigged_job(picked["job"])
    had = job.get("subjectAnchors", [])
    had = question_api.without_guesses(had, guessed_in(question))
    anchors = agent_queue.anchors_for_round(had, [picked["anchor"]])
    result, code = mark_member(deck, job, picked["anchor"], anchors,
                               {**job_records.answered("pick", deck, question, by), "question": payload["id"], "answer": answer})
    if code == 202 and picked["lost"]:
        # hidden in the scene until tracked again, so no run is started for them
        result = {**result, "lost": picked["lost"]}
    return result, code


def is_answer(answer):
    return type(answer) is int or answer in ("not_here", "unsure", "other", "undo", "at", "drop", "undo_last")


def cannot_tell(deck, question_id, by, reason):
    if by != "agent":
        raise ValueError(question_api.UNSURE_IS_AN_AGENTS)
    reason = str(reason or "").strip()
    if not (least := quality.rig_qa_verdict.MIN_REASON) <= len(reason) <= 500:
        raise ValueError(f"\"unsure\" needs a \"reason\" of {least} to 500 characters: what the picture does not show.")
    deck.cannot_tell(question_id, reason)
    return {"recorded": "unsure"}


def refuse_said(deck, by, questions):
    """Raise where an agent answers what it has said it cannot tell."""
    if by == "agent" and deck.passed_on([q for q in questions if q]):
        raise cast.Taken(question_api.SAID_CANNOT_TELL)


def guessed_in(question):
    """[(start, end)] a picked candidate voids the app's own anchors in: no anchor in the shot of such a
    question counts, so its guess there steers no more. A "gone" question's shot keeps them."""
    return [] if "gone" in question else [(question["start"], question["end"])]


def answer_many(deck, items, by):
    """Several answers in the order given, each member tracked once for all of theirs. A refused answer
    says why and stops nobody else's. {"results": [one for each answer], "runs": [{"id", "name", "lost"?}]}."""
    if not isinstance(items, list) or not items or \
            not all(isinstance(item, dict) and isinstance(item.get("id"), str) for item in items):
        return {"error": "answers is a list of {\"id\", \"answer\"}."}, 400
    results, marked = [], {}
    for item in items:
        results.append({"id": item["id"]})
        try:
            results[-1].update(answer_one(deck, item, len(results) - 1, by, marked))
        except (cast.Unknown, cast.Taken, ValueError) as error:
            results[-1]["error"] = str(error)
    runs, not_started = [], []
    for job_id, member in marked.items():
        job = member["job"]
        anchors = agent_queue.anchors_for_round(question_api.without_guesses(job.get("subjectAnchors") or [], member["void"]),
                                                [anchor for anchor, _, _ in member["answers"]])
        name = member["answers"][0][1]["label"]
        for anchor, _, _ in member["answers"]:
            note_picked(deck, job_id, anchor)
        try:
            result, code = rerun_member(job, anchors, by)
        except Exception as error:      # the others' runs are under way: say what is and what is not
            webapp.app.logger.exception("Cannot start the run of job %s", job_id)
            job_line.unmark_answer_rerun(job_id)
            result, code = {"error": f"Could not start ({type(error).__name__}). The question is still open: send again."}, 500
        if code != 202:
            for _, _, said in member["answers"]:
                results[said] = {"id": results[said]["id"], "error": result["error"]}
            not_started.append({"id": job_id, "name": name, "error": result["error"]})
            continue
        for anchor, entry, said in member["answers"]:
            previous = next((a for a in job.get("subjectAnchors") or [] if a["frame"] == anchor["frame"]), None)
            cast_history.add(deck.folder, {**entry, "frame": anchor["frame"], "point": anchor["points"][0],
                                           **({"box": anchor["box"]} if anchor.get("box") else {}),
                                           "previous": previous,
                                           "beside": given_places(job.get("subjectAnchors") or [])})
        runs.append({"id": job_id, "name": name, **aside_of(result)})
    for result in results:       # whoever is tracked again anyway has lost nothing that is not seen to
        if lost := [other for other in result.pop("lost", []) if other["job"] not in {run["id"] for run in runs}]:
            result["lost"] = lost
    return {"results": results, "runs": runs,
            **({"notStarted": not_started} if not_started else {})}, 202 if runs else 200


def answer_one(deck, item, at, by, marked):
    """What is said of one answer of several. A mark is put in marked, {job id: {"job", "answers"}}, with its
    place at in the results, and the deck is told of it, so that the answers after it find the question closed and the body taken."""
    answer = item.get("answer")
    if not is_answer(answer) or answer == "undo_last":
        raise ValueError("undo_last is sent alone." if answer == "undo_last" else question_api.NOT_AN_ANSWER)
    if answer == "not_here":
        question = deck.question(item["id"])
        refuse_said(deck, by, [deck.stored(item["id"])])
        anchor_rules.keep_persons(question["job"], question["start"], question["end"], by)
        deck.not_here(item["id"], by)
        cast_history.add(deck.folder, job_records.answered("not_here", deck, question, by))
        return {"recorded": "not_here"}
    if answer == "undo":
        deck.undo_not_here(item["id"], by)
        return {"undone": "not_here"}
    if answer == "unsure":
        return cannot_tell(deck, item["id"], by, item.get("reason"))
    if answer == "other":
        question = deck.question(item["id"])
        return {"manual": {"job": question["job"], "frames": [question["start"], question["end"] - 1]}}
    by_hand = answer == "at"
    if by_hand:
        frame = item.get("frame")
        if type(frame) is not int or not any(member["job"] == item["id"] for member, _ in deck.members):
            raise ValueError("id must be the job of a person in the scene, with frame and point.")
        question = {"job": item["id"], "start": item.get("start", frame), "end": item.get("end", frame + 1)}
        refuse_said(deck, by, deck.stored_at(item["id"], frame))
    else:
        question = deck.question(item["id"])
        refuse_said(deck, by, [deck.stored(item["id"])])
    if refused := while_tracking(deck, question["job"]):
        return refused[0]
    anchor_rules.keep_persons(question["job"], question["start"], question["end"], by)
    if by_hand:
        anchor_rules.keep_persons(question["job"], frame, frame + 1, by)
    job = marked[question["job"]]["job"] if question["job"] in marked else job_records.rigged_job(question["job"])
    lost = []
    if by_hand:
        anchor = {"frame": frame, "points": [item.get("point")]}
        anchor_rules.subject_marks([anchor], job["media"])
        question_api.refuse_taken(deck, question["job"], anchor, by)
    else:
        picked = deck.pick(item["id"], answer, AGENT if by == "agent" else PERSON)
        anchor, lost = picked["anchor"], picked["lost"]
    member = marked.setdefault(question["job"], {"job": job, "answers": [], "void": []})
    if not by_hand:
        member["void"] += guessed_in(question)
    entry = job_records.answered("hand" if by_hand else "pick", deck, question, by)
    if not by_hand:     # a failed run is repeated by the pick itself, its box with it
        entry = {**entry, "question": item["id"], "answer": answer}
    member["answers"].append((anchor, entry, at))
    claim = {**anchor, "confirmed": "agent"} if by == "agent" else anchor
    deck.members = [(who, {**record, "subjectAnchors": [
        *(a for a in record.get("subjectAnchors") or [] if a["frame"] != anchor["frame"]), claim]}
        if who["job"] == question["job"] else record) for who, record in deck.members]
    return {"picked": "at" if by_hand else answer, "job": question["job"], **({"lost": lost} if lost else {})}


def while_tracking(deck, target):
    """A pick for job `target` while members of the scene are tracked: a refusal, or None with the deck told
    who those runs were given. Their anchors are stored when they end; what a run was given is held already,
    and nothing else a running job does changes who may be picked here."""
    running = [(member, job) for member, job in deck.members if job["status"] == "running"]
    for member, job in running:
        if job["id"] == target:
            return {"error": f"{member['label']} is being tracked, so questions about this person wait until it ends; "
                             "questions about others can be answered now."}, 409
    if any(job["id"] not in job_line.asked_runs for _, job in running):
        return {"error": "A person is being tracked. Answer again when it ends."}, 409
    given = {job["id"]: {a["frame"]: a for a in [*(job.get("subjectAnchors") or []), *job_line.asked_runs[job["id"]]]}
             for _, job in running}
    deck.members = [(member, {**job, "subjectAnchors": list(given[job["id"]].values())} if job["id"] in given
                     else job) for member, job in deck.members]
    return None


def note_picked(deck, job_id, anchor, at=None):
    """Before the run of a pick or a mark: the question of the shot it answers is closed for good."""
    frame = anchor["frame"] if at is None else at
    for shot in deck.open_shots():
        if shot["job"] == job_id and shot["start"] <= frame < shot["end"]:
            deck.note_picked(job_id, anchor, shot.get("gone") or [[shot["start"], shot["end"]]])


def anchor_places(anchors):
    """Where the anchors are that somebody gave, to tell whether anything changed."""
    return [[a["frame"], a.get("points"), a.get("box")] for a in anchors]


def given_places(anchors):
    """anchor_places() without the app's own, which every run chooses again."""
    return anchor_places(a for a in anchors if not a.get("auto"))


def anchors_in(anchors, start, end):
    """The anchors somebody gave in these frames, as an answer's history keeps them."""
    return [a for a in anchors if start <= a["frame"] < end and not a.get("auto")]


def undo_point(deck, entry, by):
    """Give a member the anchors it had before an answer to the pictures, and ask
    about those shots again. An author takes back only what is theirs to change."""
    job = next(job for _, job in deck.members if job["id"] == entry["job"])
    absent = pointing.person_absent(webapp.SCENES, job["id"])
    mine = [p for p in entry["parts"] if scene_guard.may_change(by, p["by"] == "user")]
    if not mine:
        return {"error": "This answer is a person's: only a person can drop it."}, 409
    others = [p for p in entry["parts"] if p not in mine]
    stored = job.get("subjectAnchors") or []
    asked = pointing.open_spans(webapp.SCENES, job)     # what waits for a person is neither compared nor given back
    free = lambda places: [p for p in places if not any(start <= p[0] < end for start, end in asked)]
    target, undone, unrun = list(stored), [], []
    for part in mine:
        start, end = part["span"]
        now = free(given_places(anchors_in(stored, start, end)))
        if now == free(given_places(part["after"])) and scene_guard.may_change(
                by, scene_guard.decided(job, absent, start, end) is not None):
            undone.append(part)
            here = {a["frame"] for a in target if start <= a["frame"] < end}
            back = [a for a in part["before"]
                    if a["frame"] in here or not any(s <= a["frame"] < e for s, e in asked)]
            target = sorted([*(a for a in target if not start <= a["frame"] < end), *back],
                            key=lambda a: a["frame"])
        elif now == free(given_places(part["before"])):     # its run failed and stored nothing
            unrun.append(part)
    if undone and target and (why := anchor_rules.handwork_refusal(job, by)):
        return {"error": why}, 409
    cast_history.drop(deck.folder, entry)
    if not undone and not unrun:
        return {"error": "The mark was changed elsewhere, so it cannot be undone."}, 409
    pointing.forget(deck.folder, job["id"], [p["entry"] for p in undone + unrun],
                    [said for p in undone + unrun for said in p["absent"]])
    if others:
        cast_history.add(deck.folder, {**entry, "by": "user", "parts": others})
    if not undone:
        return {"undone": "point"}
    # with no anchor at all there is nothing to track: the app would choose somebody by itself
    if not target:
        return {"undone": "point", "rigKept": True}
    return rerun_member(job, target, by, authored=True)


def aside_of(result):
    """What a reply made from the reply of start_track keeps of it."""
    return {key: result[key] for key in ("correctionsWillSetAside",) if result.get(key)}


def rerun_member(job, anchors, by, authored=False):
    job_line.mark_answer_rerun(job["id"])        # before the run is queued: it may end at once
    result, code = track_api.start_track(job["id"], run_planning.rerun_payload(job, anchors, by), *([by] if authored else []))
    if code != 202:
        job_line.unmark_answer_rerun(job["id"])
    return result, code


def mark_member(deck, job, anchor, anchors, entry):
    """Run the member again with this anchor among theirs, and remember how to take it back."""
    previous = next((a for a in job.get("subjectAnchors") or [] if a["frame"] == anchor["frame"]), None)
    note_picked(deck, job["id"], anchor)
    result, code = rerun_member(job, anchors, entry["by"])
    if code == 202:
        cast_history.add(deck.folder, {**entry, "frame": anchor["frame"], "point": anchor["points"][0],
                                       **({"box": anchor["box"]} if anchor.get("box") else {}),
                                       "previous": previous,
                                       "beside": given_places(job.get("subjectAnchors") or [])})
    return result, code


def shown_by_hand(deck, payload, by):
    member = next((member for member, _ in deck.members if member["job"] == payload["id"]), None)
    frame = payload.get("frame")
    if member is None or type(frame) is not int:
        return {"error": "id must be the job of a person in the scene, with frame and point."}, 400
    if refused := while_tracking(deck, member["job"]):
        return refused
    job = job_records.rigged_job(member["job"])
    anchor = {"frame": frame, "points": [payload.get("point")]}
    anchor_rules.subject_marks([anchor], job["media"])
    anchor_rules.keep_persons(member["job"], frame, frame + 1, by)
    anchor_rules.keep_persons(member["job"], payload.get("start", frame), payload.get("end", frame + 1), by)
    question_api.refuse_taken(deck, member["job"], anchor, by)
    anchors = sorted([*(a for a in job.get("subjectAnchors") or [] if a["frame"] != frame), anchor],
                     key=lambda a: a["frame"])
    question = {"job": member["job"], "start": payload.get("start", frame), "end": payload.get("end", frame + 1)}
    return mark_member(deck, job, anchor, anchors, job_records.answered("hand", deck, question, by))


def undo_last(deck, by):
    entry = question_api.last_answer(deck)
    if entry is None:
        return {"error": "There is no answer left to undo."}, 409
    if entry["by"] == "user" and by != "user":
        return {"error": "This answer is a person's: only a person can drop it."}, 409
    if entry["kind"] == "not_here":
        said = next(item for item in deck.said_absent()
                    if (item["job"], item["start"], item["end"]) == (entry["job"], entry["start"], entry["end"]))
        deck.undo_not_here(said["id"], by)
        cast_history.drop(deck.folder, entry)
        return {"undone": "not_here"}
    if camera_api.busy(deck):
        return {"error": "The skeleton is being rebuilt. Undo when it ends."}, 409
    if entry["kind"] == "point":
        return undo_point(deck, entry, by)
    job = job_records.rigged_job(entry["job"])
    stored = job.get("subjectAnchors") or []
    current = next((a for a in stored if a["frame"] == entry["frame"]), None)
    if current is not None and not scene_guard.may_change(by, trust(current) >= PERSON):
        return {"error": "This mark is now a person's: only a person can drop it."}, 409
    if current is None or current["points"][0] != entry["point"]:
        # the run stored nothing, or the mark was changed elsewhere since
        cast_history.drop(deck.folder, entry)
        if current is None:
            return {"undone": entry["kind"]}
        return {"error": "This mark was changed elsewhere, so it cannot be undone."}, 409
    anchors = [a for a in stored if a["frame"] != entry["frame"]]
    if entry["previous"]:
        anchors = sorted([*anchors, entry["previous"]], key=lambda a: a["frame"])
    result, code = rerun_member(job, anchors, by)
    if code == 202:
        cast_history.drop(deck.folder, entry)
    return result, code


def leaves_no_mark(job, gone):
    """Would taking the anchors on the frames of gone away leave the video none that counts?"""
    stay = [a for a in job.get("subjectAnchors") or [] if a["frame"] not in gone]
    lost = claims.overruled(webapp.SCENES, webapp.JOBS, job["id"], stay)
    return not any(not any(start <= a["frame"] < end for start, end in lost) for a in stay)


def offerable(job, queue):
    """The queue without what would be refused of an agent's answer: a box on a body another member has, and
    the check of an anchor that is on one. A tile to pick a box of that is left with none is not asked."""
    def fits(item, box):
        anchor = {"frame": item["frame"], "points": [[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]], "box": box}
        return not anchor_rules.waits_for_a_person(job, {"anchors": [anchor]})
    tasks, checks = ([{**item, "candidates": [c for c in item["candidates"] if fits(item, c["box"])]}
                      for item in queue[key]] for key in ("tasks", "checks"))
    tasks = [item for item, was in zip(tasks, queue["tasks"]) if item["candidates"] or not was["candidates"]]
    tasks = [item for item in tasks if item["candidates"] or not anchor_rules.persons_waiting(job, [item["frame"]])]
    if checks:
        held = anchor_rules.held_marks(job)
        checks = [item for item in checks if item.get("anchor", item["frame"]) not in held
                  and not anchor_rules.persons_waiting(job, [item["frame"]])]
        # "wrong" on the only mark is refused, so offer what can be answered
        checks = [{**item, "only": True} if leaves_no_mark(job, {item.get("anchor", item["frame"])}) else item
                  for item in checks]
    emptied = not (tasks or checks) and bool(queue["tasks"] or queue["checks"])
    return {**queue, "tasks": tasks, "checks": checks, **({"stop": True} if emptied else {})}
