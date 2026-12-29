"""Pointing at a person in a scene (routes), and what follows a run of one."""

import contextlib
import re
import time

from flask import abort, request, send_file
import cv2

from clip2rig import cast_history, job_cache, reading
from clip2rig import transitions
from clip2rig.tracking import point_check, point_pictures, pointing
from clip2rig import scenes as scene_store
from clip2rig.tracking import cast, pending
from clip2rig.job_cache import JobCache
from clip2rig.web import (
    webapp, job_records, anchor_rules, cast_scanning, camera_api, run_planning, run_queue, track_api,
    question_api, answer_api, point_check_api,
)


def check_followed(job_id):
    """After a run of a member of a pointed scene: see whether two follows are on one body."""
    for scene in scene_store.list_scenes(webapp.SCENES):
        if any(member["job"] == job_id for member in scene["members"]):
            follow_scene(scene["id"])


run_queue.follow_run = check_followed


def follow_scene(scene_id):
    """Where a pointed scene still has its follow to check: two follows on one
    body in a shot become open questions, and those members are tracked again
    without it; where that would empty a rig, the one they have stays. It stays
    to be checked until every member is tracked and that is done: the questions
    are written, and no run is left that would be taken."""
    folder = webapp.SCENES / f"{scene_id}.cast"
    with cast.lock(folder):
        record = pointing.read(folder)
        if not record["follow"]:
            return
        deck = cast.Cast(webapp.SCENES, webapp.JOBS, scene_id, job_records.find_job)
        if not deck.members or camera_api.busy(deck):
            return
        complete = [(member, job) for member, job in deck.members if job["status"] == "complete"]
        tracked = {job["id"]: JobCache(job_records.location(job) / "preview.mp4").tracked_boxes(any_version=True)
                   for _, job in complete if job.get("subjectAnchors")}
        pointing.followed_one_body(record, deck.members, tracked, deck.members[0][1]["media"])
        absent = question_api.absent_said(deck.members)
        # the members whose anchors still hold a body that now waits for a person, and can be tracked without it
        holding = set()
        for _, job in complete:
            if not any(e["job"] == job["id"] and e["state"] == "open" for e in record["entries"]):
                continue
            target = pointing.anchors(job, record, absent[job["id"]])[0]
            if answer_api.given_places(target) != answer_api.given_places(job.get("subjectAnchors") or []) \
                    and not point_check_api.no_sure_answer(record, job, target):
                holding.add(job["id"])
        pointing.save(folder, record)
        result = {"started": [], "kept": [], "failed": []}
        # not one whose last run failed: every try would start the next
        if ready := {job["id"] for _, job in complete if job["id"] in holding and not job.get("error")}:
            run_pointed(deck, record, "agent", result, only=ready)
        for failed in result["failed"]:
            webapp.app.logger.warning("Cannot track %s again: %s", failed["member"], failed["error"])
        if len(complete) == len(deck.members) and not holding:
            pointing.save(folder, {**pointing.read(folder), "follow": False})


def checked_answers(record, deck, payload):
    """(shots said "right", {shot: the new answer of one}) of a "checked" request; ValueError or a
    refusal (words, code) when it cannot be taken as a whole."""
    said = payload["checked"]
    if not isinstance(said, dict):
        raise ValueError('"checked" is {shot number: {"code", "right": true | "answer", "nobody"}}.')
    waiting = pointing.unchecked(record)
    stored = cast._read(deck.folder / "point" / record["version"] / "check.json", {})
    right, again = [], {}
    for shot, item in said.items():
        number = int(shot) if shot.isdigit() else -1
        if not isinstance(item, dict) or ("answer" in item) == (item.get("right") is True):
            raise ValueError(f'Shot {shot}: exactly one of "right": true or "answer" is needed.')
        if number not in waiting or shot not in stored \
                or item.get("code") != pointing.code_of(waiting[number]) != None \
                or item.get("code") != stored[shot]["code"]:
            raise LookAgain(f"Shot {shot} is no longer as the checked picture showed it: get a new check picture, then answer.")
        unnamed = stored[shot]["unnamed"]
        nobody = item.get("nobody", [])
        if nobody is not True and not (isinstance(nobody, list) and set(nobody) <= set(unnamed)):
            raise ValueError(f'Shot {shot}: "nobody" is true or a list of the boxes {", ".join(unnamed)}.')
        answer = item.get("answer")
        if isinstance(answer, dict) and any(key.startswith("changes") for key in answer):
            again[shot] = answer
            continue
        left = [] if nobody is True else [name for name in unnamed if name not in nobody]
        if answer is None:
            if stored[shot].get("undrawn"):
                raise ValueError(f'Shot {shot}: a box cannot be drawn on the check picture, so do not say "right". Answer again '
                                 'with "answer".')
            right.append(number)
        else:
            if not isinstance(answer, dict):
                raise ValueError(f'Shot {shot}: "answer" needs every character.')
            again[shot] = answer
            # a white box that one of the new boxes now covers has been named
            boxes = {}
            for member in answer.values():
                for row in (member.get("seen", []) if isinstance(member, dict) else []):
                    if isinstance(row, list) and len(row) >= 5 and all(map(pointing._number, row[1:5])):
                        boxes.setdefault(row[0], []).append(row[1:5])
            left = [name for name in left if not any(
                point_check.same_body(box, unnamed[name]["box"]) for box in boxes.get(unnamed[name]["frame"], []))]
        if left:
            raise ValueError(f'Shot {shot}: some bodies are not named ({", ".join(left)}). Who is it? Give a character a box, '
                             'or write "nobody".')
    return right, again


class LookAgain(Exception):
    """The answers that were shown are no longer the ones stored."""


SAW_LONGEST = 200


def split_shots(deck, record, answers, by, result):
    """Take out of `answers` the shots said not to be one shot: say which pictures narrow it down, or cut
    the shot at the frame given."""
    cuts, fps, cut_at = record["cuts"], record.get("fps"), []
    for shot in [s for s, a in answers.items() if isinstance(a, dict) and any(k.startswith("changes") for k in a)]:
        given = answers.pop(shot)
        if not shot.isdigit() or int(shot) >= len(cuts) - 1 or not isinstance(given.get("saw", ""), str) \
                or len(given.keys() - {"saw"}) != 1:
            raise ValueError(f'Shot {shot}: only one of "changes", "changes_between", "changes_at".')
        start, end = cuts[int(shot)], cuts[int(shot) + 1]
        frames = point_pictures.shot_frames(start, end, fps)
        saw = given.pop("saw", "")
        if len(given) != 1 or not isinstance(saw, str):
            raise ValueError(f'Shot {shot}: only one of "changes", "changes_between", "changes_at".')
        ((key, value),) = given.items()
        if key == "changes_at":
            frames_at = value if isinstance(value, list) else [value]
            if not frames_at or any(type(v) is not int or not start < v < end for v in frames_at):
                raise ValueError(f"Shot {shot}: changes_at is a frame number from {start + 1} to {end - 1}.")
            saw = saw.strip()[:SAW_LONGEST]
            if by != "user" and not saw:
                raise ValueError(f'Shot {shot}: to add a cut, write "saw": how the two sides of frame {frames_at[0]} differ.')
            cut_at += [(int(shot), frame, saw) for frame in sorted(set(frames_at))]
            continue
        for pair in value if isinstance(value, list) and value and isinstance(value[0], list) else [value]:
            pair = pair if isinstance(pair, list) and len(pair) == 2 and all(type(v) is int for v in pair) else None
            if key == "changes" and pair and 1 <= pair[0] < pair[1] <= len(frames):
                pair = [frames[pair[0] - 1], frames[pair[1] - 1]]
            elif key != "changes_between" or not pair or not start <= pair[0] < pair[1] < end:
                raise ValueError(f'Shot {shot}: "changes" is two frame numbers on the picture, "changes_between" is two frame '
                                 "numbers of the video, the smaller first.")
            result["between"].append({"shot": int(shot), "frames": pair})
    return cut_at


def narrowing_pictures(deck, record, asked, scene_id):
    folder = point_check_api.pointed_folder(deck, record)
    capture = cv2.VideoCapture(str(deck.video()))
    try:
        for item in asked:
            low, high = item["frames"]
            name = f"between_{low}_{high}.jpg"
            question_api.write_picture(folder / name, lambda out: point_pictures.between_picture(capture, low, high, out / name))
            item["picture"] = f"{point_check_api.point_base(scene_id)}/{record['version']}/{name}"
    finally:
        capture.release()


def cut_shots(deck, record, cut_at, by, result):
    """Add these shot changes to the video. What was answered and asked about the shots cut goes along to
    the halves when the record is next read for the new list (pointing.load)."""
    for shot, frame, saw in cut_at:
        transitions.add_change(deck.video(), frame, by, saw)
        span = (record["cuts"][shot], record["cuts"][shot + 1])
        result["split"].append({"shot": shot, "from": span[0], "to": span[1], "at": frame})


@webapp.app.get("/api/scenes/<scene_id>/point")
def point_view(scene_id):
    """Pictures that ask where each member is: one per shot not answered yet,
    at most "limit" of them, with the task and the members' own crops."""
    deck = cast_scanning.cast_of(scene_id)
    if camera_api.busy(deck):
        return {"status": "running", "detail": "tracking", "shots": []}
    cuts = point_check_api.pointed_cuts(deck)
    if cuts is None:
        return {"status": "running", "detail": "cuts", "shots": []}
    follow_scene(scene_id)          # one left unchecked by a restart or a member that did not finish
    deck = cast_scanning.cast_of(scene_id)
    if camera_api.busy(deck):
        return {"status": "running", "detail": "tracking", "shots": []}
    references = pointing.references(deck.members, job_records.location)
    if unmarked := [entry["id"] for entry in references if not entry["marks"]]:
        return {"error": f"Not known yet who {', '.join(unmarked)} is: place a person's or an agent's mark first."}, 409
    with cast.lock(deck.folder):
        record = point_check_api.pointed_record(deck, cuts)
        pointing.save(deck.folder, record)
    shots = pointing.pages(cuts, record.get("fps"))
    waiting = pointing.unanswered(record, shots, [job["id"] for _, job in deck.members])
    limit = max(1, min(request.args.get("limit", pointing.PER_CALL, type=int), pointing.MOST_PER_CALL))
    asked, drawn = [], 0        # the limit counts pictures, and a shot's pictures stay together
    for page in waiting:
        if asked and drawn + len(page["pictures"]) > limit:
            break
        asked.append(page)
        drawn += len(page["pictures"])
    base = point_check_api.point_base(scene_id)
    folder = point_check_api.pointed_folder(deck, record)
    capture = cv2.VideoCapture(str(deck.video()))
    try:
        question_api.write_picture(folder / "references.jpg",
                      lambda out: point_pictures.references(capture, references, out))
        for page in asked:
            for at, name in enumerate(page["pictures"]):
                if not (folder / name).is_file():
                    first = at * point_pictures.SHOWN
                    question_api.write_picture(folder / name, lambda out: point_pictures.shot_picture(
                        capture, page["frames"][first:first + point_pictures.SHOWN], out / name, first + 1))
    finally:
        capture.release()
    asked_again = question_api.question_pictures(deck, record, question_api.question_list(record, deck.members), base)
    media = deck.members[0][1]["media"]
    return {"status": "ready", "version": record["version"],
            "task": point_pictures.task(media["width"], media["height"],
                                         any(len(page["pictures"]) > 1 for page in asked)), "questions": asked_again,
            "members": [{"id": member["id"], "label": member["label"]} for member, _ in deck.members],
            "references": f"{base}/{record['version']}/references.jpg",
            "referencesSize": point_pictures.size(folder / "references.jpg"),
            "shots": [{**page, "picture": f"{base}/{record['version']}/{page['picture']}",
                       "pictures": [f"{base}/{record['version']}/{name}" for name in page["pictures"]],
                       "size": point_pictures.size(folder / page["picture"])} for page in asked],
            "changes": transitions.said(deck.video()),
            "open": len(waiting), "total": len(shots), "pictures": sum(len(p["pictures"]) for p in waiting),
            "farApart": [{"shot": p["shot"], "seconds": p["apart"]} for p in shots if "apart" in p],
            **point_check_api.point_state(deck, record)}


@webapp.app.get("/api/scenes/<scene_id>/point/<version>/<name>")
def point_picture(scene_id, version, name):
    deck = cast_scanning.cast_of(scene_id)
    if not re.fullmatch(r"[0-9a-f]{12}", version) \
            or not re.fullmatch(r"(references|(shot|ask|check)_\d{3,6}(_\d)?|between_\d+_\d+)\.jpg", name):
        abort(404)
    path = deck.folder / "point" / version / name
    if not path.is_file():
        abort(404)
    if name.startswith("check_"):
        with cast.lock(deck.folder):
            seen = cast._read(path.with_name("fetched.json"), [])
            if name not in seen:
                cast._write(path.with_name("fetched.json"), [*seen, name])
    return send_file(path, mimetype="image/jpeg", max_age=0)


def cast_folders():
    return [webapp.SCENES / name for name in reading.names(webapp.SCENES) if name.endswith(".cast")]


def entries_beside(video, low, high):
    """[(scene folder, [entries])]: what every scene of this video holds in [low, high) - answers, questions,
    whatever their state."""
    key, keys, found = job_cache.video_key(video), {}, []

    def same(job_id):
        if job_id not in keys:
            path = webapp.JOBS / job_id / "preview.mp4"
            keys[job_id] = path.is_file() and job_cache.video_key(path) == key
        return keys[job_id]

    for folder in cast_folders():
        try:
            entries = pointing.read(folder)["entries"]
        except reading.Unreadable:      # stops the video of its scene and no other
            scene = scene_store.load_scene(webapp.SCENES, folder.stem)
            if scene and any(same(member["job"]) for member in scene["members"]):
                raise
            continue
        if here := [e for e in entries if e["span"][0] < high and e["span"][1] > low and same(e["job"])]:
            found.append((folder, here))
    return found


def anchors_left(beside, low, high):
    """What a drop does not take away: the marks the dropped answers had put into the videos and that
    still stand as they wrote them. A mark a person added or changed is not among them."""
    left, dropped = [], [e for _, entries in beside for e in entries]
    for job_id in sorted({e["job"] for e in dropped}):
        job = job_records.find_job(job_id)
        frames = sorted({a["frame"] for a in (job or {}).get("subjectAnchors") or []
                         if low <= a["frame"] < high
                         and any(pointing.wrote(e, job["media"], a) for e in dropped if e["job"] == job_id)})
        if frames:
            left.append({"job": job_id, "frames": frames})
    return {"anchorsLeft": left, "say": "These marks were saved in the video and remain. Remove them (a person): "
            + "; ".join(f"rigctl.py track {item['job']} " + " ".join(f"--remove {f}" for f in item["frames"])
                        + " --person" for item in left)} if left else {}


def drop_entries(beside, low, high, fps):
    """Remove these answers and what they said of absence; says what each was."""
    said = []
    # all are read before the first is changed: one that cannot be leaves every answer where it was
    away = {folder: reading.answers(folder / "not-here.json", {}) for folder, _ in beside}
    for folder, entries in beside:
        scene = scene_store.load_scene(webapp.SCENES, folder.stem) or {}
        members = {m["job"]: m["id"] for m in scene.get("members", ())}
        said += [{"scene": scene.get("name", folder.stem), "member": members.get(e["job"], e["job"]), "by": e["by"],
                  "frames": e["span"], "was": question_api.said_words(e, fps)} for e in entries]
        for job_id in {e["job"] for e in entries}:
            whose = {e["by"] == "user" for e in entries if e["job"] == job_id and (e["screen"] or not e["rows"])}
            absent = [item for item in away[folder].get(job_id, ())
                      if low <= item[0] and item[1] <= high and (len(item) == 2) in whose]
            pointing.forget(folder, job_id, {e["id"] for e in entries if e["job"] == job_id}, absent)
    return said


@contextlib.contextmanager
def every_cast_lock(scene_id):
    """The locks of all scenes, in one order: an answer of another scene waits while a change is taken back."""
    folders = sorted({webapp.SCENES / f"{scene_id}.cast", *cast_folders()})
    with contextlib.ExitStack() as held:
        for folder in folders:
            held.enter_context(cast.lock(folder))
        yield


@webapp.app.post("/api/scenes/<scene_id>/point/uncut")
def point_uncut(scene_id):
    """{"frame", "by", "drop"}: take an added shot change back, while no scene of the video holds anything
    about the shots beside it. A person's change is a person's to take back; a person may say "drop": true,
    which removes what is beside it in every scene, their own included, and the whole shot is asked again."""
    with every_cast_lock(scene_id):
        deck = cast_scanning.cast_of(scene_id)
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return webapp.NOT_AN_OBJECT
        if refused := anchor_rules.bad_by(payload) or anchor_rules.old_page(payload):
            return refused
        by, frame, drop = payload.get("by") or "agent", payload.get("frame"), payload.get("drop") is True
        if camera_api.busy(deck):
            return {"error": "A person is being tracked. Do it again when it ends."}, 409
        changes = [c for c in transitions.said(deck.video()) if c["frame"] == frame]
        if not changes:
            return {"error": "There is no cut added by hand at that frame."}, 404
        cuts = point_check_api.pointed_cuts(deck)
        if cuts is None:
            return {"error": "Cuts are being found, try again later."}, 409
        record = point_check_api.pointed_record(deck, cuts)
        # the two shots this change lies between
        low = max((c for c in cuts if c < frame), default=0)
        high = min((c for c in cuts if c > frame), default=deck.members[0][1]["media"]["frameCount"])
        if by != "user" and (drop or any(c["by"] == "user" for c in changes)):
            return {"error": "A person's cuts, and dropping an answer, are for a person only."}, 403
        pointing.save(deck.folder, record)
        beside = entries_beside(deck.video(), low, high)
        if beside and not drop:
            return {"error": "The cut is kept because there is an answer or a question next to it: answer both halves."}, 409
        dropped = drop_entries(beside, low, high, record.get("fps"))
        transitions.remove_change(deck.video(), frame)
        record = point_check_api.pointed_record(deck, point_check_api.pointed_cuts(deck))
        pointing.save(deck.folder, record)
        return {"removed": frame, "dropped": dropped, **anchors_left(beside, low, high), "version": record["version"],
                "stale": question_api.stale_members(deck.members),
                **({"staleCamera": camera} if (camera := question_api.stale_camera(deck.members[0][1]["id"])) else {})}


@webapp.app.post("/api/scenes/<scene_id>/point")
def point_answer(scene_id):
    """{"version", "answers": {shot: {member: {"seen", "sure", "screen"}}}, "by", "run"}.
    The members are tracked again once every shot has an answer, or with "run"."""
    with cast.lock(webapp.SCENES / f"{scene_id}.cast"):
        return answer_point(scene_id)


def answer_point(scene_id):
    camera_api.camera_names.touch(scene_id)
    deck = cast_scanning.cast_of(scene_id)
    limit = 1024 * 1024
    request.max_content_length = limit + 1      # a chunked body has no length to check
    if (request.content_length or 0) > limit or len(request.get_data()) > limit:
        return {"error": "The answer is too large."}, 413
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return webapp.NOT_AN_OBJECT
    if refused := anchor_rules.bad_by(payload) or anchor_rules.old_page(payload):
        return refused
    by = payload.get("by") or "agent"
    if camera_api.busy(deck):
        return {"error": "A person is being tracked. Answer again when it ends."}, 409
    cuts = point_check_api.pointed_cuts(deck)
    media = deck.members[0][1]["media"]
    if cuts is None or payload.get("version") != pointing.version(cuts, media):
        return {"error": "The picture changed (the video changed its frame count, or it was not looked at). Get a new one with GET, then answer."}, 409
    record = point_check_api.pointed_record(deck, cuts)
    shots = pointing.pages(cuts, record.get("fps"))
    if "confirm" in payload and by != "user":
        return {"error": "Only a person can confirm an open question (by: user)."}, 400
    absent = question_api.absent_said(deck.members)
    result = {"started": [], "kept": [], "failed": [], "between": [], "split": []}
    look = "checked" in payload
    try:
        right, again = checked_answers(record, deck, payload) if look else ([], payload.get("answers", {}))
        if not isinstance(again, dict):
            raise ValueError('"answers" is an object {shot number: {character: ...}}.')
        again = dict(again)
        cut_at = split_shots(deck, record, again, by, result)
        said = pointing.checked(again, shots, deck.members, by)
        for shot, people in pointing.confirmed(record, payload.get("confirm", []), deck.members, absent).items():
            said[shot] = {**said.get(shot, {}), **people}
    except LookAgain as error:
        return {"error": str(error)}, 409
    except ValueError as error:
        return {"error": str(error)}, 400
    held = []
    if by == "agent":
        for shot, people in said.items():
            start, end = cuts[int(shot)], cuts[int(shot) + 1]
            for job_id in [job_id for job_id in people if anchor_rules.persons_answer_there(job_id, start, end) and not any(
                    e["by"] == "user" for e in pointing._entries(record, job_id, (start, end)))]:
                del people[job_id]
                held.append((int(shot), job_id, "person_unfinished"))
    for shot, people in said.items() if by == "user" else ():
        for _, job in deck.members:
            if job["id"] in people:
                pending.settle(webapp.SCENES, webapp.JOBS, job, [(cuts[int(shot)], cuts[int(shot) + 1])])
    if by == "user":
        record = {**record, "entries": pointing.read(deck.folder)["entries"]}
    before = {(shot, e["job"]): e for shot, entries in pointing.unchecked(record).items() for e in entries}
    looked = {}
    if look:        # who looked, when, and whether the page with the shot was ever asked for: said, not forbidden
        folder = deck.folder / "point" / record["version"]
        pages, seen = cast._read(folder / "check.json", {}), cast._read(folder / "fetched.json", [])
        for shot in [*right, *map(int, said)]:
            names = pages.get(str(shot), {}).get("pages") or ["never"]
            looked[shot] = {"by": by, "at": time.time(), "fetched": all(name in seen for name in names)}
    unseen = sorted(shot for shot, check in looked.items() if not check["fetched"])
    stored, left = pointing.take(record, {shot: people for shot, people in said.items() if not look},
                                 deck.members, absent)
    for shot, people in said.items() if look else ():
        more, kept = pointing.take(record, {shot: people}, deck.members, absent, check=looked[int(shot)])
        stored, left = stored | more, [*left, *kept]
    for shot in [*right, *(int(shot) for shot in said if look)]:
        pointing.release(record, shot, deck.members, looked[shot])
    # questions from over a cut or waiting for a person are not answers thrown away
    left = sorted([*held, *(item for item in left if item[2] != "carried_question"
                            and not (look and item[2] == "open_question"))])
    pointing.save(deck.folder, record)
    names = {job["id"]: member for member, job in deck.members}
    if look:
        result["unseen"] = unseen
        result["changedByCheck"] = [
            {"shot": int(shot), "member": names[job]["id"], "label": names[job]["label"], "was": was, "now": now}
            for shot, people in said.items() for job in people
            if (was := question_api.said_words(before.get((int(shot), job)), record.get("fps")))
            != (now := question_api.said_words(next(iter(pointing._entries(
                record, job, (record["cuts"][int(shot)], record["cuts"][int(shot) + 1]))), None), record.get("fps")))
            and (int(shot), job) in before]
    if cut_at:
        cut_shots(deck, record, cut_at, by, result)
        cuts = point_check_api.pointed_cuts(deck)
        record = point_check_api.pointed_record(deck, cuts)
        pointing.save(deck.folder, record)
        shots = pointing.pages(cuts, record.get("fps"))
    if result["between"]:
        narrowing_pictures(deck, record, result["between"], scene_id)
    waiting = pointing.unanswered(record, shots, [job["id"] for _, job in deck.members])
    result.update({"recorded": len(stored), "open": len(waiting),
                   "ignored": [{"shot": shot, "member": names[job]["id"], "label": names[job]["label"], "why": why}
                               for shot, job, why in left]})
    # a person's own answers wait for no look at an agent's
    start = payload.get("run")      # said "no": nothing is started by this request
    if start is not False and (not waiting or start is True) and (by == "user" or not pointing.unchecked(record)):
        run_pointed(deck, record, by, result)
    if start is not False:
        follow_scene(scene_id)
    # the follow may have asked more meanwhile
    record = pointing.read(deck.folder)
    deck = cast_scanning.cast_of(scene_id)
    result["questions"] = question_api.question_list(record, deck.members)
    result.update(point_check_api.point_state(deck, record))
    if result["split"]:
        if stale := question_api.stale_members(deck.members):
            result["stale"] = stale
        if camera := question_api.stale_camera(deck.members[0][1]["id"]):
            result["staleCamera"] = camera
    return result, 202 if result["started"] else 200


def run_pointed(deck, record, by, result, only=None):
    """Track every member whose anchors the stored answers change, or who has no
    rig yet. by: who starts it; each anchor keeps the word of its own answer.
    only: these jobs, again in any case, and not to be undone: what they lose
    waits for a person."""
    cuts = record["cuts"]
    for member, job in deck.members:
        if only is not None and job["id"] not in only:
            continue
        absent = pointing.person_absent(webapp.SCENES, job["id"])
        target, used, kept = pointing.anchors(job, record, absent)
        # a person has spoken there since: that answer is over
        pointing.mark(deck.folder, [e["id"] for e in kept], "ended")
        result["kept"] += [{"member": member["id"], "shot": pointing.shot_of(cuts, e["span"])} for e in kept]
        before = job.get("subjectAnchors") or []
        answered_ = any(e["job"] == job["id"] for e in record["entries"])
        # no rig: track from their own marks, outside shots answered "not there"
        gone = [e["span"] for e in used if e["screen"] or not e["rows"]]
        marks = [a for a in answer_api.anchors_in(before, 0, job["media"]["frameCount"])
                 if not any(start <= a["frame"] < end for start, end in gone)]
        if only is None and marks and not job_records.has_rig(job) and not answer_api.anchors_in(target, 0, job["media"]["frameCount"]):
            pointing.note_absent(deck.folder, job, used)
            refused_, code = track_api.start_track(job["id"], run_planning.rerun_payload(job, marks, by))
            if code == 202:
                result["started"].append(member["id"])
            else:
                result["failed"].append({"member": member["id"], "error": refused_.get("error")})
            continue
        # a rig that does not know a change of the shot list is tracked again with the marks it has
        if only is None and not question_api.unknown_cuts(job) and (not answered_ or job["status"] == "complete"
                                                       and answer_api.anchor_places(target) == answer_api.anchor_places(before)):
            pointing.note_absent(deck.folder, job, used)
            pointing.mark(deck.folder, [e["id"] for e in used], "applied")
            continue
        if point_check_api.no_sure_answer(record, job, target):     # the questions stay open and the rig stays as it is
            result["kept"].append({"member": member["id"], "why": "no sure answer"})
            continue
        if why := anchor_rules.handwork_refusal(job, by):
            result["failed"].append({"member": member["id"], "error": why})
            continue
        said_absent = pointing.note_absent(deck.folder, job, used)
        parts = [{"entry": e["id"], "by": e["by"], "span": e["span"], "before": answer_api.anchors_in(before, *e["span"]),
                  "after": answer_api.anchors_in(target, *e["span"]),
                  "absent": [said for said in said_absent if said[:2] == e["span"]]} for e in used + kept]
        pointing.save(deck.folder, {**pointing.read(deck.folder), "follow": True})
        refused_, code = answer_api.rerun_member(job, target, by, authored=True)
        if code != 202:
            result["failed"].append({"member": member["id"], "error": refused_.get("error")})
            continue
        result["started"].append(member["id"])
        if refused_.get("correctionsWillSetAside"):
            result.setdefault("correctionsWillSetAside", {})[member["id"]] = refused_["correctionsWillSetAside"]
        if only is None and parts:
            cast_history.add(deck.folder, {
                "kind": "point", "job": job["id"], "label": member["label"],
                "by": "user" if any(p["by"] == "user" for p in parts) else "agent",
                "start": min(p["span"][0] for p in parts), "end": max(p["span"][1] for p in parts),
                "parts": parts})
