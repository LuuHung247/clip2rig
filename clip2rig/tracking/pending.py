"""What a person has said that no run has stored yet. One rule: a person's answer is replaced only by a person.

Such an answer is a stopped or waiting request of theirs, or their pick whose run failed: unfinished. What is
unfinished, and until when, is decided here and nowhere else. The lists show exactly it, and exactly there it is
theirs: an agent's run does not outdate it, an agent may not answer where it speaks, it claims its bodies like a
stored mark of theirs, and running it again applies what it changes to the marks of that moment.

A person's answer to the pictures of a scene (point.json) that is "pending" - stored, and in no anchor yet - is
one of these: it blocks its shot, claims the bodies of its boxes, and is over (state "ended") when a person says
something else of that shot. A run that stores what it says is running it, not overruling it. Their "open" entries
are questions, which block already; "applied" ones are anchors, "ended" ones are over, and "unchecked" is only
ever an agent's.

A person's later word about the same thing settles it (settle): "not here", another pick or mark of that member
there, the body given to another member, or dropping it. Their word about something else does not: a later mark
request carries the marks still waiting along (carried)."""

from pathlib import Path

from clip2rig import cast_history, ledger, reading
from clip2rig import scenes as scene_store
from clip2rig.job_cache import AGENT, PERSON, JobCache, trust


def _read(path):
    """A file that is there and cannot be read is not "nobody said anything": it raises reading.Unreadable."""
    return reading.answers(Path(path), {})


def shot_spans(folder, job, frames):
    """[(start, end)] of the shots these frames are in; the frame alone while the cuts are not known."""
    video = Path(folder) / "preview.mp4"
    cuts = JobCache(video).cuts(any_version=True) if video.is_file() else None
    if cuts is None:
        return [(frame, frame + 1) for frame in frames]
    edges = sorted({0, *cuts, job["media"]["frameCount"]})
    return [next(((a, b) for a, b in zip(edges, edges[1:]) if a <= frame < b), (frame, frame + 1))
            for frame in frames]


def persons(row):
    """Is this a person's request that says what it changes? One written before requests said so is not."""
    return ledger.sender_of(row) == "user" and row["body"].get("gave") is not None


def overtaken(row, job):
    """Are newer marks of the same thing already in the result of this job, so that the row is not to be run?
    A person's marks are overtaken only by a person's; anything else by any later run."""
    if persons(row) and ledger.points_only(row):       # by name: a run elsewhere says nothing of these frames
        return row["seq"] in job.get("donePersonPoints", ())
    name = "appliedPoints" if ledger.points_only(row) else "appliedPersonSeq" if persons(row) else "appliedSeq"
    return row["seq"] <= (job.get(name) or 0)


def change(row):
    """({frame: anchor} this run request puts, {frames} it takes away)."""
    payload = row["body"].get("payload") or {}
    anchors = payload.get("anchors")
    if not isinstance(anchors, list):
        return {}, set()
    given = {a["frame"]: a for a in anchors if isinstance(a, dict) and "frame" in a}
    gave = row["body"].get("gave")
    if gave is None:        # written before requests said what they change
        return given, set()
    return {frame: given[frame] for frame in gave if frame in given}, {frame for frame in gave if frame not in given}


def payload_now(row, job):
    """The payload to run a person's stopped or waiting run request with: what it changes, applied to the marks the
    job has now. Any other request: as it was written."""
    payload = row["body"]["payload"]
    if not persons(row) or ledger.points_only(row) or payload.get("mode") != "subject":
        return payload
    put, taken = change(row)
    now = {a["frame"]: a for a in job.get("subjectAnchors") or []}
    now.update(put)
    for frame in taken:
        now.pop(frame, None)
    return {**payload, "anchors": [now[frame] for frame in sorted(now)],
            **({"opponentAnchors": job.get("opponentAnchors") or []} if "opponentAnchors" in payload else {})}


def unstored(folder, job, entry):
    """Has no run stored the mark of this person's pick (a history entry), and has nobody of theirs spoken since?"""
    frame = entry.get("frame")
    if frame is None:
        return False
    stored = job.get("subjectAnchors") or []
    gone = [*(job.get("personRemoved") or []), *(a["frame"] for a in job.get("removedAnchors") or [])]
    # stored by the word of who gave it, or a better one: the app's own anchor at the same point is not their answer
    level = PERSON if entry["by"] == "user" else AGENT
    if frame in gone or any(a["frame"] == frame and (a.get("points") or [None])[0] == entry["point"]
                            and trust(a) >= level for a in stored):
        return False
    [(start, end)] = shot_spans(folder, job, [frame])
    return all([a["frame"], a.get("points"), a.get("box")] in entry.get("beside", []) for a in stored
               if start <= a["frame"] < end and trust(a) >= level)


def picks(cast_folder, jobs_dir, job):
    """The person's unfinished picks of job in one scene: the newest of each shot."""
    folder, found, seen = Path(jobs_dir) / job["id"], [], set()
    for entry in reversed(cast_history.read(cast_folder)):
        key = (entry["start"], entry["end"])
        if entry["job"] != job["id"] or entry["kind"] not in ("pick", "hand") or entry["by"] != "user" or key in seen:
            continue
        seen.add(key)
        if not entry.get("settled") and unstored(folder, job, entry):
            found.append(entry)
    return found


def _cast_folders(scenes_dir, job_id):
    return [Path(scenes_dir) / f"{scene['id']}.cast" for scene in scene_store.list_scenes(Path(scenes_dir))
            if any(member["job"] == job_id for member in scene["members"])]


def every_pick(scenes_dir, jobs_dir, job):
    """[(scene id, entry)] the person's unfinished picks of job, of every scene it is in."""
    return [(folder.stem, entry) for folder in _cast_folders(scenes_dir, job["id"])
            for entry in picks(folder, jobs_dir, job)]


def _picks(scenes_dir, jobs_dir, job):
    return [entry for _, entry in every_pick(scenes_dir, jobs_dir, job)]


def _rows(jobs_dir, job):
    """The person's unfinished requests about the marks or points of job."""
    book = ledger.Ledger(jobs_dir)
    return [row for row in [*book.stopped(job["id"]), *book.open()]
            if row["owner"] == job["id"] and row["kind"] in ledger.MARKING and ledger.sender_of(row) == "user"
            and not overtaken(row, job)]


def _job(jobs_dir, job):
    return job if isinstance(job, dict) else {"id": job, **_read(Path(jobs_dir) / job / "meta.json")}


def pointed(scenes_dir, job):
    """[(cast folder, entry)]: the person's pointed answers about job that no run has stored."""
    return [(folder, entry) for folder in _cast_folders(scenes_dir, job["id"])
            for entry in reading.answers(folder / "point.json", {}).get("entries", ())
            if entry["job"] == job["id"] and entry["by"] == "user" and entry["state"] == "pending"]


def marks(scenes_dir, jobs_dir, job, keeping=False):
    """The anchors a person has given job (its record, or its id) that are not stored yet. keeping: asked to
    find what a new word settles; a file of pointed answers that cannot be read then settles nothing."""
    job = _job(jobs_dir, job)
    if "media" not in job:
        return []
    from clip2rig.tracking import pointing       # it imports what imports this module

    try:
        answered = pointed(scenes_dir, job)
    except reading.Unreadable:
        if not keeping:
            raise
        answered = []       # it stays as it is, and listed where it blocks
    found = {anchor["frame"]: {key: anchor[key] for key in ("frame", "points", "box") if key in anchor}
             for _, entry in answered for anchor in pointing._written(entry, job["media"])}
    found |= {entry["frame"]: {"frame": entry["frame"], "points": [entry["point"]],
                              **({"box": entry["box"]} if entry.get("box") else {})}
             for entry in _picks(scenes_dir, jobs_dir, job)}
    for row in _rows(jobs_dir, job):
        if not ledger.points_only(row):
            found.update(change(row)[0])
    return [found[frame] for frame in sorted(found)]


def spans(scenes_dir, jobs_dir, job, said=None):
    """[(start, end)]: where a person's answer about job is not applied yet, and so is nobody else's to give.
    said: the anchors of a run about to be taken; a pointed answer they store is not in its way."""
    from clip2rig.tracking import pointing

    job = _job(jobs_dir, job)
    if "media" not in job:
        return []
    picks = _picks(scenes_dir, jobs_dir, job)
    frames = {entry["frame"] for entry in picks}
    for row in _rows(jobs_dir, job):
        if not ledger.points_only(row):
            put, taken = change(row)
            frames |= put.keys() | taken
    return sorted({*shot_spans(Path(jobs_dir) / job["id"], job, sorted(frames)),
                   *((entry["start"], entry["end"]) for entry in picks),
                   *(tuple(entry["span"]) for folder, entry in pointed(scenes_dir, job)
                     if said is None or not pointing.bound(folder, entry, job, said))})


def readable(scenes_dir, job_id):
    """Read what settle() of this job reads, raising reading.Unreadable: asked before anything is changed."""
    for folder in _cast_folders(scenes_dir, job_id):
        cast_history.read(folder)


def settle(scenes_dir, jobs_dir, job, spans, but=None):
    """A person has now said something else about job in these [(start, end)]: what was unfinished there is over.
    but: the request that says it."""
    job = _job(jobs_dir, job)
    if "media" not in job or not spans:
        return

    def there(start, end):
        return any(max(start, first) < min(end, last) for first, last in spans)

    from clip2rig.tracking import pointing

    # every answer file is read before anything is written: one that cannot be leaves all as it was
    book = ledger.Ledger(jobs_dir)
    running = next((row["body"]["payload"].get("anchors") for row in _rows(jobs_dir, job) if row["id"] == but), None)
    over = {}
    for folder, entry in pointed(scenes_dir, job):
        if there(*entry["span"]) and (running is None or not pointing.bound(folder, entry, job, running)):
            over.setdefault(folder, []).append(entry["id"])
    histories = {folder: cast_history.read(folder) for folder in _cast_folders(scenes_dir, job["id"])}
    for folder, entries in histories.items():
        said = [{**entry, "settled": True} if entry["job"] == job["id"] and entry["by"] == "user"
                and entry["kind"] in ("pick", "hand") and there(entry["start"], entry["end"]) else entry
                for entry in entries]
        if said != entries:
            cast_history.write(folder, said)
    for folder, ids in over.items():
        pointing.mark(folder, ids, "ended")
    for row in _rows(jobs_dir, job):
        if row["id"] == but or ledger.points_only(row) or row["state"] == "started":
            continue
        gave = row["body"].get("gave") or []
        kept = [frame for frame in gave if not there(frame, frame + 1)]
        if kept == gave:
            continue
        if not kept and row["state"] == "stopped":
            book.cancel(row["id"])
        else:
            book.amend(row["id"], {**row["body"], "gave": kept})


def carried(jobs_dir, job, payload, spoken):
    """payload, a person's new mark request that speaks of the frames in spoken, with the marks of their waiting
    or stopped requests about other shots put into it: this run is then theirs too."""
    anchors = payload.get("anchors")
    if not isinstance(anchors, list) or not all(isinstance(a, dict) and type(a.get("frame")) is int
                                                for a in anchors):
        return payload
    put, taken = {}, set()
    for row in _rows(jobs_dir, job):
        if not ledger.points_only(row):
            one, gone = change(row)
            put.update(one)
            taken = (taken - one.keys()) | gone
    folder = Path(jobs_dir) / job["id"]
    said = shot_spans(folder, job, sorted(spoken))
    free = [frame for frame in put.keys() | taken if not any(start <= frame < end for start, end in said)]
    if not free:
        return payload
    now = {a["frame"]: a for a in anchors}
    for frame in free:
        if frame in put:
            now[frame] = put[frame]
        else:
            now.pop(frame, None)
    return {**payload, "anchors": [now[frame] for frame in sorted(now)]}


def point_frames(scenes_dir, jobs_dir, job):
    """The frames whose joint points a person's request not applied yet speaks about."""
    job = _job(jobs_dir, job)
    if "media" not in job:
        return set()
    return {frame for row in _rows(jobs_dir, job) if ledger.points_only(row) for frame in row["body"].get("gave") or ()}


def claimed(stored, said):
    """The anchors that claim a body: the stored ones, which the rig still follows, and what a person has said
    that is not stored yet."""
    return [*stored, *said]
