"""Bodies of a video that other scene members already hold.

Every member is tracked alone, so the search for a subject in a shot without an
anchor can take another member who looks alike. Anchors say who is whom, by the
order of trust in them (job_cache.trust): what a member tracked in a shot where a
person or an agent anchored them is theirs, and the app's own guess gives way to
it. A member tracked before its scene exists knows of no one; tracking it again
once the scene is there does.

Two guesses of the app on one body answer for neither member, unless one looks
plainly more like its member than the other does (guessed_twice).
"""

import logging
from bisect import bisect_right
from pathlib import Path

import numpy as np

from clip2rig import reading
from clip2rig import scenes as scene_store
from clip2rig.job_cache import AUTOMATIC, PERSON, JobCache, restore_main, trust
from clip2rig.tracking import pending
from clip2rig.tracking.mask_pose import SAME_BOX, box_overlap
from clip2rig.tracking.sam_tracking import AUTO_MARGIN

log = logging.getLogger(__name__)

MOSTLY = .5      # two tracks are one body when they are on each other on most of the frames both have


def holds(folder, anchors=None):
    """{(start, end): (trust, {frame: box})}: the shots a job has an anchor in,
    how far the best of them is trusted, and where the job followed them. A track
    an earlier version of the tracker made still says where the person is."""
    cache = JobCache(folder / "preview.mp4")
    boxes, cuts = cache.tracked_boxes(any_version=True), cache.cuts(any_version=True)
    if not boxes or not cuts:
        return {}
    if anchors is None:
        meta = reading.answers(folder / "meta.json", {})
        anchors = restore_main(folder, meta.get("subjectAnchors") or [])
    levels = {}
    for mark in anchors:
        shot = bisect_right(cuts, int(mark["frame"])) - 1
        if 0 <= shot < len(cuts) - 1:
            levels[shot] = max(trust(mark), levels.get(shot, AUTOMATIC))
    return {(cuts[shot], cuts[shot + 1]): (level, {frame: box for frame, box in boxes.items()
                                                   if cuts[shot] <= frame < cuts[shot + 1]})
            for shot, level in levels.items()}


def marks_body(anchor, box):
    """Is this box of the body the anchor marks?"""
    given = anchor.get("box")
    if given:
        return box_overlap(np.asarray(box, float), np.asarray(given, float)) >= SAME_BOX
    x, y = anchor["points"][0]
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


# The one rule of who has which body, asked before an answer is taken and again when its run has ended: a track
# claims the body it is on with the trust of the best mark it confirms, and a mark it does not confirm claims only
# the body that mark is on, with its own trust.

def _confirmed(anchor, boxes):
    box = next((boxes[f] for f in (anchor["frame"], anchor["frame"] - 1, anchor["frame"] + 1) if f in boxes), None)
    return box is not None and marks_body(anchor, box)


def _unread(error):
    """A person's word that cannot be read refuses. Anything else of a job is skipped, and what was
    worked out without it is not kept."""
    if isinstance(error, reading.Unreadable):
        raise error
    if isinstance(error, OSError):
        reading.failed(error)


def marked(folder, anchors):
    """(anchors as given or stored, what holds() says, {shot: trust of the best mark its track confirms})."""
    if anchors is None:
        meta = reading.answers(folder / "meta.json", {})
        anchors = restore_main(folder, meta.get("subjectAnchors") or [])
    held = holds(folder, anchors)
    sure = {}
    for (start, end), (_, boxes) in held.items():
        levels = [trust(a) for a in anchors if start <= a["frame"] < end and _confirmed(a, boxes)]
        if levels:
            sure[start, end] = max(levels)
    return anchors, held, sure


def unfollowed(folder, anchors):
    """The anchors no track of the job in folder confirms."""
    try:
        _, held, sure = marked(folder, anchors)
    except (OSError, ValueError, KeyError, TypeError) as error:
        _unread(error)
        log.warning("Cannot read what job %s holds", folder.name, exc_info=True)
        return list(anchors)
    return [a for a in anchors if not any(start <= a["frame"] < end and _confirmed(a, held[start, end][1])
                                          for start, end in sure)]


def claim_on(folder, anchors, track):
    """The best trust by which the job of folder claims the body of track {frame: box}, else None."""
    return claim_of(marked(folder, anchors), track, cuts_of(folder))


def cuts_of(folder):
    return JobCache(folder / "preview.mp4").cuts(any_version=True) or ()


def claim_of(found, track, cuts):
    """claim_on() of what marked() has read already. A mark speaks of its own shot only: the frame next to it
    on the far side of a cut shows somebody else."""
    anchors, held, sure = found
    # a shot's boxes lie inside it: one the track does not reach shares no frame with it
    first, last = (min(track), max(track)) if track else (0, -1)
    levels = [level for (start, end), level in sure.items()
              if start <= last and first < end and same_body(track, held[start, end][1])]
    for anchor in anchors:
        frame = anchor["frame"]
        at = next((f for f in (frame, frame - 1, frame + 1)
                   if f in track and bisect_right(cuts, f) == bisect_right(cuts, frame)), None)
        if at is None or any(start <= frame < end and _confirmed(anchor, held[start, end][1]) for start, end in sure):
            continue        # off the track, or the track says which body that is
        if marks_body(anchor, track[at]):
            levels.append(trust(anchor))
    return max(levels) if levels else None


def same_body(first, second):
    """Are two {frame: box} tracks on one person?"""
    shared = [box_overlap(np.asarray(first[frame], float), np.asarray(second[frame], float)) >= SAME_BOX for frame in first.keys() & second.keys()]
    return sum(shared) > MOSTLY * len(shared)


def held_by(folder, above=AUTOMATIC):
    """{frame: box} of a job's track, in the shots where it confirms a mark of more than
    the given level of trust."""
    _, held, sure = marked(folder, None)
    return {frame: box for shot, level in sure.items() if level > above for frame, box in held[shot][1].items()}


SAME_SPOT = .05     # of the frame's height: two points nearer than this, nothing else known, are one person


def taken_by(jobs_dir, others, anchor, level, height):
    """The job of others [(job id, its anchors)] that claims the body this anchor is on by a word of at least
    level, as far as can be told before a run has followed it; else None."""
    frame, point = anchor["frame"], anchor["points"][0]
    for job_id, anchors in others:
        try:
            _, held, sure = marked(Path(jobs_dir) / job_id, anchors)
        except (OSError, ValueError, KeyError, TypeError) as error:
            _unread(error)
            log.warning("Cannot read what job %s holds", job_id, exc_info=True)
            held, sure = {}, {}
        if any(best >= level and frame in held[shot][1] and marks_body(anchor, held[shot][1][frame])
               for shot, best in sure.items()):
            return job_id
        for other in anchors:
            if trust(other) < level or abs(other["frame"] - frame) > 1:
                continue
            x, y = other["points"][0]
            if (marks_body(anchor, other["box"]) if other.get("box") else
                    marks_body(other, anchor["box"]) if anchor.get("box") else
                    np.hypot(x - point[0], y - point[1]) <= SAME_SPOT * height):
                return job_id
    return None


def unsure(jobs_dir, others, anchor, span, level):
    """The jobs of others with a mark of at least level in these frames that no track has followed, so that whether
    it is the body of this anchor cannot be told before a run."""
    found = []
    for job_id, anchors in others:
        try:
            left = unfollowed(Path(jobs_dir) / job_id, anchors)
        except (TypeError, KeyError):
            continue
        if any(trust(a) >= level and span[0] <= a["frame"] < span[1] and abs(a["frame"] - anchor["frame"]) > 1
               for a in left):
            found.append(job_id)
    return found


def partners(scenes_dir, job_id):
    """The other members of every scene of job_id."""
    return sorted({member["job"] for scene in scene_store.list_scenes(Path(scenes_dir))
                   if any(member["job"] == job_id for member in scene["members"])
                   for member in scene["members"]} - {job_id})


class Held(dict):
    """{frame: [box]} of the bodies the other members hold, and their masks."""

    def __init__(self):
        super().__init__()
        self._holders = []          # (job folder, frames it holds)

    def masks_at(self, frame):
        """[Mask] of the other members' bodies on the frame."""
        found = []
        for folder, frames in self._holders:
            if frame in frames:
                mask = JobCache(folder / "preview.mp4").masks(any_version=True).masks.get(frame)
                if mask is not None:
                    found.append(mask)
        return found


def said(scenes_dir, jobs_dir, job_id):
    """The anchors by which a partner claims its bodies (pending.claimed); None where they are the stored ones,
    which marked() reads itself."""
    folder = Path(jobs_dir) / job_id
    meta = reading.answers(folder / "meta.json", {})
    waiting = pending.marks(scenes_dir, jobs_dir, {**meta, "id": job_id})
    return pending.claimed(restore_main(folder, meta.get("subjectAnchors") or []), waiting) if waiting else None


def _claims_of(scenes_dir, jobs_dir, job_id):
    """marked() of a job that can be read, else nothing."""
    try:
        return marked(Path(jobs_dir) / job_id, said(scenes_dir, jobs_dir, job_id))
    except (OSError, ValueError, KeyError, TypeError) as error:
        _unread(error)
        log.warning("Cannot read what job %s holds", job_id, exc_info=True)
        return [], {}, {}


def claimed_boxes(scenes_dir, jobs_dir, job_id):
    """Held by the other members of every scene of job_id."""
    claimed = Held()
    for other in partners(scenes_dir, job_id):
        anchors, held, sure = _claims_of(scenes_dir, jobs_dir, other)
        for shot, level in sure.items():
            if level > AUTOMATIC:
                boxes = held[shot][1]
                claimed._holders.append((Path(jobs_dir) / other, set(boxes)))
                for frame, box in boxes.items():
                    claimed.setdefault(frame, []).append(box)
        for anchor in anchors:      # a mark no track confirms claims the box it gives
            if anchor.get("box") and trust(anchor) > AUTOMATIC \
                    and not any(_confirmed(anchor, held[shot][1]) for shot in sure):
                claimed.setdefault(anchor["frame"], []).append(anchor["box"])
    return claimed


def overruled(scenes_dir, jobs_dir, job_id, anchors=None):
    """{(start, end): other job}: the shots where the body job_id follows is
    another member's by a higher word than any job_id has for it there."""
    try:
        _, mine, sure = marked(Path(jobs_dir) / job_id, anchors)
    except (OSError, ValueError, KeyError, TypeError) as error:
        _unread(error)
        log.warning("Cannot read what job %s holds", job_id, exc_info=True)
        return {}
    found = {}
    cuts = cuts_of(Path(jobs_dir) / job_id)
    for other in partners(scenes_dir, job_id) if mine else ():
        try:
            read = marked(Path(jobs_dir) / other, said(scenes_dir, jobs_dir, other))      # once for all the shots
        except (OSError, ValueError, KeyError, TypeError) as error:
            _unread(error)
            log.warning("Cannot read what job %s holds", other, exc_info=True)
            continue
        for shot, (level, boxes) in mine.items():
            theirs = claim_of(read, boxes, cuts)
            # marks its own track does not keep to still defend the shot
            if theirs is not None and theirs > sure.get(shot, level):
                found[shot] = other
    return found


def _plainly_better(match, other):
    # Here AUTO_MARGIN decides only whether a question is asked, so it may move
    # with half or double: 9 / 11 / 14 tied member-shots at .04 / .08 / .16 on a
    # three-person fight, none on seven other scenes. In the automatic search
    # (sam_tracking) the same number does assign a body; not re-measured there.
    return None not in (match, other) and match <= other - AUTO_MARGIN


def _guesses(folder, anchors):
    """{(start, end): ({frame: box}, match)}: the bodies the job in folder claims by nothing but the app's guess,
    with the best appearance distance its search wrote on those anchors, or None."""
    try:
        anchors, held, sure = marked(folder, anchors)
    except (OSError, ValueError, KeyError, TypeError) as error:
        _unread(error)
        log.warning("Cannot read what job %s holds", folder.name, exc_info=True)
        return {}
    return {(start, end): (held[start, end][1], min((a["match"] for a in anchors if "match" in a
            and start <= a["frame"] < end and _confirmed(a, held[start, end][1])), default=None))
            for (start, end), level in sure.items() if level == AUTOMATIC
            # a person has marked the member there, followed or not: that shot is no guess
            and not any(trust(a) >= PERSON and start <= a["frame"] < end for a in anchors)}


def guessed_twice(folders, anchors=()):
    """{key: [(start, end)]} of {key: job folder}, the members of one scene: the
    shots where only the app's guess put a member on a body, it guessed the same
    one for another, and this member does not look plainly more like it.
    anchors: {key: the job's}, else those it has stored."""
    held = {key: _guesses(folder, dict(anchors).get(key)) if (folder / "preview.mp4").is_file() else {}
            for key, folder in folders.items()}
    found = {key: [shot for shot, (boxes, match) in held[key].items() if any(
        same_body(boxes, body) and not _plainly_better(match, rival)
        for other in folders if other != key for body, rival in held[other].values())] for key in folders}
    return {key: shots for key, shots in found.items() if shots}
