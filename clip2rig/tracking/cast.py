"""Who is in the shots nobody marked: candidates for the declared cast.

A shot is asked about when the member has no anchor in it that counts, or has
only the app's or an agent's and loses their skeleton there while somebody is
on nobody's. None is asked where everybody seen already is some member. The
people of that shot are ranked by how much they look like the member's anchored
crops. Ranking only: no candidate is hidden, none is accepted on its own. The
user (or an agent) picks one, says the member is not there, or marks them by hand.
"""

from bisect import bisect_right
import functools
import hashlib
import io
import json
import logging
import os
import threading
import zipfile
from pathlib import Path

import cv2
import numpy as np

from clip2rig import atomic, reading
from clip2rig import scenes as scene_store
from clip2rig.job_cache import AGENT, AUTOMATIC, PERSON, SWITCHES, JobCache, trust, video_key
from clip2rig.tracking import cast_scan, claims, ownership, pending, ownership_rules
from clip2rig.tracking.cast_match import anchor_tracklet, colours, distances, frame_row, inside as _inside
from clip2rig.tracking.ownership_looks import source_digest
from clip2rig.tracking.sam_tracking import SAME_BOX, unmarked_shots

log = logging.getLogger(__name__)
SHOWN = 3
# A member without a skeleton for this long in a shot, while somebody is on nobody's.
# Decides only whether a question is asked, so it may move with half or double:
# picnic asked 4 / 1 / 0 at .5 / 1 / 2 s, a three-person fight 13 / 13 / 12.
LOST_SECONDS = 1.
# Version of the ranking and of the scan: a stored scan of another one is made
# again. A test pins the code of cast.py, cast_scan.py and reid.py to it.
RULE = 8


# The code `shown` is worked out by: a stored one of other code is worked out again.
SOURCE = source_digest(Path(__file__).resolve().parents[1])
SHOWN_FILE = "shown.json"   # in <scene>.cast: `shown` and the state of the scene it is of


class Taken(ValueError):
    """The picked person is another member's on those frames."""


class Unknown(ValueError):
    """No such question: the list has changed."""


_locks, _locks_guard = {}, threading.Lock()


def lock(folder):
    """The one lock of a scene's cast: its files, and an answer from its check to
    the run it starts. Reentrant, so a write inside an answer takes it again."""
    with _locks_guard:
        return _locks.setdefault(str(folder), threading.RLock())


def _read(path, default):
    try:
        return json.loads(reading.retried(lambda: path.read_text(encoding="utf-8"), path))
    except FileNotFoundError:
        return default
    except OSError as error:
        raise reading.Unreadable(path, error) from error
    except ValueError as error:
        log.warning("Skipping damaged file %s (%s)", path, type(error).__name__)
        return default


def _write(path, data):
    with lock(path.parent):
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_text(path, json.dumps(data, ensure_ascii=False))


def _absent_id(job, start, end):
    return hashlib.sha256(json.dumps(["not_here", job, start, end]).encode()).hexdigest()[:16]


def clear_not_here(folder, job, frames, agent_frames=()):
    """A person anchored job on frames: it is there, whatever was said. An agent's new mark on
    agent_frames takes back what an agent said, and no person's word."""
    with lock(folder):
        try:
            absent = reading.answers(folder / "not-here.json", {})
        except reading.Damaged as error:      # the mark stands; the file is left as it is
            log.warning("%s", error)
            return
        kept = [said for said in absent.get(job, []) if not any(
            said[0] <= f < said[1] for f in [*frames, *(agent_frames if len(said) > 2 else ())])]
        if kept != absent.get(job, []):
            _write(folder / "not-here.json", {**absent, job: kept})


def _centre(box):
    return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]


def notices(waiting, questions):
    """[{member, job, label, shots}]: the shots where a member was never followed
    and nobody can be offered, one entry per member. Nothing has to be done."""
    asked = {(q["job"], q["start"]) for q in questions}
    found = {}
    for shot in waiting:
        if not shot["tracked"] and (shot["job"], shot["start"]) not in asked:
            found.setdefault(shot["job"], {**{key: shot[key] for key in ("member", "job", "label")}, "shots": []})
            found[shot["job"]]["shots"].append([shot["start"], shot["end"]])
    return list(found.values())


class Cast:
    def __init__(self, scenes_dir, jobs_dir, scene_id, job_of):
        """job_of(id) -> the job record with its subjectAnchors."""
        self.scenes, self.jobs = Path(scenes_dir), Path(jobs_dir)
        scene = json.loads((self.scenes / f"{scene_id}.json").read_text(encoding="utf-8"))
        self.folder = self.scenes / f"{scene_id}.cast"
        self.members = [(m, job_of(m["job"])) for m in scene["members"]]
        self.members = [(m, job) for m, job in self.members if job is not None]
        self._memo = {}         # {name: (state, value)}
        # what was read of the jobs in the state open_shots last saw: claims.marked(), who holds a track, tracked boxes
        self._read_claims = {}
        self._rig_cuts = None, None     # (the first member's rig.json as it was read, its cuts or None)
        # {job id: anchors} a person has given that no run has stored: they claim as stored ones do
        self.said = {job["id"]: pending.marks(self.scenes, self.jobs, job) for _, job in self.members}

    def _anchors(self, job, level=AGENT):
        """What job claims its bodies by, against a word of this level: a person's later word is not refused for
        what another of theirs has waiting, it replaces that (pending.settle)."""
        return pending.claimed(job.get("subjectAnchors") or [],
                               self.said.get(job["id"], []) if level < PERSON else [])

    def state(self):
        """What `shown` and the open shots are made of, as one digest: the rigs, tracks and marks of
        the members and of whoever shares a scene with them, and what was answered here."""
        def stamp(path):
            try:
                found = path.stat()
            except OSError:
                return None
            return [found.st_mtime_ns, found.st_size]

        mine = {member["job"] for member, _ in self.members}
        jobs = mine.union(*({m["job"] for m in scene["members"]} for scene in scene_store.list_scenes(self.scenes)
                            if any(m["job"] in mine for m in scene["members"])))
        files = [self.scenes / f"{self.folder.stem}.json", self.folder / "not-here.json", self.folder / "picked.json"]
        for job in sorted(jobs):
            folder = self.jobs / job
            files += [folder / name for name in ("rig.json", "meta.json", "preview.mp4")]
            if (folder / "cache").is_dir():
                files += sorted((folder / "cache").iterdir())
        def waiting(job_id):        # claims count what a person has given and no run has stored: no file above
            try:
                return pending.marks(self.scenes, self.jobs, job_id)
            except (OSError, ValueError, KeyError, TypeError):
                return "unread"

        return hashlib.sha256(json.dumps([
            SOURCE, {name: os.environ.get(name) for name in SWITCHES}, [waiting(job) for job in sorted(jobs)],
            [[member["job"], job.get("subjectAnchors"), job.get("media")] for member, job in self.members],
            [[str(path), stamp(path)] for path in files]], sort_keys=True).encode()).hexdigest()

    def _per_state(self, name, work):
        """work(), once for each state of the scene this deck is asked in."""
        state = self.state()
        if self._memo.get(name, (None,))[0] != state:
            self._memo[name] = (state, work())
        return self._memo[name][1]

    def video(self):
        return self.jobs / self.members[0][0]["job"] / "preview.mp4"

    def _followed(self, job_id):
        """The boxes the job's last run followed."""
        key = "followed", job_id
        if key not in self._read_claims:
            self._read_claims[key] = JobCache(self.jobs / job_id / "preview.mp4").tracked_boxes(any_version=True)
        return self._read_claims[key]

    def cuts(self):
        """The shots of the result the user sees; the tracker's cache may hold
        those of a later or earlier run."""
        folder = self.jobs / self.members[0][0]["job"]
        cuts = self._cuts_of_rig(folder / "rig.json")
        if cuts is not None:
            return [0, *cuts, self.members[0][1]["media"]["frameCount"]]
        return (JobCache(folder / "preview.mp4").cuts(any_version=True)
                or [0, self.members[0][1]["media"]["frameCount"]])

    def _cuts_of_rig(self, path):
        """rig["cuts"], else None. A long rig is large and this is asked for every tracklet: it is
        parsed again only when it is another file than the one read."""
        try:
            found = path.stat()
            mark = found.st_ino, found.st_size, found.st_mtime_ns, found.st_ctime_ns
        except OSError:
            return _read(path, {}).get("cuts")
        if self._rig_cuts[0] != mark:
            self._rig_cuts = mark, _read(path, {}).get("cuts")
        return self._rig_cuts[1]

    def _absent(self):
        return reading.answers(self.folder / "not-here.json", {})

    def said_absent(self):
        """[{id, member, job, label, start, end, by}]: what "not_here" closed, to be undone."""
        absent = self._absent()
        return [{"id": _absent_id(member["job"], start, end), "member": member["id"], "job": member["job"],
                 "label": member["label"], "start": start, "end": end, "by": who[0] if who else "user"}
                for member, _ in self.members for start, end, *who in absent.get(member["job"], [])]

    def undo_not_here(self, said_id, by="agent"):
        with lock(self.folder):
            found = next((said for said in self.said_absent() if said["id"] == said_id), None)
            if found is None:
                raise Unknown("That \"not here\" answer is gone.")
            if found["by"] == "user" and by != "user":
                raise Taken("This answer is a person's: only a person can drop it.")
            absent = self._absent()
            absent[found["job"]] = [said for said in absent[found["job"]]
                                    if said[:2] != [found["start"], found["end"]]]
            _write(self.folder / "not-here.json", absent)

    @property
    def twice(self):
        """claims.guessed_twice of the members: {member id: [(start, end)]} where
        two guesses are one body, which is then nobody's for sure. A guess in a shot
        the member was said not to be in is no longer one of them."""
        return self._per_state("twice", self._twice)

    def _twice(self):
        return claims.guessed_twice(
            {m["id"]: self.jobs / m["job"] for m, _ in self.members},
            {m["id"]: [a for a in self._anchors(job) if not (a.get("auto") and any(
                start <= a["frame"] < end for start, end in self._not_in(m["job"])))] for m, job in self.members})

    def _not_in(self, job_id):
        return [(start, end) for start, end, *_ in self._absent().get(job_id, [])]

    @property
    def shown(self):
        """{member id: {frame: box}} where the scene shows a skeleton that is
        surely the member's, or None for one without a rig or whose rig says
        nothing. Worked out once per state of the scene, and kept in SHOWN_FILE."""
        return self._per_state("shown", self._stored_shown)

    def _stored_shown(self):
        state, path = self.state(), self.folder / SHOWN_FILE
        saved = self._read_shown(path, state)
        if saved is not None:
            return saved
        failed = reading.failures()
        found, sure = self._work_out_shown()
        if sure and reading.failures() == failed and self.state() == state:
            try:        # written whole in one step, and under no lock an answer holds
                path.parent.mkdir(exist_ok=True)
                atomic.write_text(path, json.dumps({"state": state, "shown": found}))
            except OSError:
                log.warning("Cannot keep %s", path, exc_info=True)
        return found

    def _read_shown(self, path, state):
        """The stored `shown` of this state, else None: whatever else the file holds is worked out again."""
        try:
            saved = _read(path, None)
        except reading.Unreadable:      # only what was worked out before
            return None
        try:
            if saved["state"] != state or set(saved["shown"]) != {member["id"] for member, _ in self.members}:
                return None
            return {pid: None if boxes is None else {int(t): [float(v) for v in box] for t, box in boxes.items()}
                    for pid, boxes in saved["shown"].items()}
        except (AttributeError, KeyError, TypeError, ValueError):
            return None

    def _work_out_shown(self):
        """(shown, is it sure enough to keep): not where ownership could not be told or was told blind."""
        scene = {"id": self.folder.stem, "members": [member for member, _ in self.members]}
        unknown = {member["id"]: None for member, _ in self.members}
        rigs = {member["id"]: _read(self.jobs / member["job"] / "rig.json", None) for member, _ in self.members}
        try:
            folders = ownership.member_folders(self.scenes, self.jobs, scene)
        except ownership_rules.OwnershipError:
            return unknown, False
        found, twice = {}, self.twice
        for member, job in self.members:
            if "frames" not in (rigs[member["id"]] or {}):
                found[member["id"]] = None
                continue
            frames = _read(folders[member["id"]] / "rig.json", {}).get("frames")
            lost = [*claims.overruled(self.scenes, self.jobs, member["job"], job.get("subjectAnchors") or []),
                    *twice.get(member["id"], ()), *self._not_in(member["job"])]
            followed = JobCache(self.jobs / member["job"] / "preview.mp4").tracked_boxes(any_version=True)
            found[member["id"]] = {
                t: followed[t].tolist() for t, frame in enumerate(frames)
                if t in followed and frame.get("available") is not False
                and any(joint.get("status") != "missing" for joint in frame["joints"].values())
                and not any(start <= t < end for start, end in lost)}
        return found, not any(folder.parent.name == "unstored" for folder in folders.values())

    def cannot_tell(self, question_id, reason):
        """An agent could not tell which of the offered bodies the member is: a person's from now on."""
        with lock(self.folder):
            question = self.question(question_id)
            stored = reading.answers(self.folder / "unsure.json", {})
            offers = [_offer(c) for c in question.get("offered", question["candidates"])]
            _write(self.folder / "unsure.json", {**stored, question_id: {"offers": offers, "reason": reason}})

    def passed_on(self, questions):
        """{id: the agent's reason} of the questions it could not tell, with nobody offered now that it has
        not seen."""
        stored = reading.answers(self.folder / "unsure.json", {})
        return {q["id"]: stored[q["id"]]["reason"] for q in questions
                if q["id"] in stored and all(_offer(c) in stored[q["id"]]["offers"] for c in q["candidates"])}

    def note_picked(self, job_id, anchor, ranges):
        """Somebody said who the member is in these ranges, by this anchor: they are not asked
        about again while it stands, skeleton or not."""
        with lock(self.folder):
            picked = reading.answers(self.folder / "picked.json", {})
            kept = [said for said in picked.get(job_id, []) if said["frame"] != anchor["frame"]]
            said = {"frame": anchor["frame"], "point": anchor["points"][0], "ranges": ranges}
            _write(self.folder / "picked.json", {**picked, job_id: [*kept, said]})

    def _answered(self, job_id, anchors):
        """The frames of the picks whose anchor is still stored."""
        standing = {(a["frame"], json.dumps(a.get("points", [None])[0])) for a in anchors}
        return {t for said in reading.answers(self.folder / "picked.json", {}).get(job_id, [])
                if (said["frame"], json.dumps(said["point"])) in standing
                for start, end in said["ranges"] for t in range(start, end)}

    def still_missing(self):
        """[{member, job, label, start, end, gone}]: picked, and still no skeleton there: what
        only a person can do something about."""
        self.open_shots()
        return self._still

    def open_shots(self):
        self._read_claims = self._per_state("claims", dict)
        found, self._still = self._per_state("open", self._work_out_open)
        return [dict(shot) for shot in found]

    def _work_out_open(self):
        """(open_shots, still_missing). An open shot:
        [{member, job, label, shot, start, end, tracked}]: no anchor of the
        member in the shot that still counts, and nobody said they are not in it.
        tracked: the member's own run followed somebody there. With "gone", the
        ranges without a skeleton: there is an anchor, but not a person's."""
        cuts, absent, found, unfilled = self.cuts(), self._absent(), [], []
        everybody, twice = self.shown, self.twice
        for member, job in self.members:
            lost = claims.overruled(self.scenes, self.jobs, member["job"], job.get("subjectAnchors") or [])
            marked = [a["frame"] for a in job.get("subjectAnchors") or []
                      if not any(start <= a["frame"] < end for start, end in [*lost, *twice.get(member["id"], ())])]
            followed = self._followed(member["job"])
            fps = job["media"]["fps"]
            # as for the automatic search: a shot of a few frames is not worth an anchor
            unmarked = unmarked_shots(cuts, marked, fps)
            persons = [a["frame"] for a in job.get("subjectAnchors") or [] if trust(a) >= PERSON]
            answered = self._answered(member["job"], job.get("subjectAnchors") or [])
            gone_in = {}
            for start, end in zip(cuts, cuts[1:]):
                shown = everybody[member["id"]]
                if shown is None or (start, end) in unmarked or any(start <= f < end for f in persons):
                    continue
                frames = [t for t in range(start, end) if t not in shown]
                still = [t for t in frames if t in answered]
                frames = [t for t in frames if t not in answered]
                if len(still) >= LOST_SECONDS * fps:
                    unfilled.append({"member": member["id"], "job": member["job"], "label": member["label"],
                                        "start": start, "end": end, "gone": _runs(still)})
                if len(frames) >= LOST_SECONDS * fps:
                    gone_in[start, end] = _runs(frames)
            for start, end in sorted([*unmarked, *gone_in]):
                shot = cuts.index(start)
                # A later run may cut a frame or two elsewhere: most of the shot decides.
                gone = sum(max(0, min(end, b) - max(start, a)) for a, b, *_ in absent.get(member["job"], []))
                if gone * 2 > end - start:
                    continue
                found.append({"member": member["id"], "job": member["job"], "label": member["label"],
                              "shot": shot, "start": start, "end": end,
                              "tracked": any(start <= frame < end for frame in followed),
                              **({"gone": gone_in[start, end]} if (start, end) in gone_in else {})})
        return found, unfilled

    def _claims_of(self, job_id, anchors):
        """claims.marked() of a member's job, read once per body of a list; None when it cannot be read."""
        key = job_id, json.dumps(anchors, sort_keys=True)
        if key not in self._read_claims:        # asked once per body of a list, and reads the whole track
            try:
                self._read_claims[key] = claims.marked(self.jobs / job_id, anchors)
            except (OSError, ValueError, KeyError, TypeError):
                log.warning("Cannot read what job %s holds", job_id, exc_info=True)
                return None
        return self._read_claims[key]

    def holder_at(self, member, frame, point, level, cues):
        """The other member whose body is at this point on this frame by a word of at least this level, else
        None: a person shown by hand is as much somebody as a picked candidate."""
        cuts, tracks = self.cuts(), []
        shot = max(0, min(bisect_right(cuts, frame), len(cuts) - 1) - 1)
        stored = self._load(cuts[shot], cuts[shot + 1], self._key(cues)) or {}
        for tracklet in stored.get("tracklets", []):
            track = dict(zip(tracklet["frames"], tracklet["boxes"]))
            at = min(track, key=lambda f: abs(f - frame))
            if abs(at - frame) <= cast_scan.STRIDE and _inside(track[at], point):
                tracks.append(track)
        if tracks:      # where bodies overlap, one that nobody holds may be the one meant
            found = [[other for other, _, theirs in self._holders(member, track, level) if theirs >= level]
                     for track in tracks]
            return found[0][0] if all(found) else None
        # no scan of the shot: the followed boxes and the marks themselves
        holder = claims.taken_by(self.jobs, [(other["job"], self._anchors(job, level))
                                             for other, job in self.members if other["id"] != member],
                                 {"frame": frame, "points": [point]}, level,
                                 self.members[0][1]["media"]["height"])
        return next((other for other, _ in self.members if other["job"] == holder), None) if holder else None

    def _holders(self, member, track, level=AGENT):
        """[(other member, job record, trust)] for the others whose body the
        tracklet {frame: box} is."""
        key = "holders", member, level, tuple((frame, *box) for frame, box in track.items())
        if key in self._read_claims:
            return self._read_claims[key]
        found, sure = [], True
        for other, job in self.members:
            if other["id"] == member:
                continue
            read = self._claims_of(other["job"], self._anchors(job, level))
            theirs = None if read is None else claims.claim_of(read, track, self.cuts())
            sure = sure and read is not None        # what could not be read is asked for again
            if theirs is not None:
                found.append((other, job, theirs))
        if sure:
            self._read_claims[key] = found
        return found

    def needed(self):
        """{shot: None for everybody, or [(job id, anchor)]}: the shots a scan
        has to describe. Everybody where a question is open; elsewhere only the
        people a user's anchor shows of a member who has one open."""
        open_ = self.open_shots()
        cuts = self.cuts()
        shots = {q["shot"]: None for q in open_}
        asking = {q["member"] for q in open_}
        for member, job in self.members:
            if member["id"] not in asking:
                continue
            for anchor in job.get("subjectAnchors") or []:
                shot = bisect_right(cuts, anchor["frame"]) - 1
                if trust(anchor) > AUTOMATIC and 0 <= shot < len(cuts) - 1 and shots.get(shot, []) is not None:
                    shots.setdefault(shot, []).append((member["job"], anchor))
        return shots

    def _pointed(self, marks, tracklets):
        """The tracklets the anchors point at."""
        tracked = {job: self._followed(job) for job in {job for job, _ in marks}}
        row = frame_row(tracklets)
        return {anchor_tracklet(anchor, tracklets, tracked[job], cast_scan.STRIDE, row)
                for job, anchor in marks} - {None}

    def _shot_file(self, start, end):
        return self.folder / "shots" / f"{start}-{end}.npz"

    def _key(self, cues):
        return [RULE, video_key(self.video()), cast_scan.STRIDE, cast_scan.CROPS, cast_scan.SAME_MASK, list(cues)]

    def _load(self, start, end, key):
        path = self._shot_file(start, end)
        if not path.is_file():
            return None
        try:
            with np.load(path) as arrays:
                meta = json.loads(str(arrays["meta"]))
                if meta["key"] != key:
                    return None
                return {**meta, "who": arrays["who"], "hist": arrays["hist"],
                        "reid": arrays["reid"] if "reid" in arrays else None}
        except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as error:
            log.warning("Skipping damaged scan %s (%s)", path, type(error).__name__)
            return None

    def missing(self, cues):
        """[(start, end, choose, everybody)] of the shots no stored result covers."""
        cuts, key, found = self.cuts(), self._key(cues), []
        for shot, marks in sorted(self.needed().items()):
            start, end = cuts[shot], cuts[shot + 1]
            stored = self._load(start, end, key)
            if stored is not None and (stored["all"] or (
                    marks is not None and self._pointed(marks, stored["tracklets"]) <= set(stored["who"].tolist()))):
                continue
            choose = None if marks is None else functools.partial(self._pointed, marks)
            found.append((start, end, choose, marks is None))
        return found

    def save_shot(self, cues, start, end, everybody, result):
        path = self._shot_file(start, end)
        meta = {"key": self._key(cues), "all": everybody, "tracklets": result["tracklets"]}
        arrays = {"meta": np.array(json.dumps(meta)), "who": result["who"], "hist": result["hist"]}
        if result["reid"] is not None:
            arrays["reid"] = result["reid"]
        with lock(self.folder):
            path.parent.mkdir(parents=True, exist_ok=True)
            packed = io.BytesIO()
            np.savez_compressed(packed, **arrays)
            atomic.write_bytes(path, packed.getvalue())

    def stored_scan(self, cues):
        """The stored shots this scene needs as one scan, for rank()."""
        cuts, key = self.cuts(), self._key(cues)
        tracklets, who, hists, vectors = [], [], [], []
        for shot in sorted(self.needed()):
            found = self._load(cuts[shot], cuts[shot + 1], key)
            if found is None:
                continue
            who += [n + len(tracklets) for n in found["who"].tolist()]
            tracklets += [{**t, "shot": shot} for t in found["tracklets"]]
            hists.append(found["hist"])
            if found["reid"] is not None:
                vectors.append(found["reid"])
        return {"stride": cast_scan.STRIDE, "tracklets": tracklets, "who": np.array(who, int),
                "hist": np.concatenate(hists) if hists else np.zeros((0, 128), np.float32),
                "reid": np.concatenate(vectors) if vectors else None}

    def _strangers(self, question, scan, everybody):
        """{tracklet: [samples]} of the shot's people who are on no member's shown
        rig, or None where the rigs cannot tell. Where the member is gone, only
        the samples of those ranges, and nobody unless they add up to
        LOST_SECONDS."""
        if all(shown is None for shown in everybody.values()):
            return None
        member, start, end = question["member"], question["start"], question["end"]
        # The app's own guess says somebody is taken only where the one asked about has a rig: it
        # may be that very person, and the question is what would correct it.
        bare = "gone" in question or not any(start <= t < end for t in everybody[member] or ())
        counted = [everybody[member] or {}]
        counted += [self._somebody(job, everybody[other["id"]], AGENT if bare else AUTOMATIC)
                    for other, job in self.members if other["id"] != member and everybody[other["id"]]]
        gone = [t for a, b in question.get("gone", ()) for t in range(a, b)]
        gone, found = set(gone), {}
        for i, track in enumerate(scan["tracklets"]):
            if track["shot"] != question["shot"] or len(track["frames"]) < 2:
                continue
            alone = [k for k, (frame, box) in enumerate(zip(track["frames"], track["boxes"])) if not any(
                frame in shown and claims.box_overlap(np.asarray(shown[frame], float), np.asarray(box, float))
                >= SAME_BOX for shown in counted)]
            if "gone" in question:
                alone = [k for k in alone if track["frames"][k] in gone]
                if any(level >= PERSON for _, _, level in self._holders(
                        question["member"], dict(zip(track["frames"], track["boxes"])))):
                    continue
            elif len(alone) <= claims.MOSTLY * len(track["frames"]):
                continue
            if alone:
                found[i] = alone
        if "gone" in question:
            seen = {scan["tracklets"][i]["frames"][k] for i, alone in found.items() for k in alone}
            if len(seen) * scan["stride"] < LOST_SECONDS * self.members[0][1]["media"]["fps"]:
                return {}
        return found

    def _somebody(self, job, shown, level):
        """The frames of a member's shown rig on which, by claims' rule, it has that body by a word of at least
        this level: a track that confirms none of its marks says of nobody that they are somebody."""
        read = self._claims_of(job["id"], job.get("subjectAnchors") or [])
        claimed = [] if read is None else [shot for shot, sure in read[2].items() if sure >= level]
        return {t: box for t, box in shown.items() if any(start <= t < end for start, end in claimed)}

    def _taken(self, question, here):
        """{"taken": [members]} where the member was never followed and every body in the shot is another's on
        a person's or an agent's word: an agent may pick none of them. Else {}."""
        if question["tracked"]:
            return {}
        holders = [self._holders(question["member"], dict(zip(t["frames"], t["boxes"]))) for t in here]
        if not all(any(level >= AGENT for _, _, level in found) for found in holders):
            return {}
        return {"taken": sorted({other["id"] for found in holders for other, _, level in found if level >= AGENT})}

    def _all_held(self, question, scan):
        """Is this a shot an agent may pick nobody in (_taken)? A person must still see it, to
        correct a mark that is wrong."""
        here = [t for t in scan["tracklets"] if t["shot"] == question["shot"] and len(t["frames"]) > 1]
        return bool(here) and bool(self._taken(question, here))

    def settled(self, scan):
        """{(job, start)} of the open shots with nothing to ask: everybody seen
        is already somebody, and not a shot where all of them are held."""
        seen = {t["shot"] for t in scan["tracklets"] if len(t["frames"]) > 1}
        waiting = self.open_shots()
        everybody = self.shown
        return {(q["job"], q["start"]) for q in waiting
                if q["shot"] in seen and self._strangers(q, scan, everybody) == {} and not self._all_held(q, scan)}

    def rank(self, scan):
        """The open questions with their candidates, also stored for the answer. A question keeps its id and a
        candidate its number for as long as they are what they were: an answer may come from a list read
        before other answers. Questions and candidates once offered are kept."""
        before = {q["id"]: q for q in _read(self.folder / "questions.json", [])}
        tracklets, questions = scan["tracklets"], []
        mine, marked, row = {}, {}, frame_row(tracklets)
        waiting = self.open_shots()     # first: what it saw the files say is what is read below
        for member, job in self.members:
            tracked = self._followed(member["job"])
            found = [(anchor, anchor_tracklet(anchor, tracklets, tracked, scan["stride"], row))
                     for anchor in job.get("subjectAnchors") or []]
            marked[member["id"]] = {i for _, i in found if i is not None}
            # the app's own anchor may be on the wrong person; the most trusted ones say what they look like
            best = max([trust(a) for a, i in found if i is not None], default=AUTOMATIC)
            own = sorted({i for anchor, i in found if i is not None and trust(anchor) == best > AUTOMATIC})
            mine[member["id"]] = np.flatnonzero(np.isin(scan["who"], own))
        everybody, colour = self.shown, colours(scan)
        for question in waiting:
            here = [i for i, t in enumerate(tracklets) if t["shot"] == question["shot"]]
            strangers = self._strangers(question, scan, everybody)
            if strangers == {} and not self._all_held(question, scan):
                continue
            if "gone" in question:
                here = list(strangers or ())
            elif not question["tracked"]:
                # Never followed here: only somebody seen twice running whom no person has given to
                # another member. An agent's or the app's word gives way to a person's pick.
                here = [i for i in here if len(tracklets[i]["frames"]) > 1 and all(
                    level < PERSON for _, _, level in self._holders(
                        question["member"], dict(zip(tracklets[i]["frames"], tracklets[i]["boxes"]))))]
            if not here:
                continue
            gallery = mine[question["member"]]
            if len(gallery):
                score = {i: float(np.median(distances(scan, gallery, np.flatnonzero(scan["who"] == i), colour)))
                         for i in here}
                here.sort(key=score.get)
            ident = question_id(question["job"], question["start"], question["end"])
            candidates, offered = [], {_offer(c): c for c in before.get(ident, {}).get("offered", [])}
            for i in here[:SHOWN]:
                frame, box = tracklets[i]["show"]
                if "gone" in question:      # marked where the member is missing
                    k = strangers[i][len(strangers[i]) // 2]
                    frame, box = tracklets[i]["frames"][k], tracklets[i]["boxes"][k]
                track = list(zip(tracklets[i]["frames"], tracklets[i]["boxes"]))
                holders = self._holders(question["member"], dict(track))
                key = _offer({"frame": frame, "box": box})
                offered[key] = {"n": offered[key]["n"] if key in offered else len(offered), "frame": frame,
                                "box": box, "track": track}
                candidates.append({**offered[key], **({"heldBy": holders[0][0]["id"]} if holders else {})})
            questions.append({"id": ident, **question, "offered": list(offered.values()),
                              "ranked": bool(len(gallery)), "candidates": candidates,
                              **self._taken(question, [tracklets[i] for i in here]),
                              # they may be there although nobody is offered for them: the user can click
                              **({} if question["tracked"] else {"click": True})})
        kept = {**before, **{q["id"]: q for q in questions}}
        _write(self.folder / "questions.json", list(kept.values()))
        return [{**{k: v for k, v in q.items() if k != "offered"},
                 "candidates": [{k: v for k, v in c.items() if k != "track"} for c in q["candidates"]]}
                for q in questions]

    def stored(self, question_id):
        return next((q for q in _read(self.folder / "questions.json", []) if q["id"] == question_id), None)

    def stored_at(self, job_id, frame):
        """The listed questions about this member's job whose shot holds the frame."""
        return [q for q in _read(self.folder / "questions.json", [])
                if q["job"] == job_id and q["start"] <= frame < q["end"]]

    def question(self, question_id):
        """A listed question that is still open."""
        found = self.stored(question_id)
        if found is None:
            raise Unknown("The question is no longer in the list. Get a new list, then answer.")
        still = [q for q in self.open_shots() if q["job"] == found["job"]]
        if any((q["start"], q["end"]) == (found["start"], found["end"]) for q in still):
            return found
        instead = [f"{question_id_of(q)} (frame {q['start']}-{q['end'] - 1})" for q in still
                   if q["start"] < found["end"] and found["start"] < q["end"]]
        where = f"{found['label']} at frames {found['start']}-{found['end'] - 1}"
        if instead:
            raise Unknown(f"The question about {where} is out of date because the shot was cut again: replaced by {', '.join(instead)}. "
                          "Get a new list to see its pictures.")
        raise Unknown(f"The question about {where} is closed: there is already a mark or an answer there.")

    def pick(self, question_id, n, level=PERSON):
        """{"job", "anchor", "lost"}: the anchor a picked candidate stands for,
        given by someone of this level of trust, and the members who followed
        that person on a lesser word and lose the shot."""
        question = self.question(question_id)
        candidate = offered_as(question, n)
        if candidate is None:
            raise ValueError("There is no candidate with this number.")
        member = next(m["id"] for m, _ in self.members if m["job"] == question["job"])
        holders = self._holders(member, {frame: box for frame, box in candidate["track"]}, level)
        for other, _, theirs in holders:
            if theirs >= level:
                raise Taken(f"This person is already the mark of {other['id']} ({other['label']}) in this shot.")
        lost = [{"member": other["id"], "job": other["job"], "label": other["label"],
                 "start": question["start"], "end": question["end"], "rig": "out_of_date"}
                for other, _, _ in holders]
        box = candidate["box"]
        return {"job": question["job"], "lost": lost,
                "anchor": {"frame": candidate["frame"], "points": [_centre(box)], "box": box}}

    def not_here(self, question_id, by="agent"):
        """A shot is stored as [start, end], with "agent" behind it when an agent said so."""
        with lock(self.folder):
            question = self.question(question_id)
            absent = self._absent()
            who = [] if by == "user" else ["agent"]
            absent.setdefault(question["job"], []).append([question["start"], question["end"], *who])
            _write(self.folder / "not-here.json", absent)
        if by == "user":
            pending.settle(self.scenes, self.jobs, question["job"], [(question["start"], question["end"])])


def _runs(frames):
    return [[run[0], run[-1] + 1] for run in ownership_rules.split_runs(frames)]


def question_id(job, start, end):
    """The same question has the same id, whoever is offered in it."""
    return hashlib.sha256(json.dumps([job, start, end]).encode()).hexdigest()[:16]


def question_id_of(shot):
    return question_id(shot["job"], shot["start"], shot["end"])


def _offer(candidate):
    return json.dumps([candidate["frame"], candidate["box"]])


def offered_as(question, n):
    """The candidate a question showed under number n, now or earlier, or None."""
    every = question.get("offered", question["candidates"])
    return next((c for c in every if type(n) is int and c["n"] == n), None)


def crop_picture(image, box, height=480):
    """The candidate with some surroundings, their box drawn."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    pad = max(16, (y2 - y1) // 4)
    left, top = max(0, x1 - pad), max(0, y1 - pad)
    view = image[top:y2 + pad, left:x2 + pad].copy()
    cv2.rectangle(view, (x1 - left, y1 - top), (x2 - left, y2 - top), (0, 255, 0), max(1, view.shape[0] // 200))
    scale = height / view.shape[0]
    return cv2.resize(view, (max(1, round(view.shape[1] * scale)), height))
