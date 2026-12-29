"""How many planted faults does the quality check find, and what does it flag
on the untouched documents?

  python -m tools.rig_qa_faults clips.json [--out result.json] [--seeds 3]
      [--truth truth.json] [--only fault,fault] [--jobs 2]

clips.json: [{"name", "motion", "video", "raw": [rig.json per person],
"cast": path or null, "clean": report.json that marks the frames to keep
faults away from}]. truth.json: a viewer's judgement of the untouched clips,
[{"clip", "check", "start", "end", "label": "true" | "false", "person"?}].

Every fault is put into a copy of the document and, where the fault would come
from the pose reader, into the measured joints as well, so no check can tell it
by comparing the two. The video is read once per clip; the check is then asked
again about every copy (rig_qa.judge), with the person detections of the cache.
Positions depend only on the seed, the data and the "clean" report, so two
versions of the check are asked about the same faults.
"""

import argparse
import copy
import json
import multiprocessing as mp
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from clip2rig.camera import geometry
from clip2rig.interchange.build import HUMANOID
from tools import rig_qa, rig_qa_cast, rig_qa_detect, rig_qa_flow, rig_qa_identity, rig_qa_verdict
from tools.rig_qa_common import frames, shot_ids
from tools.rig_qa_report import decode

MARGIN = 6              # frames kept clean around a planted fault
BATCH = 16              # altered documents held at once: a long clip would not fit otherwise
NEAR = 3                # a finding this close to the fault counts for it
MIN_EFFECT = .08        # smallest change, in body sizes, worth asking about
MIN_SCREEN = .01        # smallest camera change, in screen units
LIMBS = {"arm": ("elbow", "wrist"), "leg": ("knee", "ankle")}
# Joints whose move changes the clothing colours under a skeleton.
CLOTHED = ("shoulder_L", "shoulder_R", "hip_L", "hip_R", "knee_L", "knee_R")
IGNORED_CODES = ("cast",)       # about the whole clip, never about planted frames


class Person:
    """One character as arrays that a fault can rewrite: served (T, J, 2) in
    screen units, measured (T, J, 2) in raw pixels with NaN when not measured."""

    def __init__(self, data, raw, frame):
        self.data, self.raw, self.frame = data, raw, frame
        self.names = [j["name"] for j in data["joints"]]
        self.served = np.stack([np.asarray(data["positions"][n], float) for n in self.names], 1)
        self.states = np.stack([np.asarray(data["states"][n]) for n in self.names], 1).astype(object)
        self.present = np.array(data["present"], bool)
        count = len(self.served)
        self.measured = np.full(self.served.shape, np.nan)
        self.trackers = defaultdict(list)
        for t, frame in enumerate((raw or {}).get("frames", [])[:count]):
            for tracker, joint in frame["joints"].items():
                name = HUMANOID.get(tracker, (tracker,))[0]
                if name in self.names:
                    if tracker not in self.trackers[name]:
                        self.trackers[name].append(tracker)
                    if joint.get("status") == "tracked":
                        self.measured[t, self.names.index(name)] = joint["x"], joint["y"]

    def column(self, name):
        return self.names.index(name)

    def copy(self):
        out = copy.copy(self)
        for field in ("served", "states", "present", "measured"):
            setattr(out, field, getattr(self, field).copy())
        return out

    def written(self):
        """(motion character, raw rig) with the arrays put back."""
        data = dict(self.data)
        data["positions"] = {n: self.served[:, j].tolist() for j, n in enumerate(self.names)}
        data["states"] = {n: [str(v) for v in self.states[:, j]] for j, n in enumerate(self.names)}
        data["present"] = [bool(v) for v in self.present]
        if self.raw is None:
            return data, None
        raw = dict(self.raw)
        frames = []
        for t, frame in enumerate(self.raw["frames"]):
            joints = dict(frame["joints"])
            for j, name in enumerate(self.names):
                if t >= len(self.measured):
                    break
                point = self.measured[t, j]
                for tracker in self.trackers.get(name, ()):
                    if np.isfinite(point).all():
                        joints[tracker] = {**joints.get(tracker, {}), "x": float(point[0]), "y": float(point[1]),
                                           "status": "tracked"}
                    elif joints.get(tracker, {}).get("status") == "tracked":
                        joints[tracker] = {**joints[tracker], "status": "missing"}
            frames.append({**frame, "joints": joints})
        raw["frames"] = frames
        return data, raw


class Clip:
    def __init__(self, spec):
        self.spec, self.name = spec, spec["name"]
        self.doc = rig_qa.load_document(spec["motion"])
        self.cast = rig_qa_cast.load(spec["cast"]) if spec.get("cast") else None
        self.raws, _errors = rig_qa.load_raws(spec.get("raw", []))
        self.info = rig_qa.video_info(spec["video"])
        self.count, self.fps = self.doc["frameCount"], self.doc["fps"]
        self.characters = self.build(self.doc)
        self.paired, self.raw_of = rig_qa.pair_raws(self.doc, self.characters, self.raws)
        frame = (self.doc["width"], self.doc["height"])
        self.people = [Person(data, self.raw_of.get(i), frame) for i, data in enumerate(self.doc["characters"])]
        report = json.loads(Path(spec["clean"]).read_text(encoding="utf-8")) if spec.get("clean") else {}
        self.marked = [f for f in report.get("findings", []) if f["severity"] != "low"
                       and f["check"] not in ("cast", "readers_disagree")]
        self.shots = shot_ids(self.doc["cuts"], self.count)

    def build(self, doc):
        ratio = np.array([self.info[0][0] / doc["width"], self.info[0][1] / doc["height"]])
        out = [rig_qa.Character(doc, data, i) for i, data in enumerate(doc["characters"])]
        for character in out:
            character.to_video = ratio
        return out

    def size(self, person):
        return self.characters[person].size

    def pixels(self, screen):
        return geometry.screen_to_pixels(screen, self.doc["width"], self.doc["height"])

    def free(self, person, a, b):
        """Is [a, b) a clean stretch of this person inside one shot?"""
        lo, hi = a - MARGIN, b + MARGIN
        if lo < 0 or hi > self.count or self.shots[lo] != self.shots[hi - 1]:
            return False
        if person is not None and not self.characters[person].shown[lo:hi].all():
            return False
        who = None if person is None else self.characters[person].id
        return not any(f["start"] < hi and f["end"] >= lo
                       and (who is None or who in f["person"].split("+") or f["person"] in ("?", "camera"))
                       for f in self.marked)


# ---- the faults -------------------------------------------------------------
# Each takes (clip, size, rng) and returns candidates: (person index or None,
# first frame, frame after the last, apply) with apply(people, camera) changing
# copies in place.

def _both(person, a, b, columns, move):
    """Apply `move` (served slice) -> new slice to served and measured alike.
    move works in pixels of the document."""
    clip_width, clip_height = person.frame
    scale = np.array([person.raw["width"] / clip_width, person.raw["height"] / clip_height]) if person.raw else 1.
    served = geometry.screen_to_pixels(person.served, clip_width, clip_height)
    served[a:b, columns] = move(served)[a:b, columns]
    person.served = geometry.pixels_to_screen(served, clip_width, clip_height)
    if person.raw is not None:
        measured = person.measured / scale
        seen = np.isfinite(measured[..., 0])
        filled = np.where(seen[..., None], measured, served)
        moved = move(filled)
        region = np.zeros(seen.shape, bool)
        region[a:b, columns] = True
        person.measured = np.where((region & seen)[..., None], moved * scale, person.measured)


def _sides(clip, names=("R", "L")):
    for p, person in enumerate(clip.people):
        for side in names:
            if all(f"{n}_{side}" in person.names for n in ("shoulder", "elbow", "wrist")):
                yield p, person, side


def swap_arms(clip, _size, _rng):
    """Both arms swapped for the whole shot."""
    for p, person in enumerate(clip.people):
        for shot in np.unique(clip.shots):
            frames = np.flatnonzero((clip.shots == shot) & clip.characters[p].shown)
            if len(frames) < clip.fps:
                continue
            a, b = int(np.flatnonzero(clip.shots == shot)[0]), int(np.flatnonzero(clip.shots == shot)[-1]) + 1

            def apply(people, _camera, p=p, a=a, b=b):
                q = people[p]
                left = [q.column(f"{n}_L") for n in LIMBS["arm"]]
                right = [q.column(f"{n}_R") for n in LIMBS["arm"]]
                for field in ("served", "states", "measured"):
                    array = getattr(q, field)
                    old = array[a:b].copy()
                    array[a:b, left], array[a:b, right] = old[:, right], old[:, left]
            yield p, a, b, apply


def wrist_held(clip, size, _rng):
    """The wrist stays where it was while the body moves on."""
    for p, person, side in _sides(clip):
        j = person.column(f"wrist_{side}")
        for a in range(MARGIN, clip.count - size - MARGIN):
            def apply(people, _camera, p=p, a=a, j=j):
                def move(x):
                    out = x.copy()
                    out[a:a + size, j] = x[a - 1, j]
                    out[a + size - 1, j] = (x[a - 1, j] + x[a + size - 1, j]) / 2
                    return out
                _both(people[p], a, a + size, [j], move)
            yield p, a, a + size, apply


def punch_shifted(clip, size, _rng):
    """The fastest moment of an arm comes `size` frames late."""
    for p, person, side in _sides(clip):
        joints = [person.column(f"{n}_{side}") for n in LIMBS["arm"]]
        root = person.column(f"shoulder_{side}")
        rel = clip.pixels(person.served[:, joints[1]]) - clip.pixels(person.served[:, root])
        speed = np.linalg.norm(np.diff(rel, axis=0, prepend=rel[:1]), axis=1) / clip.size(p)
        for peak in np.flatnonzero(speed > max(.12, np.percentile(speed, 90))):
            a, b = int(peak) - 6, int(peak) + 8
            if a - size < 0 or b > clip.count:
                continue

            def apply(people, _camera, p=p, a=a, b=b, joints=joints, root=root):
                weight = np.clip(np.minimum(np.arange(b - a) + 1, np.arange(b - a)[::-1] + 1) / 3, 0, 1)

                def move(x):
                    out = x.copy()
                    for j in joints:
                        late = x[a - size:b - size, j] - x[a - size:b - size, root] + x[a:b, root]
                        out[a:b, j] = x[a:b, j] + weight[:, None] * (late - x[a:b, j])
                    return out
                _both(people[p], a, b, joints, move)
            yield p, a, b, apply


def swing_damped(clip, size, _rng):
    """A swing keeps its first and last pose but reaches only `size` of the way."""
    length = 12
    for p, person, side in _sides(clip):
        joints = [person.column(f"{n}_{side}") for n in LIMBS["arm"]]
        root = person.column(f"shoulder_{side}")
        for a in range(MARGIN, clip.count - length - MARGIN, 2):
            def apply(people, _camera, p=p, a=a, joints=joints, root=root):
                def move(x):
                    out, b = x.copy(), a + length
                    share = np.linspace(0, 1, length)[:, None]
                    for j in joints:
                        rel = x[a:b, j] - x[a:b, root]
                        line = rel[0] + share * (rel[-1] - rel[0])
                        out[a:b, j] = x[a:b, root] + line + size * (rel - line)
                    return out
                _both(people[p], a, a + length, joints, move)
            yield p, a, a + length, apply


def borrowed_limb(clip, size, _rng, limb="arm"):
    """An arm or a leg is read from the person next to this one."""
    for p, person, side in _sides(clip):
        names = [f"{n}_{side}" for n in LIMBS[limb]]
        for q, other in enumerate(clip.people):
            if p == q or not all(n in person.names and n in other.names for n in names):
                continue
            gap = np.linalg.norm(clip.characters[p].xy.mean(1) - clip.characters[q].xy.mean(1), axis=1)
            near = (gap < 1.2 * clip.size(p)) & clip.characters[q].shown
            for a in range(MARGIN, clip.count - size - MARGIN, 2):
                if not near[a:a + size].all():
                    continue

                def apply(people, _camera, p=p, q=q, a=a, names=names):
                    mine, theirs = people[p], people[q]
                    for name in names:
                        j, k = mine.column(name), theirs.column(name)
                        span = slice(a, a + size)
                        mine.served[span, j] = theirs.served[span, k]
                        mine.states[span, j] = theirs.states[span, k]
                        mine.measured[span, j] = theirs.measured[span, k]
                yield p, a, a + size, apply


def borrowed_leg(clip, size, rng):
    """A leg is read from the person next to this one."""
    return borrowed_limb(clip, size, rng, "leg")


def invented_swing(clip, size, _rng):
    """An arm that is not measured (out of the picture, blurred away) is drawn
    swinging round the shoulder within `size` frames."""
    for p, person, side in _sides(clip):
        elbow, wrist = (person.column(f"{n}_{side}") for n in LIMBS["arm"])
        root = person.column(f"shoulder_{side}")
        arm = np.linalg.norm(clip.pixels(person.served[:, wrist]) - clip.pixels(person.served[:, root]), axis=1)
        reach = float(np.percentile(arm, 90))
        for a in range(MARGIN, clip.count - size - MARGIN, 3):
            def apply(people, _camera, p=p, a=a, elbow=elbow, wrist=wrist, root=root, reach=reach):
                q = people[p]
                width, height = q.frame
                x = geometry.screen_to_pixels(q.served, width, height)
                span = slice(a, a + size)
                start = np.arctan2(*(x[a - 1, wrist] - x[a - 1, root])[::-1])
                angle = start + np.linspace(0, 1.75 * np.pi, size + 2)[1:-1]
                turn = np.c_[np.cos(angle), np.sin(angle)]
                x[span, wrist] = x[span, root] + reach * turn
                x[span, elbow] = x[span, root] + reach / 2 * turn
                q.served = geometry.pixels_to_screen(x, width, height)
                q.states[span, [elbow]] = q.states[span, [wrist]] = "inferred"
                q.measured[span, elbow] = q.measured[span, wrist] = np.nan
            yield p, a, a + size, apply


def frozen_person(clip, size, _rng):
    """The whole skeleton stops for `size` seconds."""
    frames = round(size * clip.fps)
    for p, _person in enumerate(clip.people):
        for a in range(MARGIN, clip.count - frames - MARGIN, 3):
            def apply(people, _camera, p=p, a=a):
                q = people[p]
                for field in ("served", "measured"):
                    getattr(q, field)[a:a + frames] = getattr(q, field)[a - 1]
            yield p, a, a + frames, apply


def jump(clip, size, _rng, part="all"):
    """One frame far away from the movement around it, in body sizes."""
    for p, person in enumerate(clip.people):
        columns = list(range(len(person.names))) if part == "all" else [person.column("wrist_R")]
        for a in range(MARGIN, clip.count - 1 - MARGIN, 3):
            def apply(people, _camera, p=p, a=a, columns=columns):
                shift = np.array([size * clip.size(p)[a], 0.])

                def move(x):
                    out = x.copy()
                    out[a, columns] += shift
                    return out
                _both(people[p], a, a + 1, columns, move)
            yield p, a, a + 1, apply


def wrist_jump(clip, size, rng):
    """One wrist far away for one frame, in body sizes."""
    return jump(clip, size, rng, "wrist")


def _camera_spans(clip, length):
    for shot in (clip.doc["camera"] or {}).get("shots", []):
        if shot["kind"] in ("blank", "failed"):
            continue
        for a in range(shot["start"] + MARGIN, shot["end"] - length - MARGIN, 4):
            yield shot["index"], a


def camera_late(clip, size, _rng):
    """The camera of a stretch is `size` frames late."""
    length = 36
    for index, a in _camera_spans(clip, length):
        def apply(_people, camera, index=index, a=a):
            shot = camera["shots"][index]
            frames, start = shot["frames"], a - shot["start"]
            old = copy.deepcopy(frames)
            for k in range(start, start + length):
                if k - size >= 0:
                    frames[k] = {**old[k - size], "frame": old[k]["frame"]}
        yield None, a, a + length, apply


def camera_creep(clip, size, _rng):
    """The camera slides away slowly: `size` screen units (half the picture
    height is 1) reached over two seconds and kept to the end of the shot."""
    length = round(2 * clip.fps)
    for index, a in _camera_spans(clip, length):
        def apply(_people, camera, index=index, a=a):
            shot = camera["shots"][index]
            for f in shot["frames"][a - shot["start"]:]:
                offset = size * min(1., (f["frame"] - a) / length)
                angle = offset * np.tan(np.radians(f["fovY"]) / 2)
                turn = geometry.matrix_from_euler(angle, 0, 0)
                f["rotation"] = list(geometry.quat_from_matrix(geometry.matrix_from_quat(f["rotation"]) @ turn))
                if f["planar"]:
                    f["planar"]["x"] += offset / f["planar"]["scale"]
        yield None, a, a + length, apply


def person_missing(clip, size, _rng):
    """A person has no skeleton for `size` seconds."""
    frames = round(size * clip.fps)
    for p, _person in enumerate(clip.people):
        for a in range(MARGIN, clip.count - frames - MARGIN, 3):
            def apply(people, _camera, p=p, a=a):
                q = people[p]
                q.present[a:a + frames] = False
                q.states[a:a + frames] = "missing"
                q.measured[a:a + frames] = np.nan
            yield p, a, a + frames, apply


def swapped_people(clip, size, _rng):
    """Two rigs trade people from a frame to the end of the shot, where they are
    close together ("meet") or well apart."""
    for p, person in enumerate(clip.people):
        for q in range(p + 1, len(clip.people)):
            first, second = clip.characters[p], clip.characters[q]
            gap = np.linalg.norm(first.xy.mean(1) - second.xy.mean(1), axis=1) / np.maximum(first.size, second.size)
            close = (gap < .25 if size == "meet" else gap > 1.) & first.shown & second.shown
            for a in np.flatnonzero(close[MARGIN:-MARGIN]) + MARGIN:
                b = int(np.flatnonzero(clip.shots == clip.shots[a])[-1]) + 1

                def apply(people, _camera, p=p, q=q, a=int(a), b=b):
                    mine, theirs = people[p], people[q]
                    for field in ("served", "states", "present", "measured"):
                        x, y = getattr(mine, field), getattr(theirs, field)
                        x[a:b], y[a:b] = y[a:b].copy(), x[a:b].copy()
                # The fault is the moment of the trade; what follows looks right.
                yield p, int(a), int(a) + 1, apply


FAULTS = (
    ("swapped_people", swapped_people, ("meet", "apart")),
    ("swap_arms", swap_arms, ("shot",)), ("wrist_held", wrist_held, (4, 8, 14)),
    ("punch_shifted", punch_shifted, (2, 4)), ("swing_damped", swing_damped, (.5, .2)),
    ("borrowed_arm", borrowed_limb, (3, 8, 16)), ("borrowed_leg", borrowed_leg, (3, 8, 16)),
    ("invented_swing", invented_swing, (4, 10)), ("frozen_person", frozen_person, (.4, .8, 1.5)),
    ("jump", jump, (.15, .35)), ("wrist_jump", wrist_jump, (.3, .7)),
    ("camera_late", camera_late, (1, 2)), ("camera_creep", camera_creep, (.03, .08)),
    ("person_missing", person_missing, (.6, 1.2)))


# ---- planting and asking ----------------------------------------------------

def _effect(clip, people, camera, person, a, b):
    """How much the document changed: body sizes, or screen units for the camera."""
    if person is None:
        out = 0.
        for shot, before in zip(camera["shots"], clip.doc["camera"]["shots"]):
            for f, g in zip(shot["frames"], before["frames"]):
                ra, rb = geometry.matrix_from_quat(f["rotation"]), geometry.matrix_from_quat(g["rotation"])
                angle = np.arccos(np.clip((np.trace(ra.T @ rb) - 1) / 2, -1, 1))
                move = angle * geometry.distance_for(g["fovY"])
                if f["planar"] and g["planar"]:
                    move = max(move, abs(f["planar"]["x"] - g["planar"]["x"]), abs(f["planar"]["y"] - g["planar"]["y"]))
                out = max(out, float(move))
        return out
    new, old = people[person], clip.people[person]
    if (new.present != old.present).any():
        return 1.
    gap = np.linalg.norm(clip.pixels(new.served[a:b]) - clip.pixels(old.served[a:b]), axis=2)
    return float((gap / clip.size(person)[a:b, None]).max())


def plant(clip, name, make, size, seed):
    """The seed-th mutant of this fault and size, or None when the clip has no
    clean place where the fault would change anything."""
    rng = np.random.default_rng([zlib.crc32(f"{clip.name} {name} {size}".encode()), seed])
    # A whole shot cannot keep a margin; the new findings still tell the fault apart.
    places = [c for c in make(clip, size, rng) if size in ("shot", "meet") or clip.free(c[0], c[1], c[2])]
    for k in rng.permutation(len(places)):
        person, a, b, apply = places[k]
        people = [p.copy() for p in clip.people]
        camera = copy.deepcopy(clip.doc["camera"]) if person is None else clip.doc["camera"]
        apply(people, camera)
        effect = _effect(clip, people, camera, person, a, b)
        if effect < (MIN_SCREEN if person is None else MIN_EFFECT):
            continue
        return {"fault": name, "size": size, "seed": seed, "person": person, "start": a, "end": b - 1,
                "effect": round(effect, 3), "people": people, "camera": camera}
    return None


def altered(clip, mutant):
    """(doc, characters, paired, raw_of, raws, changed character indexes)."""
    data, raws, changed = [], list(clip.raws), []
    for i, (new, old) in enumerate(zip(mutant["people"], clip.people)):
        same = (np.array_equal(new.served, old.served) and np.array_equal(new.measured, old.measured, equal_nan=True)
                and np.array_equal(new.present, old.present) and np.array_equal(new.states, old.states))
        if same:
            data.append(clip.doc["characters"][i])
            continue
        changed.append(i)
        character, raw = new.written()
        data.append(character)
        if raw is not None:
            raws[next(k for k, r in enumerate(clip.raws) if r is old.raw)] = raw
    doc = {**clip.doc, "characters": data, "camera": mutant["camera"]}
    characters = clip.build(doc)
    paired, raw_of = rig_qa.pair_raws(doc, characters, raws)
    return doc, characters, paired, raw_of, raws, changed


def read_video(clip):
    """What rig_qa.run reads of a video, once, in this process."""
    wanted = list(range(min(clip.info[1], clip.count)))
    step = max(1, round(clip.fps / rig_qa.DETECT_PER_SECOND))
    from clip2rig.pipeline import MODELS
    store = rig_qa_detect.cache_path(clip.spec["video"], MODELS, rig_qa.ANY_SCORE, step)
    saved = rig_qa_detect.load_cache(store)

    class Here:
        map = staticmethod(lambda f, jobs: [f(job) for job in jobs])

    cuts, steps, pairs, colours, thumbs, samples, painted, apart = rig_qa.look_at_video(
        Here, clip.doc, clip.spec["video"], clip.characters, wanted, step if saved is None else 0)
    if saved is None:
        saved, _device, why = rig_qa_detect.run_detector(Here, MODELS, samples, rig_qa.ANY_SCORE, 1)
        if why:
            raise RuntimeError(why)
        rig_qa_detect.save_cache(store, saved)
    not_run = {} if clip.doc["camera"] else dict.fromkeys(("camera", "world", "drift"), "No camera.")
    return {"cuts": cuts, "steps": steps, "pairs": pairs, "colours": colours, "thumbs": thumbs, "flow": apart,
            "painted": painted, "detections": saved, "why": None, "step": step, "not_run": not_run}


def changed_frames(new, old):
    """(T,) frames on which two skeletons of one person differ on screen."""
    return (np.abs(new.xy - old.xy).max((1, 2)) > .5) | (new.shown != old.shown)


def looks_of(clip, seen, mutants):
    """What the video shows under the altered skeletons, in one pass: a list of
    {"colours", "flow"} per mutant."""
    out = [{"colours": seen["colours"], "flow": seen["flow"]} for _ in mutants]
    colours, flows = defaultdict(list), defaultdict(list)     # frame -> work to do on it
    for m, mutant in enumerate(mutants):
        _doc, characters, *_rest, changed = mutant["altered"]
        for i in changed:
            new, old = characters[i], clip.characters[i]
            moved = changed_frames(new, old)
            columns = [new.names.index(n) for n in CLOTHED if n in new.names]
            clothed = np.flatnonzero((np.abs(new.xy[:, columns] - old.xy[:, columns]).max((1, 2)) > .5)
                                     | (new.shown != old.shown))
            if len(clip.characters) > 1 and len(clothed):
                if out[m]["colours"] is seen["colours"]:
                    out[m]["colours"] = seen["colours"].copy()
                for t in clothed:
                    colours[int(t)].append((m, new, i))
            # Chains that start or end on a changed frame are followed again.
            starts, length = moved.copy(), frames(rig_qa_flow.FOLLOW_SECONDS, clip.fps)
            starts[:-length] |= moved[length:]
            follow = rig_qa_flow.Follow([new], clip.fps)
            for t in np.flatnonzero(starts):
                for k in range(length + 1):
                    flows.setdefault(int(t) + k, [])
                    if (follow, starts) not in flows[int(t) + k]:
                        flows[int(t) + k].append((follow, starts))
            mutant.setdefault("follows", []).append((i, follow, np.flatnonzero(starts)))
    order = sorted({*colours, *flows} & set(range(min(clip.info[1], clip.count))))
    if order:
        for t, frame in decode(clip.spec["video"], order[0], order):
            for m, character, i in colours.get(t, ()):
                out[m]["colours"][i, t] = (rig_qa_identity.clothing(frame, character, t) if character.shown[t]
                                           else np.nan)
            if flows.get(t):
                gray, zoom = rig_qa_flow.gray_of(frame)
                for follow, starts in flows[t]:
                    follow.add(t, gray, zoom, lambda _c, s, starts=starts: s < len(starts) and starts[s])
    for m, mutant in enumerate(mutants):
        for i, follow, starts in mutant.get("follows", ()):
            if out[m]["flow"] is seen["flow"]:
                out[m]["flow"] = dict(seen["flow"])
            again = set(starts.tolist())
            for end in rig_qa_flow.ENDS:
                values = {s: v for s, v in out[m]["flow"].get((i, end), {}).items() if s not in again}
                values.update(follow.out.get((i, end), {}))
                out[m]["flow"][i, end] = values
    return out


def judge(clip, doc, characters, paired, raw_of, raws, seen):
    found, camera, coverage, not_run = rig_qa.judge(doc, characters, paired, raw_of, raws, clip.cast,
                                                    clip.info, seen)
    checks, _alone = rig_qa.judged_checks(found, camera, coverage, not_run)
    verdict, _reviewed = rig_qa_verdict.review(found, checks, [])
    return found, verdict


def _new_findings(found, clean, a, b, person, asks=()):
    """Findings on the planted frames that the untouched document does not have.
    asks: codes that send a viewer to those frames; they count either way."""
    rank = {"low": 0, "medium": 1, "high": 2}
    # A grouped item is compared place by place: a new place in it is a new finding.
    found, clean = ([{**item, **part} for item in items for part in item.get("ranges", [item])]
                    for items in (found, clean))

    def known(item):
        return any(o["check"] == item["check"] and o["person"] == item["person"]
                   and o["start"] <= item["end"] and o["end"] >= item["start"]
                   and rank[o["severity"]] >= rank[item["severity"]] for o in clean)

    return [f for f in found if f["start"] <= b + NEAR and f["end"] >= a - NEAR
            and f["check"] not in IGNORED_CODES and (f["check"] in asks or not known(f))
            and (person is None or person in f["person"].split("+") or f["person"] in ("?", "camera"))]


def ask(clip, seen, clean, mutants):
    """One row per planted fault: did the check point at it?"""
    rows = []
    for mutant, looks in zip(mutants, looks_of(clip, seen, mutants)):
        doc, characters, paired, raw_of, raws, _changed = mutant["altered"]
        found, _verdict = judge(clip, doc, characters, paired, raw_of, raws, {**seen, **looks})
        person = None if mutant["person"] is None else clip.characters[mutant["person"]].id
        asks = ("identity_unsure",) if mutant["fault"] == "swapped_people" else ()
        new = _new_findings(found, clean, mutant["start"], mutant["end"], person, asks)
        strong = [f for f in new if f["severity"] != "low"]
        rows.append({**{k: mutant[k] for k in ("fault", "size", "seed", "start", "end", "effect")},
                     "clip": clip.name, "planted": True, "person": person or "camera",
                     "verdict": "FAIL" if any(f["severity"] == "high" for f in strong) else
                     "LOOK" if strong else "missed",
                     "caught_by": sorted({f["check"] for f in strong}),
                     "low_only": sorted({f["check"] for f in new} - {f["check"] for f in strong}),
                     "reported": sorted({(f["start"], f["end"]) for f in strong})})
    return rows


def run_clip(job):
    """(clean findings, clean verdict, one row per planted fault) of a clip."""
    spec, seeds, only = job
    cv2.setNumThreads(1)
    clip = Clip(spec)
    seen = read_video(clip)
    clean, verdict = judge(clip, clip.doc, clip.characters, clip.paired, clip.raw_of, clip.raws, seen)
    mutants, rows = [], []
    for name, make, sizes in FAULTS:
        if only and name not in only:
            continue
        for size in sizes:
            for seed in range(seeds):
                mutant = plant(clip, name, make, size, seed)
                if mutant is None:
                    rows.append({"clip": clip.name, "fault": name, "size": size, "seed": seed, "planted": False})
                    continue
                mutant["altered"] = altered(clip, mutant)
                mutants.append(mutant)
                if len(mutants) == BATCH:
                    rows += ask(clip, seen, clean, mutants)
                    mutants = []
    rows += ask(clip, seen, clean, mutants)
    return {"clip": clip.name, "verdict": verdict, "findings": clean, "rows": rows}


def false_alarms(result, truth):
    """Medium and high findings of the untouched clip, sorted by the viewer's
    judgement: {"true": n, "false": n, "unjudged": n}."""
    out = Counter()
    for f in result["findings"]:
        if f["severity"] == "low" or f["check"] in ("cast", "readers_disagree"):
            continue
        labels = [t["label"] for t in truth if t["clip"] == result["clip"] and t["check"] == f["check"]
                  and t.get("person", f["person"]) == f["person"] and t["start"] <= f["end"] and t["end"] >= f["start"]]
        f["viewer"] = labels[0] if labels else "unjudged"
        out[f["viewer"]] += 1
    return dict(out)


def table(results, truth):
    rows = [r for result in results for r in result["rows"] if r["planted"]]
    lines = [f"{'fault':16s} {'size':>5s} {'caught':>7s} {'FAIL':>4s} {'LOOK':>4s}  by"]
    for name, _make, sizes in FAULTS:
        for size in sizes:
            mine = [r for r in rows if (r["fault"], r["size"]) == (name, size)]
            if not mine:
                continue
            by = Counter(c for r in mine for c in r["caught_by"])
            caught = sum(r["verdict"] != "missed" for r in mine)
            lines.append(f"{name:16s} {str(size):>5s} {caught:3d}/{len(mine):<3d} "
                         f"{sum(r['verdict'] == 'FAIL' for r in mine):4d} {sum(r['verdict'] == 'LOOK' for r in mine):4d}  "
                         + ", ".join(f"{c} {n}" for c, n in by.most_common(4)))
    caught = sum(r["verdict"] != "missed" for r in rows)
    lines.append(f"all faults: {caught}/{len(rows)} caught")
    lines.append("findings on the untouched clips (medium and high, without readers_disagree and cast):")
    for result in results:
        lines.append(f"  {result['clip']:16s} {result['verdict']:4s} {false_alarms(result, truth)}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clips")
    parser.add_argument("--out")
    parser.add_argument("--truth")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--only", default="")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args(argv)
    specs = json.loads(Path(args.clips).read_text(encoding="utf-8"))
    truth = json.loads(Path(args.truth).read_text(encoding="utf-8")) if args.truth else []
    jobs = [(spec, args.seeds, set(filter(None, args.only.split(",")))) for spec in specs]
    if args.jobs > 1:
        with mp.get_context("spawn").Pool(args.jobs) as pool:
            results = pool.map(run_clip, jobs, chunksize=1)
    else:
        results = [run_clip(job) for job in jobs]
    print(table(results, truth))
    if args.out:
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
