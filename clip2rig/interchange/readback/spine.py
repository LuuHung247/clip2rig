"""Read Spine 4.2 JSON back with its rules: timelines are offsets (scale: factors)
on the setup pose, "stepped" holds, everything else is linear."""

import json
from pathlib import Path

import numpy as np

from clip2rig.interchange.readback import names
from clip2rig.interchange.readback.report import marked, Found, Track, close, require


class Spine:
    def __init__(self, path):
        self.json = json.loads(Path(path).read_text(encoding="utf-8"))
        self.animation = next(iter(self.json["animations"].values()))["bones"]

    def value(self, bone, timeline, key, times, default):
        keys = self.animation.get(bone, {}).get(timeline)
        if not keys:
            return np.full(len(times), float(default))
        when = np.array([k.get("time", 0) for k in keys])
        values = np.array([k.get(key, default) for k in keys], float)
        i = np.maximum(np.searchsorted(when, times + 1e-4, "right") - 1, 0)
        next_i = np.minimum(i + 1, len(keys) - 1)
        stepped = np.array([k.get("curve") == "stepped" for k in keys])[i]
        mix = np.clip((times - when[i]) / np.maximum(when[next_i] - when[i], 1e-9), 0, 1)
        return values[i] + (values[next_i] - values[i]) * np.where(stepped, 0, mix)

    def world(self, times):
        """name -> (origin (Q, 2), tip (Q, 2), size (Q,)) in Spine units."""
        out, matrices = {}, {}
        for bone in self.json["bones"]:
            name = bone["name"]
            angle = np.radians(bone.get("rotation", 0) + self.value(name, "rotate", "value", times, 0))
            x_scale = bone.get("scaleX", 1) * self.value(name, "scale", "x", times, 1)
            y_scale = bone.get("scaleY", 1) * self.value(name, "scale", "y", times, 1)
            local = np.tile(np.eye(3), (len(times), 1, 1))
            local[:, 0, 0], local[:, 1, 0] = np.cos(angle) * x_scale, np.sin(angle) * x_scale
            local[:, 0, 1], local[:, 1, 1] = -np.sin(angle) * y_scale, np.cos(angle) * y_scale
            for i, key in enumerate("xy"):
                local[:, i, 2] = bone.get(key, 0) + self.value(name, "translate", key, times, 0)
            matrix = matrices[bone["parent"]] @ local if "parent" in bone else local
            matrices[name] = matrix
            tip = matrix @ np.array([bone.get("length", 0), 0, 1.])
            out[name] = (matrix[:, :2, 2], tip[:, :2], np.linalg.norm(matrix[:, :2, 0], axis=1))
        return out


def _check_times(spine, promise):
    """A key stored after its frame would show the previous pose on a cut."""
    frames = np.arange(promise.count) / promise.fps
    for bone, tracks in spine.animation.items():
        for kind, keys in tracks.items():
            when = np.array([k.get("time", 0) for k in keys])
            require(len(when) == promise.count, f"bone {bone} ({kind}): {len(when)} keys instead of {promise.count}")
            late = (when > frames + 1e-9) | (when < frames - .5 / promise.fps)
            require(not late.any(), f"bone {bone} ({kind}): the key of frame {int(np.argmax(late))} is at the wrong time")


def _guessed(spine, person, promise):
    spans = {}
    for event in spine.json["animations"]["video"].get("events", ()):
        if event["name"] != "guessed":
            continue
        who, joint, frames = event["string"].split(" ")
        if who == person.id:
            start, last = map(int, frames.split("-"))
            require(abs(event["time"] * promise.fps - start) < 1, f"{who}: guessed event at the wrong time")
            spans.setdefault(person.names.index(joint), []).append((start, last + 1))
    return marked(person, spans)


def _kept(spine, person, promise):
    kept = np.zeros(promise.count, bool)
    for event in spine.json["animations"]["video"].get("events", ()):
        if event["name"] == "held" and event["string"].split(" ")[0] == person.id:
            start, last = map(int, event["string"].split(" ")[1].split("-"))
            require(abs(event["time"] * promise.fps - start) < 1, f"{person.id}: held event at the wrong time")
            kept[start:last + 1] = True
    return kept


def read(path, promise):
    spine, found = Spine(path), Found()
    close(spine.json["skeleton"]["fps"], promise.fps, "fps in the Spine file")
    _check_times(spine, promise)
    world = spine.world(promise.at / promise.fps)
    bones = spine.json["bones"]

    def children(key):
        return [(b["name"], b["name"]) for b in bones if b.get("parent") == key]

    require(len(children("root")) <= len(promise.people), "the Spine file has an unknown character")
    centre = np.zeros(2)
    half = promise.height / 2
    for person in promise.people:
        top = names.pick(children("root"), person.id, ())
        if top is None:
            continue
        keys = names.joints(person, lambda key: children(key), children(top), f"{person.id}_")
        points = []
        for j, key in enumerate(keys):
            # A joint is where the bones below it start; an extremity is the tip of its own bone.
            below = [world[keys[c]][0] for c, p in enumerate(person.parents) if p == j]
            tip = world[key][1] if person.parents[j] is not None else world[key][0]
            points.append(below[0] if below else tip)
            for other in below[1:]:
                require(np.abs(other - below[0]).max() < .01, f"{person.id}: joint {person.names[j]} is split apart")
        shown = world[top][2] > 1e-6
        found.people[person.id] = Track((np.stack(points, 1) - centre) / half, shown,
                                        guessed=_guessed(spine, person, promise),
                                        kept=_kept(spine, person, promise))
    return found
