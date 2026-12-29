"""Read .bvh (or the .zip of several) back. It has no camera and cannot hide anyone.

It promises the screen positions for foreshortened bones. With constant bones
it promises the root's position, each bone's direction and its usual length.
"""

import zipfile
from pathlib import Path

import numpy as np

from clip2rig.interchange.readback import maths, names
from clip2rig.interchange.readback.report import Found, Track, close, require

# Centimetres per screen unit in the files (FORMAT: half the picture height is one unit).
UNITS = 100.


class Bvh:
    def __init__(self, text):
        head, motion = text.split("MOTION")
        self.joints, stack, pending = [], [], None
        for line in head.splitlines():
            words = line.split()
            if not words:
                continue
            if words[0] in ("ROOT", "JOINT"):
                pending = {"name": words[1], "parent": stack[-1] if stack else None, "channels": []}
            elif words[0] == "End":
                pending = {"name": "", "parent": stack[-1], "channels": []}
            elif words[0] == "{":
                self.joints.append(pending)
                stack.append(len(self.joints) - 1)
            elif words[0] == "}":
                stack.pop()
            elif words[0] == "OFFSET":
                self.joints[stack[-1]]["offset"] = np.array(words[1:], float)
            elif words[0] == "CHANNELS":
                self.joints[stack[-1]]["channels"] = words[2:]
        lines = motion.split("\n")
        self.count = int(lines[1].split(":")[1])
        self.frame_time = float(lines[2].split(":")[1])
        self.frames = np.array([line.split() for line in lines[3:3 + self.count]], float)
        require(len(self.frames) == self.count, "the .bvh file is cut short")

    def positions(self):
        """(T, joints, 3) of every joint of the file."""
        count, column = len(self.frames), 0
        out, rotations = np.zeros((count, len(self.joints), 3)), []
        for i, joint in enumerate(self.joints):
            offset = np.tile(joint["offset"], (count, 1))
            rotation = np.tile(np.eye(3), (count, 1, 1))
            for channel in joint["channels"]:
                value, column = self.frames[:, column], column + 1
                axis = channel[0].lower()
                if channel.endswith("position"):
                    offset[:, "xyz".index(axis)] = value
                else:
                    rotation = rotation @ maths.turn(axis, np.radians(value))
            parent = joint["parent"]
            if parent is None:
                out[:, i] = offset
                rotations.append(rotation)
            else:
                out[:, i] = out[:, parent] + np.einsum("tij,tj->ti", rotations[parent], offset)
                rotations.append(rotations[parent] @ rotation)
        require(column == self.frames.shape[1], ".bvh file: the channel count does not match")
        return out

    def children(self, key):
        """Joints below, looking through the "_base" joints that only turn a child."""
        out = []
        for i, joint in enumerate(self.joints):
            if joint["parent"] == key:
                out += self.children(i) if "_base" in joint["name"] else [(joint["name"], i)]
        return out


def files(path, promise):
    """{person id: parsed file}."""
    if Path(path).suffix != ".zip":
        absent = ", ".join(p.id for p in promise.people[1:])
        require(len(promise.people) == 1, f"a .bvh file holds one person only, {absent} is missing")
        return {promise.people[0].id: Bvh(Path(path).read_text(encoding="utf-8"))}
    with zipfile.ZipFile(path) as archive:
        return {name.removesuffix(".bvh"): Bvh(archive.read(name).decode()) for name in archive.namelist()
                if name.endswith(".bvh")}


def _kept(path, person, count):
    """(T,) from the "P1 held first-last" lines of guesses.txt, frames from 1."""
    kept = np.zeros(count, bool)
    if Path(path).suffix != ".zip":
        return kept
    with zipfile.ZipFile(path) as archive:
        if "guesses.txt" not in archive.namelist():
            return kept
        for line in archive.read("guesses.txt").decode().splitlines():
            words = line.split()
            if words[:2] == [person.id, "held"]:
                first, _, last = words[2].partition("-")
                kept[int(first) - 1:int(last or first)] = True
    return kept


def _promised(person, got):
    """What constant bones can hold: (T, J, 2) built from the root along the document's directions."""
    want = got.copy()
    want[:, 0] = person.screen[:, 0]
    here = np.array(person.present, bool)
    for j, parent in enumerate(person.parents):
        if parent is None:
            continue
        bone = person.screen[:, j] - person.screen[:, parent]
        length = np.linalg.norm(bone, axis=1)
        rows = here
        if person.reviewed:
            rows = here & (np.asarray(person.states[j]) != "missing") & (np.asarray(person.states[parent]) != "missing")
            rows = rows if rows.any() else here
        usual = np.median(length[rows] if rows.any() else length)
        in_file = got[:, j] - got[:, parent]
        direction = np.where(length[:, None] > 1e-5, bone / np.maximum(length, 1e-12)[:, None],
                             in_file / np.maximum(np.linalg.norm(in_file, axis=1), 1e-12)[:, None])
        # Relative to the parent in the file, so one wrong bone is named once, not all below it.
        want[:, j] = got[:, parent] + direction * usual
    return want


def read(path, promise):
    found, parsed = Found(), files(path, promise)
    require(set(parsed) <= {p.id for p in promise.people}, "the .bvh file has an unknown character")
    for person in promise.people:
        if person.id not in parsed:
            continue
        bvh = parsed[person.id]
        close(bvh.count, promise.count, f"frame count of {person.id}.bvh")
        close(bvh.frame_time * promise.fps, 1, f"frame duration of {person.id}.bvh", 1e-4)
        roots = [(j["name"], i) for i, j in enumerate(bvh.joints) if j["parent"] is None]
        keys = names.joints(person, bvh.children, roots)
        got = bvh.positions()[:, keys, :2] / UNITS
        want = _promised(person, got) if person.fixed else person.screen
        found.people[person.id] = Track(got[promise.of], None, want[promise.of],
                                        kept=_kept(path, person, promise.count))
    return found
