"""Put the shots one after another: what a viewer sees is the cut.

A shot's own units drift (a solved 3D path is not exact), so one related pair of
frames somewhere in two shots does not promise equal sizes where they meet. Every
shot is therefore checked against the one before it on the frames next to the
cut: the main person must keep one height there. The grade says how much the
placement can be trusted.
"""

import logging
import math
from dataclasses import dataclass

import numpy as np

from clip2rig import card
from clip2rig.camera import world_subject
from clip2rig.camera.da3 import Unavailable
from clip2rig.camera.world_place import Transform, units

log = logging.getLogger(__name__)

SOLID = ("rotation", "full3d")    # kinds whose distances come from a 3D solve
NEAR_CUT = 3             # key frames a shot end falls back to when the nearest shows nobody
NEAR_FRAMES = 8          # key frames this close to the end count as the same moment
STABLE_UNITS = 1.25      # spread of shot units per network unit over a shot
DISAGREE = 1.25          # world height of the person across a cut, either way
STEADY_PERSON = 1.35     # spread of one shot's height samples to believe them
BODY = .25               # middle share of a box whose depth is the person's
LOCKED_TURN = 2.         # degrees: a tripod solve that turns less says nothing a flat picture cannot
GRADES = ("low", "medium", "high")
DOUBT = "The position of this shot in the shared world is not certain; the character size may jump at the cut."


def weakest(*grades):
    return min(grades, key=GRADES.index)


@dataclass(frozen=True)
class Edge:
    a: int
    b: int
    transform: Transform     # b -> a
    exact: bool              # a 2D similarity between 2D shots
    grade: str


def solid(shot):
    """Do the shot's distances and directions need the 3D network? A camera
    that barely turns on its spot is as flat as the picture it sees."""
    if shot["kind"] != "rotation":
        return shot["kind"] in SOLID
    quats = np.array([f["rotation"] for f in shot["frames"] if f.get("valid", True)])
    if not len(quats):
        return True
    return 2 * np.degrees(np.arccos(np.clip(np.abs(quats @ quats[0]), 0, 1))).max() > LOCKED_TURN


class Probe:
    """What the 3D network says about single shots: how far a person stands and
    whether the shot's units hold along its path."""

    def __init__(self, pictures, joint):
        self.pictures, self.joint = pictures, joint
        self.views, self.units_held = {}, {}
        self.starved = False

    def _run(self, frames):
        if self.joint is None:
            return None
        try:
            return self.joint.views([self.pictures.images[n] for n in frames],
                                    [self.pictures.masks[n] for n in frames])
        except (Unavailable, card.TooBig) as error:
            log.warning("3D probe unavailable: %s", error)
            self.joint, self.starved = None, True
            return None

    def stable(self, shot):
        """True when shot units per network unit stay put over one joint run of
        the shot; 2D shots live on their plane, so they always do."""
        if not solid(shot):
            return True
        index = shot["index"]
        if index not in self.units_held:
            keys = self.pictures.keys[index]
            views = self._run(keys)
            if views is None:
                return False
            along = [units(shot, _entry(shot, n), v)[1] for n, v in zip(keys, views)]
            low, high = np.percentile(along, [10, 90])
            self.units_held[index] = bool(high <= STABLE_UNITS * low)
        return self.units_held[index]

    def depth_of(self, shot):
        """Depth lookup for world_subject.measure; None means the reference plane."""
        if self.joint is None or not solid(shot):
            return None
        return lambda n, box: self._depth(shot, n, box)

    def _depth(self, shot, n, box):
        if n not in self.views:
            views = self._run([n])
            if views is None:
                return None
            self.views[n] = views[0]
        view = self.views[n]
        ratio = np.array(view.depth.shape[::-1] * 2) / np.array(self.pictures.size * 2)
        x0, y0, x1, y1 = np.asarray(box, float) * ratio
        w, h = x1 - x0, y1 - y0
        inner = view.depth[max(0, int(y0 + h * BODY)):max(1, int(np.ceil(y1 - h * BODY))),
                           max(0, int(x0 + w * BODY)):max(1, int(np.ceil(x1 - w * BODY)))]
        if not inner.size:
            return None
        return float(np.median(inner)) * units(shot, _entry(shot, n), view)[1]


def _entry(shot, frame):
    return shot["frames"][frame - shot["start"]]


def trees(indices, edges):
    """{root: {shot: (Transform to the root's space, grade, exact)}} per
    component. A grade is the weakest link on the way from the root."""
    links = {i: [] for i in indices}
    for e in edges:
        links[e.a].append((e.b, e.transform, e.grade, e.exact))
        links[e.b].append((e.a, e.transform.inverse(), e.grade, e.exact))
    found, placed = {}, set()
    for root in sorted(indices):
        if root in placed:
            continue
        members = {root: (Transform(), "high", True)}
        queue = [root]
        while queue:
            here = queue.pop()
            for there, transform, grade, exact in links[here]:
                if there not in members:
                    outer, so_far, all_exact = members[here]
                    members[there] = outer.after(transform), weakest(so_far, grade), all_exact and exact
                    queue.append(there)
        placed |= members.keys()
        found[root] = members
    return found


class People:
    """The main person of a shot, read on the frames next to one of its ends."""

    def __init__(self, pictures, probe, shots, rigs):
        self.pictures, self.probe, self.rigs = pictures, probe, rigs
        self.by_index = {s["index"]: s for s in shots}

    def __call__(self, index, at_end):
        """{source: Person} at the cut itself. Body parts and depth change too
        much over seconds, so later key frames only stand in for an end frame
        on which nobody can be measured."""
        keys = self.pictures.keys[index]
        keys = keys[::-1] if at_end else keys
        near = [n for n in keys[:NEAR_CUT] if abs(n - keys[0]) <= NEAR_FRAMES]
        return self._measure(index, near, at_end) or self._measure(index, keys[:NEAR_CUT], at_end)

    def _measure(self, index, near, at_end):
        shot = self.by_index[index]
        boxes = {n: self.pictures.boxes[n] for n in near}
        pose = self.pictures.pose
        poses = None if pose is None else {n: p for n in near if (p := pose(n))}
        if pose is not None and pose.reader.broken:
            poses = None     # no pose model: boxes are believed as before
        return world_subject.measure(shot, self.rigs, boxes, self.pictures.size, at_end,
                                     self.probe.depth_of(shot), poses)


def size_jump(first, outer_a, second, outer_b):
    """(height of B's person / height of A's in the world, the two Persons) as
    agreed by every measure both shots have, or None when they disagree."""
    found = []
    for source in ("torso", "box", "head"):     # shoulder width turns too much to overrule
        a, b = first.get(source), second.get(source)
        if a and b and max(a.spread, b.spread) <= STEADY_PERSON:
            found.append((b.height * outer_b.scale / (a.height * outer_a.scale), a, b))
    if not found or max(f[0] for f in found) > STEADY_PERSON * min(f[0] for f in found):
        return None
    ratio = float(np.exp(np.mean([math.log(f[0]) for f in found])))
    return ratio, found[0][1], found[0][2]     # anchored on the most trusted one


def checked(outer, grade, jump, outer_before, stable):
    """(Transform, grade) of a scene-placed shot after looking at the person on
    both sides of the cut into it. A clear disagreement is settled by the better
    evidence: the scene when both shots' units hold, the person otherwise."""
    if jump is None:
        return outer, grade if stable else "low"
    ratio, before, after = jump
    if abs(math.log(ratio)) <= math.log(DISAGREE):
        return outer, grade if stable else "low"
    if stable:
        return outer, "low"
    scale = outer.scale / ratio
    feet = outer_before.apply(before.feet)
    return Transform(scale, outer.rotation, feet - scale * outer.rotation @ after.feet), "low"


def _join(before, outer_before, index, people):
    """(Transform, "low") by the person alone, or None."""
    found = world_subject.subject_link(people.by_index[before], people(before, True),
                                       people.by_index[index], people(index, False))
    return (outer_before.after(found[0]), "low") if found else None


def place(shots, edges, rigs, pictures, probe):
    """{shot: (group, Transform, method, confidence)}."""
    people = People(pictures, probe, shots, rigs)
    by_index = people.by_index
    component = {i: (root, members) for root, members in trees(by_index, edges).items() for i in members}
    placed, lifts, groups, before = {}, {}, 0, None
    for index in sorted(by_index):
        root, members = component[index]
        inner, grade, exact = members[index]
        method = "scene"
        if root in lifts:
            group, lift = lifts[root]
            outer = lift.after(inner)
            if not exact and before is not None and placed[before][0] == group:
                stable = probe.stable(by_index[before]) and probe.stable(by_index[index])
                jump = size_jump(people(before, True), placed[before][1], people(index, False), outer)
                outer, grade = checked(outer, grade, jump, placed[before][1], stable)
        else:
            joined = None if before is None else _join(before, placed[before][1], index, people)
            if joined:
                group, (outer, grade), method = placed[before][0], joined, "subject"
            else:
                group, outer, groups = groups, Transform(), groups + 1
                method, grade = ("scene", grade) if len(members) > 1 else ("none", "none")
            lifts[root] = group, outer.after(inner.inverse())
        placed[index] = group, outer, method, grade
        before = index
    return placed
