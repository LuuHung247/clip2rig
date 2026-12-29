"""All shots of a video in one world, so the exported camera feels like one
operator filming inside it. See docs/camera/WORLD.md.

`scene`: shots that show the same background are joined by a maximum spanning
tree over verified feature matches. `subject`: the remaining groups follow one
another so that the main person keeps one height and place. `none`: identity.
"""

import logging
from itertools import combinations

import cv2
import numpy as np

from clip2rig import card
from clip2rig.camera import geometry, masks as masking, overlay as overlays, schema, world_insert, world_match, world_subject
from clip2rig.camera.da3 import Unavailable
from clip2rig.camera.world_deep import Deep
from clip2rig.camera.tracks import read_frames, work_size
from clip2rig.camera.world_chain import DOUBT, Edge, Probe, place, solid as is_solid
from clip2rig.camera.world_joint import Joint, check
from clip2rig.camera.world_pose import PoseCache, PoseReader
from clip2rig.camera.world_place import flat_link, view_link, world_camera

__all__ = ["link_shots", "world_camera"]

log = logging.getLogger(__name__)

KEYS = 7                 # key frames per shot, first and last clean one included
CANDIDATES = 6           # partner shots looked at closely, per shot
TRIES = 3                # best frame pairs of a shot pair that get a full match
EXTRA_VIEWS = 3          # more frames of each shot help the network place the pair
ATTEMPTS = 2             # frame pairs of one shot pair the 3D check may try
HIGH_INLIERS = 60
NO_VIEW = "The 3D model did not run, so two different camera views of one place could not be joined."
NO_MEMORY = "The graphics card ran out of memory, so very different camera views were not matched."
CUT_FRAMES = 2           # key frames either side of a cut that are compared


def key_frames(shot):
    """Video frames spread over the measured part of a shot."""
    mixed = shot.get("transition") or {"in": 0, "out": 0}
    clean = [f["frame"] for f in shot["frames"]
             if f.get("valid", True) and shot["start"] + mixed["in"] <= f["frame"] < shot["end"] - mixed["out"]]
    if not clean:
        return []
    picks = np.linspace(0, len(clean) - 1, min(KEYS, len(clean))).round().astype(int)
    return sorted({clean[i] for i in picks})


class Pictures:
    """Key frames of every solved shot with their background masks and features."""

    def __init__(self, video, info, shots, masks=None, detector=None, progress=None, reader=None):
        self.size = work_size(info)
        self.keys = {s["index"]: key_frames(s) for s in shots}
        wanted = sorted({n for keys in self.keys.values() for n in keys})
        self.images = {i: image.copy() for i, image
                       in read_frames(video, info, [(n, n + 1) for n in wanted], self.size)}
        self.keys = {k: [n for n in v if n in self.images] for k, v in self.keys.items()}
        detector = detector or _detector()
        self.pose = None if reader is False else PoseCache(self, reader or PoseReader())
        self.boxes, self.masks, self.features, self.grey = {}, {}, {}, {}
        for done, shot in enumerate(shots):
            self._shot(video, info, shot, masks, detector)
            if progress:
                progress((done + 1) / len(shots))

    def _shot(self, video, info, shot, given, detector):
        mine = (given or {}).get(shot["index"])
        if mine is None:
            overlay = overlays.find_overlay(video, info, shot["start"], shot["end"])
            mine = masking.Masks(*self.size, overlay, [], [])
        for n in self.keys[shot["index"]]:
            image = self.images[n]
            found = np.asarray(detector(image), float).reshape(-1, 4) if detector else np.zeros((0, 4))
            self.boxes[n] = found
            mask = mine.background(n, self.size)
            for x0, y0, x1, y1 in masking.padded(found):
                mask[max(0, int(y0)):max(0, int(np.ceil(y1))), max(0, int(x0)):max(0, int(np.ceil(x1)))] = 0
            self.masks[n] = mask
            self.grey[n] = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            self.features[n] = world_match.features(self.grey[n], mask)

    def relate(self, a, b):
        return world_match.relate(self.features[a], self.features[b], self.grey[a], self.grey[b],
                                  self.masks[a], self.masks[b])


def _detector():
    try:
        return masking.default_detector()
    except (ImportError, ValueError):
        log.warning("No person detector: people are not masked and cannot anchor shots", exc_info=True)
        return None


def shortlist(pictures, shots):
    """[(shot a, shot b, [(frame a, frame b)])] worth a full match, a before b."""
    scored = {}
    for a, b in combinations([s["index"] for s in shots], 2):
        pairs = [(world_match.shortlist_score(pictures.features[x], pictures.features[y]), x, y)
                 for x in pictures.keys[a] for y in pictures.keys[b]]
        best = sorted((p for p in pairs if p[0]), reverse=True)[:TRIES]
        if best:
            scored[a, b] = best
    keep = set()
    for index in {i for pair in scored for i in pair}:
        mine = sorted((p for p in scored if index in p), key=lambda p: -scored[p][0][0])
        keep.update(mine[:CANDIDATES])
    return [(a, b, [(x, y) for _, x, y in scored[a, b]]) for a, b in sorted(keep)]


def _deep_relations(pictures, shots, deep, known):
    """Relations of the shot pairs SIFT could not relate, from the wide
    baseline matcher on a few frames of each."""
    found = []
    for a, b in combinations([s["index"] for s in shots], 2):
        if (a, b) in known:
            continue
        here = []
        for x in _few(pictures.keys[a]):
            for y in _few(pictures.keys[b]):
                points = deep.matches(x, pictures.images[x], pictures.masks[x], y, pictures.images[y], pictures.masks[y])
                if points is None:
                    if deep.broken:
                        return found
                    continue
                relation = world_match.relate_points(*points, pictures.grey[x], pictures.grey[y],
                                                     pictures.masks[x], pictures.masks[y])
                if relation:
                    here.append((relation.inliers, a, b, x, y, relation))
        found += sorted(here, key=lambda h: (h[5].kind != "flat", -h[0]))[:ATTEMPTS]
    return found


def _few(frames):
    """First, middle and last key frame."""
    return sorted({frames[0], frames[len(frames) // 2], frames[-1]}) if frames else []


def _cut_relations(pictures, shots, deep):
    """Relations between the frames on the two sides of each cut: the most direct
    evidence of how sizes must continue there."""
    found = []
    for first, second in zip(shots, shots[1:]):
        a, b = first["index"], second["index"]
        here = []
        for x in pictures.keys[a][-CUT_FRAMES:]:
            for y in pictures.keys[b][:CUT_FRAMES]:
                relation = pictures.relate(x, y)
                if relation is None and deep is not None and not deep.broken:
                    points = deep.matches(x, pictures.images[x], pictures.masks[x],
                                          y, pictures.images[y], pictures.masks[y])
                    relation = None if points is None else world_match.relate_points(
                        *points, pictures.grey[x], pictures.grey[y], pictures.masks[x], pictures.masks[y])
                if relation:
                    here.append((relation.inliers, a, b, x, y, relation))
        found += sorted(here, key=lambda h: -h[0])[:ATTEMPTS]
    return found


def relations(pictures, shots, deep=None):
    """[(inliers, shot a, shot b, frame a, frame b, Relation)] in the order to be
    believed: flat relations (exact), then those across a cut, then the rest."""
    found = []
    for a, b, pairs in shortlist(pictures, shots):
        here = [(r.kind == "flat", r.inliers, x, y, r) for x, y in pairs if (r := pictures.relate(x, y))]
        for flat in (True, False):
            same = sorted((h for h in here if h[0] == flat), key=lambda h: -h[1])
            found += [(inliers, a, b, x, y, relation) for _, inliers, x, y, relation in same[:ATTEMPTS]]
    if deep is not None:
        found += _deep_relations(pictures, shots, deep, {(f[1], f[2]) for f in found})
    cuts = _cut_relations(pictures, shots, deep)
    across = {(f[3], f[4]) for f in cuts}
    found = cuts + [f for f in found if (f[3], f[4]) not in across]
    return sorted(found, key=lambda f: (f[5].kind != "flat", (f[3], f[4]) not in across, -f[0]))


def _view(joint, pictures, shot_a, x, shot_b, y, relation):
    """Transform B -> A from a joint network run checked against the matches."""
    def around(shot, n):       # the nearest frames: a shot's units drift with time
        return sorted(pictures.keys[shot["index"]], key=lambda k: abs(k - n))[:1 + EXTRA_VIEWS]

    near_a, near_b = around(shot_a, x), around(shot_b, y)
    frames = [x, y, *near_a[1:], *near_b[1:]]
    views = dict(zip(frames, joint.views([pictures.images[n] for n in frames], [pictures.masks[n] for n in frames])))
    height, width = views[x].depth.shape
    ratio = np.array([width / pictures.size[0], height / pictures.size[1]])
    if not check(views[x], views[y], relation.a * ratio, relation.b * ratio):
        return None
    return view_link(shot_a, [(_entry(shot_a, n), views[n]) for n in near_a],
                     shot_b, [(_entry(shot_b, n), views[n]) for n in near_b])


def _entry(shot, frame):
    return shot["frames"][frame - shot["start"]]


def _flat_edge(pictures, shot_a, x, shot_b, y, relation, inliers):
    transform = flat_link(shot_a, _entry(shot_a, x), shot_b, _entry(shot_b, y), relation.matrix, pictures.size)
    solid = is_solid(shot_a) or is_solid(shot_b)
    # on 3D shots a plane similarity ignores how the camera turned or travelled
    grade = "low" if solid else "high" if inliers >= HIGH_INLIERS else "medium"
    return Edge(shot_a["index"], shot_b["index"], transform, not solid, grade)


def _same_place(pictures, edges):
    """same_place() for world_insert.find: A and B joined by scene already, or
    by a 2D match of A's end found here (B may show the stage only later on),
    while no shot of the run is a view of that place. Adds that edge."""
    def joined(index):
        group, grown = {index}, True
        while grown:
            grown = False
            for e in edges:
                if (e.a in group) != (e.b in group):
                    group |= {e.a, e.b}
                    grown = True
        return group

    def check(a, b, run):
        place_of_a = joined(a["index"])
        if any(x["index"] in place_of_a for x in run):
            return False
        if b["index"] in place_of_a:
            return True
        best = None
        for x in pictures.keys.get(a["index"], [])[-CUT_FRAMES:]:
            for y in pictures.keys.get(b["index"], []):
                relation = pictures.relate(x, y)
                if relation and relation.kind == "flat" and (best is None or relation.inliers > best[2].inliers):
                    best = x, y, relation
        if best is None:
            return False
        edge = _flat_edge(pictures, a, best[0], b, best[1], best[2], best[2].inliers)
        if not edge.transform.plausible():
            return False
        edges.append(edge)
        return True

    return check


def scene_edges(pictures, shots, probe, warnings, deep=None):
    """Spanning forest of verified scene links, as world_chain.Edge."""
    by_index = {s["index"]: s for s in shots}
    root = {i: i for i in by_index}

    def find(i):
        while root[i] != i:
            i = root[i]
        return i

    edges = []
    found = relations(pictures, shots, deep)
    if deep is not None:
        deep.close()                  # the card is small: one network at a time
        if deep.starved:
            warnings.append(NO_MEMORY)
    for inliers, a, b, x, y, relation in found:
        if find(a) == find(b):
            continue
        shot_a, shot_b = by_index[a], by_index[b]
        solid = is_solid(shot_a) or is_solid(shot_b)
        transform, exact = None, False
        if probe.joint is not None and (solid or relation.kind == "view"):
            # A 3D camera may have turned or travelled, which a 2D similarity cannot say.
            try:
                transform = _view(probe.joint, pictures, shot_a, x, shot_b, y, relation)
            except (Unavailable, card.TooBig) as error:
                log.warning("Joint 3D run unavailable: %s", error)
                probe.joint, probe.starved = None, True
            if transform is not None:
                grade = "medium" if probe.stable(shot_a) and probe.stable(shot_b) else "low"
        if transform is None and relation.kind == "flat":
            flat = _flat_edge(pictures, shot_a, x, shot_b, y, relation, inliers)
            transform, exact, grade = flat.transform, flat.exact, flat.grade
        if transform is None or not transform.plausible():
            continue
        root[find(b)] = find(a)
        edges.append(Edge(a, b, transform, exact, grade))
    return edges


def _record(group, transform, method, confidence):
    quat = geometry.quat_from_matrix(transform.rotation)
    return {"group": int(group), "scale": round(float(transform.scale), 6),
            "rotation": [round(float(v), 8) for v in quat],
            "position": [round(float(v), 6) for v in transform.position],
            "method": method, "confidence": confidence}


def link_shots(video, info, doc, rigs=(), masks=None, progress=None, *, detector=None, joint=None,
               deep=None, reader=None) -> dict:
    """A new document whose solved shots carry "world", and whose inserts
    (world_insert) keep the camera of the view they interrupt. masks: optional
    {shot index: Masks}. joint, deep: the 3D network and the wide baseline
    matcher; reader: (image, box) -> (joints, scores). False to do without."""
    doc = {**doc, "shots": [world_insert.restored(s) for s in doc["shots"]]}
    shots = [s for s in doc["shots"] if s["frames"]]
    report = progress or (lambda _ratio, _detail=None: None)
    report(0., "Joining the shots into one world")
    pictures = Pictures(video, info, shots, masks, detector, lambda r: report(.6 * r), reader)
    shots = [s for s in shots if pictures.keys[s["index"]]]
    own_joint = joint is None
    joint = Joint() if own_joint else (joint or None)
    # without the 3D network a view relation is unusable, so no need to search for more
    deep = Deep() if deep is None and joint is not None else (deep or None)
    warnings = []
    try:
        probe = Probe(pictures, joint)
        edges = scene_edges(pictures, shots, probe, warnings, deep)
        report(.9)
        inserts = world_insert.find(doc["shots"], info["fps"],
                                    lambda some: world_insert.screens(video, info, some),
                                    _same_place(pictures, edges))
        cut_in = {x["index"] for _a, run, _b in inserts for x in run}
        placed = place([s for s in shots if s["index"] not in cut_in],
                       [e for e in edges if e.a not in cut_in and e.b not in cut_in], rigs, pictures, probe)
    finally:
        if deep is not None:
            deep.close()
        if own_joint:
            joint.close()
    if probe.starved:
        warnings.append(NO_VIEW)
    out = []
    for shot in doc["shots"]:
        if shot["index"] in placed:
            method, grade = placed[shot["index"]][2:]
            doubt = [DOUBT] if method != "none" and grade == "low" else []
            extra = [w for w in [*warnings, *doubt] if w not in shot["warnings"]]
            shot = {**shot, "world": _record(*placed[shot["index"]]), "warnings": [*shot["warnings"], *extra]}
        out.append(shot)
    report(1.)
    return schema.validate({**doc, "shots": world_insert.hold(out, inserts)})
