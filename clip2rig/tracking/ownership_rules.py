"""The rule: when two members read one body, who owns each stretch, and which frames of the other are hidden."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import combinations

import cv2
import numpy as np

from clip2rig.interchange import place
from clip2rig.job_cache import PERSON
from clip2rig.tracking.subject_tracking import appearance_distance
from clip2rig.tracking import ownership_turns


# Same body: joint distances in units of the smaller figure's diagonal. Two
# people holding or passing each other do not put half their joints this close.
MIN_JOINTS = 6
CLOSE = .1
SEED_MEDIAN, SEED_SHARE = .08, .55
# Two readings of one body also agree on where its neck and pelvis are.
TORSO = .12
# A frame next to such a frame still belongs to the stretch on weaker evidence.
NEAR_MEDIAN, NEAR_SHARE = .15, .4
# Two stretches this close are one, if the bodies stay roughly together between.
MERGE_SECONDS, MERGE_MEDIAN = .2, .25
# Appearance margins smaller than this do not tell the members apart.
MARGIN = .05
# Written on the frames of a stretch that nobody was chosen for.
UNDECIDED = ("Not settled yet whether this stretch belongs to {who}: the skeletons are reading the same person. "
             "Mark exactly one character on one frame of this stretch.")
REFERENCE_SECONDS = 1.
REFERENCE_FRAMES, RUN_FRAMES = 24, 12
# A track continues while it is seen again this soon, moves less than this and
# keeps its size within this factor.
GAP_SECONDS = .5
JUMP = .6
SCALE_CHANGE = 2.
# The drift around a stretch is looked at frame by frame: this far from it, and
# no further once the own look has been back for this long.
TAIL_SECONDS, OWN_SECONDS = 5., .5
TAIL_MARGIN = .1
# Both rigs lost this long ends a run: a screen transition can hide that the
# body under them is now another person.
BREAK_SECONDS = .1
CLUSTER_GAP = 90
READERS = 4
# Continuity: a stretch that starts within this distance of the own track.
CONTINUES = .25

LEGS = {"thigh": "knee", "shin": "hind_paw"}


class OwnershipError(RuntimeError):
    """The members cannot be compared, so their rigs must not be shown together."""


class Member:
    """One member's raw rig as arrays, and its anchors: (frame, point) or
    (frame, point, trust), a person's when no trust is given."""

    def __init__(self, data, anchors):
        frames = data["frames"]
        self.names = list(frames[0]["joints"])
        self.points = np.array([[(f["joints"][n]["x"], f["joints"][n]["y"]) for n in self.names]
                                for f in frames], dtype=float)
        self.seen = np.array([[f["joints"][n]["status"] == "tracked" for n in self.names] for f in frames])
        self.tracked = self.seen.sum(axis=1) >= MIN_JOINTS
        self.fps = float(data["fps"])
        self.width = data.get("width")
        self.shot = np.searchsorted(sorted(data.get("cuts", ())), np.arange(len(frames)), side="right")
        marked = [(frame, level[0] if level else PERSON) for frame, _point, *level in anchors
                  if 0 <= frame < len(frames)]
        # The most trusted anchor of each shot; lesser ones there do not count.
        self.levels = {}
        for frame, level in marked:
            shot = int(self.shot[frame])
            self.levels[shot] = max(level, self.levels.get(shot, level))
        self.anchors = sorted(frame for frame, level in marked if level == self.levels[int(self.shot[frame])])
        self.gone = np.zeros(len(frames), dtype=bool)
        # Frames this member was chosen for against another one.
        self.kept = np.zeros(len(frames), dtype=bool)

    def size(self, t):
        points = self.points[t][self.seen[t]]
        return max(float(np.linalg.norm(points.max(axis=0) - points.min(axis=0))), 1.)

    def center(self, t):
        torso = [self.names.index(n) for n in ("neck", "pelvis") if n in self.names]
        picked = [j for j in torso if self.seen[t, j]] or list(np.flatnonzero(self.seen[t]))
        return self.points[t, picked].mean(axis=0)


def seconds(member, value):
    return max(1, round(member.fps * value))


def spaced(frames, count):
    if len(frames) <= count:
        return list(frames)
    return [frames[i] for i in np.linspace(0, len(frames) - 1, count).astype(int)]


def mirrored(names):
    """Joint order with left and right exchanged: a reader may swap the sides."""
    swap = {"left": "right", "right": "left"}
    other = [f"{swap[n.split('_')[0]]}_{n.split('_', 1)[1]}" if n.split("_")[0] in swap else n for n in names]
    return [names.index(n) for n in other]


def likeness(a, b, t, order):
    """(median joint distance, share of joints that coincide, torso gap), or None."""
    common = a.seen[t] & b.seen[t]
    if common.sum() < MIN_JOINTS:
        return None
    size = min(a.size(t), b.size(t))
    direct = np.linalg.norm(a.points[t] - b.points[t], axis=1)
    swapped = np.linalg.norm(a.points[t] - b.points[t][order], axis=1)
    swapped[~b.seen[t][order]] = np.inf
    distance = np.minimum(direct, swapped) / size
    torso = [distance[j] for j, n in enumerate(a.names) if n in ("neck", "pelvis") and common[j]]
    return (float(np.median(distance[common])), float(np.mean(distance[common] < CLOSE)),
            float(max(torso, default=0.)))


def conflicts(a, b):
    """Stretches [start, end) where a and b read the same body, one shot each."""
    order = mirrored(a.names)
    count = min(len(a.points), len(b.points))
    scores = [likeness(a, b, t, order) for t in range(count)]
    seed = [s is not None and s[0] < SEED_MEDIAN and s[1] >= SEED_SHARE and s[2] < TORSO for s in scores]
    near = [s is not None and (s[0] < NEAR_MEDIAN or s[1] >= NEAR_SHARE) for s in scores]
    found, t = [], 0
    while t < count:
        if not near[t]:
            t += 1
            continue
        end = t + 1
        while end < count and near[end] and a.shot[end] == a.shot[t]:
            end += 1
        if any(seed[t:end]):
            last = found[-1] if found else None
            if (last and t - last[1] <= seconds(a, MERGE_SECONDS) and a.shot[last[0]] == a.shot[t]
                    and all(s is None or s[0] < MERGE_MEDIAN for s in scores[last[1]:t])):
                found[-1] = (last[0], end)
            else:
                found.append((t, end))
        t = end
    return found


def part_masks(joints, size, shape):
    """Pixels of the torso, thighs and shins of one pose: the whole body, without
    the background a box would take in. joints are {name: (x, y)} in the picture."""
    width = max(2, int(.07 * size))
    masks = {name: np.zeros(shape, np.uint8) for name in ("torso", *LEGS)}
    pixel = lambda name: tuple(int(v) for v in joints[name])  # noqa: E731
    corners = [n for n in ("left_shoulder", "right_shoulder", "right_hip", "left_hip") if n in joints]
    if len(corners) >= 3:
        cv2.fillPoly(masks["torso"], [np.array([pixel(n) for n in corners])], 1)
    for side in ("left", "right"):
        for part, end in LEGS.items():
            start = f"{side}_hip" if part == "thigh" else f"{side}_knee"
            if start in joints and f"{side}_{end}" in joints:
                cv2.line(masks[part], pixel(start), pixel(f"{side}_{end}"), 1, width)
    return masks


def body_looks(frame, member, t):
    """{part: hue-saturation-value histogram} of one pose on its frame."""
    scale = frame.shape[1] / member.width if member.width else 1.
    points = np.clip(member.points[t] * scale, -1e5, 1e5)
    size = member.size(t) * scale
    # Only the part of the picture around the pose is converted.
    edge = np.array(frame.shape[1::-1])
    low = np.clip(points[member.seen[t]].min(axis=0) - .1 * size, 0, edge).astype(int)
    high = np.clip(points[member.seen[t]].max(axis=0) + .1 * size + 1, 0, edge).astype(int)
    if np.any(high <= low):
        return {}
    hsv = cv2.cvtColor(frame[low[1]:high[1], low[0]:high[0]], cv2.COLOR_BGR2HSV)
    # The hue of grey, black and white pixels is noise.
    hsv[:, :, 0][hsv[:, :, 1] < 50] = 0
    joints = {n: points[j] - low for j, n in enumerate(member.names) if member.seen[t, j]}
    looks = {}
    for part, mask in part_masks(joints, size, hsv.shape[:2]).items():
        if int(mask.sum()) < max(12, 50 * scale * scale):
            continue
        hist = cv2.calcHist([hsv], [0, 1, 2], mask, [8, 4, 4], [0, 180, 0, 256, 0, 256])
        looks[part] = cv2.normalize(hist, None, 1, 0, cv2.NORM_L1)
    return looks


class Looks:
    """Appearance of members, read from the video only where it is needed.

    read(indices) yields (index, BGR frame) for those of the indices it can read."""

    def __init__(self, read, members, busy, kept=None):
        self.read, self.members, self.busy, self.kept = read, members, busy, kept
        self.cache, self.references = {}, {}
        # Frames a look was asked of and the video gave, and did not give.
        self.got, self.missed = set(), set()

    def fetch(self, requests):
        """Read the looks of many (member, frame) pairs, close frames together."""
        wanted = {}
        for k, t in requests:
            if (k, t) not in self.cache:
                self.cache[k, t] = {}
                if self.members[k].tracked[t]:
                    found = self.kept.get(self.members[k], t) if self.kept else None
                    if found is None:
                        wanted.setdefault(int(t), []).append(k)
                    else:
                        self.cache[k, t] = found
                        self.got.add(int(t))
        clusters = []
        for t in sorted(wanted):
            if clusters and t - clusters[-1][-1] <= CLUSTER_GAP:
                clusters[-1].append(t)
            else:
                clusters.append([t])

        def look(cluster):
            for t, frame in self.read(cluster):
                self.got.add(t)
                for k in wanted[t]:
                    self.cache[k, t] = body_looks(frame, self.members[k], t)
                    if self.kept:
                        self.kept.put(self.members[k], t, self.cache[k, t])

        with ThreadPoolExecutor(READERS) as pool:
            for at in range(0, len(clusters), READERS):
                list(pool.map(look, clusters[at:at + READERS]))
                ownership_turns.give_way()
        self.missed.update(t for t in wanted if t not in self.got)

    def of(self, k, t):
        if (k, t) not in self.cache:
            self.fetch([(k, t)])
        return self.cache[k, t]

    def reference_frames(self, k):
        """The member's own frames: those around its anchors first."""
        member = self.members[k]
        free = [int(t) for t in np.flatnonzero(member.tracked) if not self.busy[k][t]]
        reach = seconds(member, REFERENCE_SECONDS)
        near = [t for t in free if any(abs(t - a) <= reach for a in member.anchors)]
        return spaced(near or free, REFERENCE_FRAMES)

    def reference(self, k):
        """Mean look of each part on the member's own frames."""
        if k not in self.references:
            frames = self.reference_frames(k)
            self.fetch([(k, t) for t in frames])
            samples = [self.of(k, t) for t in frames]
            parts = {p for look in samples for p in look}
            self.references[k] = {p: np.mean([s[p] for s in samples if p in s], axis=0).astype(np.float32)
                                  for p in parts}
        return self.references[k]

    def margin(self, look, own, other):
        """Above zero when look is closer to own than to other; parts count by
        how differently the two members wear them. None when nothing tells."""
        mine, theirs = self.reference(own), self.reference(other)
        parts = [p for p in look if p in mine and p in theirs]
        weights = [float(appearance_distance(mine[p], [theirs[p]])[0]) for p in parts]
        if sum(weights) < MARGIN:
            return None
        gain = [w * float(appearance_distance(theirs[p], [look[p]])[0] - appearance_distance(mine[p], [look[p]])[0])
                for p, w in zip(parts, weights)]
        return sum(gain) / sum(weights)


def run_margin(looks, a, b, frames):
    """How much the body of a stretch looks like a rather than b."""
    values = [looks.margin(looks.of(k, t), a, b) for t in spaced(frames, RUN_FRAMES) for k in (a, b)]
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else 0.


def seen_in_video(looks, a, b, frames):
    """Were the frames that appearance would compare for this stretch read?"""
    wanted = [t for t in spaced(frames, RUN_FRAMES) if looks.members[a].tracked[t] or looks.members[b].tracked[t]]
    for k in (a, b):
        looks.reference(k)
        wanted += [t for t in looks.reference_frames(k) if looks.members[k].tracked[t]]
    looks.fetch([(k, t) for t in wanted for k in (a, b)])
    return all(t in looks.got for t in wanted)


def nearest_tracked(member, start, end, step):
    """The tracked frame of [start, end) nearest to the side step points at, or None.
    The loser of a stretch need not be read at its edges."""
    inside = np.flatnonzero(member.tracked[start:end])
    return start + int(inside[0 if step < 0 else -1]) if len(inside) else None


def continues(member, busy, start, end):
    """Does the member's own confident track lead into or out of the stretch?"""
    reach = seconds(member, GAP_SECONDS)
    for edge, step in ((start, -1), (end - 1, 1)):
        inside = nearest_tracked(member, start, end, step)
        if inside is None:
            return False
        for t in range(edge + step, inside + step * (reach + 1), step):
            if not 0 <= t < len(member.points) or member.shot[t] != member.shot[inside]:
                break
            if member.tracked[t] and not busy[t] and not member.gone[t]:
                jump = np.linalg.norm(member.center(t) - member.center(inside)) / member.size(inside)
                if jump < CONTINUES:
                    return True
                break
    return False


def anchor_distance(member, start, end):
    """(outside the shot, frames from the stretch) of the closest anchor."""
    return min(((int(member.shot[a] != member.shot[start]), max(start - a, a - end + 1, 0))
                for a in member.anchors), default=(2, 0))


def owner(members, looks, busy, a, b, frames, sighted=True):
    """Which of a and b keeps the frames of a stretch, or None when nothing tells.

    sighted: there is a video. Without the frames of the stretch only the marks
    decide: the rest of the evidence was never meant to stand in for the picture."""
    start, end = frames[0], frames[-1] + 1
    # Both marked in this shot, one by a lesser word: the other keeps the body.
    mine, theirs = (members[k].levels.get(int(members[k].shot[start])) for k in (a, b))
    if mine is not None and theirs is not None and mine != theirs:
        return a if mine > theirs else b
    anchored = anchored_in(members, (a, b), start, end)
    if len(anchored) == 1:
        return anchored[0]
    if not (sighted and seen_in_video(looks, a, b, frames)):
        return None
    margin = run_margin(looks, a, b, frames)
    if abs(margin) >= MARGIN:
        return a if margin > 0 else b
    linked = [k for k in (a, b) if continues(members[k], busy[k], start, end)]
    if len(linked) == 1:
        return linked[0]
    distances = {k: anchor_distance(members[k], start, end) for k in (a, b)}
    return None if distances[a] == distances[b] else min(distances, key=distances.get)


def continuation(member, frame, step):
    """Tracked frames that follow on from frame without a gap or a jump in
    position or size."""
    found, last, t = [], frame, frame + step
    while (0 <= t < len(member.points) and member.shot[t] == member.shot[frame]
           and abs(t - last) <= seconds(member, GAP_SECONDS)):
        if member.tracked[t]:
            ratio = member.size(t) / member.size(last)
            if (np.linalg.norm(member.center(t) - member.center(last)) > JUMP * member.size(last)
                    or not 1 / SCALE_CHANGE <= ratio <= SCALE_CHANGE):
                break
            found.append(t)
            last = t
        t += step
    return found


def tail_tracks(member, start, end):
    """The tracks leading into and out of a stretch that no anchor vouches for."""
    reach = seconds(member, TAIL_SECONDS)
    for edge, step in ((start, -1), (end - 1, 1)):
        first = nearest_tracked(member, start, end, step)
        if first is None:
            return
        track = continuation(member, first, step)
        if track and not any(min(edge, track[-1]) <= a <= max(edge, track[-1]) and not start <= a < end
                             for a in member.anchors):
            yield [t for t in track if abs(t - edge) <= reach]


def whose(looks, k, t, count):
    """-1 when the pose looks like another member, 1 like its own, else 0."""
    values = [looks.margin(looks.of(k, t), k, other) for other in range(count) if other != k]
    values = [v for v in values if v is not None]
    if not values or abs(min(values)) <= TAIL_MARGIN:
        return 0
    return 1 if min(values) > 0 else -1


def foreign_frames(members, looks, k, track):
    """Frames of a track, walking away from a stretch, that are someone else."""
    member, lost, own_since = members[k], [], None
    step = seconds(member, OWN_SECONDS)
    for i, t in enumerate(track):
        if i % step == 0:
            looks.fetch([(k, near) for near in track[i:i + step]])
        verdict = whose(looks, k, t, len(members))
        if verdict < 0:
            lost.append(t)
        own_since = None if verdict <= 0 else own_since if own_since is not None else t
        if own_since is not None and abs(t - own_since) >= step:
            break
    return lost


def drift_tail(members, looks, k, start, end):
    """Frames only reachable through a stretch that k lost, and that look like
    someone else: the same drift before or after the bodies overlapped."""
    member, lost = members[k], []
    for track in tail_tracks(member, start, end):
        won = next((i for i, t in enumerate(track) if member.kept[t]), len(track))
        lost += foreign_frames(members, looks, k, track[:won])
    return lost


def anchored_in(members, pair, start, end):
    return [k for k in pair if any(start <= f < end for f in members[k].anchors)]


def planned(members, looks, stretches):
    """The (member, frame) pairs the decisions will most likely look at."""
    if not stretches:
        return []
    requests = [(k, t) for k in range(len(members)) for t in looks.reference_frames(k)]
    for a, b, start, end in stretches:
        for run in decided_runs(members[a], members[b], range(start, end)):
            if len(anchored_in(members, (a, b), run[0], run[-1] + 1)) != 1:
                requests += [(k, t) for k in (a, b) for t in spaced(run, RUN_FRAMES)]
        for k in (a, b):
            for track in tail_tracks(members[k], start, end):
                requests += [(k, t) for t in track[:seconds(members[k], OWN_SECONDS)]]
    return requests


def split_runs(frames):
    runs = []
    for t in sorted(frames):
        if runs and t == runs[-1][-1] + 1:
            runs[-1].append(t)
        else:
            runs.append([t])
    return runs


def decided_runs(a, b, frames):
    """Frames split into runs, each decided on its own: at every skipped frame,
    and where both rigs are lost for a while."""
    lost = [t for t in frames if not (a.tracked[t] or b.tracked[t])]
    breaks = {t for run in split_runs(lost) if len(run) >= seconds(a, BREAK_SECONDS) for t in run}
    return split_runs([t for t in frames if t not in breaks])


def find_removed(rigs, anchors, read):
    """Frame ranges [start, end) that are not the member's, one list per rig."""
    return decisions(rigs, anchors, read)[0]


def decisions(rigs, anchors, read, kept=None):
    """(ranges to hide, one list per rig; [(a, b, start, end)] left undecided,
    hidden for both; were all frames that were asked of the video read).

    anchors[k] is [(frame, point)] of member k; read(indices) yields (index,
    BGR frame) of the video, at any size, and skips what it cannot read. read
    is None without a video. kept: the KeptLooks of that video."""
    members = [Member(data, marks) for data, marks in zip(rigs, anchors)]
    stretches = [(a, b, s, e) for a, b in combinations(range(len(members)), 2)
                 for s, e in conflicts(members[a], members[b])]
    busy = [np.zeros(len(m.points), dtype=bool) for m in members]
    for a, b, start, end in stretches:
        busy[a][start:end] = busy[b][start:end] = True
    sighted = read is not None
    looks = Looks(read, members, busy, kept)
    with ownership_turns._video_turn() if sighted and stretches else nullcontext():
        if sighted:
            looks.fetch(planned(members, looks, stretches))
        undecided = []
        # Stretches a user click settles go first, then the longest.
        stretches.sort(key=lambda s: (not anchored_in(members, s[:2], s[2], s[3]), s[2] - s[3], s))
        for a, b, start, end in stretches:
            open_frames = [t for t in range(start, end) if not (members[a].gone[t] or members[b].gone[t])]
            for frames in decided_runs(members[a], members[b], open_frames):
                keeper = owner(members, looks, busy, a, b, frames, sighted)
                if keeper is None:
                    # Hidden only after every pair is decided: a third member on this
                    # body must still be compared, not find it free.
                    undecided.append((a, b, frames[0], frames[-1] + 1))
                    continue
                loser = b if keeper == a else a
                tail = drift_tail(members, looks, loser, frames[0], frames[-1] + 1) if sighted else []
                members[loser].gone[frames + tail] = True
                members[keeper].kept[frames] = True
    for a, b, start, end in undecided:
        members[a].gone[start:end] = members[b].gone[start:end] = True
    removed = [[(run[0], run[-1] + 1) for run in split_runs(np.flatnonzero(m.gone).tolist())] for m in members]
    complete = sighted and not looks.missed
    return removed, sorted(undecided, key=lambda s: (s[2], s[3], s[0], s[1])), complete or not stretches


def masked(data, ranges, reason=None):
    """A copy of a rig where the given frames hold no one, and say why if told."""
    frames = list(data["frames"])
    for start, end in ranges:
        for t in range(start, end):
            joints = {name: {"x": joint["x"], "y": joint["y"], "status": "missing"}
                      for name, joint in frames[t]["joints"].items()}
            # No section: the cleanup must not bridge the hole, however short.
            frames[t] = {**frames[t], "joints": joints, "available": False, "section": None,
                         "subjectPresence": "unconfirmed", place.HELD: True,
                         **({"unavailableReason": reason} if reason else {})}
            frames[t].pop("facing", None)     # which way the hidden person faced
    return {**data, "frames": frames}
