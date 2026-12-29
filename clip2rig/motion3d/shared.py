"""Two persons on one body.

A reading that lands on the other person's body is turned down frame by frame,
so who keeps it can change with every frame. Where the job's own joints of both
lie on that one body as well, one of them owns it for the whole stretch: the one
who was at that place just before or after in the same shot, else the one whose
mask and joints agree better. The other has nothing there and needs a pose.
"""

import itertools

import numpy as np

from clip2rig.motion3d import check, maths

FLAG = "the same body"
ALONE = "the same body as the other person"      # turned down for that and nothing else
GAP = .3            # seconds between flagged frames of one stretch
NEAR = 1.           # seconds away a clean frame still says who was there
CLOSER = .3         # torso lengths one must be nearer than the other
SURE = .15          # difference in (share on own mask - torso lengths off its joints)
CONTINUITY, LOOKS = "continuity", "mask and joints"
# MHR70 picture points of the joints both the reading and the job name
READING = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
SERVED = [f"{side}_{part}" for part in ("shoulder", "elbow", "hip", "knee", "hind_paw") for side in ("left", "right")]


def _joints(raw):
    columns = [raw["asked"].tolist().index(name) for name in SERVED]
    return raw["served"][:, columns], raw["ok"][:, columns]


def _centre(raw, t):
    served, ok = _joints(raw)
    trunk = [0, 1, 4, 5]
    return served[t, trunk][ok[t, trunk]].mean(0) if ok[t, trunk].any() else None


def _torso(raws):
    lengths = []
    for raw in raws:
        served, ok = _joints(raw)
        both = ok[:, [0, 1, 4, 5]].all(1)
        lengths.extend(np.linalg.norm(served[both][:, [0, 1]].mean(1) - served[both][:, [4, 5]].mean(1), axis=1))
    return float(np.median(lengths)) if lengths else 1.


def apart(one, two, torso):
    """(T,) torso lengths between the job's joints of two persons; NaN where too few are read."""
    (a, ok_a), (b, ok_b) = _joints(one), _joints(two)
    d, both = np.linalg.norm(a - b, axis=2), ok_a & ok_b
    return np.array([np.median(d[t][both[t]]) / torso if both[t].sum() >= check.SHARED else np.nan
                     for t in range(len(d))])


def _score(raw, t, torso):
    points, scale = raw["kp2d"][t, READING], raw["masks"].shape[2] / raw["meta"]["width"]
    mine = float(check.on_mask(points, raw["masks"][t], scale)[0].mean()) if raw["masks"][t].any() else 0.
    served, ok = _joints(raw)
    off = np.median(np.linalg.norm(points[ok[t]] - served[t][ok[t]], axis=1)) / torso if ok[t].any() else 1.
    return mine - float(off)


def owner(pair, flagged, clean, a, b, shot, torso, fps):
    """(index of the owner in pair, how it was told or None) of frames [a, b] of a shot."""
    votes = []
    for edge, search in ((a, range(a - 1, shot[0] - 1, -1)), (b, range(b + 1, shot[1]))):
        there = next((c for c in (_centre(raw, edge) for raw in pair) if c is not None), None)
        near = []
        for who, raw in enumerate(pair):
            t = next((t for t in search if clean[who][t] and abs(t - edge) <= NEAR * fps), None)
            was = None if t is None else _centre(raw, t)
            near.append(np.inf if was is None or there is None else np.linalg.norm(was - there) / torso)
        if abs(np.subtract(*near)) > CLOSER if np.isfinite(near).all() else min(near) < CLOSER:
            votes.append(int(np.argmin(near)))
    if votes and len(set(votes)) == 1:
        return votes[0], CONTINUITY
    scores = [np.mean([_score(raw, t, torso) for t in np.flatnonzero(flagged[a:b + 1]) + a]) for raw in pair]
    if abs(scores[0] - scores[1]) > SURE:
        return int(np.argmax(scores)), LOOKS
    return 0, None          # not to be told: always the first, so that it does not change between stretches


def _together(pair, torso):
    """(T,) frames on which the two are on one body as far as the job can say: its joints of both agree, or
    cannot say, the readings are one body and the frames run on from ones where the joints do agree."""
    distance = apart(*pair, torso)
    near = distance < check.SAME_BODY
    unsaid = np.isnan(distance) & pair[0]["fab"] & pair[1]["fab"]
    unsaid[unsaid] = [check.same_body(pair[0]["kp2d"][t, READING], pair[1]["kp2d"][t, READING], torso)
                      for t in np.flatnonzero(unsaid)]
    found = near.copy()
    for a, b in maths.ranges(near | unsaid):
        found[a:b + 1] = near[a:b + 1].any()
    return found


def _resolve(edges, names, count):
    """Who has nothing on each frame, and whose body it is: of those on one body the one beaten by fewest
    keeps it, and whoever is on a body with them loses it to them. edges: [(keep, lose, span, told)]."""
    taken = {who: np.full(count, "", object) for who in names}
    for t in np.flatnonzero(np.logical_or.reduce([span for *_, span, _ in edges] or [np.zeros(count, bool)])):
        here = [(keep, lose) for keep, lose, span, _ in edges if span[t]]
        left = [who for who in names if any(who in edge for edge in here)]
        while left:
            keeper = min(left, key=lambda who: sum(keep in left for keep, lose in here if lose == who))
            left.remove(keeper)
            for who in [w for w in left if (keeper, w) in here or (w, keeper) in here]:
                taken[who][t] = keeper
                left.remove(who)
    return taken


def settle(raws, cuts, fps):
    """({person: raw with `doubt` settled}, {person: (T,) name of whoever owns their body there, else ""},
    [{range, owner, other, told}]).

    Each pair is settled by itself and only on the frames where the job has its two on one body: a frame
    flagged while the job has them apart was only a wrong reading, and one flagged over a third person is
    not this pair's."""
    count = len(next(iter(raws.values()))["status"])
    out = {who: {**raw, "doubt": raw["doubt"].copy()} for who, raw in raws.items()}
    edges = []
    for one, two in itertools.combinations(raws, 2):
        pair, names = [raws[one], raws[two]], [one, two]
        torso = _torso(pair)
        flags = [np.array([FLAG in str(w) for w in raw["why"]]) for raw in pair]
        together = _together(pair, torso)
        flagged = (flags[0] | flags[1]) & pair[0]["fab"] & pair[1]["fab"] & together
        flagged[flagged] = [check.same_body(pair[0]["kp2d"][t, READING], pair[1]["kp2d"][t, READING], torso)
                            for t in np.flatnonzero(flagged)]
        clean = [raw["fab"] & ~raw["doubt"] & (raw["status"] == 1) & ~(flags[i] & together)
                 for i, raw in enumerate(pair)]
        for shot in maths.shots(cuts, count):
            frames = np.flatnonzero(flagged[shot[0]:shot[1]]) + shot[0]
            if not len(frames):
                continue
            for group in np.split(frames, np.flatnonzero(np.diff(frames) > max(GAP * fps, 1)) + 1):
                a, b = int(group[0]), int(group[-1])
                who, told = owner(pair, flagged, clean, a, b, shot, torso, fps)
                span = np.zeros(count, bool)
                span[a:b + 1] = together[a:b + 1]
                edges.append((names[who], names[1 - who], span, told))
    taken = _resolve(edges, list(raws), count)
    record = []
    for keep, lose, span, told in edges:
        for t in np.flatnonzero(span & (taken[keep] == "")):
            if str(raws[keep]["why"][t]) == ALONE:
                out[keep]["doubt"][t] = False
    for lose in raws:
        out[lose]["doubt"][taken[lose] != ""] = True
        for keep in raws:
            for a, b in maths.ranges_in(taken[lose] == keep, cuts):
                told = next((told for k, l, span, told in edges if (k, l) == (keep, lose) and span[a:b + 1].any()),
                            None)
                record.append({"range": [a, b], "owner": keep, "other": lose, "told": told})
    return out, taken, record
