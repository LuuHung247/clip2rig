"""The fixed-bone rig: one set of bone lengths for the clip, and the angles that follow the measured joints."""

from bisect import bisect_right

import numpy as np

from clip2rig.motion import cut_off as rebuilding
from clip2rig.motion import guess
from clip2rig.motion import reach
from clip2rig.motion.guess import in_picture
from clip2rig.motion import foreshortening
from clip2rig.motion.motion_harden import (CUTOFF_HZ, PRIOR_WEIGHT, UNCERTAIN_FRAME_BONES, harden_run,
    smoothing_lambda, solve_whittaker)
from clip2rig.motion.motion_filter import DEFAULT_SMOOTH, apply_plan, gap_plan, lowpass, one_euro
from clip2rig.motion import readings


# Camera distance changes slowly; a 0.35 Hz cutoff follows a zoom without
# letting per-frame limb foreshortening breathe the whole skeleton.
SCALE_CUTOFF = .35
# How fast the fixed rig may move its hold from the torso's middle to the neck.
HOLD_CUTOFF = 2.
# A limb that left the picture is turned to the person's usual angle only where
# the readings agree on one: explained over unexplained spread (usual_angles).
USUAL_ODDS = 1.


def symmetric(lengths):
    result = dict(lengths)
    for name in lengths:
        other = "left_" + name.removeprefix("right_")
        if name.startswith("right_") and other in lengths:
            result[name] = result[other] = (lengths[name] + lengths[other]) / 2
    return result


def bone_sizes(points, statuses, active, bones, indices):
    sizes, trusted, measured = {}, {}, {}
    for start, end in bones:
        i, j = indices[start], indices[end]
        size = np.linalg.norm(points[:, j] - points[:, i], axis=1)
        sizes[end] = size
        trusted[end] = active & (statuses[:, i] != "missing") & (statuses[:, j] != "missing") & (size > 2)
        measured[end] = trusted[end] & (statuses[:, i] == "tracked") & (statuses[:, j] == "tracked")
    return sizes, trusted, measured


def median_lengths(sizes, trusted, scale):
    lengths = {}
    for end, size in sizes.items():
        pick = trusted[end]
        values = size[pick] / scale[pick] if pick.any() else size[size > 2]
        lengths[end] = float(np.median(values)) if len(values) else 2.
    return symmetric(lengths)


def camera_scale(sizes, measured, lengths, active, sections, rate):
    """Per-frame subject size relative to its median, from the less
    foreshortened bones (upper quartile of length ratios)."""
    ratios = np.column_stack([sizes[end] / lengths[end] for end in sizes])
    seen = np.column_stack([measured[end] for end in sizes])
    raw = np.full(len(ratios), np.nan)
    for t in np.flatnonzero(seen.sum(axis=1) >= 3):
        raw[t] = np.percentile(ratios[t, seen[t]], 75)
    scale = np.ones(len(ratios))
    window = max(1, round(rate * .25))
    for begin, end in readings.runs(active, sections):
        values = raw[begin:end]
        known = np.flatnonzero(np.isfinite(values))
        if not len(known):
            continue
        values = np.interp(np.arange(end - begin), known, values[known])
        padded = np.pad(values, window, mode="edge")
        values = np.array([np.median(padded[k:k + 2 * window + 1]) for k in range(end - begin)])
        scale[begin:end] = lowpass(values, rate, SCALE_CUTOFF)
    return np.clip(scale, .2, 5.)


# Trust of a bone direction by how its end joints were found. A joint the
# two pose readers disagree on counts little: its neighbours decide.
TRUST_MEASURED, TRUST_RECOVERED, TRUST_DISPUTED = 1., .3, .1
LIMB_ENDS = ("front_paw", "hind_paw")     # the wrist and ankle


def joint_trust(statuses, raw, names):
    """(T, joints) trust: 1 read by the pose model, 0.3 from optical flow or
    just outside the picture, 0 interpolated or missing."""
    recovered = disputed = np.zeros(statuses.shape, dtype=bool)
    if raw is not None:
        sources = np.array([[frame["joints"][name].get("source") for name in names] for frame in raw["frames"]])
        recovered = np.isin(sources, ("optical_flow", "hint_flow", "review_hint", "review_path", guess.OLD))
        disputed = sources == "disputed"
        if "width" in raw:
            recovered |= readings.read_pose(raw)["beyond"] & ~disputed
    return np.where(statuses == "tracked", np.where(disputed, TRUST_DISPUTED, TRUST_MEASURED), np.where(
        (statuses == "inferred") & recovered, TRUST_RECOVERED, 0.))


def bone_trust(statuses, raw, names, bones):
    """(T, bones) trust: that of the weaker end (joint_trust)."""
    joint = joint_trust(statuses, raw, names)
    index = {name: i for i, name in enumerate(names)}
    return np.column_stack([np.minimum(joint[:, index[a]], joint[:, index[b]]) for a, b in bones])


def reviewed_joints(raw, names):
    """(T, joints): placed by a reviewer, or bridged between such places."""
    return np.array([[frame["joints"][name].get("source") in ("review_hint", "review_path", guess.OLD) for name in names]
                     for frame in raw["frames"]])


def answered_limbs(data, raw, names, bones, points, clean, factors, lengths, scale, joint, spans):
    """Elbows and knees a reviewer answered as unseen (hidden or guess), above a
    wrist or ankle that was read, on a rig whose lengths may change. Somebody
    looked at those frames and left the end standing, so the ends are fixed
    first (the shoulder or hip where the rig has it, the wrist or ankle as
    cleaned), then the middle, bent as on the nearest drawings before and after
    that show all three; last the two length factors. A guessed middle is taken
    to its guess afterwards (guess.place, which takes the factors from the same
    ends): here a guess and "hidden" are the same, so a guess teaches nothing.
    The middle never moves an end: where the bend does not fit the longest the
    bones may be, it gives way. An end out of reach of both bones at their
    longest gives way by what is beyond, unless a reviewer placed it. An end
    unread for a moment between two answered frames that read it is carried
    between them (carried_ends). Fills clean and factors.

    NOT for every unread middle without new evidence: on 101 uncorrected jobs
    aiming the lower bone at the read end took its median distance from .269 to
    .086 torso lengths, but the pictures were no better, because on those frames
    the end's reading is itself often wrong (docs/interchange/FORMAT.md). And
    not on fixed bones, where it made the limb jitter."""
    index = {name: i for i, name in enumerate(names)}
    frames, cuts = data["frames"], list(data.get("cuts", ()))
    upper = {finish: (k, start) for k, (start, finish) in enumerate(bones)}
    longest = 1 + foreshortening.TOLERANCE
    reviewed = reviewed_joints(raw or data, names)
    limit = max(1, round(data["fps"] * readings.BRIDGE_SECONDS))
    for low, (middle, end) in enumerate(bones):
        if not end.endswith(LIMB_ENDS):
            continue
        high, root = upper[middle]
        p, m, e = index[root], index[middle], index[end]
        answered = np.array([middle in frame.get(guess.HIDDEN, ()) or middle in frame.get(guess.GUESSED_AT, ())
                             for frame in frames])
        bone = np.array([lengths[middle], lengths[end]]) * scale[:, None]
        read = (joint[:, [p, m, e]] == TRUST_MEASURED).all(axis=1) & ~answered
        read &= (np.linalg.norm(points[:, m] - points[:, p], axis=1) <= bone[:, 0] * longest) \
            & (np.linalg.norm(points[:, e] - points[:, m], axis=1) <= bone[:, 1] * longest)
        torso = np.maximum(lengths["neck"] * scale, 1e-6)
        # A held picture has one time, so that the bend does not slide over it.
        when = [(raw or data)["frames"][t]["joints"][middle].get("drawing", t) for t in range(len(frames))]
        for begin, stop in spans:
            ends, stands = carried_ends(points[:, e], answered & (joint[:, e] == TRUST_MEASURED), answered,
                                        (begin, stop), cuts, limit)
            for t in np.flatnonzero(stands[begin:stop]) + begin:
                above, below = clean[t, p], ends[t]
                reach, far = bone[t] * longest, np.linalg.norm(below - above)
                if far > reach.sum() and not reviewed[t, e]:
                    below = above + (below - above) * reach.sum() / far
                shot = bisect_right(cuts, t)
                near = [next((o for o in others if read[o] and bisect_right(cuts, o) == shot), None)
                        for others in (range(t - 1, begin - 1, -1), range(t + 1, stop))]
                near = [o for o in near if o is not None]
                bent = (above + below) / 2
                if near:
                    seen = [foreshortening.bend_of(points[o, m], points[o, p], points[o, e], torso[o]) for o in near]
                    share = np.clip((when[t] - near[0]) / (near[-1] - near[0]), 0, 1) if len(near) == 2 else 0
                    screen, local = (a + (b - a) * share for a, b in zip(seen[0], seen[-1]))
                    bent = bent + torso[t] * foreshortening.turned_bend(screen, local, above, below, bone[t].sum())
                bent = give_way(bent, above, below, reach)
                clean[t, m], clean[t, e] = bent, below
                factors[t, [high, low]] = np.maximum(foreshortening.MIN_FACTOR, np.array(
                    [np.linalg.norm(bent - above), np.linalg.norm(below - bent)]) / bone[t])


def carried_ends(ends, stands, answered, span, cuts, limit):
    """(ends, stands) with the ends of the answered frames of span that are not
    read carried, where no more than limit of them in a row lie between two
    frames of the same answered run and shot that read theirs."""
    ends, stands = ends.copy(), stands.copy()
    begin, stop = span
    for first, last in guess.ranges((answered & ~stands)[begin:stop]):
        before, after = begin + first - 1, begin + last
        if last - first <= limit and before >= begin and after < stop and stands[before] and stands[after] \
                and bisect_right(cuts, before) == bisect_right(cuts, after):
            share = (np.arange(1, after - before) / (after - before))[:, None]
            ends[before + 1:after] = ends[before] * (1 - share) + ends[after] * share
            stands[before + 1:after] = True
    return ends, stands


def give_way(middle, above, below, reach):
    """middle, moved as little towards the straight limb as lets both bones
    (reach: their greatest lengths) meet the two ends; straight where even that
    cannot."""
    straight = above + (below - above) * reach[0] / max(float(reach.sum()), 1e-9)
    share = 1.
    for end, radius in zip((above, below), reach):
        start, step = straight - end, middle - straight
        a, b, c = step @ step, 2 * start @ step, start @ start - radius ** 2
        if a > 0 and a + b + c > 0:     # middle is outside this circle
            share = min(share, max(0., (-b + np.sqrt(max(b * b - 4 * a * c, 0.))) / (2 * a)))
    return straight + share * (middle - straight)


def heed_review(lengths, sizes, trusted, reviewed, scale, percentile):
    """Bone lengths after a review. Where reviewed readings are most of the
    evidence they alone set the length; otherwise they can only lengthen it, a
    bone seen that long being at least that long. sizes, trusted: {end: (T,)};
    reviewed: {end: (T,) bool}."""
    result = dict(lengths)
    for end in lengths:
        other = foreshortening.mirrored(end)
        sides = [side for side in (end, other) if side in sizes]
        picked = np.concatenate([(sizes[s] / scale)[reviewed[s]] for s in sides])
        if len(picked) < foreshortening.MIN_SAMPLES:
            continue
        value = float(np.percentile(picked, percentile))
        most = 2 * len(picked) >= sum(int(trusted[s].sum()) for s in sides)
        result[end] = value if most else max(result[end], value)
    return result


def shown_lengths(bones, measured_points, points, trust, lengths, scale, spans, rate, level, both, either,
                  learnt=None):
    """(true lengths, (T, bones) factors) for bones that foreshorten. The raw
    reading gives the length on screen; where it has none, the cleaned one.
    both, either: (T, bones), how many ends of the bone a reviewer placed.
    learnt: the true lengths of an answered clip's reading, which answers do not
    change (motion.reach)."""
    sizes, weights = {}, {}
    for k, (start, finish, a, b) in enumerate(bones):
        read = np.linalg.norm(measured_points[:, b] - measured_points[:, a], axis=1)
        clean = np.linalg.norm(points[:, b] - points[:, a], axis=1)
        sizes[finish] = np.where(trust[:, k] > 0, read, clean)
        weights[finish] = trust[:, k]
    true = symmetric(foreshortening.true_lengths(sizes, weights, scale, lengths))
    ends = [finish for _start, finish, _a, _b in bones]
    if learnt is None:
        true = heed_review(true, sizes, {end: weights[end] > 0 for end in ends},
                           {end: both[:, k] for k, end in enumerate(ends)}, scale, foreshortening.LONG_PERCENTILE)
    else:
        true = {**true, **learnt}
    ratios = np.column_stack([sizes[end] / (true[end] * scale) for end in sizes])
    factors = foreshortening.smooth_factors(ratios, trust, spans, rate, level)
    exact = np.clip(np.nan_to_num(ratios, nan=1.), foreshortening.MIN_FACTOR, 1 + foreshortening.TOLERANCE)
    return true, np.where(either, exact, factors)


def place_rebuilt(points, read, bones, reach, root, mode):
    """A rebuilt frame on the fixed rig: (joints, factors). Each bone keeps the
    direction of the rebuilt figure at the rig's length (in "foreshortened"
    mode, shorter where the figure is), and the whole is laid on the joints read.
    In "foreshortened" mode, where lengths may change, a read joint is then shown
    exactly where it was read.
    bones: [(start, end)] indices from the root outwards; reach: their lengths."""
    out, factors = points.copy(), np.ones(len(bones))
    out[root] = points[root]
    for k, (a, b) in enumerate(bones):
        delta = points[b] - points[a]
        size = float(np.linalg.norm(delta))
        if mode == "foreshortened":
            factors[k] = np.clip(size / max(reach[k], 1e-6), foreshortening.MIN_FACTOR,
                                 1 + foreshortening.TOLERANCE)
        out[b] = out[a] + (delta / size if size > 1e-6 else np.zeros(2)) * reach[k] * factors[k]
    if read.any():
        out += (points[read] - out[read]).mean(axis=0)
    if mode != "foreshortened":
        return out, factors
    pinned = out.copy()
    for k, (a, b) in enumerate(bones):
        pinned[b] = points[b] if read[b] else pinned[a] + (out[b] - out[a])
        factors[k] = max(foreshortening.MIN_FACTOR,
                         float(np.linalg.norm(pinned[b] - pinned[a])) / max(reach[k], 1e-6))
    return pinned, factors


def continue_from_rebuilt(points, bones, gaps, shown, rate, breaks, root):
    """The held poses of gaps (T,), beside a rebuilt frame, hold and ease from
    its pose. Bones turn and keep their lengths on the way. Fills points."""
    if not gaps.any():
        return
    plan = gap_plan(shown, rate, breaks)
    start, end = np.array(bones).T
    delta = points[:, end] - points[:, start]
    length = apply_plan(np.linalg.norm(delta, axis=2), plan)
    angle = apply_plan(np.arctan2(delta[..., 1], delta[..., 0]), plan, angular=True)
    points[gaps, root] = apply_plan(points[:, root], plan)[gaps]
    for k, (a, b) in enumerate(bones):
        step = length[:, k, None] * np.column_stack([np.cos(angle[:, k]), np.sin(angle[:, k])])
        points[gaps, b] = points[gaps, a] + step[gaps]


def fixed_rig(data, level=DEFAULT_SMOOTH, raw=None, hardened=True, diag=None, mode="fixed", within=True):
    """_fixed_rig with its guessed joints placed and bones marked (motion.guess).
    Of an answered clip, only as far as the answers reach (motion.reach), unless
    the caller does that itself (within=False)."""
    read = guess.unplaced(data)
    base = learnt = None
    if within and hardened and raw is not None and reach.answered(raw):
        from clip2rig.pipeline import served_motion

        unanswered = reach.as_read(raw)
        clean = served_motion(unanswered, data.get("smooth", level))
        if "quality" in clean:
            base = _fixed_rig(guess.unplaced(clean), level, unanswered, hardened, None, mode)
            learnt = _learnt(base, clean)
    made = guess.place(_fixed_rig(read, level, raw, hardened, diag, mode, learnt), read["frames"])
    if base is not None:
        made = reach.within_reach(made, base, raw, chain=mode != "foreshortened")
    return guess.mark(made)


def _learnt(base, clean):
    """What the fixed rig of the reading alone learnt of the clip: the length of
    every bone somebody read, and the figure's size on each frame."""
    names, points, statuses = readings.joint_arrays(clean)
    index = {name: i for i, name in enumerate(names)}
    trusted = bone_sizes(points, statuses, np.ones(len(points), bool), clean["bones"], index)[1]
    seen = {end for end, frames in trusted.items() if frames.any()}
    seen |= {foreshortening.mirrored(end) for end in seen}
    return {"lengths": {end: value for end, value in base["referenceLengths"].items() if end in seen},
            "scale": np.array([frame["scale"] for frame in base["frames"]])}


def usual_angles(points, trust, spine):
    """(bones,) the direction each bone usually has against the spine, over the
    frames that read both; NaN where the readings do not agree on one.
    points: (T, bones, 2) deltas.

    The squared mean resultant of the angles, corrected for their number
    ((n R^2 - 1) / (n - 1)), is the part the mean explains. It must be more
    than USUAL_ODDS times what it leaves unexplained; one reading explains
    nothing about the next."""
    angle = np.arctan2(points[..., 1], points[..., 0])
    both = (trust > 0) & (trust[:, spine, None] > 0)
    turn = np.where(both, np.exp(1j * (angle - angle[:, spine, None])), 0).sum(axis=0)
    count = both.sum(axis=0)
    explained = (np.abs(turn) ** 2 / np.maximum(count, 1) - 1) / np.maximum(count - 1, 1)
    agreed = (count > 1) & (explained > USUAL_ODDS * (1 - explained))
    return np.where(agreed, np.angle(turn), np.nan)


def unseen_limbs(ours, joint, ends, inside):
    """(bones,) limbs of one run that left the picture unread: no frame read
    their end joint or any joint hung on it, and some frame has the end joint
    outside. joint: (T, J) trust of the automatic readings; inside: (T, J) the
    reading in the picture, or answered by a reviewer."""
    read = subtrees(ours, (joint > 0).any(axis=0)[None])[0]
    return ~read & ~inside[:, ends].all(axis=0)


def subtrees(ours, joint):
    """(T, bones): whether the end joint of a bone, or any joint hung on it, is
    set in joint (T, J). ours: [(start, end)] from the root outwards."""
    below = {}
    found = np.zeros((len(joint), len(ours)), dtype=bool)
    for k in reversed(range(len(ours))):
        start, end = ours[k]
        found[:, k] = joint[:, end] | below.get(end, False)
        below[start] = below.get(start, False) | found[:, k]
    return found


def turned_with_body(run, turned, pulls, answered, lam):
    """run (T, limbs) with each limb turned with the body (turned), but for a
    reviewer's answers: those frames stay as run has them. Where a point gives a
    bone its direction, being a reading, it also pulls the neighbours as one
    does. pulls: (T, bones) that; answered: (T, limbs) an answer on the limb."""
    offset = np.angle(np.exp(1j * (run - turned)))
    eased = np.zeros_like(run)
    for k in np.flatnonzero(pulls.any(axis=0)):
        at = pulls[:, k]
        offset[at, k] = np.unwrap(offset[at, k])
        eased[:, k] = solve_whittaker(np.where(at, 1., PRIOR_WEIGHT)[:, None],
                                      np.where(at, offset[:, k], 0.)[:, None], lam)[:, 0]
    return np.where(answered, run, turned + eased)


def _fixed_rig(data, level, raw, hardened, diag, mode, learnt=None):
    """Constant bone proportions that still overlay the video: each bone keeps
    its reference length times a slowly varying camera scale. The Moho export
    divides that scale back out, so the character never changes size.

    With hardened, bone directions come from the unsmoothed reading (raw) and
    go through motion_harden: measured frames pin them, misread frames are
    outvoted and unmeasured ones bridged; doubtful joints are listed per frame.

    mode "foreshortened": the reference length is the true one and each frame
    also shows a factor of it (motion.foreshortening), so a limb pointing at the
    camera gets shorter instead of overshooting."""
    names, points, statuses = readings.joint_arrays(data)
    # Built by the states the clean-up had before a guessed midpoint was marked: the
    # mark says what a joint is, and moves nothing.
    stated = statuses.copy()
    for t, frame in enumerate(data["frames"]):
        for name, state in frame.get("unreadMidpoints", {}).items():
            statuses[t, names.index(name)] = state
    measured_points = readings.joint_arrays(raw)[1] if hardened and raw is not None else points
    sections = [frame.get("section") for frame in data["frames"]]
    indices = {name: i for i, name in enumerate(names)}
    shown = np.array([frame.get("available", True) for frame in data["frames"]], dtype=bool)
    rebuilt = np.array([bool(frame.get(rebuilding.FIELD)) for frame in data["frames"]], dtype=bool)
    active = shown & ~rebuilt
    rate = float(data["fps"])
    bones = data["bones"]
    # What a reviewer could not see sets no length, scale or direction of
    # another frame.
    hidden = np.array([[name in frame.get(guess.HIDDEN, ()) for name in names] for frame in data["frames"]])
    states = np.where(hidden, "missing", statuses)
    sizes, trusted, measured = bone_sizes(points, states, active, bones, indices)
    lengths = median_lengths(sizes, trusted, np.ones(len(points)))
    scale = camera_scale(sizes, measured, lengths, active, sections, rate)
    lengths = median_lengths(sizes, trusted, scale)
    middle = float(np.median(scale[active])) if active.any() else 1.
    scale /= middle
    lengths = {name: value * middle for name, value in lengths.items()}
    if learnt is not None:
        scale = learnt["scale"]
        lengths = {**lengths, **learnt["lengths"]}
    placed = reviewed_joints(raw, names) if hardened and raw is not None else np.zeros(statuses.shape, dtype=bool)
    # One end a reviewer placed is enough to keep a bone's direction; only two
    # say how long it is.
    ours = [(indices[start], indices[finish]) for start, finish in bones]
    both = np.column_stack([placed[:, a] & placed[:, b] for a, b in ours])
    either = np.column_stack([(placed[:, a] | placed[:, b])
                              & (statuses[:, a] != "missing") & (statuses[:, b] != "missing") for a, b in ours])
    if both.any() and learnt is None:
        ends = [finish for _start, finish in bones]
        lengths = symmetric(heed_review(lengths, sizes, trusted, {e: both[:, k] & active for k, e in
                                                                  enumerate(ends)}, scale, 50))

    directions = np.zeros((len(points), len(bones)))
    trust = bone_trust(states, raw, names, bones) if hardened else None
    if hardened:
        spine = ours.index((indices["pelvis"], indices["neck"]))
        # What a reviewer said, and the motion followed from it, is no reading
        # of the model: it decides its own frames, not whether a limb was read.
        said = hidden | np.array([[name in frame.get(guess.GUESSED_AT, ()) for name in names]
                                  for frame in data["frames"]])
        given = placed.copy()
        if raw is not None:
            given |= np.array([[frame["joints"][name].get("source") == "hint_flow" for name in names]
                               for frame in raw["frames"]])
        answered = said | given
        seen_joints = np.where(answered, 0., joint_trust(states, raw, names))
        by_model = np.column_stack([np.minimum(seen_joints[:, a], seen_joints[:, b]) for a, b in ours])
        usual = usual_angles(np.stack([measured_points[:, b] - measured_points[:, a] for a, b in ours], axis=1),
                             by_model * active[:, None], spine)
        inside = in_picture(measured_points, raw or data) if "width" in data else np.ones(statuses.shape, bool)
        inside = inside | given        # a placed point has replaced the reading there
        on_limb = subtrees(ours, answered)
        # a bone takes a direction from an answer only where it has both its ends
        pulls = np.column_stack([given[:, a] | given[:, b] for a, b in ours]) & (trust > 0)
    doubtful = np.zeros((len(points), len(bones)), dtype=bool)
    for begin, end in readings.runs(active, sections):
        run = np.empty((end - begin, len(bones)))
        weight = np.zeros((end - begin, len(bones)))
        for k, (start, finish) in enumerate(bones):
            a, b = indices[start], indices[finish]
            source = measured_points if hardened else points
            delta = source[begin:end, b] - source[begin:end, a]
            size = np.linalg.norm(delta, axis=1)
            direction = np.arctan2(delta[:, 1], delta[:, 0])
            expected = np.maximum(2., lengths[finish] * scale[begin:end] * .23)
            good = (size > expected) & (statuses[begin:end, a] != "missing") & (statuses[begin:end, b] != "missing")
            if hardened:
                # A strongly foreshortened bone points almost anywhere.
                weight[:, k] = trust[begin:end, k] * np.clip(size / (2 * expected), 0, 1) * good
            run[:, k] = direction
        if hardened and CUTOFF_HZ.get(level):
            read = run
            run, doubtful[begin:end] = harden_run(np.nan_to_num(run), weight, rate, level)
            run = np.where(either[begin:end], read, run)
            # Nothing was read of a limb that left the picture: the readings
            # there were refused, so its direction is not taken from them. It
            # turns with the body, as this person usually holds it.
            gone = unseen_limbs(ours, seen_joints[begin:end], [b for _a, b in ours], inside[begin:end]) \
                & np.isfinite(usual)
            if gone.any() and (trust[begin:end, spine] > 0).any():
                run[:, gone] = turned_with_body(
                    run[:, gone], run[:, spine, None] + usual[gone], pulls[begin:end][:, gone],
                    on_limb[begin:end][:, gone], smoothing_lambda(CUTOFF_HZ[level][0], rate))
            # Bones the readers disagree on stay labelled, even when smoothing
            # bridged them: the pose there is inferred, not seen.
            doubtful[begin:end] |= (trust[begin:end] > 0) & (trust[begin:end] <= TRUST_DISPUTED)
            doubtful[begin:end] &= ~either[begin:end]
        else:
            for k, (start, finish) in enumerate(bones):
                a, b = indices[start], indices[finish]
                good = (sizes[finish][begin:end] > np.maximum(2., lengths[finish] * scale[begin:end] * .23))
                good &= (statuses[begin:end, a] != "missing") & (statuses[begin:end, b] != "missing")
                known = np.flatnonzero(good)
                if len(known):
                    run[:, k] = np.interp(np.arange(end - begin), known, np.unwrap(run[known, k]))
                else:
                    run[:, k] = np.unwrap(np.nan_to_num(run[:, k]))
            # One pass for every bone; each bone keeps its own speed-adaptive cutoff.
            run = one_euro(run[..., None], rate, level)[..., 0]
        directions[begin:end] = run

    plan = gap_plan(active, rate, readings.motion_breaks(data, active))
    directions = apply_plan(directions, plan, angular=True)
    scale = apply_plan(scale, plan)
    clean = points.copy()
    # A fixed torso cannot foreshorten. Centre it on the measured torso so the
    # error is shared by hips and shoulders instead of pushing the arms away.
    # While the hips are not in the picture nothing shows their error: hold the
    # rig at the neck, so the visible body stays on the person.
    hip, neck = indices["pelvis"], indices["neck"]
    share = np.where((statuses[:, neck] == "tracked") & (statuses[:, hip] != "tracked"), 0., .5)
    for begin, end in readings.runs(active, sections):
        share[begin:end] = lowpass(share[begin:end], rate, HOLD_CUTOFF)
    share = apply_plan(share, plan)[:, None]
    factors = np.ones((len(points), len(bones)))
    if mode == "foreshortened":
        columns = [(start, finish, indices[start], indices[finish]) for start, finish in bones]
        read = trust if hardened else bone_trust(states, raw, names, bones)
        lengths, factors = shown_lengths(columns, measured_points, points, read * active[:, None], lengths, scale,
                                         list(readings.runs(active, sections)), rate, level,
                                         both & active[:, None], either & active[:, None],
                                         None if learnt is None else learnt["lengths"])
        factors = apply_plan(factors, plan)
    spine = ours.index((hip, neck))
    held = share * points[:, hip] + (1 - share) * points[:, neck]
    below = (1 - share) * (lengths["neck"] * scale * factors[:, spine])[:, None]
    down = below * np.column_stack([np.cos(directions[:, spine]), np.sin(directions[:, spine])])
    clean[:, hip] = held - down
    # Where the length may change, a point a reviewer placed is shown there.
    pinned = placed & active[:, None] & (mode == "foreshortened")
    clean[pinned[:, neck], hip] = (points[:, neck] - down)[pinned[:, neck]]
    clean[pinned[:, hip], hip] = points[pinned[:, hip], hip]
    for k, (start, finish) in enumerate(bones):
        a, b = indices[start], indices[finish]
        reach = lengths[finish] * scale * factors[:, k]
        clean[:, b] = clean[:, a] + reach[:, None] * np.column_stack([
            np.cos(directions[:, k]), np.sin(directions[:, k]),
        ])
        if mode == "foreshortened":
            seen = active & (statuses[:, a] == "tracked") & (statuses[:, b] == "tracked")
            clean[:, b], factors[:, k] = foreshortening.stay_near(
                clean[:, a], clean[:, b], points[:, b], seen,
                foreshortening.STRAY * lengths["neck"] * scale, lengths[finish] * scale)
            pin = pinned[:, b]
            clean[pin, b] = points[pin, b]
            factors[pin, k] = np.maximum(foreshortening.MIN_FACTOR, np.linalg.norm(
                clean[pin, b] - clean[pin, a], axis=1) / (lengths[finish] * scale[pin]))
    if mode == "foreshortened":
        answered_limbs(data, raw, names, bones, points, clean, factors, lengths, scale,
                       joint_trust(states, raw, names), list(readings.runs(active, sections)))
    if diag is not None:
        diag.mark('fixed', 'bone_length_and_direction', np.linalg.norm(clean - points, axis=2) > 1e-9, names)
        diag.mark('fixed', 'unavailable_gap', np.broadcast_to((~active)[:, None], statuses.shape), names)
        left, right, weight = plan
        mixed = (~active) & (left != right) & (weight > 0) & (weight < 1)
        diag.mark('fixed', 'gap_interpolation', np.broadcast_to(mixed[:, None], statuses.shape), names)
        diag.mark('fixed', 'gap_hold_or_fallback', np.broadcast_to(((~active) & ~mixed)[:, None], statuses.shape), names)
        flags = np.zeros(statuses.shape, dtype=bool)
        for k, (_, finish) in enumerate(bones):
            flags[:, indices[finish]] |= doubtful[:, k]
        diag.mark('fixed', 'uncertain_direction', flags, names)
    for t in np.flatnonzero(rebuilt):
        clean[t], factors[t] = place_rebuilt(points[t], statuses[t] == "tracked", ours,
                                             np.array([lengths[finish] for _start, finish in bones]) * scale[t],
                                             indices["pelvis"], mode)
    continued = np.array([bool(frame.get(rebuilding.CONTINUED)) for frame in data["frames"]], dtype=bool)
    continue_from_rebuilt(clean, ours, continued, shown, rate, readings.motion_breaks(data, shown), indices["pelvis"])
    frames = readings.make_frames(data, names, clean, stated, shown)
    ends = [finish for _start, finish in bones]
    for frame, value, flags, shown in zip(frames, scale, doubtful, active):
        frame["scale"] = float(value)
        frame.pop("uncertain", None)  # the stretch rig may carry an earlier copy
        if shown and flags.any():
            frame["uncertain"] = [ends[k] for k in np.flatnonzero(flags)]
    if mode == "foreshortened":
        for frame, row in zip(frames, factors):
            frame["lengthFactors"] = {end: float(value) for end, value in zip(ends, row)}
    result = {**data, "frames": frames, "referenceLengths": lengths}
    if hardened:
        result["hardening"] = {"uncertainFrames": int(((doubtful.sum(axis=1) >= UNCERTAIN_FRAME_BONES) & active).sum()),
                               "uncertainBones": int(doubtful[active].sum())}
    return result
