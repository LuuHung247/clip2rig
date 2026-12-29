"""Prepare measured motion for preview and editable bone export."""

import numpy as np

from clip2rig.interchange import place
from clip2rig.motion import cut_off as rebuilding
from clip2rig.motion import guess
from clip2rig.motion.motion_filter import DEFAULT_SMOOTH, apply_plan, gap_plan, one_euro
from clip2rig.motion import readings


MIN_VISIBLE_SECONDS = .2
# Share of the joints that must be in the picture to hang a body on a neck outside it.
BODY_IN_PICTURE = .4


def cleanup_human(data, level=DEFAULT_SMOOTH, diag=None):
    pose = readings.read_pose(data)
    names, points, status = pose["names"], pose["points"], pose["status"]
    sources, finite, in_view = pose["sources"], pose["finite"], pose["in_view"]
    recovered, measured, beyond = pose["recovered"], pose["measured"], pose["beyond"]
    pelvis_inferred = pose["pelvis_inferred"]
    sections = [frame.get("section") for frame in data["frames"]]
    same_section = np.array([first == second for first, second in zip(sections, sections[1:])], dtype=bool)
    hip, neck = names.index("pelvis"), names.index("neck")
    body_scale = np.maximum(np.linalg.norm(points[:, hip] - points[:, neck], axis=1), 8)
    before_outlier = measured.copy() if diag is not None else None
    known_joints = measured | beyond
    readings.discard_isolated(points, known_joints, body_scale)
    measured &= known_joints
    if diag is not None:
        diag.mark('stretch', 'outlier', (before_outlier & ~measured) | pose["spikes"], names)
        diag.mark('stretch', 'pelvis_inferred', np.broadcast_to(pelvis_inferred[:, None], measured.shape) &
                  (np.arange(len(names)) == hip), names)
    reviewed = np.isin(sources, ("review_hint", "review_path", guess.OLD))
    hinted = reviewed & finite & in_view
    measured |= hinted
    known_joints |= hinted
    # A neck read just outside the picture (close-ups) still anchors a body
    # that is mostly in it.
    mostly_inside = measured.sum(axis=1) >= BODY_IN_PICTURE * len(names)
    body = (measured[:, hip] | pelvis_inferred) & (measured[:, neck] | (beyond[:, neck] & mostly_inside))
    torso_seen = body.copy()
    # Someone still in the picture whose neck or pelvis was read outside it has
    # no rig on purpose; say so, to tell it from a person who was not found.
    seen = (status == "tracked") & finite
    cut_off = measured.any(axis=1) & (seen[:, [neck, hip]] & ~in_view[:, [neck, hip]]).any(axis=1)
    for begin, end in readings.runs(body.copy(), sections):
        if end - begin < 2:
            body[begin:end] = False
    lone = torso_seen & ~body

    # A break in subject position is a tracking loss, not an invitation to
    # animate the pelvis across an entire screen in one frame.
    movement = np.linalg.norm(np.diff(points[:, hip], axis=0), axis=1)
    leap = movement > np.maximum(.12 * data["height"], 1.6 * np.minimum(body_scale[:-1], body_scale[1:]))
    jump = leap & body[:-1] & body[1:] & same_section
    jump &= ~reviewed[1:, hip]     # a reviewer put the body there
    body[jumped_frames(body, jump, same_section, reviewed[:, hip])] = False
    jumped = torso_seen & ~lone & ~body
    if not (body.any() or (hinted[:, hip] & hinted[:, neck]).any()):
        return readings.with_reason(data, cut_off)
    gap_limit = max(1, round(data["fps"] * readings.BRIDGE_SECONDS))
    available = body.copy()
    for begin, end in readings.runs(~body):
        if not (begin and end < len(body) and end - begin <= gap_limit):
            continue
        if not same_section[begin - 1:end].all():
            continue
        distance = np.linalg.norm(points[end, hip] - points[begin - 1, hip])
        bound = max(.10 * data["height"], 1.5 * min(body_scale[end], body_scale[begin - 1]))
        if distance <= bound:
            available[begin:end] = True

    # A few frames found between two losses are usually a lucky detection;
    # showing them makes the preview flash and the Moho pose twitch. A body that
    # goes on in its place when the tracker starts a new section is no flash.
    shortest = max(2, round(data["fps"] * MIN_VISIBLE_SECONDS))
    flashing = available.copy()
    for begin, end in readings.runs(available.copy(), readings.unbroken(data, same_section, leap)):
        if end - begin < shortest:
            available[begin:end] = body[begin:end] = False
    if diag is not None:
        every = lambda mask: np.broadcast_to(mask[:, None], measured.shape)  # noqa: E731
        for reason, mask in (("torso_unread", ~torso_seen), ("lone_reading", lone), ("tracking_jump", jumped),
                             ("short_appearance", flashing & ~available)):
            diag.mark('stretch', reason, every(mask), names)
    # A torso a reviewer placed is a skeleton, however short the run or far the jump.
    answered = hinted[:, hip] & hinted[:, neck]
    body |= answered
    available |= answered
    if not available.any():
        return readings.with_reason(data, cut_off & ~body)

    clean = points.copy()
    output_status = np.full(status.shape, "missing", dtype=object)
    local = points - points[:, hip, None, :]
    rate = float(data["fps"])
    for begin, end in readings.runs(available, sections):
        root, _ = readings.sample_path(points[begin:end, hip], body[begin:end], gap_limit, (0, 0))
        size = float(np.median(body_scale[begin:end]))
        root_before_filter = root.copy() if diag is not None else None
        root = one_euro(root / size, rate, level) * size
        relative = np.empty((end - begin, len(names), 2))
        for j in range(len(names)):
            known = known_joints[begin:end, j] & body[begin:end]
            candidates = local[measured[:, j] & body, j]
            fallback = np.median(candidates, axis=0) if len(candidates) else (0, 0)
            relative[:, j], reliable = readings.sample_path(local[begin:end, j], known, gap_limit, fallback)
            if diag is not None:
                gap = np.zeros_like(measured)
                gap[begin:end, j] = ~known & reliable
                diag.mark('stretch', 'gap_interpolation', gap, names)
                gap[begin:end, j] = ~known & ~reliable
                diag.mark('stretch', 'gap_hold_or_fallback', gap, names)
            direct = known & measured[begin:end, j] & (status[begin:end, j] == "tracked")
            output_status[begin:end, j] = np.where(direct, "tracked", np.where(reliable, "inferred", "missing"))
        output_status[begin:end, hip] = np.where(pelvis_inferred[begin:end] & body[begin:end], "inferred",
                                                 output_status[begin:end, hip])
        filtered_relative = one_euro(relative / size, rate, level) * size
        clean[begin:end] = root[:, None] + filtered_relative
        if diag is not None:
            smoothed = np.zeros_like(measured)
            smoothed[begin:end] = ((np.linalg.norm(filtered_relative - relative, axis=2) > 1e-9) |
                                   (np.linalg.norm(root - root_before_filter, axis=1)[:, None] > 1e-9))
            diag.mark('stretch', 'smoothing', smoothed, names)

    # A Moho document still needs a finite pose on every key. Hold the last
    # established pose, then ease into the next one instead of snapping.
    plan = gap_plan(available, rate, readings.motion_breaks(data, available))
    if diag is not None:
        left, right, weight = plan
        mixed = (~available) & (left != right) & (weight > 0) & (weight < 1)
        diag.mark('stretch', 'gap_interpolation', np.broadcast_to(mixed[:, None], measured.shape), names)
        diag.mark('stretch', 'gap_hold_or_fallback', np.broadcast_to(((~available) & ~mixed)[:, None], measured.shape), names)
        diag.mark('stretch', 'unavailable_gap', np.broadcast_to((~available)[:, None], measured.shape), names)
    clean = apply_plan(clean, plan)
    # What a reviewer placed, and the path between two such drawings, is shown
    # as given: a jitter filter would pull it back towards the misreadings.
    kept = reviewed & available[:, None]
    clean[kept] = points[kept]
    # A guessed midpoint still says that the person is there and still holds the rig
    # where it held it; only its state says that it is a guess. The state it had is
    # kept for the fixed rig, which measures bones between joints by state.
    unread = readings.unread_midpoints(names, status, sources) & available[:, None]
    frames = readings.make_frames(data, names, clean, np.where(unread, "inferred", output_status), available)
    frames = [{**frame, "unreadMidpoints": {names[j]: str(output_status[t, j]) for j in np.flatnonzero(row)}}
              if row.any() else frame for t, (frame, row) in enumerate(zip(frames, unread))]
    torso_outside = cut_off & ~body
    frames = [{**frame, "torsoOutside": True} if torso_outside[i] and not available[i] else frame
              for i, frame in enumerate(frames)]
    served = {
        **data, "frames": frames,
        "quality": {"visibleFrames": int(available.sum()),
                    "trackedFrames": int((body & ~recovered[:, [hip, neck]].any(axis=1)).sum())},
        "smooth": level,
    }
    served = readings.mark_outside(not_held(served, data), pose)
    return readings.unseen(rebuilding.rebuild(served, data, pose, measured, torso_seen, jumped, readings.motion_breaks,
                                     readings.unread_midpoints(names, status, sources)), data)


def jumped_frames(body, jump, same_section, reviewed):
    """One frame of each jump, to be distrusted: the end of the shorter of the
    two stretches it separates, the later one on a tie. A lone bad reading then
    does not take the good frame that follows it. jump: (T - 1,) between t and
    t + 1."""
    joined = body[:-1] & body[1:] & same_section & ~jump
    begins = np.flatnonzero(body & ~np.r_[False, joined])
    ends = np.flatnonzero(body & ~np.r_[joined, False]) + 1
    length = np.zeros(len(body), dtype=int)
    for begin, end in zip(begins, ends):
        length[begin:end] = end - begin
    return [t if length[t] < length[t + 1] and not reviewed[t] else t + 1 for t in np.flatnonzero(jump)]


def not_held(served, data):
    """served, hidden on the absent frames where no pose may be held: a held
    pose says the person is there and hidden, which takes a figure before and
    after in the same shot and a person who has not left the picture."""
    available = np.array([frame["available"] for frame in served["frames"]], dtype=bool)
    shot = rebuilding.shots(data)
    hidden = np.array([frame.get("subjectPresence") == "out_of_view" for frame in data["frames"]]) & ~available
    # An absent frame may have no section of its own (nobody confirmed there):
    # only the figures on both sides say whether it is one shot.
    for begin, end in readings.runs(~available):
        if not (begin and end < len(available) and shot[begin - 1] == shot[end]):
            hidden[begin:end] = True
    return {**served, "frames": [{**frame, place.ABSENT: True} if hidden[t] else frame
                                 for t, frame in enumerate(served["frames"])]}
