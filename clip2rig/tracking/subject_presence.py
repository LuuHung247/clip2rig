"""Check tracking gaps against the video independently of the active track."""

from itertools import groupby

import numpy as np


def exits_frame(previous, edge, size):
    """A box near a border and moving outward in the direction of the gap."""
    width, height = size
    dimensions = np.array([width, height] * 2)
    distance = np.array([edge[0], edge[1], width - edge[2], height - edge[3]])
    extent = edge[2:] - edge[:2]
    centre = (edge[:2] + edge[2:]) / 2
    centre_distance = np.r_[centre, [width, height] - centre]
    centre_change = centre - (previous[:2] + previous[2:]) / 2
    outward = np.r_[-centre_change, centre_change]
    ratio = extent / np.maximum(previous[2:] - previous[:2], 1.)
    if np.any((ratio > 1.5) | (ratio < .4)):
        return False
    # An expanded mask can touch the border while the subject is near the
    # middle. Require the centre to approach the border as well.
    return bool(np.any((distance <= dimensions * .02) &
                       (centre_distance <= dimensions * .07) &
                       (outward >= np.maximum(3., np.tile(extent, 2) * .18))))


def match_candidate(reader, index, looks, scales, turned=None):
    from clip2rig.tracking.sam_tracking import AUTO_MARGIN, AUTO_MATCH, SEED_SCORE
    from clip2rig.tracking.subject_tracking import appearance_distance, box_scale
    from clip2rig.tracking.detectors import STRONG_SCORE

    if turned is None:
        boxes, scores = reader.scored(index)
        strong = scores >= STRONG_SCORE
        boxes, scores = boxes[strong], scores[strong]
        hists = reader.describe(index, boxes) if len(boxes) else []
    else:
        boxes, scores, hists = reader.turned(index, turned)
        strong = scores >= STRONG_SCORE
        boxes, scores = boxes[strong], scores[strong]
        hists = [hist for hist, good in zip(hists, strong) if good]
    if not len(boxes):
        return None, False
    costs = [min(appearance_distance(hist, looks)) if hist is not None else 1. for hist in hists]
    best = int(np.argmin(costs))
    unique = sum(cost <= costs[best] + AUTO_MARGIN for cost in costs) == 1
    scale = box_scale(boxes[best])[0]
    ratio = 3. if turned else 2.
    plausible = np.any((scale >= scales / ratio) & (scale <= scales * ratio))
    if unique and costs[best] <= AUTO_MATCH and scores[best] >= SEED_SCORE and plausible:
        return boxes[best], True
    return None, costs[best] <= AUTO_MATCH + AUTO_MARGIN


def same_motion(left, right):
    from clip2rig.tracking.subject_tracking import box_scale

    sizes = box_scale([left, right])
    distance = np.linalg.norm((left[:2] + left[2:] - right[:2] - right[2:]) / 2)
    return sizes.max() <= sizes.min() * 1.8 and distance < sizes.min() * 1.2


def recover_islands(matches, samples, states, tracks, stride):
    from clip2rig.tracking.subject_tracking import interpolate_boxes

    pairs = [index for index in range(len(matches) - 1) if matches[index] is not None
             and matches[index + 1] is not None and same_motion(matches[index], matches[index + 1])]
    for _, group in groupby(enumerate(pairs), key=lambda item: item[1] - item[0]):
        run = [value for _, value in group]
        if len(run) < 2:
            continue
        start, end = run[0], run[-1] + 1
        # Keep the original track section when the near-boundary recovery
        # already claimed this interval.
        if "recovered" in states[samples[start]:samples[end] + 1]:
            continue
        seed = dict(zip(samples[start:end + 1], matches[start:end + 1]))
        boxes = dict(interpolate_boxes(seed, stride))
        tracks.append(boxes)
        for index in boxes:
            states[index] = "recovered"


def check_presence(reader, tracks, cuts, fps, size, skip_shots=None):
    """Probe missing spans in tracked shots. Recover only between agreeing detections."""
    from clip2rig.tracking.sam_tracking import overlap
    from clip2rig.tracking.subject_tracking import box_scale, interpolate_boxes

    owned = {index: (section, box) for section, boxes in enumerate(tracks) for index, box in boxes.items()}
    states = ["unconfirmed"] * cuts[-1]
    for index in owned:
        states[index] = "tracked"
    stride = max(1, round(fps * .15))
    lookback = max(1, round(fps * .12))
    zoom_budget = min(180, max(8, round(cuts[-1] / fps * .7)))
    turn_budget = min(240, max(24, round(cuts[-1] / fps * 6)))
    for shot, (start, end) in enumerate(zip(cuts, cuts[1:])):
        if skip_shots and shot in skip_shots:
            for index in range(start, end):
                if index not in owned:
                    states[index] = 'lost_track'
            continue
        for present, span in groupby(range(start, end), key=owned.__contains__):
            if present:
                continue
            first = next(span)
            stop = first + 1 + sum(1 for _ in span)
            before = first - 1 if first > start else None
            after = stop if stop < end else None
            edges = [index for index in (before, after) if index is not None]
            if not edges or stop - first < max(2, stride // 2):
                continue
            references = [owned[index][1] for index in edges]
            long_gap = stop - first >= fps * .75
            look_frames = edges.copy()
            if long_gap:
                for edge in edges:
                    direction = -1 if edge == before else 1
                    for offset in (lookback, lookback * 2):
                        index = edge + direction * offset
                        if start <= index < end and index in owned and owned[index][0] == owned[edge][0]:
                            look_frames.append(index)
            looks = [hist for index in look_frames if (hist := reader.look(index, owned[index][1])) is not None]
            if not looks:
                continue
            scales = box_scale([owned[index][1] for index in look_frames])
            # Sample at both ends so a short reappearance has a chance to pair.
            samples = sorted({*range(first, stop, stride), stop - 1})
            # Spread expensive probes across long gaps so a difficult opening
            # cannot consume every rotated detection before the subject returns.
            probes = max(1, int(np.ceil(len(samples) / max(1, turn_budget))))
            matches, possible = [], []
            for number, index in enumerate(samples):
                candidate, could_match = match_candidate(reader, index, looks, scales)
                closest = min(edges, key=lambda edge: abs(index - edge))
                if (candidate is None and not could_match and zoom_budget
                        and abs(index - closest) <= fps * .35 and min(scales) < min(size) * .26):
                    zoom_budget -= 1
                    if reader.zoom(index, owned[closest][1]) is not None:
                        candidate, could_match = match_candidate(reader, index, looks, scales)
                if candidate is None and long_gap and turn_budget and number % probes == 0:
                    turn_budget -= 1
                    candidate, other_match = match_candidate(reader, index, looks, scales, turned=2)
                    could_match |= other_match
                    if candidate is None and other_match and turn_budget:
                        turn_budget -= 1
                        candidate, other_match = match_candidate(reader, index, looks, scales, turned=3)
                        could_match |= other_match
                matches.append(candidate)
                possible.append(could_match)

            # Short internal losses can be placed in their original section.
            # Across sections or at an open end, keep the evidence for review.
            recover = (len(edges) == 2 and owned[before][0] == owned[after][0]
                       and stop - first <= round(fps * .5))
            for a, b, left, right in zip(samples, samples[1:], matches, matches[1:]):
                if left is None or right is None or overlap(left, right) < .3:
                    continue
                section = None
                if recover:
                    expected = np.array(references[0]) + (np.array(references[1]) - references[0]) * (
                        (np.array([a, b]) - before) / (after - before))[:, None]
                    recover_pair = all(overlap(box, predicted) >= .25 for box, predicted in zip((left, right), expected))
                    if recover_pair:
                        section = owned[before][0]
                else:
                    # A confirmed return close to an existing track is useful
                    # even if most of the surrounding gap cannot be recovered.
                    for edge, probe, candidate in ((before, a, left), (after, b, right)):
                        if (edge is not None and max(abs(edge - a), abs(edge - b)) <= fps * .3
                                and overlap(candidate, owned[edge][1]) >= .38
                                and abs(edge - probe) <= stride):
                            section = owned[edge][0]
                            break
                if section is not None:
                    recovered = dict(interpolate_boxes({a: left, b: right}, stride))
                    tracks[section].update(recovered)
                    for index in recovered:
                        states[index] = "recovered"
                    continue
                for index in range(a, b + 1):
                    if states[index] != "recovered":
                        states[index] = "lost_track"

            if long_gap:
                recover_islands(matches, samples, states, tracks, stride)

            # Blank detections alone tell us little. Require an observed exit
            # or entry at each available boundary in this same shot.
            if not any(possible) and stop - first >= fps * .5:
                neighbours = [edge - lookback if edge == before else edge + lookback for edge in edges]
                if all(start <= other < end and other in owned and owned[other][0] == owned[edge][0]
                       and exits_frame(np.asarray(owned[other][1]), np.asarray(owned[edge][1]), size)
                       for other, edge in zip(neighbours, edges)):
                    states[first:stop] = ["out_of_view"] * (stop - first)
    return states
