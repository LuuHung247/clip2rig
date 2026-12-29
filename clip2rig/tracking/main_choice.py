"""Which person is the main one when nobody was marked."""

import cv2
import numpy as np

from clip2rig.tracking.mask_pose import SAME_BOX, box_overlap
from clip2rig.tracking import detectors


# Choosing the main subject when the user places no anchor.
MAIN_SAMPLE_SECONDS = .5
MAIN_MIN_HEIGHT, MAIN_MAX_HEIGHT = .15, .85
MAIN_DOMINANCE = 2.  # area ratio over the next person for a frame with company
MAIN_GOOD_ENOUGH = .8


def motion_images(read, index, neighbour, size):
    """Grey 480-wide images of two frames; read(index) returns a full frame."""
    scale = min(480 / size[0], 1.)
    frames = [cv2.cvtColor(read(at), cv2.COLOR_BGR2GRAY) for at in (index, neighbour)]
    return [cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for frame in frames], scale


def independent_motion(images, box):
    """Measure movement inside a candidate relative to nearby camera motion."""
    from clip2rig.pose.pose_recovery import follow_points

    grid = np.stack(np.meshgrid(np.linspace(-.8, .8, 7), np.linspace(-.8, .8, 7)), axis=-1).reshape(-1, 2)
    radius = np.abs(grid).max(axis=1)
    centre = (box[:2] + box[2:]) / 2
    extent = box[2:] - box[:2]
    seed = centre + grid * extent
    height, width = images[0].shape
    inside = ((seed >= 4) & (seed < [width - 4, height - 4])).all(axis=1)
    paths, observed = follow_points(images, seed[inside])
    inner = (radius[inside] <= .35) & observed[1]
    outer = (radius[inside] >= .54) & observed[1]
    if inner.sum() < 5 or outer.sum() < 7:
        return None
    displacement = paths[1] - paths[0]
    coordinates = np.column_stack((grid[inside], np.ones(len(displacement))))
    background = np.linalg.lstsq(coordinates[outer], displacement[outer], rcond=None)[0]
    residual = np.linalg.norm(displacement - coordinates @ background, axis=1)
    return max(0., float(np.median(residual[inner]) - 1.5 * np.median(residual[outer]))) / max(12., np.sqrt(np.prod(extent)))


class NobodyLeft(ValueError):
    """Everyone who could be the main character belongs to another member."""


def held_body(held, frame, box):
    """Is the box a body that another member of the video holds on this frame?"""
    return any(box_overlap(np.asarray(box, float), np.asarray(other, float)) >= SAME_BOX
               for other in (held or {}).get(frame, ()))


def main_subject(cache, reader, count, fps, size, moving=None, held=None):
    """(frame, box) of the main character nobody else holds, as for the search in
    shots without an anchor: the earlier choice if it still stands, else chosen again."""
    found = cache.main_subject()
    if found is None or held_body(held, *found):
        found = choose_main_subject(reader, count, fps, size, moving, held)
        if found is None:
            unclear = "Could not find a clear character. Place a mark on the character's body."
            # nobody even with nothing held is a failure of the search, not a body given away
            if not held or choose_main_subject(reader, count, fps, size, moving) is None:
                raise ValueError(unclear)
            raise NobodyLeft("The person picked automatically belongs to another character in the scene, and nobody else is left. "
                             "Place a mark on this character.")
        cache.save_main_subject(*found)
    return found


def choose_main_subject(reader, count, fps, size, moving=None, held=None):
    """Pick a clear frame of the main character: one confident person (or one
    clearly bigger than the rest), fully inside the frame, big enough to read
    joints. Returns (frame, box) or None."""
    width, height = size
    best = best_moving = None
    for index in range(0, count, max(1, round(fps * MAIN_SAMPLE_SECONDS))):
        boxes, scores = reader.scored(index)
        strong = scores >= detectors.STRONG_SCORE
        boxes, scores = boxes[strong], scores[strong]
        if held:
            free = np.array([not held_body(held, index, box) for box in boxes], bool)
            boxes, scores = boxes[free], scores[free]
        if not len(boxes):
            continue
        areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
        order = np.argsort(-areas)
        top = order[0]
        if moving is not None:
            indices = [j for j in order[:3] if scores[j] >= .5 and .08 <= (boxes[j, 3] - boxes[j, 1]) / height <= MAIN_MAX_HEIGHT]
            for j, evidence in zip(indices, moving(index, boxes[indices]) if indices else ()):
                if evidence is None or evidence < .045:
                    continue
                value = float(scores[j]) * min(.5, (boxes[j, 3] - boxes[j, 1]) / height) * min(evidence, .35)
                if best_moving is None or value > best_moving[0]:
                    best_moving = (value, index, boxes[j])
            if best_moving is not None and best_moving[0] >= .028:
                break
        if len(order) > 1 and areas[top] < MAIN_DOMINANCE * areas[order[1]]:
            continue
        box, score = boxes[top], float(scores[top])
        tall = (box[3] - box[1]) / height
        inside = box[1] > .01 * height and box[3] < .99 * height
        if not (MAIN_MIN_HEIGHT <= tall <= MAIN_MAX_HEIGHT and inside):
            continue
        # Once the body occupies enough pixels for pose, a much larger
        # detection is not stronger evidence (it can be a foreground poster).
        readable_height = .32 if moving is not None else .6
        value = score * min(tall, readable_height) / readable_height
        if best is None or value > best[0]:
            best = (value, index, box)
            if value >= MAIN_GOOD_ENOUGH and moving is None:
                break
    if best_moving is not None:
        return best_moving[1], best_moving[2]
    return None if best is None else (best[1], best[2])
