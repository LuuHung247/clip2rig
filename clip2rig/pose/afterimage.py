"""Experimental selection between two independent pose readings.

The tracking box is an imperfect silhouette bound, not a segmentation mask.
Only prefer the second reading when the template's torso is far outside that
bound and the other model finds a complete, spatially plausible body inside.
"""
import numpy as np

from clip2rig.pose import head_point

# Torso displacement in units of the tracked box width/height. The large
# margin tolerates ordinary mask clipping; it does not establish identity.
OUTSIDE = .25
INSIDE_MARGIN = .05
MIN_JOINTS = 10


def clipped_weak_reading(alternate, box, image_shape):
    """Detect a clipped subject with almost no independent joint evidence.

    A template can hallucinate an entire in-frame body from an isolated limb.
    Keep the weak measured reading instead of asserting that template is seen.
    The box touches the image boundary; it need not be an exact silhouette.
    """
    if alternate is None or image_shape is None or len(image_shape) < 2:
        return False
    box = np.asarray(box, dtype=float)
    height, width = image_shape[:2]
    if box.shape != (4,) or not np.isfinite(box).all() or height <= 0 or width <= 0:
        return False
    if box[2] <= box[0] or box[3] <= box[1]:
        return False
    edge_x, edge_y = max(2., width * .01), max(2., height * .01)
    clipped = (box[0] <= edge_x or box[1] <= edge_y or
               box[2] >= width - edge_x or box[3] >= height - edge_y)
    # Exclude derived torso joints, so weak midpoints cannot inflate support.
    measured = sum(bool(good) for name, (_point, good) in head_point.body(alternate).items()
                   if name not in ('neck', 'pelvis'))
    return bool(clipped and measured <= 3)


def prefer_clipped_reading(template, alternate, box, image_shape):
    """Keep the weak reading only when the edge evidence is credible.

    A box can reach an image edge because it was interpolated or includes
    background. A complete in-frame template occupying only a small part of
    the box along every touched axis is evidence against using that box as a
    clipping cue. Independently measured joints agreeing with the template
    also argue against throwing it away. Neither check promotes weak joints.
    """
    if not clipped_weak_reading(alternate, box, image_shape) or not template:
        return False
    box = np.asarray(box, dtype=float)
    height, width = image_shape[:2]
    points = []
    for point, good in head_point.body(template).values():
        if good:
            point = np.asarray(point, dtype=float)
            if point.shape != (2,) or not np.isfinite(point).all():
                return False
            points.append(point)
    if not points:
        return False
    points = np.asarray(points)
    in_frame = bool(np.all(points >= 0) and np.all(points[:, 0] < width)
                    and np.all(points[:, 1] < height))
    if in_frame:
        edge_x, edge_y = max(2., width * .01), max(2., height * .01)
        touch_x = box[0] <= edge_x or box[2] >= width - edge_x
        touch_y = box[1] <= edge_y or box[3] >= height - edge_y
        extent = np.ptp(points, axis=0) / (box[2:] - box[:2])
        if (not touch_x or extent[0] < .4) and (not touch_y or extent[1] < .4):
            return False
        diagonal = np.linalg.norm(box[2:] - box[:2])
        agreement = 0
        for name, (point, good) in head_point.body(alternate).items():
            if not good or name in ('neck', 'pelvis') or name not in template or not template[name][1]:
                continue
            point = np.asarray(point, dtype=float)
            other = np.asarray(template[name][0], dtype=float)
            if point.shape == (2,) and np.isfinite(point).all() and np.linalg.norm(point - other) <= .08 * diagonal:
                agreement += 1
        if agreement >= 2:
            return False
    return True


def outside_fraction(point, box):
    point, box = np.asarray(point, float), np.asarray(box, float)
    if point.shape != (2,) or box.shape != (4,) or not np.isfinite(point).all() or not np.isfinite(box).all():
        return None
    size = box[2:] - box[:2]
    if np.any(size < 12):
        return None
    return float(np.max(np.maximum(np.maximum(box[:2] - point, point - box[2:]), 0) / size))


def prefer_alternate(template, alternate, box):
    """Use a complete alternate observation only with strong box evidence.

    False also covers missing/non-finite readings. Never merge individual
    limbs from the two models: their left/right identities can disagree.
    """
    if template is None or alternate is None:
        return False
    torso = ('neck', 'pelvis')
    if not all(name in template and template[name][1] and name in alternate and alternate[name][1]
               for name in torso):
        return False
    template_dist = [outside_fraction(template[n][0], box) for n in torso]
    alternate_dist = [outside_fraction(alternate[n][0], box) for n in torso]
    if any(d is None for d in template_dist + alternate_dist):
        return False
    if max(template_dist) <= OUTSIDE or max(alternate_dist) > INSIDE_MARGIN:
        return False
    plausible = sum(bool(good) and (d is not None and d <= INSIDE_MARGIN)
                    for point, good in head_point.body(alternate).values()
                    for d in [outside_fraction(point, box)])
    if plausible < MIN_JOINTS:
        return False
    box_size = np.asarray(box, float)[2:] - np.asarray(box, float)[:2]
    length = np.linalg.norm(np.asarray(alternate['neck'][0]) - np.asarray(alternate['pelvis'][0]))
    return bool(np.isfinite(length) and .08 * np.linalg.norm(box_size) <= length <= 1.1 * np.linalg.norm(box_size))
