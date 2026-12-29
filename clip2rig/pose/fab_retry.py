"""A second FAB reading from a larger box, where RTMPose-x disagrees with the first.

FAB sometimes turns a body upside down or folds it when the subject box leaves
it little context (drawn characters with big heads, limbs cut by the box). A
box 1.4 times larger often reads the same frame correctly, but read blindly it
breaks other frames, so RTMPose-x referees: it reads every frame before FAB
takes the GPU, and the larger box wins only where it sits clearly closer.
CLIP2RIG_FAB_RETRY=0 turns it off.
"""

import os

import numpy as np

from clip2rig.pose import fab_reader

# The larger box, as a multiple of the subject box around the same centre.
SCALE = 1.4
# Disagreements are mean joint distances weighted by RTMPose's scores, in box
# diagonals. Below ASK the first reading stands unread; the larger box must be
# GAIN closer to replace it.
ASK = .10
GAIN = .02
# RTMPose's COCO indices of the joints compared.
COCO = {
    "nose": 0, "left_shoulder": 5, "right_shoulder": 6, "left_elbow": 7, "right_elbow": 8,
    "left_front_paw": 9, "right_front_paw": 10, "left_hip": 11, "right_hip": 12,
    "left_knee": 13, "right_knee": 14, "left_hind_paw": 15, "right_hind_paw": 16,
}


def opinions(model, frames, owner):
    """{frame: (points, scores)} of RTMPose on each subject box. frames yields
    (index, image); owner maps index to (section, box). Empty without a model."""
    if model is None or os.environ.get("CLIP2RIG_FAB_RETRY", "1") == "0":
        return {}
    found = {}
    for index, frame in frames:
        if index not in owner:
            continue
        points, scores = model(frame, bboxes=[owner[index][1]])
        found[index] = (np.asarray(points[0], float), np.asarray(scores[0], float))
    return found


def disagreement(joints, opinion, box):
    points, scores = opinion
    picks = list(COCO.values())
    weights = np.clip(scores[picks], 0., None)
    if joints is None or weights.sum() <= 0:
        return None
    diagonal = max(float(np.hypot(box[2] - box[0], box[3] - box[1])), 1.)
    apart = np.linalg.norm(np.array([joints[name][0] for name in COCO], float) - points[picks], axis=1)
    return float((weights * np.minimum(apart / diagonal, 1.)).sum() / weights.sum())


def enlarged(box):
    box = np.asarray(box, float)
    centre, half = (box[:2] + box[2:]) / 2, (box[2:] - box[:2]) / 2 * SCALE
    return np.concatenate((centre - half, centre + half))


def retry(predictor, frame, box, first, opinion):
    """(joints, yaw) from the larger box when it should replace first, else None."""
    if opinion is None:
        return None
    before = disagreement(first, opinion, box)
    if before is None or before <= ASK:
        return None
    second, yaw = fab_reader.read_with_yaw(predictor, frame, enlarged(box))
    if second is None or not (second["neck"][1] and second["pelvis"][1]):
        return None
    if disagreement(second, opinion, box) >= before - GAIN:
        return None
    return second, yaw
