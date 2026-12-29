"""Readings made up for tests of the 3D export: a standing body seen by a level camera."""

import numpy as np

from clip2rig import shown
from clip2rig.motion3d import evidence, skeleton
from tests.test_motion3d import body_points

NAMES = sorted(set(skeleton.POSITION) | set(skeleton.ROTATION))
WIDTH, HEIGHT, FOCAL = 1280, 720, 1000.
# served joint -> the BVH joint it is drawn on
ON = {"left_shoulder": "LeftArm", "right_shoulder": "RightArm", "left_elbow": "LeftForeArm",
      "right_elbow": "RightForeArm", "left_front_paw": "LeftHand", "right_front_paw": "RightHand",
      "left_hip": "LeftUpLeg", "right_hip": "RightUpLeg", "left_knee": "LeftLeg", "right_knee": "RightLeg",
      "left_hind_paw": "LeftFoot", "right_hind_paw": "RightFoot"}
# MHR70 picture point -> BVH joint: those of the depth, big toes, heels
DRAWN = {**evidence.POINTS, 15: "LeftToeBase", 17: "LeftFoot", 18: "RightToeBase", 20: "RightFoot"}


def raw(places, fps=30, job="one", level=1.4):
    """places (T, 2): metres to the right of and ahead of the camera, which is `level` metres up."""
    places = np.asarray(places, float)
    count, rest = len(places), body_points() / 100
    pick = skeleton.pick(NAMES, skeleton.POSITION)
    points = np.zeros((count, len(NAMES), 3), np.float32)
    points[:, pick] = rest
    cam_t = np.c_[places[:, 0], np.full(count, level), places[:, 1]]      # y down, z ahead
    at = (rest[None] + cam_t[:, None] * [1, -1, -1])
    pixels = np.stack([WIDTH / 2 + FOCAL * at[..., 0] / -at[..., 2], HEIGHT / 2 - FOCAL * at[..., 1] / -at[..., 2]], -1)
    kp2d, served = np.zeros((count, 70, 2), np.float32), np.zeros((count, len(shown.ASKED), 2))
    for k, joint in DRAWN.items():
        kp2d[:, k] = pixels[:, skeleton.NAMES.index(joint)]
    for i, name in enumerate(shown.ASKED):
        served[:, i] = pixels[:, skeleton.NAMES.index(ON.get(name, "Head"))]
    spins = np.tile(np.eye(3, dtype=np.float32), (count, len(NAMES), 1, 1))
    rest_points = np.zeros((len(NAMES), 3), np.float32)
    rest_points[pick] = rest
    return {"status": np.ones(count, int), "fab": np.ones(count, bool), "doubt": np.zeros(count, bool),
            "why": np.full(count, ""), "first_why": np.full(count, ""), "masks": np.zeros((count, 90, 160), bool),
            "served": served, "ok": np.ones((count, len(shown.ASKED)), bool), "asked": np.array(shown.ASKED),
            "names": np.array(NAMES), "rest_points": rest_points, "rest_turns": spins[0].copy(),
            "points": points, "turns": spins, "cam_t": cam_t.astype(np.float32), "kp2d": kp2d,
            "meta": {"job": job, "video": f"{job}/preview.mp4", "first": 0, "fps": fps, "width": WIDTH,
                     "height": HEIGHT, "focal": FOCAL, "focalFrom": "test"}}


def camera(*shots):
    """camera.json of still shots [(start, end), ...]."""
    fov = float(2 * np.degrees(np.arctan(HEIGHT / 2 / FOCAL)))
    return {"shots": [{"start": a, "end": b, "kind": "rotation", "frames": [
        {"frame": t, "valid": True, "fovY": fov, "rotation": [1, 0, 0, 0], "position": [0, 0, 0]}
        for t in range(a, b)]} for a, b in shots]}
