"""Documents for the export checks: any picture size, frame rate and bone mode,
two people, one long absence across a cut, a camera that moves and zooms."""

import math

import numpy as np

from demo.export_moho import rest_pose
from clip2rig.camera import geometry, schema as camera_schema
from clip2rig.interchange import build, schema
from tests.test_interchange import BONES

COUNT = 36
CUT = 18            # the camera cuts here
TRACK_CUT = 27      # only the tracking breaks here: the camera goes on
MODES = ("fixed", "foreshortened", "measured")


def motion(width, height, fps, mode, left, count=COUNT):
    """Served motion: limbs swing, the figure walks and grows."""
    rest, frames, unit = rest_pose(), [], height / 2
    for t in range(count):
        scale = .5 + .2 * t / count
        at, factors = {"pelvis": np.array(rest["pelvis"])}, {}
        for n, (start, end) in enumerate(BONES):
            angle = (.02 + .01 * n) * t * (-1) ** n
            c, s = math.cos(angle), math.sin(angle)
            factors[end] = 1 if mode == "fixed" else .7 + .3 * math.cos(.2 * t + n)
            at[end] = at[start] + np.array([[c, -s], [s, c]]) @ np.subtract(rest[end], rest[start]) * factors[end]
        joints = {name: {"x": left * width + 3 * t + p[0] * unit * scale, "y": .5 * height - p[1] * unit * scale,
                         "status": "tracked"} for name, p in at.items()}
        frame = {"frame": t, "joints": joints, "available": True, "headOffset": [0, -.08 * unit * scale],
                 # the second shot sees the head much closer, as a cut-in does
                 "headRadius": (.04 if t < CUT else .11) * unit * scale}
        if mode != "measured":
            frame["scale"] = scale
        if mode == "foreshortened":
            frame["lengthFactors"] = factors
        frames.append(frame)
    frames[3]["joints"]["nose"]["status"] = "missing"
    return {"fps": fps, "width": width, "height": height, "bones": BONES, "cuts": [CUT, TRACK_CUT],
            "frames": frames, **({} if mode == "measured" else {"referenceLengths": {}})}


def camera(width, height, fps, count=COUNT):
    """A zooming 2D shot, then a travelling, turning, zooming 3D shot."""
    flat = [camera_schema.frame_entry(t, *geometry.planar_to_camera(.01 * t, .005 * t, 1 + .03 * t, .01 * t, 40.))
            for t in range(CUT)]
    spatial = []
    for t in range(CUT, count):
        u = t - CUT
        rotation = geometry.quat_from_matrix(geometry.matrix_from_euler(.2 + .02 * u, -.1 + .01 * u, .005 * u))
        spatial.append(camera_schema.frame_entry(t, (.3 + .02 * u, .1, 2.7 - .02 * u), rotation, 35 + u))
    info = {"width": width, "height": height, "fps": fps, "frameCount": count}
    return camera_schema.document(info, [
        camera_schema.shot_entry(0, 0, CUT, "planar", flat, confidence="high"),
        camera_schema.shot_entry(1, CUT, count, "full3d", spatial, confidence="medium")])


def document(size=(1920, 1080), fps=24000 / 1001, mode="foreshortened", with_camera=True):
    """P2 is away from before the camera cut until after it; P1 misses one frame."""
    width, height = size
    doc = build.document([("P1", "Zoë", motion(width, height, fps, mode, .3)),
                          ("P2", "Björn", motion(width, height, fps, mode, .65))],
                         camera(width, height, fps) if with_camera else None)
    first, second = doc["characters"]
    present = [[t != 5 for t in range(COUNT)], [not CUT - 8 <= t < CUT + 8 for t in range(COUNT)]]
    return schema.validate({**doc, "characters": [{**first, "present": present[0]},
                                                  {**second, "present": present[1]}]})
