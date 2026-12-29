"""Sample motion for the export tests. The files are parsed by the product's own
readers (clip2rig/interchange/readback), which share nothing with the writers."""

import numpy as np

from demo.export_moho import rest_pose
from clip2rig.interchange import build
from clip2rig.interchange.readback import bvh
from tests.test_interchange import BONES, COUNT, HEIGHT, WIDTH

def animated(scales=None, fixed=True, shift=0., count=COUNT):
    """Served motion whose limbs swing (one past 180 degrees) while the figure walks and changes size."""
    scales = np.ones(count) if scales is None else np.asarray(scales, float)
    rest, frames = rest_pose(), []
    for t, scale in enumerate(scales):
        at = {"pelvis": np.array(rest["pelvis"])}
        for n, (start, end) in enumerate(BONES):
            bone = np.subtract(rest[end], rest[start])
            angle = (.05 + .03 * n) * t * (-1) ** n + (.4 * t if end == "right_front_paw" else 0)
            c, s = np.cos(angle), np.sin(angle)
            stretch = 1 if fixed else 1 + .2 * np.sin(t + n)
            at[end] = at[start] + np.array([[c, -s], [s, c]]) @ bone * stretch
        joints = {name: {"x": 700 + shift + 25 * t + p[0] * 540 * scale, "y": 500 - p[1] * 540 * scale,
                         "status": "tracked"} for name, p in at.items()}
        frames.append({"frame": t, "joints": joints, "available": True, **({"scale": scale} if fixed else {})})
    frames[3]["joints"]["nose"]["status"] = "missing"
    return {"fps": 24., "width": WIDTH, "height": HEIGHT, "bones": BONES, "cuts": [6], "frames": frames,
            **({"referenceLengths": {}} if fixed else {})}


def document(camera=None, fixed=True, scales=None):
    scales = np.linspace(.6, 1.4, COUNT) if scales is None else scales
    return build.document([("P1", "Zoë", animated(scales, fixed)),
                           ("P2", "Björn", animated(scales, fixed, 500.))], camera)


def pixels(screen):
    return np.asarray(screen, float) * HEIGHT / 2 * [1, -1] + [WIDTH / 2, HEIGHT / 2]


class Bvh(bvh.Bvh):
    def named(self, frame):
        """{joint name: position} of one frame."""
        positions = self.positions()[frame]
        return {joint["name"] or f"end {i}": positions[i] for i, joint in enumerate(self.joints)}
