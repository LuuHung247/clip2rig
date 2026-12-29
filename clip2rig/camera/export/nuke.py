"""Nuke / SynthEyes .chan: frame tx ty tz rx ry rz vfov.

Nuke shares our axes (y up, camera along -Z). Angles are degrees for its default
rotation order ZXY, which is R = Ry(ry) @ Rx(rx) @ Rz(rz). Frames count from 1.
"""

import math

from clip2rig.camera.export import common


def export(doc, output, shot=None, **options):
    keys, clips = common.timeline(doc, shot)
    angles = common.euler_track([k.rotation for k in keys], "yxz", {c.start for c in clips})
    lines = []
    for number, (key, (pan, tilt, roll)) in enumerate(zip(keys, angles), 1):
        values = [*key.position, *(math.degrees(a) for a in (tilt, pan, roll)), key.fov_y]
        lines.append(" ".join([str(number), *(f"{v:.6f}" for v in values)]))
    return common.write_atomic(output, "\n".join(lines) + "\n")
