"""Turn the file written by tools/moho/camera_calibration.lua into CONVENTION.

Every combination of rotation order and signs is compared with Moho's own
camera matrix. The matrix may be world-to-camera or camera-to-world and may
carry a constant scale or flip; the all-zero first row removes it, and the
varying camera positions tell the two directions apart.

    python -m clip2rig.camera.export.moho_calibration calibration.txt
"""

import itertools
import sys
from pathlib import Path

import numpy as np

from clip2rig.camera.export import common, moho

# Largest mismatch (matrix entries and units) still counted as a fit.
FIT_LIMIT = 2e-3


def read(path):
    rows = np.array([line.split() for line in Path(path).read_text(encoding="utf-8").splitlines()
                     if line.strip()], float)
    if rows.ndim != 2 or rows.shape[1] != 20 or len(rows) < 8:
        raise ValueError("The calibration file needs at least 8 lines of 20 numbers.")
    points = rows[:, 8:].reshape(len(rows), 4, 3)
    origin = points[:, 0]
    linear = np.transpose(points[:, 1:] - origin[:, None], (0, 2, 1))
    return rows[:, 1:4], rows[:, 5:8], origin, linear      # track, (roll, tilt, pan), o, A


def mismatch(track, angles, origin, linear, order, signs, is_view):
    """Worst error of one hypothesis over all probes."""
    axes = "".join(moho.AXIS_OF[name] for name in order)
    cameras = []
    for roll, tilt, pan in angles:
        signed = {"roll": roll * signs["roll"], "tilt": tilt * signs["tilt"], "pan": pan * signs["pan"]}
        cameras.append(common.euler_matrix([signed[name] for name in order], axes))
    base = linear[0]
    predicted = [base @ c.T if is_view else c @ base for c in cameras]
    error = max(np.abs(a - p).max() for a, p in zip(linear, predicted))
    # A view matrix sends the camera position to one fixed point; a camera
    # matrix sends the origin to the camera position.
    anchor = (np.einsum("tij,tj->ti", linear, track) + origin) if is_view else origin - track
    return float(max(error, np.abs(anchor - anchor[0]).max()))


def solve(path):
    """{"convention", "matrix", "error", "runnerUp"}; raises if nothing fits or
    if two different conventions fit equally well."""
    data = read(path)
    found = []
    for order in itertools.permutations(("pan", "tilt", "roll")):
        for values in itertools.product((1, -1), repeat=3):
            signs = dict(zip(("pan", "tilt", "roll"), values))
            for is_view in (True, False):
                error = mismatch(*data, order, signs, is_view)
                convention = {"order": order, **{f"{k}_sign": v for k, v in signs.items()}}
                found.append((error, convention, "view" if is_view else "camera"))
    found.sort(key=lambda item: item[0])
    best, second = found[0], found[1]
    if best[0] > FIT_LIMIT:
        raise ValueError(f"No convention matches Moho (smallest error {best[0]:.4f}).")
    if second[0] <= FIT_LIMIT and second[1] != best[1]:
        raise ValueError(f"The data matches more than one convention: {best[1]} and {second[1]}.")
    return {"convention": best[1], "matrix": best[2], "error": best[0], "runnerUp": second[0]}


def main():
    result = solve(sys.argv[1])
    print(f"Matrix: {result['matrix']}, error {result['error']:.2g} (next best {result['runnerUp']:.2g})")
    print(f"CONVENTION = {result['convention']}")
    print("Matches moho.py." if result["convention"] == moho.CONVENTION
      else "DIFFERS from moho.py: replace the CONVENTION line in clip2rig/camera/export/moho.py with the line above.")


if __name__ == "__main__":
    main()
