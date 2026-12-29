"""The few formulas the checks need, written apart from the exporters on purpose.

Nothing in this package imports camera/geometry.py, interchange/place.py or an
exporter: a wrong formula on the writing side must not also judge the file.

Axes: +X right, +Y up, a camera looks along its own -Z; rotation is
camera-to-world. Screen units: image centre (0, 0), y up, half the height is 1.
"""

import numpy as np

# Half the height of a 1080p picture: one screen unit in the pixels errors are given in.
PIXELS = 540.


def quat_matrix(quats):
    """(..., 3, 3) of quaternions (..., 4) in (w, x, y, z) order."""
    q = np.asarray(quats, float)
    w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    rows = [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
    return np.stack(rows, -1).reshape(*w.shape, 3, 3)


def turn(axis, radians):
    """(..., 3, 3) right-handed rotation about "x", "y" or "z"."""
    angle = np.asarray(radians, float)
    i, j = ("xyz".index(axis) + 1) % 3, ("xyz".index(axis) + 2) % 3
    out = np.zeros((*angle.shape, 3, 3))
    out[..., "xyz".index(axis), "xyz".index(axis)] = 1
    out[..., i, i] = out[..., j, j] = np.cos(angle)
    out[..., j, i], out[..., i, j] = np.sin(angle), -np.sin(angle)
    return out


def project(points, camera):
    """World points (T, N, 3) through (position (T, 3), rotation (T, 3, 3), fovY degrees (T,))
    to screen units (T, N, 2). A point that is not in front of the camera is NaN."""
    position, rotation, fov = camera
    local = np.einsum("tnj,tjk->tnk", points - position[:, None], rotation)
    depth = -local[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        screen = local[..., :2] / depth[..., None] / np.tan(np.radians(fov) / 2)[:, None, None]
    screen[depth <= 1e-9] = np.nan
    return screen


def probes(camera, aspect):
    """(T, 18, 3) world points that fill the picture of each camera, near and far."""
    position, rotation, fov = camera
    half = np.tan(np.radians(fov) / 2)
    grid = np.array([(x * aspect, y) for x in (-1, 0, 1) for y in (-1, 0, 1)], float)
    local = np.concatenate([np.c_[grid, -np.ones(len(grid))] * d for d in (2., 6.)])
    local = local[None] * np.stack([half, half, np.ones(len(half))], 1)[:, None]
    return position[:, None] + np.einsum("tjk,tnk->tnj", rotation, local)
