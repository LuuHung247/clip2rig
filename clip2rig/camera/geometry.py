"""Shared camera geometry. Every solver and exporter uses these conventions.

World and camera axes: +X right, +Y up, +Z towards the viewer (glTF, Blender
camera, Moho). A camera looks along its own -Z. `rotation` is camera-to-world,
a unit quaternion (w, x, y, z). `fovY` is the vertical field of view, degrees.

Screen units: the image centre is (0, 0), y up, and half the image height is 1.

Unit and origin of a shot: on the shot's first solved frame the camera has
identity rotation and sits at (0, 0, D), D = 1 / tan(fovY / 2). The plane z = 0
is the shot's reference plane, and one unit there is half the frame height.
Planar and 3D shots share these units, so exporters need only one path.
"""

import math

import numpy as np

FLIP = np.diag([1., -1., -1.])   # OpenCV camera axes <-> ours


def distance_for(fov_y):
    """Camera distance at which the plane z = 0 is two units tall."""
    return 1. / math.tan(math.radians(fov_y) / 2)


def quat_from_matrix(matrix):
    m = np.asarray(matrix, float)
    # Shepperd's method: take the largest of the four diagonal combinations.
    options = [1 + m[0, 0] + m[1, 1] + m[2, 2], 1 + m[0, 0] - m[1, 1] - m[2, 2],
               1 - m[0, 0] + m[1, 1] - m[2, 2], 1 - m[0, 0] - m[1, 1] + m[2, 2]]
    k = int(np.argmax(options))
    a, b, c = m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]
    d, e, f = m[0, 1] + m[1, 0], m[0, 2] + m[2, 0], m[1, 2] + m[2, 1]
    q = np.array([[options[0], a, b, c], [a, options[1], d, e], [b, d, options[2], f], [c, e, f, options[3]]][k])
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def matrix_from_quat(quat):
    w, x, y, z = np.asarray(quat, float) / np.linalg.norm(quat)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def euler_from_matrix(matrix):
    """(pan, tilt, roll) radians with R = Ry(pan) @ Rx(tilt) @ Rz(roll).
    +pan turns left, +tilt looks up, +roll turns the camera counter-clockwise."""
    m = np.asarray(matrix, float)
    tilt = math.asin(float(np.clip(-m[1, 2], -1, 1)))
    if abs(m[1, 2]) > 1 - 1e-9:
        return math.atan2(-m[2, 0], m[0, 0]), tilt, 0.
    return math.atan2(m[0, 2], m[2, 2]), tilt, math.atan2(m[1, 0], m[1, 1])


def matrix_from_euler(pan, tilt, roll):
    cp, sp, ct, st, cr, sr = (f(v) for v in (pan, tilt, roll) for f in (math.cos, math.sin))
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return ry @ rx @ rz


def project(points, position, rotation, fov_y):
    """World points (N, 3) to screen units (N, 2); NaN behind the camera."""
    local = (np.atleast_2d(points) - np.asarray(position, float)) @ matrix_from_quat(rotation)
    depth = -local[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        screen = local[:, :2] / depth[:, None] * distance_for(fov_y)
    screen[depth <= 1e-9] = np.nan
    return screen


def pixels_to_screen(pixels, width, height):
    p = np.asarray(pixels, float)
    return np.stack([(p[..., 0] - width / 2) / (height / 2), (height / 2 - p[..., 1]) / (height / 2)], -1)


def screen_to_pixels(screen, width, height):
    s = np.asarray(screen, float)
    return np.stack([s[..., 0] * height / 2 + width / 2, height / 2 - s[..., 1] * height / 2], -1)


def planar_to_camera(x, y, scale, roll, base_fov):
    """The camera that shows the plane z = 0 exactly as a 2D pan/zoom/roll does.

    Planar model: a point X of the plane appears at scale * R(-roll) @ (X - (x, y)).
    Size changes become zoom (field of view), never dolly."""
    distance = distance_for(base_fov)
    fov = 2 * math.degrees(math.atan(1 / (distance * scale)))
    half = roll / 2
    return (float(x), float(y), distance), (math.cos(half), 0., 0., math.sin(half)), fov


def from_opencv(extrinsics, fov_y, reference_depth):
    """World-to-camera OpenCV matrices (T, 3|4, 4) to shot-local (positions, quats).

    fov_y: first frame's vertical field of view. reference_depth: distance, in
    solver units, from the first camera to what should become the z = 0 plane."""
    w2c = np.asarray(extrinsics, float)
    rotations = np.transpose(w2c[:, :3, :3], (0, 2, 1))           # camera-to-world, OpenCV
    centres = -np.einsum("tij,tj->ti", rotations, w2c[:, :3, 3])
    first_r, first_c = rotations[0], centres[0]
    distance = distance_for(fov_y)
    local_r = FLIP @ (first_r.T @ rotations) @ FLIP
    local_c = (centres - first_c) @ first_r @ FLIP * (distance / reference_depth) + [0, 0, distance]
    quats = [quat_from_matrix(r) for r in local_r]
    for i in range(1, len(quats)):
        if np.dot(quats[i], quats[i - 1]) < 0:
            quats[i] = -quats[i]
    return local_c, np.array(quats)
