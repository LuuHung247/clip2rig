"""Where shot B stands in shot A's space, from one related pair of frames."""

from dataclasses import dataclass

import numpy as np

from clip2rig.camera import geometry
from clip2rig.camera.geometry import FLIP, distance_for

FLAT_KINDS = ("planar", "static")
SCALE_RANGE = (.05, 20.)     # beyond this two shots do not show one place at one size


@dataclass(frozen=True)
class Transform:
    """X_outer = scale * rotation @ X_inner + position."""
    scale: float = 1.
    rotation: np.ndarray = None
    position: np.ndarray = None

    def __post_init__(self):
        object.__setattr__(self, "rotation", np.eye(3) if self.rotation is None else np.asarray(self.rotation, float))
        object.__setattr__(self, "position", np.zeros(3) if self.position is None else np.asarray(self.position, float))

    def apply(self, points):
        return self.scale * np.asarray(points, float) @ self.rotation.T + self.position

    def after(self, inner):
        """self applied to the result of inner."""
        return Transform(self.scale * inner.scale, self.rotation @ inner.rotation, self.apply(inner.position))

    def inverse(self):
        back = self.rotation.T
        return Transform(1 / self.scale, back, -(back @ self.position) / self.scale)

    def plausible(self):
        return bool(np.isfinite(self.position).all()) and SCALE_RANGE[0] <= self.scale <= SCALE_RANGE[1]


def turned(first, second):
    """Quaternion product (w, x, y, z): second, then first. Keeps the sign of a
    continuous track continuous."""
    w1, x1, y1, z1 = first
    w2, x2, y2, z2 = second
    product = np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
    return [float(v) for v in product / np.linalg.norm(product)]


def world_points(shot, points):
    """Points of a shot's space in the shared world."""
    world = shot.get("world")
    points = np.asarray(points, float).reshape(-1, 3)
    if not world:
        return points
    return world["scale"] * points @ geometry.matrix_from_quat(world["rotation"]).T + world["position"]


def world_camera(shot, frame):
    """(position, rotation quaternion, fov_y) of a frame entry in world space."""
    world = shot.get("world")
    if not world:
        return list(frame["position"]), list(frame["rotation"]), frame["fovY"]
    position = [float(v) for v in world_points(shot, frame["position"])[0]]
    return position, turned(world["rotation"], frame["rotation"]), frame["fovY"]


def planar_values(shot, frame):
    """(x, y, scale, roll) of the reference plane seen by a frame entry."""
    planar = frame.get("planar")
    if planar:
        return planar["x"], planar["y"], planar["scale"], planar["roll"]
    return 0., 0., 1., 0.


def flat_link(shot_a, frame_a, shot_b, frame_b, matrix, size):
    """B -> A when a 2D similarity `matrix` (pixel of A -> pixel of B) joins the
    two frames: the reference planes are made to coincide."""
    width, height = size

    def screen(pixel):
        x, y = geometry.pixels_to_screen(pixel, width, height)
        return complex(x, y)

    origin = matrix[:, 2]
    beta = screen(origin)                                  # image of pixel (0, 0)
    alpha = (screen(matrix @ [width, 0, 1]) - beta) / (screen([width, 0]) - screen([0, 0]))
    beta -= alpha * screen([0, 0])

    def plane(shot, frame):       # plane point X -> screen g X + h
        x, y, scale, roll = planar_values(shot, frame)
        gain = scale * np.exp(-1j * roll)
        return gain, -gain * complex(x, y)

    ga, ha = plane(shot_a, frame_a)
    gb, hb = plane(shot_b, frame_b)
    k, m = alpha * ga / gb, (alpha * ha + beta - hb) / gb     # X_b = k X_a + m
    shift = -m / k
    angle = -np.angle(k)
    c, s = np.cos(angle), np.sin(angle)
    return Transform(float(1 / abs(k)), [[c, -s, 0], [s, c, 0], [0, 0, 1]], [shift.real, shift.imag, 0.])


def plane_depth(frame):
    """Distance along the view axis to the shot's reference plane z = 0."""
    position = np.asarray(frame["position"], float)
    forward = -geometry.matrix_from_quat(frame["rotation"])[:, 2]
    if forward[2] < -.2 and position[2] > 0:
        return float(position[2] / -forward[2])
    return distance_for(frame["fovY"])


def points_in_view(shot, frame, size):
    """(pixels (M, 2), axial depths (M,)) of the shot's sparse points in a frame."""
    points = np.asarray(shot.get("points") or [], float).reshape(-1, 3)
    local = (points - frame["position"]) @ geometry.matrix_from_quat(frame["rotation"])
    depth = -local[:, 2]
    front = depth > 1e-6
    screen = local[front, :2] / depth[front, None] * distance_for(frame["fovY"])
    pixels = geometry.screen_to_pixels(screen, *size)
    inside = (pixels >= 0).all(1) & (pixels[:, 0] < size[0]) & (pixels[:, 1] < size[1])
    return pixels[inside], depth[front][inside]


@dataclass(frozen=True)
class View:
    """What a joint network run says about one of the two frames."""
    w2c: np.ndarray      # 4x4 OpenCV
    k: np.ndarray        # 3x3, network pixels
    depth: np.ndarray    # (h, w)
    usable: np.ndarray   # (h, w) bool, background


MIN_POINTS = 12          # sparse points that must be in view to trust their depth


def units(shot, frame, view):
    """(shot units per network unit across the picture, the same along the axis)
    for one frame."""
    height, width = view.depth.shape
    f_net = 2 * view.k[1, 1] / height              # screen units at distance 1
    f_shot = distance_for(frame["fovY"])
    pixels, depths = points_in_view(shot, frame, (width, height))
    # a camera that only turns says nothing about depth: its points are not distances
    if shot["kind"] == "full3d" and len(depths) >= MIN_POINTS:
        at = pixels.astype(int)
        ratio = float(np.median(depths / view.depth[at[:, 1], at[:, 0]]))
        return ratio * f_net / f_shot, ratio
    distance = plane_depth(frame)
    return (distance / f_shot) / (scene_depth(view) / f_net), distance / scene_depth(view)


def scene_depth(view):
    return float(np.median(view.depth[view.usable] if view.usable.any() else view.depth))


def view_link(shot_a, seen_a, shot_b, seen_b):
    """B -> A from the relative pose of two frames. seen_a, seen_b: [(frame entry,
    View)] of one joint run, the related pair first; the others steady the
    scale. Scale matches the size on screen: what both cameras see keeps its real
    ratio between the two."""
    (frame_a, view_a), (frame_b, view_b) = seen_a[0], seen_b[0]
    across_a, along_a = np.median([units(shot_a, f, v) for f, v in seen_a], axis=0)
    across_b, along_b = np.median([units(shot_b, f, v) for f, v in seen_b], axis=0)
    scale = across_a / across_b
    relative = view_a.w2c @ np.linalg.inv(view_b.w2c)       # camera b -> camera a, OpenCV
    turn = FLIP @ relative[:3, :3] @ FLIP
    r_a = geometry.matrix_from_quat(frame_a["rotation"])
    r_b = geometry.matrix_from_quat(frame_b["rotation"])
    rotation = r_a @ turn @ r_b.T
    # the point b looks at, in a's camera frame, then in a's space
    net_depth = scene_depth(view_b)
    seen = relative[:3, :3] @ [0, 0, net_depth] + relative[:3, 3]
    looked = frame_a["position"] + r_a @ (FLIP @ (seen * [across_a, across_a, along_a]))
    camera_b = looked + r_a @ turn @ [0, 0, scale * along_b * net_depth]
    return Transform(float(scale), rotation, camera_b - scale * rotation @ frame_b["position"])
