"""Relative pose of two frames from one joint Depth Anything 3 run, accepted
only when the verified feature matches agree with it."""

import cv2
import numpy as np

from clip2rig.camera import da3, room
from clip2rig.camera.world_place import View

AGREE_PIXELS = .03       # reprojection error, share of the long side
AGREE_SHARE = .6         # of the matches within it
ROTATION_DEG = 8.
# When depth and pose explain nearly every match, the matches' own rotation (poorly
# defined for distant or flat scenes) may disagree a little more.
SURE_SHARE, SURE_ROTATION_DEG = .85, 15.       # against the essential matrix of the matches


def reproject_share(view_a, view_b, a, b):
    """Share of matches a -> b (network pixels) that the depth and poses predict."""
    height, width = view_a.depth.shape
    at = np.clip(a.astype(int), 0, [width - 1, height - 1])
    depth = view_a.depth[at[:, 1], at[:, 0]]
    rays = np.column_stack([a, np.ones(len(a))]) @ np.linalg.inv(view_a.k).T
    relative = view_b.w2c @ np.linalg.inv(view_a.w2c)
    moved = rays * depth[:, None] @ relative[:3, :3].T + relative[:3, 3]
    seen = moved @ view_b.k.T
    with np.errstate(divide="ignore", invalid="ignore"):
        error = np.linalg.norm(seen[:, :2] / seen[:, 2:] - b, axis=1)
    return float(((error < AGREE_PIXELS * max(width, height)) & (moved[:, 2] > 0)).mean())


def rotation_gap(view_a, view_b, a, b):
    """Degrees between the network's relative rotation and the matches' own, or
    None when the matches cannot give one."""
    rays = [cv2.undistortPoints(p.reshape(-1, 1, 2).astype(np.float64), v.k.astype(np.float64), None)
            for p, v in ((a, view_a), (b, view_b))]
    try:
        essential, mask = cv2.findEssentialMat(rays[0], rays[1], np.eye(3), cv2.USAC_MAGSAC, .999,
                                               2. / view_a.k[1, 1])
        if essential is None or essential.shape != (3, 3):
            return None
        _, rotation, _, _ = cv2.recoverPose(essential, rays[0], rays[1], np.eye(3), mask=mask)
    except cv2.error:
        return None
    network = (view_b.w2c @ np.linalg.inv(view_a.w2c))[:3, :3]
    cosine = (np.trace(rotation.T @ network) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def check(view_a, view_b, a, b):
    """Is the network's answer backed by the matches?"""
    share = min(reproject_share(view_a, view_b, a, b), reproject_share(view_b, view_a, b, a))
    if share < AGREE_SHARE:
        return False
    gap = rotation_gap(view_a, view_b, a, b)
    return gap is not None and gap <= (SURE_ROTATION_DEG if share >= SURE_SHARE else ROTATION_DEG)


class Joint:
    """The network, loaded on first use and released by close()."""

    def __init__(self, size=None):
        self.size, self.context, self.model = size, None, None

    def views(self, images, masks):
        """View of each BGR picture (one size); masks are uint8, 255 = background."""
        height, width = images[0].shape[:2]
        shape = da3.model_shape(width, height)
        if self.model is None:
            context = da3.loaded(self.size)
            try:
                self.model = context.__enter__()
            except da3.Unavailable:
                raise
            except RuntimeError as error:
                raise da3.Unavailable(f"Could not load Depth Anything 3: {error}") from error
            self.context = context
        small = [cv2.resize(i, shape, interpolation=cv2.INTER_AREA) for i in images]
        w2c, k, depth, _ = room.when_room(lambda: da3.run_window(self.model, small))
        return [View(w2c[n], k[n], depth[n], cv2.resize(m, shape, interpolation=cv2.INTER_NEAREST) > 0)
                for n, m in enumerate(masks)]

    def close(self):
        if self.context is not None:
            self.context.__exit__(None, None, None)
            self.context = self.model = None
