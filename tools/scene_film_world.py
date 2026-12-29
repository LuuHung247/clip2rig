"""What the comparison film draws, taken from one motion.json document (and the
camera inside it). No job folder, rig.json or pose code is read here."""

import numpy as np

from clip2rig.camera import geometry, schema as camera_schema
from clip2rig.motion import guess
from clip2rig.camera.gravity import trusted_up
from clip2rig.camera.export import common as camera_common
from clip2rig.interchange import place
from clip2rig.pose import head_point

UNSOLVED = ("blank", "failed")
FLOOR_BONES = ("foot_L", "foot_R")


def _shot_list(doc):
    """Camera shots, or the pieces between the cuts when there is no camera."""
    if doc["camera"] is not None:
        return doc["camera"]["shots"]
    edges = [0, *doc["cuts"], doc["frameCount"]]
    return [{"index": i, "start": a, "end": b, "kind": None, "frames": []}
            for i, (a, b) in enumerate(zip(edges, edges[1:]))]


def _joint(joints, *bones, default=0):
    for bone in bones:
        for i, joint in enumerate(joints):
            if joint["bone"] == bone:
                return i
    return default


class Person:
    def __init__(self, doc, character):
        # With a head point the circle sits on it. The joint on top of it only
        # gives the radius, and the nose line would look like a raised arm.
        character = self.character = head_point.with_joint(character)
        joints = character["joints"]
        names = [j["name"] for j in joints]
        self.label = character["label"]
        self.parents = [names.index(j["parent"]) if j["parent"] else -1 for j in joints]
        # "L", "R" or None for the middle of the body
        self.side = [bone[-1] if bone.endswith(("_L", "_R")) else None
                     for bone in (str(j["bone"]) for j in joints)]
        self.head = _joint(joints, head_point.BONE, "head", "neck", default=len(joints) - 1)
        self.neck = max(self.parents[self.head], 0)
        self.top = names.index(head_point.TOP) if head_point.TOP in names else None
        if self.top is not None:
            for i in (self.top, _joint(joints, "head")):
                self.parents[i] = -1
        self.feet = [i for i, j in enumerate(joints) if j["bone"] in FLOOR_BONES] or list(range(len(joints)))
        self.screen = place.screen_points(character)
        self.shown = place.visible(doc, character)
        self.present = np.asarray(character["present"], bool)
        # Drawn although not found: the pose the exports hold over a short gap.
        self.held = self.shown & ~self.present
        self.guessed = guess.column(character) | self.held[:, None]      # bones to draw as a guess
        self.measured = np.any([np.asarray(character["states"][names[i]]) == "measured" for i in self.feet], 0)
        self.world = None


class Scene:
    """Per frame: every person on screen and, where solved, in the camera's world."""

    def __init__(self, doc):
        self.doc, self.count, self.fps = doc, doc["frameCount"], float(doc["fps"])
        self.people = [Person(doc, c) for c in doc["characters"]]
        self.shots = _shot_list(doc)
        self.position = np.tile([0., 0., 1.], (self.count, 1))
        self.rotation = np.tile(np.eye(3), (self.count, 1, 1))
        self.fov = np.full(self.count, 40.)
        self.valid = np.zeros(self.count, bool)
        self.state = camera_common.states(doc["camera"]) if doc["camera"] is not None else []
        self.planar = np.full((self.count, 4), np.nan)     # x, y, scale, roll of a 2D camera
        quats = np.tile([1., 0, 0, 0], (self.count, 1))
        for shot in self.shots:
            for f in shot["frames"] or []:
                t = f["frame"]
                self.valid[t] = f["valid"]
        if doc["camera"] is not None:
            for t, key in enumerate(camera_common.camera_keys(doc["camera"])[:self.count]):
                self.position[t], quats[t], self.fov[t] = key.position, key.rotation, key.fov_y
                self.rotation[t] = geometry.matrix_from_quat(key.rotation)
                if key.planar:
                    self.planar[t] = [key.planar[k] for k in ("x", "y", "scale", "roll")]
            for person in self.people:
                person.world = place.world_points(doc, person.character, self.position, quats, self.fov)
        self._of = np.zeros(self.count, int)
        for i, shot in enumerate(self.shots):
            self._of[shot["start"]:shot["end"]] = i
        self._up, self._floor, self._size = {}, {}, {}

    def shot_of(self, t):
        return self.shots[self._of[t]]

    def number(self, shot):
        """The scene number shown: camera_schema.scene_numbers of the camera's shots."""
        if self.doc["camera"] is None:
            return shot["index"] + 1
        return camera_schema.scene_numbers(self.shots)[self.shots.index(shot)]

    def solved(self, shot):
        return self.doc["camera"] is not None and shot["kind"] not in UNSOLVED and bool(shot["frames"])

    def up(self, shot):
        if shot["index"] not in self._up:
            up = trusted_up(shot)
            self._up[shot["index"]] = np.array([0., 1., 0.]) if up is None else up
        return self._up[shot["index"]]

    def body(self, shot):
        """About the height of one person in this shot's units."""
        if shot["index"] not in self._size:
            span = slice(shot["start"], shot["end"])
            torso = [np.linalg.norm(p.world[span][p.shown[span]][:, p.head] - p.world[span][p.shown[span]][:, 0], axis=1)
                     for p in self.people if p.shown[span].any()]
            size = np.median(np.concatenate(torso)) * 2.1 if torso else 0.
            self._size[shot["index"]] = size or .5 * geometry.distance_for(self.fov[shot["start"]])
        return self._size[shot["index"]]

    def floor(self, shot):
        """Height of the ground along `up`: under the measured feet, else below the camera."""
        if shot["index"] not in self._floor:
            span, up = slice(shot["start"], shot["end"]), self.up(shot)
            low = []
            for p in self.people:
                keep = p.shown[span] & p.measured[span]
                low += list((p.world[span][:, p.feet] @ up).min(1)[keep])
            fallback = float(np.median(self.position[span] @ up)) - self.body(shot)
            self._floor[shot["index"]] = float(np.median(low)) if low else fallback
        return self._floor[shot["index"]]

    def angles(self, shot):
        """(frames, 3) pan, tilt, roll in degrees; pan starts at 0 in each shot."""
        up = self.up(shot)
        side = np.cross(up, [0., 0, 1.])
        side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.array([1., 0, 0])
        ahead = np.cross(side, up)
        rotation = self.rotation[shot["start"]:shot["end"]]
        forward, right = -rotation[:, :, 2], rotation[:, :, 0]
        flat = np.cross(forward, up)
        flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-9)
        pan = np.arctan2(forward @ side, forward @ ahead)
        tilt = np.arcsin(np.clip(forward @ up, -1, 1))
        roll = np.arctan2(right @ up, np.einsum("tk,tk->t", right, flat))
        out = np.degrees(np.stack([np.unwrap(pan), tilt, roll], 1))
        out[:, 0] -= out[0, 0]
        return out

    def flat(self, shot):
        """Whether this shot's camera only pans, zooms and rolls a flat picture."""
        return shot["kind"] in place.FLAT and bool(np.isfinite(self.planar[shot["start"]:shot["end"]]).all())

    def flat_values(self, shot):
        """(frames, 4) of a 2D camera from the first frame of its shot: travel to the right
        as % of the picture width, travel up as % of its height, how many times larger
        the picture is shown, and roll in degrees."""
        x, y, scale, roll = self.planar[shot["start"]:shot["end"]].T
        # Screen motion is scale times view motion; a picture is 2 units high.
        mean = (scale[1:] + scale[:-1]) / 2
        right, up = (np.concatenate([[0.], np.cumsum(np.diff(v) * mean)]) for v in (x, y))
        width = 2 * self.doc["width"] / self.doc["height"]
        roll = np.degrees(np.unwrap(roll))
        return np.stack([100 * right / width, 100 * up / 2, scale / scale[0], roll - roll[0]], 1)
