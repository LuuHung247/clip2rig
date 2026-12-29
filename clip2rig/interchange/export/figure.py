"""What the skeleton adapters share: the camera to export, unique bone names
and each character as rest pose plus per-frame bone angles and lengths."""

import re
from dataclasses import dataclass

import numpy as np

from clip2rig.camera import geometry, schema as camera_schema
from clip2rig.camera.export import common as camera_common
from clip2rig.interchange import place, schema
from clip2rig.pose import head_point

# Bones that carry the body line: a joint with several children turns with one of them.
SPINE = ("spine", "neck", "head")


def require_characters(doc):
    schema.validate(doc)
    if not doc["characters"]:
        raise schema.MotionError("This format needs at least one character.")


def boundaries(doc):
    """[0, every cut, frameCount]."""
    starts = [s["start"] for s in doc["camera"]["shots"]] if doc["camera"] else []
    return sorted({0, doc["frameCount"], *doc["cuts"], *starts})


def switches(doc, character):
    """[(frame, shown)] at frame 0 and wherever visibility flips; [] when it never hides."""
    shown = place.visible(doc, character)
    if shown.all():
        return []
    return [(int(t), bool(shown[t])) for t in (0, *np.flatnonzero(np.diff(shown)) + 1)]


def stage(doc):
    """(document with a camera, keys, clips). Without one, a still camera that
    frames the video, one shot per cut."""
    schema.validate(doc)
    if doc["camera"] is None:
        fov = camera_common.FALLBACK_FOV
        position = (0., 0., geometry.distance_for(fov))
        edges = boundaries(doc)
        shots = [camera_schema.shot_entry(i, start, end, "static", [
            camera_schema.frame_entry(t, position, (1, 0, 0, 0), fov) for t in range(start, end)])
            for i, (start, end) in enumerate(zip(edges, edges[1:]))]
        doc = {**doc, "camera": camera_schema.document(doc, shots)}
    keys, clips = camera_common.timeline(doc["camera"])
    return doc, keys, clips


def unique(wanted, taken):
    name = base = re.sub(r"[^A-Za-z0-9_-]", "_", wanted) or "joint"
    number = 2
    while name in taken:
        name, number = f"{base}_{number}", number + 1
    taken.add(name)
    return name


def bone_names(character, taken=None, prefix=""):
    taken = set() if taken is None else taken
    return [unique(prefix + (j["bone"] or j["name"]), taken) for j in character["joints"]]


@dataclass(frozen=True)
class Figure:
    parents: tuple          # joint index or None; parents come first
    primary: tuple          # the child a joint turns with, None for extremities
    rest: np.ndarray        # (J, 2), root at (0, 0)
    points: np.ndarray      # (T, J, 3) joints in the target space
    basis: np.ndarray       # (T, 3, 3) plane the flat figure lies in
    angles: np.ndarray      # (T, J) radians from rest of the bone ending here, continuous per shot
    lengths: np.ndarray     # (T, J) length of that bone
    rest_lengths: np.ndarray

    def turn(self):
        """(T, J) angle of each joint node: its primary bone, else its parent's."""
        out = np.zeros_like(self.angles)
        for j, parent in enumerate(self.parents):
            child = self.primary[j]
            out[:, j] = self.angles[:, child] if child is not None else \
                out[:, parent] if parent is not None else 0.
        return out


def _primary(joints, parents):
    out = []
    for j in range(len(joints)):
        children = [c for c, p in enumerate(parents) if p == j]
        spine = [c for c in children if joints[c]["bone"] in SPINE]
        out.append((spine or children or [None])[0])
    return tuple(out)


def figure(character, points, basis, edges):
    joints = character["joints"]
    index = {j["name"]: i for i, j in enumerate(joints)}
    parents = tuple(None if j["parent"] is None else index[j["parent"]] for j in joints)
    rest = np.array([j["rest"] for j in joints], float)
    rest = rest - rest[0]
    ends = [p if p is not None else j for j, p in enumerate(parents)]
    local = np.einsum("tij,tki->tkj", basis, points - points[:, ends])[..., :2]
    still = rest - rest[ends]
    lengths, rest_lengths = np.linalg.norm(local, axis=2), np.linalg.norm(still, axis=1)
    angles = np.arctan2(local[..., 1], local[..., 0]) - np.arctan2(still[:, 1], still[:, 0])
    angles[:, rest_lengths < 1e-9] = 0.
    for start, end in zip(edges, edges[1:]):
        # A bone of no length points nowhere: it keeps the angle it had.
        for t in range(start + 1, end):
            angles[t] = np.where(lengths[t] > 1e-9, angles[t], angles[t - 1])
        shot = np.unwrap(angles[start:end], axis=0)
        angles[start:end] = shot - np.round(shot[0] / (2 * np.pi)) * 2 * np.pi
    angles[:, 0] = 0.
    return Figure(parents, _primary(joints, parents), rest, points, basis, angles, lengths, rest_lengths)


def on_screen(doc, character):
    """The figure as the viewer sees it, on the plane z = 0 (formats without a camera)."""
    screen = place.screen_points(character)
    points = np.concatenate([screen, np.zeros((*screen.shape[:2], 1))], 2)
    basis = np.broadcast_to(np.eye(3), (doc["frameCount"], 3, 3))
    return figure(character, points, basis, boundaries(doc))


def in_world(doc, keys, clips, character):
    """The figure in the camera's world; doc, keys and clips come from stage()."""
    points = place.world_points(doc, character, [k.position for k in keys], [k.rotation for k in keys],
                                [k.fov_y for k in keys], linked=True)
    basis = np.tile(np.eye(3), (doc["frameCount"], 1, 1))
    for clip in clips:
        shot = doc["camera"]["shots"][clip.index]
        if place.stands_on_plane(shot):
            basis[clip.start:clip.end] = place.reference_plane(shot)[1]
        else:
            for t in range(clip.start, clip.end):
                basis[t] = geometry.matrix_from_quat(keys[t].rotation)
    return figure(character, points, basis, boundaries(doc))


# The formats that draw the head circle at its size.
DRAWS_HEAD = ("moho", "gltf", "aftereffects")
# The formats with no place for which bones are a guess: the export report lists them.
DROPS_GUESSES = ("bvh",)


def head_warning(doc):
    """What the user must be told when a head circle's size is a guess, else ""."""
    who = [f"{c['id']} ({' '.join(str(c['label']).split())})"
           for c in doc["characters"] if "headCenter" in c and "headRadius" not in c]
    if not who:
        return ""
    return (f"The head size of {', '.join(who)} is only an estimate from the torso and may be far off: "
            "the data has no measured head size. Export again from the job to get the measured one.")


def head_in_world(doc, keys, clips, person):
    """(centre (T, 3), radius (T,)) of the head circle in the camera's world, or None."""
    if "headCenter" not in person:
        return None
    centre = np.asarray(person["headCenter"], float)
    radius = person.get("headRadius")
    if radius is None:                  # an older document: the usual head of that torso
        joined = head_point.with_joint(person)["positions"]
        radius = np.linalg.norm(np.subtract(joined[head_point.TOP], joined[head_point.BONE]), axis=1)
    rim = centre + np.stack([radius, np.zeros(len(centre))], 1)
    pair = {**person, "joints": [{"name": "centre"}, {"name": "rim"}],
            "positions": {"centre": centre, "rim": rim}}
    points = place.world_points(doc, pair, [k.position for k in keys], [k.rotation for k in keys],
                                [k.fov_y for k in keys], linked=True)
    return points[:, 0], np.linalg.norm(points[:, 1] - points[:, 0], axis=1)


def plane_rotations(basis, angles):
    """(T, 3, 3): from rest (in the xy plane) turned by `angles`, then laid into the plane of `basis`."""
    c, s = np.cos(angles), np.sin(angles)
    turn = np.tile(np.eye(3), (len(angles), 1, 1))
    turn[:, 0, 0], turn[:, 0, 1], turn[:, 1, 0], turn[:, 1, 1] = c, -s, s, c
    return basis @ turn
