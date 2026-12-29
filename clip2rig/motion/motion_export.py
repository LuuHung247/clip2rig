"""Convert cleaned video-space motion into Moho units for a bound character.

Moho artwork is bound to the setup pose on frame 0. Bone scale on later frames
is measured against that pose, so the setup must have the subject's typical
proportions and the subject must keep a stable size in Moho units. Normalising
by the whole clip's bounding box made a character that travels across the
frame shrink to a few percent of its setup size.
"""

import math

import numpy as np

from demo.export_moho import rest_pose
from clip2rig.motion.fixed_bones import symmetric

# The rest pose has a 0.44 unit torso (pelvis to neck).
TORSO_UNITS = .44
# Moho camera: zoom = base FoV / FoV, base FoV 60 degrees (MohoDoc fCameraZoom).
# The default zoom of 2.0 sees a 30 degree field, 2 units tall at depth 0.
BASE_FOV = math.pi / 3
DEFAULT_ZOOM = 2.


def _available(data):
    return np.array([frame.get("available", True) for frame in data["frames"]], dtype=bool)


def _points(data, names):
    return np.array([[(f["joints"][n]["x"], f["joints"][n]["y"]) for n in names]
                     for f in data["frames"]], dtype=float)


def _reference_torso(points, available, names):
    torso = np.linalg.norm(points[:, names.index("neck")] - points[:, names.index("pelvis")], axis=1)
    usable = available & (torso > 2)
    return float(np.median(torso[usable] if usable.any() else torso[torso > 2] if np.any(torso > 2) else [60.]))


def _stretch_poses(data, names, points, available, reference):
    unit = TORSO_UNITS / _reference_torso(reference, available, names)
    pelvis = reference[:, names.index("pelvis")]
    center = np.median(pelvis[available] if available.any() else pelvis, axis=0)
    local = (points - center) * unit
    return [{name: (float(local[i, j, 0]), float(-local[i, j, 1])) for j, name in enumerate(names)}
            for i in range(len(points))]


def _fixed_poses(data, names, points):
    """Bones keep their reference length. The root walks by the pelvis motion
    measured in body units, so a camera zoom changes neither the character's
    size nor its stride, and a shot cut never teleports it."""
    scale = np.array([frame.get("scale", 1.) for frame in data["frames"]], dtype=float)
    scale = np.where(np.isfinite(scale) & (scale > 1e-3), scale, 1.)
    lengths = data.get("referenceLengths") or {}
    torso = lengths.get("neck") or _reference_torso(points / scale[:, None, None], np.ones(len(points), bool), names)
    unit = TORSO_UNITS / torso
    hip = names.index("pelvis")
    body = (points - points[:, hip, None]) / scale[:, None, None] * unit
    steps = np.diff(points[:, hip], axis=0) / scale[1:, None] * unit
    cuts = [c for c in data.get("cuts", []) if 0 < c < len(points)]
    steps[np.array(cuts, dtype=int) - 1] = 0
    # Nothing is measured while the subject is lost, so the character waits
    # in place (the pose still eases) and walks on once tracking resumes.
    available = _available(data)
    steps[~(available[1:] & available[:-1])] = 0
    start = np.array(rest_pose()["pelvis"]) * [1, -1]
    root = start + np.vstack([[0, 0], np.cumsum(steps, axis=0)])
    world = body + root[:, None]
    return [{name: (float(world[i, j, 0]), float(-world[i, j, 1])) for j, name in enumerate(names)}
            for i in range(len(points))]


def zoom_for(scale):
    """Camera zoom that makes the depth-0 plane appear `scale` times larger."""
    fov0 = BASE_FOV / DEFAULT_ZOOM
    fov = 2 * math.atan(math.tan(fov0 / 2) / scale)
    return BASE_FOV / fov


def video_framing(data):
    """Fixed bones, with the subject's distance moved into the Moho camera.

    One Moho unit is half the frame height, matching the default camera view.
    Each frame's camera zoom reproduces the subject's on-screen size (its
    per-frame scale), and joints sit where they render over the video once
    that zoom is applied. Bone lengths stay constant: the camera, not the
    rig, gets nearer and further. Returns (poses, zooms per frame)."""
    names = list(data["frames"][0]["joints"])
    points = _points(data, names)
    scale = np.array([frame.get("scale", 1.) for frame in data["frames"]], dtype=float)
    scale = np.where(np.isfinite(scale) & (scale > 1e-3), scale, 1.)
    half = data["height"] / 2
    centre = np.array([data["width"] / 2, half])
    world = (points - centre) / half / scale[:, None, None]
    poses = [{name: (float(world[i, j, 0]), float(-world[i, j, 1])) for j, name in enumerate(names)}
             for i in range(len(points))]
    return poses, [zoom_for(value) for value in scale]


def still_joints(width, height):
    """A standing figure in the middle of the picture, for frames with nobody:
    a rig file needs a finite pose, and it must not be some other person's."""
    pose = rest_pose()
    unit = height / 8
    return {name: {"x": float(width / 2 + x * unit), "y": float(height / 2 - (y - pose["pelvis"][1]) * unit),
                   "status": "missing"} for name, (x, y) in pose.items()}


def moho_poses(data, fixed=False, reference=None):
    """reference: the data that sets the unit and the middle of the stage."""
    names = list(data["frames"][0]["joints"])
    points = _points(data, names)
    if fixed:
        return _fixed_poses(data, names, points)
    return _stretch_poses(data, names, points, _available(data), _points(reference or data, names))


def setup_pose(data, normalized):
    """Rest directions with the subject's median bone lengths, so bone scale
    stays near 1 and artwork bound on frame 0 keeps its size."""
    available = _available(data)
    statuses = [frame["joints"] for frame in data["frames"]]
    lengths = {}
    for start, end in data["bones"]:
        sizes = [math.dist(pose[start], pose[end]) for pose in normalized]
        trusted = [size for i, size in enumerate(sizes) if available[i] and size > 1e-6
                   and statuses[i][start]["status"] != "missing" and statuses[i][end]["status"] != "missing"]
        candidates = trusted or [size for size in sizes if size > 1e-6] or [1e-3]
        lengths[end] = float(np.median(candidates))
        if "lengthFactors" in data["frames"][0]:
            # Artwork is drawn at the true length; bone scale shows the factor.
            lengths[end] = float(np.median([size / data["frames"][i]["lengthFactors"][end]
                                            for i, size in enumerate(sizes) if available[i]] or candidates))
    # A limb that is often foreshortened would make the setup lopsided; bind
    # artwork to a symmetric figure and let bone scale carry the difference.
    lengths = symmetric(lengths)
    neutral = rest_pose()
    # The head bones are not in the rest pose; they stand up from the neck.
    neutral["head_center"] = (neutral["neck"][0], neutral["neck"][1] + 1.)
    neutral["head_top"] = (neutral["neck"][0], neutral["neck"][1] + 2.)
    setup = {"pelvis": neutral["pelvis"]}
    for start, end in data["bones"]:
        dx = neutral[end][0] - neutral[start][0]
        dy = neutral[end][1] - neutral[start][1]
        norm = math.hypot(dx, dy)
        setup[end] = (setup[start][0] + lengths[end] * dx / norm, setup[start][1] + lengths[end] * dy / norm)
    return setup
