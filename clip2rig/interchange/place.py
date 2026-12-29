"""Characters in the world of the camera.

A document stores joints as seen on screen. A tool with a camera needs them in
the world, or the camera move would be applied twice. Every world position
returned here projects back onto the joint's screen position exactly.
"""

import numpy as np

from clip2rig.camera import geometry
from clip2rig.camera.export import common as camera_common

HIDE_SECONDS = .5       # a shorter absence is a tracking gap; hiding it would flicker
# A frame whose body belongs to another member of the scene (tracking/ownership).
HELD = "heldByOther"
# Frames of an absence that a rebuilt figure next to it made short: it was not
# shown before and stays so (motion.cut_off).
ABSENT = "keptAbsent"
# 2D shots are explained by one plane, so characters stand on it (reference_plane).
FLAT = ("planar", "static")


def screen_points(character):
    """(T, J, 2) in the order of character["joints"]."""
    return np.stack([np.asarray(character["positions"][j["name"]], float) for j in character["joints"]], 1)


def visible(doc, character):
    """(T,) whether the figure is drawn: the one answer for web, film and exports.
    False while it is absent for long, and wherever its body is another member's,
    however short: drawing it there would put a second skeleton on that member.
    character: {"present": [...], "heldByOther": [frame, ...] or nothing}."""
    shown = np.asarray(character["present"], bool).copy()
    edges = np.flatnonzero(np.diff(np.r_[True, shown, True].astype(int)))
    for start, end in zip(edges[::2], edges[1::2]):
        shown[start:end] = end - start < HIDE_SECONDS * doc["fps"]
    shown[[*character.get(HELD, ()), *character.get(ABSENT, ())]] = False
    return shown


def held(doc, character):
    """(T,) absent but still drawn: the short gap over which the pose is kept as a
    help ("held"). Every export says which frames these are."""
    return visible(doc, character) & ~np.asarray(character["present"], bool)


def visible_frames(data):
    """visible, for the served motion of one job: {"fps", "frames": [...]}."""
    frames = data["frames"]
    marked = {key: [t for t, frame in enumerate(frames) if frame.get(key)] for key in (HELD, ABSENT)}
    return visible(data, {"present": [bool(f.get("available", True)) for f in frames], **marked})


def reference_plane(shot):
    """(point, rotation) of a shot's plane z = 0 in the world the cameras are in:
    a shot linked into the shared world takes its plane with it."""
    link = shot.get("world")
    if not link:
        return np.zeros(3), np.eye(3)
    return np.asarray(link["position"], float), geometry.matrix_from_quat(link["rotation"])


def stands_on_plane(shot):
    """Whether a shot's figures are on its plane z = 0. A shot without a measured
    camera is seen by another shot's, which that plane may be behind: its figures
    are placed in front of the camera instead."""
    return shot["kind"] in FLAT and bool(shot["frames"])


def _on_reference_plane(rays, position, rotation, plane_of):
    point, plane = reference_plane(plane_of)
    world, normal = rays @ rotation.T, plane[:, 2]
    return position + world * ((point - position) @ normal / (world @ normal))[:, None]


def _depths(scale, present, fov_y):
    """Distance per frame of a flat figure that keeps its real size: what grows
    on screen beyond the zoom has come nearer. Its typical distance is that of
    the reference plane, since one lens cannot tell how large a person is."""
    tangent = np.tan(np.radians(fov_y) / 2)
    size = scale * tangent
    typical = np.median(size[present] if present.any() else size)
    return typical / size / tangent[0]


def world_points(doc, character, positions, rotations, fov_y, linked=False):
    """(T, J, 3) for one finite camera per frame (blank shots hold the last one).
    linked: the cameras are in the world all shots share (camera.export timeline),
    not each in its shot's own space as camera.json stores them."""
    screen, out = screen_points(character), np.zeros((doc["frameCount"], len(character["joints"]), 3))
    positions, fov_y = np.asarray(positions, float), np.asarray(fov_y, float)
    scale, present = np.asarray(character["scale"], float), np.asarray(character["present"], bool)
    shots = doc["camera"]["shots"]
    # World units per unit of the shot whose camera is in use: depths grow with it.
    size = next(((s.get("world") or {}).get("scale", 1.) for s in shots if s["frames"]), 1.)
    for shot in shots:
        span = slice(shot["start"], shot["end"])
        if shot["frames"]:
            size = (shot.get("world") or {}).get("scale", 1.)
        depths = _depths(scale[span], present[span], fov_y[span]) * (size if linked else 1.)
        for t, depth in zip(range(shot["start"], shot["end"]), depths):
            tangent = np.tan(np.radians(fov_y[t]) / 2)
            rays = np.c_[screen[t] * tangent, -np.ones(len(screen[t]))]
            rotation = geometry.matrix_from_quat(rotations[t])
            out[t] = (_on_reference_plane(rays, positions[t], rotation, shot if linked else {}) if stands_on_plane(shot)
                      else positions[t] + (rays * depth) @ rotation.T)
    return out
