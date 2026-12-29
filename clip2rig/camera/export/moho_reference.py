"""Something to look at when the project opens: per shot, a grid on the z = 0
plane, the first view's frame, and the shot's sparse 3D points as small marks at
their real depth. Each shot's group is visible only during that shot.
"""

import math
from copy import deepcopy
from uuid import uuid4

import numpy as np

from clip2rig.camera import geometry
from clip2rig.camera.export import common
from clip2rig.export import moho_vector

POINTS_CAP = 40
# Grid: half a half-frame between lines, never wider than this from the origin.
SPACING = .5
EXTENT_LIMIT = 10.
LINE_HALF = .003
MARK_RADIUS = .015
GRID_COLOUR = {"r": .55, "g": .6, "b": .7, "a": .6}
FRAME_COLOUR = {"r": .95, "g": .6, "b": .2, "a": 1.}
POINT_COLOUR = {"r": .2, "g": .65, "b": .9, "a": 1.}


def comb(low, high, positions, vertical):
    """All parallel grid lines as one closed outline: a spine along the low edge
    with one tooth per line. One shape per layer is the mesh layout this repo
    already ships to Moho, so the grid needs nothing new from the file format."""
    along, across = (1, 0) if vertical else (0, 1)
    base, top = low[along] - LINE_HALF, high[along]
    outline = [(positions[0] - LINE_HALF, base)]
    for number, at in enumerate(positions):
        if number:
            outline.append((at - LINE_HALF, base + 2 * LINE_HALF))
        outline += [(at - LINE_HALF, top), (at + LINE_HALF, top)]
        if number < len(positions) - 1:
            outline.append((at + LINE_HALF, base + 2 * LINE_HALF))
    outline.append((positions[-1] + LINE_HALF, base))
    return [((u, v) if vertical else (v, u), 0.) for u, v in outline]


def first_view(aspect):
    """The first frame's picture edge: a ring, cut open at one corner."""
    t = LINE_HALF * 3
    outer = [(-aspect - t, -1 - t), (aspect + t, -1 - t), (aspect + t, 1 + t), (-aspect - t, 1 + t)]
    inner = [(-aspect + t, -1 + t), (-aspect + t, 1 - t), (aspect - t, 1 - t), (aspect - t, -1 + t)]
    return [(p, 0.) for p in (*outer, outer[0], inner[0], *inner[1:], inner[0])]


def footprint(cameras, aspect):
    """Bounding box on z = 0 of everything the camera sees, plus the first view."""
    seen = [(-aspect, -1.), (aspect, 1.)]
    for key in cameras:
        matrix = geometry.matrix_from_quat(key.rotation)
        distance = geometry.distance_for(key.fov_y)
        for x, y in ((-aspect, -1), (-aspect, 1), (aspect, -1), (aspect, 1)):
            ray = matrix @ (x, y, -distance)
            if ray[2] < -1e-6:
                t = -key.position[2] / ray[2]
                seen.append((key.position[0] + ray[0] * t, key.position[1] + ray[1] * t))
    seen = np.clip(seen, -EXTENT_LIMIT, EXTENT_LIMIT)
    low = np.floor(seen.min(0) / SPACING) * SPACING
    high = np.ceil(seen.max(0) / SPACING) * SPACING
    return low, high


def grid_layers(prototype, cameras, aspect):
    low, high = footprint(cameras, aspect)
    lines = [np.arange(low[i], high[i] + SPACING / 2, SPACING).tolist() for i in (0, 1)]
    return [_mesh_layer(prototype, "Grid z=0 |", comb(low, high, lines[0], True), GRID_COLOUR),
            _mesh_layer(prototype, "Grid z=0 -", comb(low, high, lines[1], False), GRID_COLOUR),
            _mesh_layer(prototype, "First view", first_view(aspect), FRAME_COLOUR)]


def _mesh_layer(prototype, name, outline, colour, translation=None):
    layer = moho_vector.vector_layer(prototype, name, -1, outline, colour)
    layer["mesh"]["shapes"][0]["has_outline"] = False
    layer["uuid"] = str(uuid4()).upper()
    if translation is not None:
        layer["transforms"]["translation"] = moho_vector.static("Vec3", dict(zip("xyz", translation)))
    return layer


def point_layers(prototype, clip, first, cap):
    """One layer per point, because a Moho layer has one depth. Marks grow with
    distance so they look alike on the shot's first frame."""
    layers = []
    for number, point in enumerate(common.spread(clip.points, cap), 1):
        depth = math.dist(point, first.position) / (math.hypot(*first.position) or 1.)
        r = MARK_RADIUS * max(depth, .1)
        diamond = [((r, 0.), 0.), ((0., r), 0.), ((-r, 0.), 0.), ((0., -r), 0.)]
        layers.append(_mesh_layer(prototype, f"Point {number}", diamond, POINT_COLOUR,
                                  [float(v) for v in point]))
    return layers


def group_layer(prototype, name, children):
    layer = {k: deepcopy(v) for k, v in prototype.items() if k not in ("skeleton", "grandpa_bone")}
    layer.update(type="GroupLayer", name=name, uuid=str(uuid4()).upper(), layers=children,
                 actions=[], parent_bone=-1, visible=True, shown_in_timeline=True,
                 layer_user_comments="", layer_user_tags="")
    if "physics" in layer:
        layer["physics"]["enabled"] = False
    return layer


def visibility(clip, is_first):
    """Step keys: on from the shot's first Moho frame, off after its last."""
    frames = [0, clip.start + 1, clip.end + 1]
    interp = {"im": 3, "v1": .1, "v2": .5, "in": 1, "h": 0, "s": False, "t": 0}
    return {"type": "Bool", "ref": False, "mute": False, "when": frames,
            "val": [is_first, True, False], "interp": [dict(interp) for _ in frames]}


def reference_layer(prototype, cameras, clips, aspect, cap):
    groups = []
    for number, clip in enumerate(clips):
        shown = cameras[clip.start:clip.end]
        children = grid_layers(prototype, shown, aspect)
        children += point_layers(prototype, clip, shown[0], cap)
        group = group_layer(prototype, clip.label, children)
        group["layer_effects"]["visibility"] = visibility(clip, number == 0)
        groups.append(group)
    return group_layer(prototype, "Camera reference (delete if unwanted)", groups)
