"""3D drawing of the comparison film: the floor and the view from outside."""

import cv2
import numpy as np

from tools import scene_film_look as look

FOV = 38.
NEAR = .05


def project(points, camera, width, height):
    position, rotation, fov = camera
    local = (points - position) @ rotation
    depth = -local[..., 2]
    k = height / 2 / np.tan(np.radians(fov) / 2)
    safe = np.maximum(depth, 1e-6)
    return np.stack([width / 2 + k * local[..., 0] / safe, height / 2 - k * local[..., 1] / safe], -1), depth


def lines3(image, ends, camera, colour, thickness=1):
    """World segments (n x 2 x 3), cut at the near plane, projected and drawn in one go."""
    position, rotation, _fov = camera
    depth = -((ends - position) @ rotation)[..., 2]
    ahead = (depth >= NEAR).any(1)
    ends, depth = ends[ahead], depth[ahead]
    cut = ends.copy()
    for end, other in ((0, 1), (1, 0)):
        behind = depth[:, end] < NEAR
        za, zb = depth[behind, end], depth[behind, other]
        a, b = ends[behind, end], ends[behind, other]
        cut[behind, end] = a + (b - a) * ((NEAR - za) / (zb - za))[:, None]
    points, _ = project(cut, camera, image.shape[1], image.shape[0])
    points = points[np.abs(points).max((1, 2)) <= 2e4]
    if len(points):
        cv2.polylines(image, list(points.astype(np.int32)), False, colour, thickness, cv2.LINE_AA)


def line3(image, a, b, camera, colour, thickness=1):
    """One world segment, cut at the near plane."""
    lines3(image, np.array([[a, b]]), camera, colour, thickness)


def _axes(up):
    a = np.cross(up, [0, 0, 1.])
    a = a / np.linalg.norm(a) if np.linalg.norm(a) > 1e-6 else np.array([1., 0, 0])
    return a, np.cross(a, up)


def floor_grid(image, camera, centre, up, height, step, colour, lines=14):
    a, b = _axes(up)
    origin = centre - up * (centre @ up - height)
    across = np.arange(-lines, lines + 1)[:, None, None, None] * step      # which line
    along = (np.arange(-lines, lines, 2)[:, None] + [0, 2]) * step          # its pieces
    p, q = np.array([a, b])[:, None, None], np.array([b, a])[:, None, None]
    ends = origin + p * across[:, None] + q * along[..., None]
    lines3(image, ends.reshape(-1, 2, 3), camera, colour)


def stage(scene, shot):
    """A fixed outside camera that sees the people of the shot and the whole camera path."""
    span, up = slice(shot["start"], shot["end"]), scene.up(shot)
    body, path = scene.body(shot), scene.position[span]
    see = [p.world[span][p.shown[span]].reshape(-1, 3) for p in scene.people if p.shown[span].any()]
    if see:
        see = np.concatenate(see)
        # only wild jumps are left out: a person who walks away must stay in view
        low, high = np.percentile(see, .5, axis=0), np.percentile(see, 99.5, axis=0)
        see = see[::max(1, len(see) // 4000)]
        see = see[((see >= low) & (see <= high)).all(1)]
    else:       # nobody: look at what the camera looks at
        see = path - scene.rotation[span][:, :, 2] * body
    see = np.concatenate([see, path, path + up * body * .35])
    view = -scene.rotation[span][:, :, 2].mean(0)
    view -= up * (view @ up)
    view = view / np.linalg.norm(view) if np.linalg.norm(view) > 1e-6 else _axes(up)[1]
    side = np.cross(view, up)
    best = None
    for sign in (1, -1):
        d = -view * .75 + side * sign * .8 + up * .55
        d /= np.linalg.norm(d)
        x = np.cross(up, d)
        x /= np.linalg.norm(x)
        rotation = np.stack([x, np.cross(d, x), d], 1)
        middle, distance = (see.min(0) + see.max(0)) / 2, body * 1.5
        for _ in range(400):
            seen, depth = project(see, (middle + d * distance, rotation, FOV), 1280, 540)
            if depth.min() > .05 * body:
                off = (seen.min(0) + seen.max(0)) / 2 - [640, 285]
                k = distance * np.tan(np.radians(FOV / 2)) / 270
                middle = middle + rotation[:, 0] * off[0] * k * .5 - rotation[:, 1] * off[1] * k * .5
                if (np.ptp(seen, axis=0) < [1080, 400]).all() and np.abs(off).max() < 6:
                    break
            if depth.min() <= .05 * body or (np.ptp(seen, axis=0) >= [1080, 400]).any():
                distance *= 1.03
        if best is None or distance < best[0]:
            best = distance, (middle + d * distance, rotation, FOV), middle
    return best[1], best[2]


# The sides of a body are told apart by lightness, which survives a small picture
# and every kind of colour blindness.
LIGHT, DARK = .45, .45      # share of white mixed into the left, of the colour kept on the right


def shade(colour, side):
    """The colour of one side ("L" light, "R" dark) of a person drawn in `colour`."""
    if side == "L":
        return tuple(round(v + (255 - v) * LIGHT) for v in colour)
    if side == "R":
        return tuple(round(v * DARK) for v in colour)
    return tuple(colour)


def figure(image, person, points, colour, thickness, head, t):
    """A stick figure from screen points, outlined so that it shows on any
    background. The left side is a light shade of the person's colour, the right
    side a dark one; the head is a ring with a mark in its middle, so it hides no
    limb. What is a guess in video frame t is drawn as scene_film_look says."""
    strokes, joints = [], {}
    for joint, parent in enumerate(person.parents):
        if parent < 0:
            continue
        ends = points[[parent, joint]]
        if np.abs(ends).max() > 5000:
            continue
        side = person.side[joint]
        pieces, hollow = ([tuple(ends)], False) if not person.guessed[t, joint] else look.line(
            *ends, thickness, look.margin(thickness))
        strokes.append((pieces, shade(colour, side), side == "R", hollow))
        for end in (parent, joint):
            joints[end] = bool(person.guessed[t, end])
    centre = None
    if np.abs(points[person.head]).max() < 5000:
        centre, size = points[person.head], max(2., float(head))
        pieces, hollow = (look.ring(centre, size, thickness) if person.guessed[t, person.head]
                          else (_circle(centre, size), False))
        strokes.append((pieces, colour, False, hollow))
    look.paint(image, strokes, thickness)
    for joint, guessed in joints.items():
        if joint != person.head:
            side = person.side[joint]
            fill = shade(colour, side) if side else colour if guessed else look.RIMS[1]
            _joint(image, points[joint], thickness, fill, side == "R", guessed)
    if centre is not None:
        _joint(image, centre, thickness, colour, False, bool(person.guessed[t, person.head]))


def _joint(image, at, thickness, colour, dark, guessed):
    if np.abs(at).max() > 5000:
        return
    if guessed:
        return look.joint(image, at, thickness, colour, dark)
    centre, radius = tuple(int(v) for v in at), max(2, round(thickness * .6))
    cv2.circle(image, centre, radius + 1, look.RIMS[dark], -1, cv2.LINE_AA)
    cv2.circle(image, centre, radius, colour, -1, cv2.LINE_AA)


def _circle(centre, radius):
    """The head circle as short chords."""
    angles = np.linspace(0, 2 * np.pi, 49)
    chain = centre + radius * np.column_stack([np.cos(angles), np.sin(angles)])
    return list(zip(chain, chain[1:]))


def _camera_shape(image, scene, t, camera, body):
    """The solved camera: a pyramid that opens as the lens does."""
    d = body * .55
    h = np.tan(np.radians(scene.fov[t]) / 2) * d
    w = h * scene.doc["width"] / scene.doc["height"]
    centre, rotation = scene.position[t], scene.rotation[t]
    corner = [centre + rotation @ np.array([x * w, y * h, -d]) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    colour = (90, 90, 255) if scene.valid[t] else (130, 130, 150)
    for i in range(4):
        line3(image, centre, corner[i], camera, colour, 2)
        line3(image, corner[i], corner[(i + 1) % 4], camera, colour, 2)
    tip = centre + rotation @ np.array([0, h * 1.5, -d])
    line3(image, corner[2], tip, camera, colour, 2)
    line3(image, corner[3], tip, camera, colour, 2)


def outside(image, scene, shot, t, staged, colours):
    """Draw the set from outside into a 1280 x 540 image."""
    camera, centre = staged
    up, floor, body = scene.up(shot), scene.floor(shot), scene.body(shot)
    floor_grid(image, camera, centre, up, floor, body * .5, (78, 68, 60))
    path, depth = project(scene.position[shot["start"]:shot["end"]], camera, 1280, 540)
    k = t - shot["start"]
    if depth.min() > NEAR:
        cv2.polylines(image, [path.astype(int)], False, (95, 85, 110), 1, cv2.LINE_AA)
        cv2.polylines(image, [path[:k + 1].astype(int)], False, (90, 90, 255), 2, cv2.LINE_AA)
    order = sorted((i for i, p in enumerate(scene.people) if p.shown[t]),
                   key=lambda i: -np.linalg.norm(scene.people[i].world[t].mean(0) - camera[0]))
    for i in order:
        person, colour = scene.people[i], colours[i % len(colours)]
        foot = person.world[t][0]
        foot = foot - up * (foot @ up - floor)
        a, b = _axes(up)
        ring = np.array([foot + (a * np.cos(q) + b * np.sin(q)) * body * .16 for q in np.linspace(0, 6.2832, 24)])
        points, depth = project(ring, camera, 1280, 540)
        if depth.min() > NEAR:
            cv2.fillPoly(image, [points.astype(int)], tuple(int(v * .35) for v in colour), cv2.LINE_AA)
        points, depth = project(person.world[t], camera, 1280, 540)
        if depth.min() > NEAR:
            size = 540 * body / depth.mean()
            figure(image, person, points, colour, max(2, int(size * .028)), size * .075, t)
    _camera_shape(image, scene, t, camera, body)
