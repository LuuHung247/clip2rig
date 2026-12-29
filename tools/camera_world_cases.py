"""Videos with a known shared world, for tools/camera_world.py.

A case is one video, the shots in it, a camera.json built from the truth (every
shot in its own shot space, as a perfect solver would write it) and, per shot,
the Transform from its shot space to one common space.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from clip2rig.camera import geometry, schema
from clip2rig.camera.geometry import FLIP, distance_for
from clip2rig.camera.world_place import Transform
from tools.camera_bench import BENCH, ROOT

OUT = ROOT / ".runtime" / "camera-dev" / "world"
JOB = ROOT / ".runtime" / "jobs" / "543d3f20849549cfbe4754d2160a2923" / "preview.mp4"
SIZE = (960, 540)
BASE_FOV = 40.


@dataclass
class Case:
    name: str
    video: Path
    info: dict
    spans: list              # [(start, end)] of the solved shots
    doc: dict                # camera.json from the truth
    truth: list              # Transform shot space -> common space, per span
    depth: list              # scene distance in shot units, per span


def read(path, start, count, size=None, step=1):
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    while len(frames) < count:
        ok, image = capture.read()
        if not ok:
            break
        frames.append(cv2.resize(image, size, interpolation=cv2.INTER_AREA) if size else image)
        for _ in range(step - 1):
            capture.grab()
    capture.release()
    return frames


def write(name, images, fps=24.):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.mp4"
    height, width = images[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for image in images:
        writer.write(image)
    writer.release()
    return path, {"width": width, "height": height, "fps": fps, "frameCount": len(images)}


def document(info, shots, kind):
    """camera.json from [(start, end, frames, points)]; gaps become blank shots."""
    entries, at = [], 0
    for start, end, frames, points in shots:
        if start > at:
            entries.append(schema.shot_entry(len(entries), at, start, "blank"))
        entries.append(schema.shot_entry(len(entries), start, end, kind, frames, "truth", "high", points=points))
        at = end
    if at < info["frameCount"]:
        entries.append(schema.shot_entry(len(entries), at, info["frameCount"], "blank"))
    return schema.document(info, entries)


# ---- 3D ground truth --------------------------------------------------------

def ground_truth(clip):
    """(extrinsics (T, 4, 4), fov_y (T,)) of a manifest clip."""
    data = np.load(BENCH / "groundtruth" / f"{clip}.npz")
    count = len(data["extrinsics"])
    w2c = np.tile(np.eye(4), (count, 1, 1))
    w2c[:, :3] = data["extrinsics"][:, :3]
    fov = np.array(np.broadcast_to(data["fov_y"], (count,)), float)
    valid = np.asarray(data["valid"], bool)
    for i in np.flatnonzero(~valid):       # hold the nearest measured pose
        near = np.flatnonzero(valid)[np.argmin(np.abs(np.flatnonzero(valid) - i))]
        w2c[i], fov[i] = w2c[near], fov[near]
    return w2c, fov


def _intrinsics(fov, size):
    focal = size[1] / 2 / np.tan(np.radians(fov) / 2)
    return np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1.]])


def triangulate(images, w2c, fov, at):
    """World points seen from frame `at`, triangulated with the true poses
    against the frames of the video that stand furthest from it."""
    sift = cv2.SIFT_create(3000, contrastThreshold=.01)
    size = (images[0].shape[1], images[0].shape[0])
    centres = -np.einsum("tji,tj->ti", w2c[:, :3, :3], w2c[:, :3, 3])
    first = sift.detectAndCompute(cv2.cvtColor(images[at], cv2.COLOR_BGR2GRAY), None)
    probe = np.arange(0, len(images), max(1, len(images) // 40))
    order = probe[np.argsort(-np.linalg.norm(centres[probe] - centres[at], axis=1))]
    found = []
    for other in order:
        second = sift.detectAndCompute(cv2.cvtColor(images[other], cv2.COLOR_BGR2GRAY), None)
        if second[1] is None:
            continue
        pairs = [m for m, n in cv2.BFMatcher().knnMatch(first[1], second[1], 2) if m.distance < .75 * n.distance]
        if len(pairs) < 15:
            continue
        a = np.float64([first[0][m.queryIdx].pt for m in pairs]).T
        b = np.float64([second[0][m.trainIdx].pt for m in pairs]).T
        projections = [_intrinsics(fov[i], size) @ w2c[i][:3] for i in (at, other)]
        points = cv2.triangulatePoints(*projections, a, b)
        points = (points[:3] / points[3]).T
        keep = np.ones(len(points), bool)
        for projection, pixels in zip(projections, (a, b)):
            seen = np.column_stack([points, np.ones(len(points))]) @ projection.T
            keep &= (seen[:, 2] > 0) & (np.linalg.norm(seen[:, :2] / seen[:, 2:] - pixels.T, axis=1) < 2)
        rays = [points - centres[i] for i in (at, other)]
        cosine = (rays[0] * rays[1]).sum(1) / np.linalg.norm(rays[0], axis=1) / np.linalg.norm(rays[1], axis=1)
        keep &= cosine < np.cos(np.radians(1.))
        found.extend(points[keep])
        if len(found) > 200:
            break
    return np.array(found).reshape(-1, 3)


def truth_transform(w2c0, scene_depth, frame0, depth_units):
    """Shot space -> ground truth world, from the shot's first frame: its pose
    and the true distance of the scene it looks at."""
    rotation = w2c0[:3, :3].T @ FLIP @ geometry.matrix_from_quat(frame0["rotation"]).T
    centre = -w2c0[:3, :3].T @ w2c0[:3, 3]
    scale = scene_depth / depth_units
    return Transform(scale, rotation, centre - scale * rotation @ frame0["position"])


MIN_TRUTH_POINTS = 30


def in_view(points, w2c, fov, size):
    seen = points @ (_intrinsics(fov, size) @ w2c[:3, :3]).T + _intrinsics(fov, size) @ w2c[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels = seen[:, :2] / seen[:, 2:]
    return points[(seen[:, 2] > 0) & (pixels >= 0).all(1) & (pixels < size).all(1)]


def clip_case(name, parts):
    """parts: [(clip, start, end, gap before)]; clips share one world."""
    images, w2c, fov, spans = [], [], [], []
    for clip, start, end, gap in parts:
        poses, lens = ground_truth(clip)
        frames = read(BENCH / "videos" / f"{clip}.mp4", start, end - start)
        if gap:
            images += [np.zeros_like(frames[0])] * gap
            w2c += [poses[start]] * gap
            fov += [lens[start]] * gap
        spans.append((len(images), len(images) + len(frames)))
        images += frames
        w2c += list(poses[start:start + len(frames)])
        fov += list(lens[start:start + len(frames)])
    w2c, fov = np.array(w2c), np.array(fov)
    video, info = write(name, images)
    seen = np.concatenate([np.arange(a, b) for a, b in spans])
    # one cloud for all shots, so their scene distances are measured alike
    cloud = np.concatenate([triangulate([images[i] for i in seen], w2c[seen], fov[seen], int(np.searchsorted(seen, a)))
                            for a, _ in spans])
    shots, truth, depth = [], [], []
    for a, b in spans:
        points = in_view(cloud, w2c[a], fov[a], (info["width"], info["height"]))
        if len(points) < MIN_TRUTH_POINTS:
            raise ValueError(f"{name}: too few true points to know the scene distance")
        metres = float(np.median((points @ w2c[a][:3, :3].T + w2c[a][:3, 3])[:, 2]))
        distance = distance_for(fov[a])
        positions, quats = geometry.from_opencv(w2c[a:b], fov[a], metres)
        frames = [schema.frame_entry(a + t, positions[t], quats[t], fov[a + t], planar=(0, 0, 1, 0))
                  for t in range(b - a)]
        local = ((points @ w2c[a][:3, :3].T + w2c[a][:3, 3]) @ FLIP * (distance / metres) + [0, 0, distance])
        shots.append((a, b, frames, local[::max(1, len(local) // 500)]))
        truth.append(truth_transform(w2c[a], metres, frames[0], distance))
        depth.append(distance)
    return Case(name, video, info, spans, document(info, shots, "full3d"), truth, depth)


# ---- 2D: windows into one picture -----------------------------------------

def window(picture, centre, zoom, roll):
    """2x3 matrix picture pixel -> frame pixel of a camera looking at `centre`
    (share of the picture) with `zoom` (1 = half the picture's height)."""
    height, width = picture.shape[:2]
    scale = zoom * SIZE[1] / (height / 2)
    c, s = np.cos(np.radians(roll)) * scale, np.sin(np.radians(roll)) * scale
    matrix = np.array([[c, -s, 0], [s, c, 0]])
    matrix[:, 2] = np.array(SIZE) / 2 - matrix[:, :2] @ (np.array(centre) * [width, height])
    return matrix


def similarity(matrix, source_size, target_size):
    """Screen units of the source picture -> of the target: w' = alpha w + beta."""
    def screen(size, pixel):
        x, y = geometry.pixels_to_screen(pixel, *size)
        return complex(x, y)

    def mapped(pixel):
        return screen(target_size, matrix[:, :2] @ pixel + matrix[:, 2])

    zero = np.zeros(2)
    alpha = (mapped(np.array([100., 0])) - mapped(zero)) / (screen(source_size, [100, 0]) - screen(source_size, zero))
    return alpha, mapped(zero) - alpha * screen(source_size, zero)


def planar_frames(start, matrices):
    """Frame entries of a 2D shot from its picture -> frame matrices."""
    first = np.vstack([matrices[0], [0, 0, 1]])
    frames = []
    for n, matrix in enumerate(matrices):
        relative = (np.vstack([matrix, [0, 0, 1]]) @ np.linalg.inv(first))[:2]
        alpha, beta = similarity(relative, SIZE, SIZE)
        centre = -beta / alpha
        values = (centre.real, centre.imag, abs(alpha), -np.angle(alpha))
        position, rotation, fov = geometry.planar_to_camera(*values, BASE_FOV)
        frames.append(schema.frame_entry(start + n, position, rotation, fov, planar=values))
    return frames


def picture_case(name, picture, views, count=24):
    """views: [(centre, zoom, roll, pan per shot)] one per shot."""
    images, shots, truth, spans = [], [], [], []
    height, width = picture.shape[:2]
    rng = np.random.default_rng(1)
    for centre, zoom, roll, pan in views:
        start = len(images)
        matrices = [window(picture, np.add(centre, np.multiply(pan, t / count)), zoom, roll) for t in range(count)]
        for matrix in matrices:
            image = cv2.warpAffine(picture, matrix, SIZE, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
            noise = rng.normal(0, 2, image.shape)
            images.append(np.clip(image + noise, 0, 255).astype(np.uint8))
        frames = planar_frames(start, matrices)
        shots.append((start, start + count, frames, []))
        spans.append((start, start + count))
        alpha, beta = similarity(matrices[0], (width, height), SIZE)
        back = -np.angle(alpha)
        c, s = np.cos(back), np.sin(back)
        shift = -beta / alpha
        truth.append(Transform(1 / abs(alpha), [[c, -s, 0], [s, c, 0], [0, 0, 1]], [shift.real, shift.imag, 0]))
    video, info = write(name, images)
    return Case(name, video, info, spans, document(info, shots, "planar"), truth,
                [distance_for(BASE_FOV)] * len(views))


def drawing(seed, size=(1920, 1080)):
    """A flat-colour cartoon background: outlined shapes on sky and ground."""
    rng = np.random.default_rng(seed)
    width, height = size
    picture = np.full((height, width, 3), (235, 206, 135), np.uint8)
    picture[int(height * .6):] = (90, 160, 90)
    colours = [(60, 76, 231), (50, 180, 240), (180, 105, 60), (130, 60, 150), (240, 240, 240), (70, 130, 180)]
    for _ in range(90):
        centre = rng.integers((0, height // 5), (width, height))
        colour = colours[rng.integers(len(colours))]
        kind = rng.integers(3)
        if kind == 0:
            radius = int(rng.integers(15, 80))
            cv2.circle(picture, centre.tolist(), radius, colour, -1)
            cv2.circle(picture, centre.tolist(), radius, (30, 30, 30), 4)
        else:
            corners = (centre + rng.integers(-90, 90, (3 + kind * 2, 2))).astype(np.int32)
            hull = cv2.convexHull(corners)
            cv2.fillPoly(picture, [hull], colour)
            cv2.polylines(picture, [hull], True, (30, 30, 30), 4)
    return picture


def pictures():
    """Source pictures for 2D cases: drawn film, render, nature, live action."""
    videos = BENCH / "videos"
    found = {"drawn": drawing(3)}
    for name, path, frames in (("old_drawn", videos / "clip_old_drawn.mp4", range(100, 1500, 100)),
                               ("dream", videos / "clip_elephants_dream.mp4", (100,)),
                               ("nature", videos / "clip_nikon_nature.mp4", (60,)),
                               ("gym", JOB, (1000,))):
        got = [image for n in frames for image in read(path, n, 1, (1920, 1080))]
        if got:      # the most detailed frame: a blank wall shows no place
            found[name] = max(got, key=lambda i: cv2.Laplacian(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
    return found


# (name, [(centre, zoom, roll, pan)]): known punch-ins, pan jumps and rolls
PUNCHES = {
    "punch1.3": [((.5, .5), 1., 0, (0, 0)), ((.55, .48), 1.3, 0, (0, 0))],
    "punch2": [((.5, .5), 1., 0, (.04, 0)), ((.42, .55), 2., 0, (0, 0))],
    "punch3": [((.5, .5), 1., 0, (0, 0)), ((.6, .45), 3., 0, (.02, 0))],
    "panjump": [((.36, .5), 1.4, 0, (.03, 0)), ((.62, .52), 1.4, 0, (-.03, 0))],
    "roll": [((.5, .5), 1.1, 0, (0, 0)), ((.52, .5), 1.5, 14, (0, .02))],
    "abab": [((.4, .5), 1.2, 0, (0, 0)), ((.65, .5), 2.2, 0, (0, 0)),
             ((.42, .52), 1.2, -8, (.02, 0)), ((.62, .5), 2.2, 0, (0, 0))],
}

# one short stretch of each unrelated source; sintel scenes are all different places
UNRELATED = ["sintel_alley_1", "sintel_ambush_4", "sintel_bamboo_2", "sintel_bandage_1", "sintel_cave_2",
             "sintel_market_2", "sintel_mountain_1", "sintel_shaman_3", "sintel_sleeping_1", "sintel_temple_2",
             "tum_walking_xyz", "clip_nikon_nature", "clip_old_drawn", "clip_elephants_dream"]


def negative_case(name="negatives", count=16):
    """Shots of different places one after another: nothing may link by scene."""
    stills = [read(BENCH / "videos" / f"{clip}.mp4", 0, count, SIZE) for clip in UNRELATED]
    for seed in (11, 12):      # two drawings in one style: the hard negative
        picture = drawing(seed)
        stills.append([cv2.resize(picture, SIZE)] * count)
    images, shots, spans = [], [], []
    for frames in filter(None, stills):
        start = len(images)
        images += frames
        identity = np.array([[1., 0, 0], [0, 1, 0]])
        shots.append((start, len(images), planar_frames(start, [identity] * len(frames)), []))
        spans.append((start, len(images)))
    video, info = write(name, images)
    return Case(name, video, info, spans, document(info, shots, "planar"), [], [])


def cases(group):
    """The cases of a group: gap, tum, 2d, negatives."""
    if group == "gap":
        for clip in ("sintel_alley_1", "sintel_bamboo_2", "sintel_market_2", "sintel_shaman_3",
                     "sintel_sleeping_1", "sintel_temple_2", "sintel_mountain_1", "sintel_cave_4"):
            count = len(ground_truth(clip)[0])
            for gap in (0, 10, 20):
                half = (count - gap) // 2
                if half < 8:
                    continue
                yield clip_case(f"{clip}_gap{gap}", [(clip, 0, half, 0), (clip, half + gap, count, 4)])
    elif group == "tum":
        xyz, rpy = "tum_walking_xyz", "tum_walking_rpy"
        for n, (first, second) in enumerate((
                ((xyz, 0, 60), (xyz, 300, 360)), ((xyz, 100, 160), (xyz, 600, 660)),
                ((xyz, 0, 60), (rpy, 0, 60)), ((xyz, 200, 260), (rpy, 300, 360)),
                ((rpy, 100, 160), (xyz, 450, 510)), ((rpy, 0, 60), (rpy, 500, 560)),
                ((xyz, 400, 460), (rpy, 600, 660)), ((rpy, 200, 260), (rpy, 700, 760)))):
            yield clip_case(f"tum{n}", [(*first, 0), (*second, 0)])
    elif group == "2d":
        for picture_name, picture in pictures().items():
            for name, views in PUNCHES.items():
                yield picture_case(f"{picture_name}_{name}", picture, views)
    else:
        yield negative_case()


def solved(case, solve):
    """The same video solved for real (cached): solve(video, info, spans) -> doc."""
    path = OUT / f"{case.name}.solved.json"
    if not path.is_file():
        schema.save(solve(case.video, case.info, case.doc["shots"]), path)
    return schema.load(path)
