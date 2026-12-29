"""The pictures of one product: one frame that shows its people with their rig,
and a sheet of frames spread over the clip. Both are drawn as the comparison film
draws its first panel (tools/scene_film_draw), so they show what an export holds.

  poster.jpg   the frame that shows the most people, whole and measured
  sheet.jpg    COLUMNS x ROWS frames in order of time, each with its number

They are made once for a document and kept; a request only sends the file.
"""

import cv2
import numpy as np

from clip2rig import atomic
from clip2rig.tracking.pose_reading import decode_frames
from tools import scene_film_view as view
from tools.scene_film_draw import COLOURS

COLUMNS, ROWS = 4, 3
POSTER_WIDTH, TILE_WIDTH = 960, 480
# Bump when a picture is drawn another way.
VERSION = "pictures-v3"
# A frame this close to a cut may hold a cross-fade or motion blur.
CUT_SECONDS = .25
# Of the best frames, this many are decoded; the one with the most detail is kept.
CANDIDATES = 5
QUALITY = 82


def scores(scene):
    """How well each frame shows the people: each one counts by how much of the
    figure is inside the picture, measured and large."""
    width, height = scene.doc["width"], scene.doc["height"]
    total = np.zeros(scene.count)
    for person in scene.people:
        points = person.screen * [height / 2, -height / 2] + [width / 2, height / 2]
        drawn = np.array([parent >= 0 for parent in person.parents])
        points, guessed = points[:, drawn], person.guessed[:, drawn]
        with np.errstate(invalid="ignore"):
            inside = ((points >= 0) & (points < [width, height])).all(2)
            tall = np.clip(np.ptp(points[..., 1], axis=1) / height, 0, 1)
        # The root of the height: a figure twice as tall is better, not twice as good.
        found = (inside & ~guessed).mean(1) * np.sqrt(tall)
        total += np.where(person.shown, np.nan_to_num(found), 0)
    margin = max(1, round(scene.fps * CUT_SECONDS))
    for cut in (0, *scene.doc["cuts"], scene.count):
        total[max(0, cut - margin):cut + margin] *= .5
    return total


def candidates(score, fps):
    """The best frames, a second or more apart, best first."""
    left, found = np.asarray(score, float).copy(), []
    apart = max(1, round(fps))
    while len(found) < CANDIDATES and left.max(initial=0) > 0:
        best = int(left.argmax())
        found.append(best)
        left[max(0, best - apart):best + apart + 1] = 0
    return found


def spread(count, wanted=COLUMNS * ROWS):
    """Frame numbers in the middle of equal parts of the clip."""
    return sorted({int((i + .5) * count / wanted) for i in range(wanted)})


def pictures_at(video, indices):
    """{frame number: picture} of the frames that can be read."""
    capture = cv2.VideoCapture(str(video))
    try:
        wanted = set(indices)
        return {index: frame.copy() for index, frame in decode_frames(capture, video, sorted(wanted)) if index in wanted}
    finally:
        capture.release()


def drawn(picture, scene, t, width):
    """The frame at this width with everybody who is shown in it."""
    height = max(2, round(picture.shape[0] * width / picture.shape[1]))
    image = cv2.resize(picture, (width, height), interpolation=cv2.INTER_AREA)
    thick = max(2, round(height / 135))
    for number, person in enumerate(scene.people if scene else ()):
        if not person.shown[t]:
            continue
        points = person.screen[t] * [height / 2, -height / 2] + [width / 2, height / 2]
        head = (np.linalg.norm(points[person.head] - points[person.neck]) * .25 if person.top is None
                else np.linalg.norm(points[person.top] - points[person.head]))
        view.figure(image, person, points, COLOURS[number % len(COLOURS)], thick, head, t)
    return image


def _detail(picture):
    """Contrast of a small copy: low for black, faded and blurred frames."""
    small = cv2.cvtColor(cv2.resize(picture, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(small, cv2.CV_64F).std())


def _best(score, frames, found):
    """The shown frame: as good as the best one, and with the most detail of those."""
    readable = [t for t in frames if t in found]
    if not readable:
        return None
    top = max(score[t] for t in readable)
    return max(readable, key=lambda t: (score[t] / top if top else 1.) * _detail(found[t]) ** .5)


def _label(tile, t, fps):
    text = f"{t + 1}  {int(t / fps) // 60:02d}:{t / fps % 60:04.1f}"
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .5, 1)
    cv2.rectangle(tile, (0, tile.shape[0] - h - 12), (w + 14, tile.shape[0]), (20, 16, 14), -1)
    cv2.putText(tile, text, (7, tile.shape[0] - 7), cv2.FONT_HERSHEY_SIMPLEX, .5, (240, 240, 240), 1, cv2.LINE_AA)


def _write(path, image):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, QUALITY, cv2.IMWRITE_JPEG_PROGRESSIVE, 1])
    if not ok:
        raise ValueError(f"Could not write {path.name}.")
    atomic.write_bytes(path, data.tobytes())


def make(video, media, scene, folder):
    """Write poster.jpg and sheet.jpg into folder. scene: a tools.scene_film_world
    Scene, or None for a video without a rig. Returns {"frame", "tile", "frames"}."""
    count, fps = int(media["frameCount"]), float(media["fps"])
    score = scores(scene) if scene and scene.people else np.zeros(count)
    best = candidates(score, fps) or [count // 2]
    rows = spread(count)
    found = pictures_at(video, {*best, *rows})
    shown = _best(score, best, found)
    if shown is None:
        raise ValueError("Could not read any frame of the video.")
    _write(folder / "poster.jpg", drawn(found[shown], scene, shown, min(POSTER_WIDTH, media["width"])))
    tiles = [drawn(found[t], scene, t, TILE_WIDTH) for t in rows if t in found]
    for tile, t in zip(tiles, (t for t in rows if t in found)):
        _label(tile, t, fps)
    blank = np.full_like(tiles[0], 24)
    tiles += [blank] * (COLUMNS * ROWS - len(tiles))
    _write(folder / "sheet.jpg", np.vstack([np.hstack(tiles[r * COLUMNS:(r + 1) * COLUMNS]) for r in range(ROWS)]))
    return {"frame": shown, "tile": [TILE_WIDTH, tiles[0].shape[0]], "frames": [t for t in rows if t in found]}
