"""The pictures to judge a person's head size by: for each distinct size of the
head in the video one clear frame, with today's circle drawn on it."""

import numpy as np

from clip2rig import focus
from clip2rig.pose.head_mark import markable, shots as shot_numbers

# Sizes this far apart are two sizes.
DISTINCT = 1.25
CANDIDATES, MOST = 12, 8
TILE = 360
# A head of fewer pixels in radius shows too little to be judged.
SEEN_PX = 12
# A tile darker or flatter than this (8-bit levels) shows no head.
DARK, FLAT = 20, 8
ARMS = ("left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_front_paw", "right_front_paw")
COLOUR = (0, 255, 255)


def _circles(data):
    """(centre, radius, whether the frame shows the whole head clearly) per frame."""
    found = []
    for frame in data["frames"]:
        if "headRadius" not in frame or "headOffset" not in frame or not markable(frame):
            found.append(None)
            continue
        neck = frame["joints"]["neck"]
        centre = np.array([neck["x"], neck["y"]], float) + frame["headOffset"]
        radius = float(frame["headRadius"])
        inside = all(1.2 * radius <= value <= size - 1.2 * radius
                     for value, size in zip(centre, (data["width"], data["height"])))
        free = not any(np.hypot(joint["x"] - centre[0], joint["y"] - centre[1]) <= 1.6 * radius
                       for name, joint in frame["joints"].items() if name in ARMS and joint["status"] != "missing")
        found.append((centre, radius, radius >= SEEN_PX and inside and free))
    return found


def _groups(data, circles):
    """The frames of each distinct head size, the clearly seen ones where there are any."""
    shot = shot_numbers(len(data["frames"]), data.get("cuts", ()))
    by_shot = {}
    for i, circle in enumerate(circles):
        if circle:
            by_shot.setdefault(int(shot[i]), []).append(i)
    sized = sorted((float(np.median([circles[i][1] for i in frames])), frames) for frames in by_shot.values())
    groups = []
    for size, frames in sized:
        if groups and size <= DISTINCT * groups[-1][0]:
            groups[-1][1].extend(frames)
        else:
            groups.append((size, list(frames)))
    # The most seen sizes first, when there are more than a sheet holds.
    groups = sorted(groups, key=lambda group: -len(group[1]))[:MOST]
    for size, frames in sorted(groups):
        clear = [i for i in frames if circles[i][2]]
        yield sorted(clear or frames), bool(clear), size


def shots(data, video):
    """([{"frame", "radius", "centre", "clear"}], their pictures): per distinct
    size the sharpest of its stillest clear frames."""
    import cv2

    from clip2rig.tracking.pose_reading import decode_frames

    circles = _circles(data)

    def moved(i):
        near = [j for j in (i - 1, i + 1) if 0 <= j < len(circles) and circles[j]]
        return max((float(np.linalg.norm(circles[j][0] - circles[i][0])) for j in near), default=0.)

    chosen = []
    for frames, clear, size in _groups(data, circles):
        usual = [i for i in frames if abs(np.log(circles[i][1] / size)) <= np.log(DISTINCT) / 2] or frames
        chosen.append((sorted(sorted(usual, key=moved)[:CANDIDATES]), clear))
    wanted = sorted({i for frames, _clear in chosen for i in frames})
    capture = cv2.VideoCapture(str(video))
    try:
        images = dict(decode_frames(capture, video, wanted))
    finally:
        capture.release()

    def grey(i, reach):
        centre, radius, _clear = circles[i]
        return cv2.cvtColor(_crop(images[i], centre, radius * reach), cv2.COLOR_BGR2GRAY)

    def sharpness(i):
        return float(cv2.Laplacian(grey(i, 1.), cv2.CV_64F).var())

    def shows(i):
        inner = grey(i, 1 / 3)          # the circle's own square
        return inner.mean() >= DARK and inner.std() >= FLAT

    found, pictures = [], []
    for frames, clear in chosen:
        frames = [i for i in frames if i in images]
        if not frames:
            continue
        seen = [i for i in frames if shows(i)]
        best = max(seen or frames, key=sharpness)
        clear = clear and bool(seen)
        centre, radius, _clear = circles[best]
        found.append({"frame": best, "radius": round(radius, 1), "clear": clear,
                      "centre": [round(float(v), 1) for v in centre]})
        pictures.append(images[best])
    return found, pictures


def _crop(image, centre, radius):
    """A square of six radii around the head, black past the picture's border."""
    half = max(8, int(round(3 * radius)))
    x, y = (int(round(float(v))) for v in centre)
    padded = np.pad(image, ((half, half), (half, half), (0, 0)))
    x, y = (int(np.clip(v, 0, size - 1)) for v, size in ((x, image.shape[1]), (y, image.shape[0])))
    return padded[y:y + 2 * half, x:x + 2 * half]


def sheet(found, pictures):
    """One image, a tile per frame: the head enlarged, the circle and what it measures."""
    import cv2

    tiles = []
    for item, image in zip(found, pictures):
        crop = _crop(image, item["centre"], item["radius"])
        scale = TILE / crop.shape[0]
        tile = cv2.resize(crop, (TILE, TILE), interpolation=cv2.INTER_CUBIC)
        cv2.circle(tile, (TILE // 2, TILE // 2), max(1, int(round(item["radius"] * scale))), COLOUR, 1, cv2.LINE_AA)
        for text, row in ((f"frame {item['frame']}", 22), (f"radius {item['radius']:g} px", 46)):
            focus.outlined(tile, text, (8, row), .6, COLOUR)
        tiles.append(tile)
    columns = min(4, len(tiles))
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % columns)
    return np.vstack([np.hstack(tiles[k:k + columns]) for k in range(0, len(tiles), columns)])
