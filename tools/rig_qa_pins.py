"""Make camera drift visible in still pictures.

A few background points of the solved camera are pinned to the picture at the
first frame of a finding and projected through the camera in the frames after it.
Crosses that stay on the same spot of the background mean the camera is right;
crosses that slide off it are drift. The circle is where the picture's own point
went (optical flow), a second witness that may be lost in motion blur.
"""

from pathlib import Path

import cv2
import numpy as np

from clip2rig import focus
from clip2rig.camera import geometry
from tools.rig_qa_common import frame_label
from tools.rig_qa_scene import OVERLAY_CELL

PINS, FRAMES, TILE, ZOOM_HALF, ZOOM_TILE, MARGIN = 4, 6, 640, 40, 240, .08
BODY_MARGIN = .15          # a skeleton box grows by this share to cover the body
COLOURS = [(0, 255, 255), (0, 255, 0), (255, 0, 255), (255, 200, 0)]


def window(start, end, count):
    """Frames to show, evenly over the finding."""
    end = max(end, start + FRAMES - 1)
    return sorted({int(t) for t in np.linspace(start, min(end, count - 1), FRAMES)})


def pinned(shot, wanted, size):
    """(P, T, 2) pixel positions of the shot's points in the wanted frames. An
    unmeasured frame still has the interpolated camera that gets exported."""
    frames = {f["frame"]: f for f in shot["frames"]}
    points = np.asarray(shot["points"], float).reshape(-1, 3)
    out = np.full((len(points), len(wanted), 2), np.nan)
    for k, t in enumerate(wanted):
        entry = frames.get(t)
        if entry and len(points):
            screen = geometry.project(points, entry["position"], entry["rotation"], entry["fovY"])
            out[:, k] = geometry.screen_to_pixels(screen, *size)
    return out


def candidates(shape, tracks, boxes, fixed=()):
    """Pins that stay inside the picture and start away from the people and from
    screen overlays (cells of rig_qa_scene.overlay_cells)."""
    height, width = shape
    good = []
    for i, track in enumerate(tracks):
        if not np.isfinite(track).all():
            continue
        inside = ((track > (width * MARGIN, height * MARGIN)).all(axis=1)
                  & (track < (width * (1 - MARGIN), height * (1 - MARGIN))).all(axis=1))
        x, y = track[0]
        if (int(x // OVERLAY_CELL), int(y // OVERLAY_CELL)) in fixed:
            continue
        if inside.all() and not any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in boxes):
            good.append(i)
    return good


def choose(gray, starts, lasting, limit=PINS):
    """Indices into starts: points the picture can be followed from for longest,
    then the most textured, spread out. Never by agreement with the camera."""
    strength = cv2.cornerMinEigenVal(gray, 7)
    at = np.round(starts).astype(int)
    order = sorted(range(len(starts)), key=lambda i: (lasting[i], strength[at[i, 1], at[i, 0]]), reverse=True)
    chosen = []
    for spacing in (gray.shape[1] / 8, gray.shape[1] / 30):
        for i in order:
            if len(chosen) < limit and all(np.linalg.norm(starts[i] - starts[j]) > spacing for j in chosen):
                chosen.append(i)
    return chosen


def follow(grays, points):
    """(P, T, 2) optical flow of the points over the frames, NaN once lost."""
    out = np.full((len(points), len(grays), 2), np.nan)
    now = np.asarray(points, np.float32).reshape(-1, 1, 2)
    out[:, 0] = now[:, 0]
    alive = np.ones(len(now), bool)
    for k in range(1, len(grays)):
        ahead, ok, _ = cv2.calcOpticalFlowPyrLK(grays[k - 1], grays[k], now, None, winSize=(31, 31), maxLevel=4)
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(grays[k], grays[k - 1], ahead, None, winSize=(31, 31), maxLevel=4)
        alive &= (ok.ravel() == 1) & (ok_back.ravel() == 1) & (np.linalg.norm(back - now, axis=2).ravel() < 2.)
        out[alive, k] = ahead[alive, 0]
        now = ahead
    return out


def _cross(image, point, colour, size=14):
    cv2.drawMarker(image, tuple(np.round(point).astype(int)), (0, 0, 0), cv2.MARKER_CROSS, size, 4)
    cv2.drawMarker(image, tuple(np.round(point).astype(int)), colour, cv2.MARKER_CROSS, size, 2)


def _label(image, text):
    focus.outlined(image, text, (6, 22), .65, (255, 255, 255))


def _whole(frame, k, t, camera_track, flow):
    zoom = TILE / frame.shape[1]
    tile = cv2.resize(frame, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)
    for n, (pin, seen) in enumerate(zip(camera_track, flow)):
        colour = COLOURS[n]
        cv2.polylines(tile, [np.round(pin[:k + 1] * zoom).astype(int)], False, colour, 1, cv2.LINE_AA)
        _cross(tile, pin[k] * zoom, colour)
        if np.isfinite(seen[k]).all():
            cv2.circle(tile, tuple(np.round(seen[k] * zoom).astype(int)), 7, colour, 1, cv2.LINE_AA)
    _label(tile, frame_label(t))
    return tile


def _close(frame, pin, colour, text):
    """Crop centred on the pinned spot: the background under the cross must not change."""
    shift = np.float32([[1, 0, ZOOM_HALF - pin[0]], [0, 1, ZOOM_HALF - pin[1]]])
    crop = cv2.warpAffine(frame, shift, (2 * ZOOM_HALF, 2 * ZOOM_HALF))
    tile = cv2.resize(crop, (ZOOM_TILE, ZOOM_TILE), interpolation=cv2.INTER_CUBIC)
    _cross(tile, (ZOOM_TILE / 2, ZOOM_TILE / 2), colour, 30)
    _label(tile, text)
    return tile


def draw(frames, wanted, shot, boxes, size, fixed=()):
    """(picture, gaps, every) for decoded frames; gaps is (P, T) pixels between
    the pinned spot and the picture's own point. All None when no pin fits."""
    tracks = pinned(shot, wanted, size)
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    for margin in (BODY_MARGIN, 0.):     # crowded picture: allow pins close to people
        grown = [np.r_[box[:2] - grow, box[2:] + grow] for box in boxes
                 for grow in [margin * max(box[2:] - box[:2])]]
        usable = tracks[candidates(grays[0].shape, tracks, grown, fixed)]
        if len(usable) >= PINS:
            break
    if not len(usable):
        return None, None, None
    followed = follow(grays, usable[:, 0])
    all_gaps = np.linalg.norm(followed - usable, axis=2)
    lasting = np.isfinite(all_gaps).sum(axis=1)
    chosen = choose(grays[0], usable[:, 0], lasting)
    camera_track, flow, gaps = usable[chosen], followed[chosen], all_gaps[chosen]
    # Every followable pin, not only the drawn ones: (frames seen, median gap, pins).
    seen = np.isfinite(all_gaps).sum(axis=0)
    last = int(np.flatnonzero(seen >= min(5, seen[0])).max())
    every = {"frame": wanted[last], "median_px": round(float(np.nanmedian(all_gaps[:, last])), 1),
             "pins": int(seen[last])}
    top = [_whole(f, k, t, camera_track, flow) for k, (f, t) in enumerate(zip(frames, wanted))]
    top += [np.zeros_like(top[0])] * (-len(top) % 3)
    rows = [np.hstack(top[i:i + 3]) for i in range(0, len(top), 3)]
    width = rows[0].shape[1]
    for n, pin in enumerate(camera_track):
        cells = [_close(f, pin[k], COLOURS[n], f"{frame_label(t)} " + (f"{gaps[n, k]:.0f}px" if np.isfinite(gaps[n, k]) else "?"))
                 for k, (f, t) in enumerate(zip(frames, wanted))]
        row = np.hstack(cells)
        rows.append(cv2.resize(row, (width, round(width * row.shape[0] / row.shape[1]))))
    picture = np.vstack(rows)
    text = f"all followed pins at {frame_label(every['frame'])}: median {every['median_px']}px of {every['pins']}"
    focus.outlined(picture, text, (6, 48), .65, (0, 255, 255))
    return picture, gaps, every


def strip(decode, job):
    """One drift finding -> strip_NN.jpg.
    job: (video, out, number, item, shot, boxes, size, count, overlay cells)."""
    video, out, number, item, shot, boxes, size, count, fixed = job
    wanted = window(item["start"], item["end"], count)
    frames = [frame for _t, frame in decode(video, wanted[0], wanted)]
    picture, gaps, every = draw(frames, wanted[:len(frames)], shot, boxes, size, fixed)
    if picture is None:
        return None
    path = Path(out) / f"strip_{number:02d}.jpg"
    cv2.imwrite(str(path), picture, [cv2.IMWRITE_JPEG_QUALITY, 90])
    measured = np.where(np.isfinite(gaps), gaps, np.nan)
    last = [None if not np.isfinite(row).any() else round(float(row[np.isfinite(row)][-1]), 1) for row in measured]
    return {"file": path.name, "check": item["check"], "person": item["person"], "start": item["start"],
            "end": item["end"], "pin_gap_px": last, "all_pins": every}
