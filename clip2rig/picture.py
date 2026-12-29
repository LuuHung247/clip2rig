"""The rectangle of a video that holds its picture, without black bars. Found once
per video and given to the person detector, the camera and the motion clean-up:
what lies in a bar is outside the picture.

A bar is black and flat, the same value all along it apart from compression
noise, with a straight edge at one place. The area is the largest any sampled
frame uses: picture seen there once keeps it, dim or not. A subtitle or a channel
mark is a few bright marks on a flat line, and does not."""

import json
import logging
from pathlib import Path

import cv2
import numpy as np

from clip2rig import atomic
from clip2rig.job_cache import PREVIEW, video_key

log = logging.getLogger(__name__)

SAMPLES = 64
DARK = 20                      # grey level: the most a bar's black may be
NOISE, SPECK = 4, .05          # a flat line: at most this share of it further than this from its black
BRIGHT, LIT_SHARE = 48, .5     # lettering: under this share of the line, much of that this bright
LETTERED = .2                  # ... namely at least this share of it
BAR_STEP = 8.                  # grey levels: a bar ends abruptly, a dim picture does not
EDGE_FRAMES = 2                # frames that show the straight edge
BAR_MOST = .4                  # of the side, on one side: an upright video in a wide frame takes a third
VERSION = 2


def _lines(grey):
    """Of a (lines, pixels) image, counted from one border: (the number of lines
    before the picture begins, the share of each line off the border's black, the
    median of each line)."""
    black = np.median(grey[0])
    median = np.median(grey, axis=1)
    if black > DARK:
        return 0, np.ones(len(grey)), median
    away = np.abs(grey.astype(np.int16) - int(black))
    off = (away > NOISE).mean(axis=1)
    bright = (away > BRIGHT).mean(axis=1)
    lettering = (off < LIT_SHARE) & (bright >= LETTERED * off)
    shown = (off > SPECK) & ~lettering
    return int(np.argmax(shown)) if shown.any() else len(grey), off, median


def _bar(greys):
    """Lines of bar before the picture, of (lines, pixels) frames."""
    size = len(greys[0])
    seen = [_lines(grey) for grey in greys]
    run = min(found[0] for found in seen)          # the largest area ever used
    if not 0 < run <= BAR_MOST * size:
        return 0
    inner, outer = min(run + 1, size - 1), run - 1
    edges = sum(off[inner] >= LIT_SHARE and median[inner] - median[outer] >= BAR_STEP
                for _run, off, median in seen)
    return run if edges >= min(EDGE_FRAMES, len(greys)) else 0


def inside(found, frame, scale=1.):
    """(the picture of a frame, what to add to boxes found in it). found: area() of
    the video, or None; scale: the frame's size as a share of the video's."""
    if found is None:
        return frame, np.zeros(4)
    x0, y0, x1, y1 = (int(round(v * scale)) for v in found)
    if (x1 - x0, y1 - y0) == (frame.shape[1], frame.shape[0]):
        return frame, np.zeros(4)
    return frame[y0:y1, x0:x1], np.array([x0, y0, x0, y0], float)


def area_of(greys):
    """(x0, y0, x1, y1), end exclusive, of grey frames spread over one video."""
    height, width = greys[0].shape
    top, bottom = _bar(greys), _bar([g[::-1] for g in greys])
    between = [g[top:height - bottom] for g in greys]
    left, right = _bar([g.T for g in between]), _bar([g.T[::-1] for g in between])
    return left, top, width - right, height - bottom


def _sampled(video, count):
    capture = cv2.VideoCapture(str(video))
    try:
        greys = []
        for index in np.unique(np.linspace(0, max(0, count - 1), SAMPLES).astype(int)):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if ok:
                greys.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        return greys
    finally:
        capture.release()


def area(video):
    """(x0, y0, x1, y1) of the video's picture, or None when it cannot be read."""
    video = Path(video)
    capture = cv2.VideoCapture(str(video))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if count <= 0:
        return None
    stored = video.parent / "cache" / f"picture-v{VERSION}-{video_key(video)}.json" if video.name == PREVIEW else None
    if stored is not None:
        try:
            x0, y0, x1, y1 = json.loads(stored.read_text(encoding="utf-8"))
            return int(x0), int(y0), int(x1), int(y1)
        except (OSError, ValueError, TypeError):
            pass
    greys = _sampled(video, count)
    if not greys:
        return None
    found = area_of(greys)
    if stored is not None:
        try:
            stored.parent.mkdir(exist_ok=True)
            atomic.write_text(stored, json.dumps(found))
        except OSError:
            log.warning("Could not keep the picture area of %s", video.parent, exc_info=True)
    return found
