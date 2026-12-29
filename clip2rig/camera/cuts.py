"""Where one shot becomes the next: cuts, dissolves, fades, wipes, slides.

TransNetV2 (Soucek and Lokoc, MIT) finds cuts and most of what mixes two
pictures. It does not see wipes and slides and is unsure about long dissolves,
so those are modelled in travel.py. A change that leads back to the same view
(flash, light, something passing the lens) or that leaves the scenery matching
is dropped (views.py): for the camera the shot goes on.
"""

from __future__ import annotations

import logging
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from clip2rig import card
from clip2rig.camera import room
from clip2rig.tracking import frame_stream

from . import continuity, travel, views

log = logging.getLogger(__name__)

SITE = Path(__file__).resolve().parents[2] / ".runtime" / "camera-site"
NET_SIZE = (48, 27)
VIEW_SIZE = (96, 54)
LOOKED_FPS = 30.                        # faster footage is looked at every second frame or so
WINDOW, STEP, MARGIN = 100, 50, 25      # frames the network reads at once, and keeps
ON = .2                                 # network output that belongs to a transition ...
PEAK = .4                               # ... which must reach this somewhere
JOIN = 3                                # frames between two runs of one transition
WEAK = .15                              # network output worth checking for a dissolve
SPIKE, SPIKE_STEP = 5., 15.             # one-frame change over the motion around it, grey levels
WASHED = .4                             # contrast left by a flash, of the frame before
SPIKE_VIEW = .35                        # no resemblance left, so not a shake or a flicker
PUNCH = 2.                              # one-frame change over the motion around it worth measuring
REPEATED = .15                          # share of repeated frames worth a second look
HOLD = 3                                # repeats of a picture that are the frame rate, not a still shot
DIP, RISE = 7., .5                      # grey deviation left in a faded picture; its growth over a few frames
NEAR_CUT = 2                            # a travelling edge ending this close to a cut is its motion
FLOW_SIZE = (160, 90)


class Unavailable(RuntimeError):
    """No network weights; the caller falls back to thumbnail differences."""


@lru_cache(maxsize=1)
def network():
    if str(SITE) not in sys.path:
        sys.path.append(str(SITE))
    try:
        from transnetv2_pytorch import TransNetV2
    except ImportError as error:
        raise Unavailable("TransNetV2 is not installed (tools/camera_setup.sh).") from error

    class Net(TransNetV2):
        def _setup_deterministic_behavior(self):
            """The original changes torch settings of the whole process."""
    return Net(device="cpu")


def probabilities(frames, progress=None):
    """Per frame: chance of a transition centre, chance of being inside one. RGB (T, 27, 48, 3)."""
    import torch

    try:
        net = network()
    except Unavailable as error:
        log.warning("Shot detection without its network, dissolves and fast cuts may be missed: %s", error)
        return np.zeros(len(frames)), np.zeros(len(frames))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        if device == "cuda":
            card.wait("cuts")
        if room.solving() and device == "cuda":
            try:
                return room.when_room(lambda: _run(net, frames, device, progress), undo=lambda: net.to("cpu"))
            except card.TooBig:
                log.warning("Shot detection runs on the CPU: it does not fit the card")
                return _run(net, frames, "cpu", progress)
        return _run(net, frames, device, progress)     # a tracking run tries it all again itself
    finally:
        net.to("cpu")
        if device == "cuda":
            torch.cuda.empty_cache()


def _run(net, frames, device, progress):
    import torch

    net.to(device)
    count = len(frames)
    centre, inside = np.zeros(count), np.zeros(count)
    for start in range(0, count, STEP):
        index = np.clip(np.arange(start - MARGIN, start - MARGIN + WINDOW), 0, count - 1)
        with torch.no_grad():
            one, many = net(torch.from_numpy(frames[index][None]).to(device))
        stop = min(count, start + STEP)
        keep = slice(MARGIN, MARGIN + stop - start)
        centre[start:stop] = torch.sigmoid(one)[0, keep, 0].cpu().numpy()
        inside[start:stop] = torch.sigmoid(many["many_hot"])[0, keep, 0].cpu().numpy()
        if progress:
            progress(stop / count)
    return centre, inside


def runs(mask):
    edges = np.diff(np.r_[0, np.asarray(mask, int), 0])
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def network_runs(level):
    """Runs of network output, neighbouring pieces of one transition joined."""
    merged = []
    for a, b in runs(level >= WEAK):
        strong = level[a:b].max() >= ON
        if merged and strong and merged[-1][2] and a - merged[-1][1] < JOIN and b - merged[-1][0] > JOIN:
            merged[-1][1] = b
        else:
            merged.append([a, b, strong])
    return [(a, b) for a, b, _strong in merged]


def network_transitions(centre, inside):
    """[(run, (first mixed frame, first clean frame) or None if too weak)]. The
    network marks the last frame of the old shot at a hard cut, so a run of one
    or two frames is a cut right after it."""
    level = np.maximum(centre, inside)
    found = []
    for a, b in network_runs(level):
        span = None
        if level[a:b].max() >= PEAK:
            strong = np.flatnonzero(level[a:b] >= ON)
            c, d = a + int(strong[0]), a + int(strong[-1]) + 1
            span = (d, d) if d - c <= 2 else (c, d)
        found.append(((a, b), span))
    return found


def held(step):
    """Frames to show the network: a picture repeated a few times (animation on
    twos, low frame rate in a fast container) once, a real hold as it is."""
    keep = np.ones(len(step), bool)
    for a, b in runs(step < travel.REPEAT):
        if a and b - a <= HOLD:
            keep[a:b] = False
    return np.flatnonzero(keep)


# ---- cuts the network blurs or misses -----------------------------------------

def steps_of(greys):
    """Mean change of each frame from the one before."""
    small = [cv2.resize(g, NET_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32) for g in greys]
    return np.array([0.] + [float(np.abs(b - a).mean()) for a, b in zip(small, small[1:])])


def snap(step, cut):
    """The frame of the largest change next to the network's cut."""
    near = range(max(1, cut - 2), min(len(step), cut + 2))
    best = max(near, key=step.__getitem__)
    return best if step[best] > 1.5 * step[cut] else cut


def jumps(step, ratio):
    """Frames whose change is `ratio` times the motion around them."""
    for k in np.flatnonzero(step >= SPIKE_STEP).tolist():
        around = np.r_[step[max(1, k - 5):k], step[k + 1:k + 6]]
        around = around[around >= travel.REPEAT]
        if step[k] >= ratio * max(4., float(np.median(around)) if around.size else 0.):
            yield k


def spikes(greys, step):
    """Hard cuts seen as a sudden change into a view that stays. Amid fast motion
    the change stands out less; then most of the picture has to be another one."""
    stark = set(jumps(step, SPIKE))
    return [(k, k) for k in jumps(step, PUNCH)
            if k + views.RETURN <= len(greys) and greys[k].std() > WASHED * greys[k - 1].std()
            and not views.same_view(greys, k, k, SPIKE_VIEW)
            and (k in stark or views.same_parts(greys[k - 1], greys[k]) < views.SAME_PARTS)]


def dips(greys):
    """Fades through black or one colour, however dim or slow: the picture loses
    its contrast and another one comes out of it."""
    spread = np.array([float(g.std()) for g in greys])
    found = []
    for a, b in runs(spread < DIP):
        while a > 0 and (spread[a] <= 2 * DIP or spread[max(0, a - HOLD - 1)] > spread[a] + RISE):
            a -= 1
        while b < len(spread) and (spread[b - 1] <= 2 * DIP
                                   or spread[min(len(spread) - 1, b + HOLD)] > spread[b - 1] + RISE):
            b += 1
        if not (0 < a < b < len(spread)) or b - a < 2 * HOLD or min(spread[a], spread[b - 1]) <= 2 * DIP:
            continue
        # a fade takes time; a cut to black drops the whole contrast at once
        sudden = np.abs(np.diff(spread[a:b])).max() > .5 * max(spread[a], spread[b - 1])
        if not sudden and not views.same_view(greys, a, b) and not overlaps(a, b, found):
            found.append((a, b))
    return found


# ---- all of them together -----------------------------------------------------

def overlaps(a, b, found, gap=0):
    return any(a < d + gap and b > c - gap for c, d in found)


def from_network(greys, step, centre, inside):
    """Network transitions that change the view, with weak and rejected runs
    tried as dissolves."""
    found, doubted = [], []
    for run, span in network_transitions(centre, inside):
        if span and span[0] == span[1]:
            span = (snap(step, min(span[0], len(step) - 1)),) * 2
        if span and 0 < span[0] and span[1] < len(greys) and not views.same_view(greys, *span):
            found.append(span)
        else:
            doubted.append(run)
    kept, small = travel.distinct(greys)
    for a, b in doubted:
        span = travel.dissolve(kept, small, a, b)
        if span and not overlaps(*span, found) and not views.same_view(greys, *span):
            found.append(span)
    return found


class Source:
    """The video behind the small pictures: every stride-th frame is looked at, so
    that lengths mean about the same time at 24 and at 60 frames a second."""

    def __init__(self, video, fps, full=None, looked=()):
        self.fps = fps
        self.frames = views.Frames(video, None if full is None else len(full))
        self.looked = looked            # looked-at frames, BGR at FLOW_SIZE
        self.stride = max(1, round(fps / LOOKED_FPS))
        self.full = full                # change of every video frame from the one before

    def frame(self, k):
        """Video frame where looked-at frame k begins; a cut lies on the largest
        change since the frame looked at before."""
        if self.full is None or self.stride == 1:
            return k * self.stride
        near = range((k - 1) * self.stride + 1, min(k * self.stride + 1, len(self.full)))
        return max(near, key=self.full.__getitem__, default=k * self.stride)


def moving(source, a, b):
    """Frames a..b-1 are explained by motion alone."""
    return views.only_motion([cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                              for image in source.looked[max(0, a - 1):b + 1]])


def sliding(source, a, b):
    """Frames a..b-1 show the seam between two pictures travelling."""
    return views.travelling_seam(source.looked[a:b])


def spans(source, a, b):
    """The video frames of a looked-at span, with one clean frame on either side."""
    return a * source.stride - 1, b * source.stride + 1


def carried_on(source, a, b):
    """What stands of a gradual claim on frames a..b-1 after a look at the video
    itself: the claim, nothing (one camera moving) or a cut hidden in the move."""
    first, stop = spans(source, a, b)
    moved = continuity.camera_moved(source.frames.get((first, stop))) if a != b else None
    if moved is None:
        return [(a, b)]
    return [((first + k + source.stride - 1) // source.stride,) * 2 for k in moved]


def short_dissolves(source, greys, taken):
    """Dissolves of a few frames the network left out. It may see nothing, or too
    little, or put a cut among the mixed frames, where both sides look alike."""
    free = [w for w in travel.blends(greys) if 0 < w[3] < w[4] < len(greys) and not overlaps(*w[3:], taken, NEAR_CUT)]

    @lru_cache(maxsize=None)
    def changes(a, b):
        # the two pictures the mix was fitted on first: one moving shot is a mix of
        # its own frames, and it is by far the most frequent window turned down
        return views.view_similarity(greys[a - 1], greys[b]) < views.SAME_VIEW \
            and views.outlines_stayed(greys[a - 1], greys[b]) < views.STAYED \
            and not views.unchanged(greys, a, b) and not moving(source, a, b)
    return travel.whole_blends(free, changes)


def from_edges(source, greys, taken):
    """Wipes and slides, surest first. A span inside which the scenery was seen to
    go on also rules out every narrower reading of those frames."""
    edges = [(a, b, slides) for _score, a, b, slides in travel.edges(greys, taken)
             if 0 < a < b < len(greys) and not overlaps(a, b, taken, NEAR_CUT) and not views.unchanged(greys, a, b)]
    # a travelling seam is proof; without one a slide is just a pan, and any
    # other edge must not be explained by motion
    edges = [(a, b, sliding(source, a, b) or (not slides and not moving(source, a, b))) for a, b, slides in edges]
    source.frames.load([spans(source, a, b) for a, b, proven in edges if proven])
    found, going = [], []
    for a, b, proven in edges:
        if overlaps(a, b, found) or any(c <= a and b <= d for c, d in going):
            continue
        # then the costly look at the video itself: scenery or a camera that goes on
        kept = []
        if proven and not views.continues(source.frames, a * source.stride, b * source.stride):
            kept = carried_on(source, a, b)
        found += kept
        if not kept:
            going.append((a, b))
    return found


def on_twos(step, small, centre, inside, progress=None):
    """The network also sees the distinct pictures alone, where repeats no longer
    chop a dissolve into pieces; per frame the stronger of the two readings."""
    shown = held(step)
    if len(shown) > (1 - REPEATED) * len(step):
        return centre, inside
    at = np.searchsorted(shown, np.arange(len(step)), side="right") - 1
    again = probabilities(small[shown], progress)
    return np.maximum(centre, again[0][at]), np.maximum(inside, again[1][at])


def detect(source, greys, small, progress):
    """Transitions in looked-at frames: network, travelling edges, sudden changes."""
    step = steps_of(greys)
    centre, inside = probabilities(small, lambda share: progress(.4 + .25 * share))
    found = from_network(greys, step, *on_twos(step, small, centre, inside))
    # the network takes some fast camera moves for dissolves
    # ... and a light show for a dissolve, though most of the picture stays
    found = [(a, b) for a, b in found
             if a == b or not (moving(source, a, b) or views.same_parts(greys[a - 1], greys[b]) >= views.SAME_PARTS)]
    found += [(a, b) for a, b in dips(greys) if not overlaps(a, b, found)]
    found += short_dissolves(source, greys, found)
    source.frames.load([spans(source, a, b) for a, b in found if a != b])
    found = [kept for a, b in found for kept in carried_on(source, a, b)]
    progress(.7)
    found += from_edges(source, greys, found)
    progress(.95)
    sudden = [(a, b) for a, b in spikes(greys, step) if not overlaps(a, b, found, JOIN + 1)]
    closer = [k for k in jumps(step, PUNCH) if 2 <= k < len(greys) - 2 and not overlaps(k, k, found, JOIN + 1)]
    source.frames.load([r for a, b in sudden for r in views.ends(source.frame(a), source.frame(b))]
                       + [r for k in closer for r in views.around(source.frame(k))])
    for a, b in sudden:
        if not overlaps(a, b, found, JOIN + 1) \
                and not views.continues(source.frames, source.frame(a), source.frame(b)):
            found.append((a, b))
    for k in closer:
        if not overlaps(k, k, found, JOIN + 1) and views.punched(source.frames, source.frame(k)):
            found.append((k, k))
    return sorted(found)


def find_transitions(video, info, progress=None):
    """[(first mixed frame, first clean frame)] in order; equal numbers are a hard cut."""
    if not frame_stream.available():
        raise Unavailable("ffmpeg is needed.")
    tell = progress or (lambda _share: None)
    source = Source(video, info["fps"])
    small, greys, full, last = [], [], [], None
    store = tempfile.TemporaryFile()        # the colour frames stay on disk: gigabytes for a long video
    for index, frame in frame_stream.frames(video, 0, 0, None, size=FLOW_SIZE):
        image = cv2.resize(frame, VIEW_SIZE, interpolation=cv2.INTER_AREA)
        tiny = cv2.resize(image, NET_SIZE, interpolation=cv2.INTER_AREA)
        full.append(0. if last is None else float(cv2.absdiff(tiny, last).mean()))
        last = tiny
        if index % source.stride == 0:
            small.append(tiny[..., ::-1])
            greys.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            store.write(frame.tobytes())
        if index % 300 == 0:
            tell(.4 * index / info["frameCount"])
    if len(full) != info["frameCount"]:
        raise ValueError("Could not read all the frames of the video.")
    store.flush()
    source.full, source.frames.count = full, len(full)
    source.looked = np.memmap(store, np.uint8, "r", shape=(len(greys), FLOW_SIZE[1], FLOW_SIZE[0], 3))
    return [(source.frame(a), source.frame(a)) if a == b else (a * source.stride, b * source.stride)
            for a, b in detect(source, greys, np.stack(small), tell)]
