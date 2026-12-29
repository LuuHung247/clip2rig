"""Which way is up, so a camera solve gets absolute angles.

GeoCalib (github.com/cvg/GeoCalib, code Apache-2.0, weights CC BY 4.0) reads the
up direction of single frames on the CPU. Each reading is turned into shot space
with the solved rotation of its frame; readings of one shot must then agree.

The network learnt from photographs. On drawn art it still answers, with
uncertainties close to the ones of photos, so `confidence` is built from how much
of the image carried a cue, not from the answer alone.
"""

from __future__ import annotations

import logging
import math
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from clip2rig import card, stop
from clip2rig.camera import room
from clip2rig.camera.geometry import FLIP, matrix_from_quat

log = logging.getLogger(__name__)

RUNTIME = Path(__file__).resolve().parents[2] / ".runtime"
SITE = RUNTIME / "camera-site"
WEIGHTS = RUNTIME / "camera-weights" / "geocalib-pinhole.tar"

MAX_SAMPLES = 5             # about 1 s of CPU each; more barely changes a median
MODEL_HEIGHT = 640          # the network reads 320 px; larger inputs only slow its upsampling
# Mean of the network's per-pixel up confidence over a frame. Measured on the clips
# of this repo: sprite games .012-.029 (median .026 or less), a real gym and room
# .03-.09. Dark or blurred 3D game frames also fall low, and then no angle is named.
EVIDENCE_NONE, EVIDENCE_FULL = .022, .040
INLIER_DEG = 8.             # readings of one still "up" scatter a few degrees
SPREAD_DEG = 15.            # beyond this mean disagreement the answer means nothing
SINGLE_FRAME = .7           # one reading cannot be cross-checked
# The network reads roll to within a degree up to about here; past it, it reads short
# (frames turned 50 degrees came out as 36 and 41) and further on it jumps by 90.
LARGE_TILT_DEG = 45.
# The second witness for the roll (roll_parting): every picture on its own, often
# enough to follow it through a shot. It is heard on frames whose up is clear only.
WITNESS_PER_SECOND = 2
WITNESS_FRAMES = (5, 40)        # fewest sure pictures that say anything, most read
WITNESS_UNSURE_DEG = 10.        # the network's own roll uncertainty
WITNESS_WINDOW = .2             # share of the readings a running median covers, three at least


@dataclass(frozen=True)
class Reading:
    """One frame: up in camera axes of geometry.py, image evidence, lens."""
    up: np.ndarray
    evidence: float
    fov_y: float            # vertical, degrees
    roll_unsure: float = 0.  # degrees, as the network rates itself


def camera_up(opencv_up):
    """GeoCalib's up vector (OpenCV axes: y down, z forward) in our camera axes."""
    up = FLIP @ np.asarray(opencv_up, float)
    return up / np.linalg.norm(up)


def view_angles(up, rotation):
    """(look, roll) degrees of a camera under an up vector given in shot space.

    look: elevation of the view direction, + looks up. roll: + is the camera
    turned counter-clockwise about its view axis (dutch angle)."""
    local = matrix_from_quat(rotation).T @ (np.asarray(up, float) / np.linalg.norm(up))
    look = math.degrees(math.asin(float(np.clip(-local[2], -1, 1))))
    return look, math.degrees(math.atan2(local[0], local[1]))


def _angles_to(ups, up):
    return np.degrees(np.arccos(np.clip(ups @ up, -1, 1)))


MIN_CONFIDENCE = .25        # below this the up vector is a guess: nothing is built on it


def trusted_up(shot):
    """The shot's unit up vector, or None when there is none worth believing."""
    estimate = shot.get("gravity")
    if not estimate or estimate.get("confidence", 0) < MIN_CONFIDENCE:
        return None
    up = np.asarray(estimate["up"], float)
    return up / np.linalg.norm(up)


def roll_conflict(readings, rotations):
    """Degrees by which the roll of the solved cameras parts from the roll each
    picture shows, one wild reading left out; None when the pictures are unreadable.
    A solver that turns perspective into roll shows up here."""
    if len(readings) < 3 or np.median([r.evidence for r in readings]) <= EVIDENCE_NONE:
        return None
    read, solved = _rolls(readings, rotations)
    apart = sorted((read - solved + 180) % 360 - 180)
    return float(min(apart[-2] - apart[0], apart[-1] - apart[1]))


def level_frames(readings, rotations):
    """Indices of the frames where neither the picture nor the solved camera is
    tilted so far that the reading of the picture cannot be believed."""
    read, solved = _rolls(readings, rotations)
    return [i for i in range(len(readings)) if max(abs(read[i]), abs(solved[i])) <= LARGE_TILT_DEG]


def _rolls(readings, rotations):
    """(roll the picture shows, roll the solved camera has) per frame, in degrees,
    both against the one up vector the frames agree on best."""
    turns = [matrix_from_quat(q) for q in rotations]
    up = np.median([m @ r.up for m, r in zip(turns, readings)], axis=0)
    up /= np.linalg.norm(up)
    return tuple(np.array([math.degrees(math.atan2(v[0], v[1])) for v in vectors])
                 for vectors in ([r.up for r in readings], [turn.T @ up for turn in turns]))


def combine_up(readings, rotations):
    """{"up", "confidence"} in shot space, or None when the frames disagree badly.

    The reading with the least weighted distance to the others picks the group,
    the group is averaged, and everything outside it still lowers confidence."""
    ups = np.array([matrix_from_quat(q) @ r.up for r, q in zip(readings, rotations)])
    weights = np.clip([r.evidence for r in readings], 1e-4, None)
    costs = [float(weights @ np.minimum(_angles_to(ups, u), 2 * SPREAD_DEG)) for u in ups]
    inside = _angles_to(ups, ups[int(np.argmin(costs))]) <= INLIER_DEG
    mean = weights[inside] @ ups[inside]
    mean /= np.linalg.norm(mean)
    off = np.minimum(_angles_to(ups, mean), 3 * SPREAD_DEG)
    spread = float(weights @ off / weights.sum())
    if spread >= SPREAD_DEG:
        return None
    evidence = float(np.median([r.evidence for r in readings]))
    strength = np.clip((evidence - EVIDENCE_NONE) / (EVIDENCE_FULL - EVIDENCE_NONE), 0, 1)
    agreement = (1 - spread / SPREAD_DEG) * (weights[inside].sum() / weights.sum())
    confidence = float(strength * agreement) * (SINGLE_FRAME if len(readings) == 1 else 1.)
    return {"up": [round(float(v), 6) for v in mean], "confidence": round(confidence, 3)}


class ReaderMissing(RuntimeError):
    """GeoCalib is not on this machine: no weights, or no package."""


@dataclass(frozen=True)
class Witness:
    """What the single pictures say of a shot's solved roll."""
    parting: float | None       # degrees the two drift apart; None when too few pictures can tell
    sure: int                   # pictures compared, of
    read: int                   # those looked at
    span: tuple | None = None   # video frames of the first and last picture compared
    whole: bool = False         # they reach from the first to the last picture of the shot


@lru_cache(maxsize=1)
def _model():
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"GeoCalib weights missing: {WEIGHTS}")
    if str(SITE) not in sys.path:
        sys.path.append(str(SITE))      # appended: the image's own packages win
    from geocalib import GeoCalib
    return GeoCalib(weights=str(WEIGHTS)).eval()


def _shrunk(image):
    """The picture at the height the model reads."""
    import cv2
    scale = MODEL_HEIGHT / image.shape[0]
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image


def _read_frames(video, frames):
    """{index in `frames`: BGR image}, only those that could be decoded, each kept
    at the model's size: a shot's pictures at full size would fill the memory."""
    import cv2
    capture = cv2.VideoCapture(str(video))
    images = {}
    try:
        for i, frame in enumerate(frames):
            stop.check()
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
            found, image = capture.read()
            if found:
                images[i] = _shrunk(image)
    finally:
        capture.release()
    return images


def _calibrate(image):
    """Reading of one BGR image of the model's size."""
    import torch
    tensor = torch.from_numpy(image[..., ::-1].copy()).permute(2, 0, 1).float() / 255
    model = _model()
    found = model.calibrate(tensor.to(next(model.parameters()).device))
    unsure = found.get("roll_uncertainty")
    return Reading(camera_up(found["gravity"].vec3d[0].cpu().numpy()),
                   float(found["up_confidence"].mean()),
                   math.degrees(float(found["camera"].vfov[0])),
                   0. if unsure is None else math.degrees(float(unsure.reshape(-1)[0])))


def _calibrate_all(images):
    """Readings of the pictures, one at a time: a called-off run stops between two."""
    found = {}
    for i, image in images.items():
        stop.check()
        found[i] = _calibrate(image)
    return found


def _readings(video, frames):
    """{index in `frames`: Reading}; empty when the model or video cannot run."""
    try:
        images = _read_frames(video, frames)
        try:
            return _on_gpu(images)
        except RuntimeError as error:      # no card
            if card.out_of_memory(error):
                raise
            if isinstance(error, card.TooBig):
                card.say("Not enough graphics memory to read the horizon: reading on the CPU, much slower.")
            log.warning("GeoCalib runs on the CPU: %s", error)
        return _calibrate_all(images)
    except (ImportError, OSError, RuntimeError) as error:
        if card.out_of_memory(error):
            raise               # the solve is made again once there is room, not without a vertical
        log.warning("GeoCalib cannot run on %s: %s", video, error)
        return {}


def _on_gpu(images):
    """10 to 30 times faster than the CPU, 0.5 GB; the card is handed back."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("no GPU")
    model = _model()
    card.wait("gravity")
    try:
        def read():
            model.to("cuda")
            return _calibrate_all(images)

        return room.when_room(read, undo=lambda: model.to("cpu"))
    finally:
        model.to("cpu")
        torch.cuda.empty_cache()


def _sample(count):
    return np.unique(np.linspace(0, count - 1, min(count, MAX_SAMPLES)).round().astype(int))


def estimate_gravity(video, info, frames, rotations):
    """Up vector of a shot from a few of its frames, or None.

    frames: video frame numbers; rotations: their camera-to-world quaternions."""
    if not len(frames) or len(frames) != len(rotations):
        return None
    picks = _sample(len(frames))
    found = _readings(video, [frames[i] for i in picks])
    if not found:
        return None
    readings, turns = [found[i] for i in sorted(found)], [rotations[picks[i]] for i in sorted(found)]
    estimate, conflict = combine_up(readings, turns), roll_conflict(readings, turns)
    if conflict is None:
        return estimate
    # readings that contradict the cameras often agree on no up vector at all
    level = level_frames(readings, turns)
    believed = roll_conflict([readings[i] for i in level], [turns[i] for i in level])
    return {**(estimate or {"up": [0., 1., 0.], "confidence": 0.}), "rollConflictDeg": round(conflict, 1),
            "rollConflictSure": believed is not None and believed > INLIER_DEG}


def _sure(reading):
    """Whether a picture shows a vertical clear enough to testify."""
    return reading.evidence > EVIDENCE_NONE and reading.roll_unsure < WITNESS_UNSURE_DEG


def _read_at(video, frames, keys, seen):
    """{key: Reading} of frames[key], reading only what `seen` does not hold yet;
    raises when the reader gives nothing."""
    wanted = [frames[k] for k in keys if frames[k] not in seen]
    found = _readings(video, wanted) if wanted else {}
    if wanted and not found:
        try:
            _model()
        except (ImportError, OSError) as error:
            raise ReaderMissing(str(error)) from error
        raise RuntimeError("GeoCalib gave no reading")
    seen.update({wanted[i]: reading for i, reading in found.items()})
    return {k: seen[frames[k]] for k in keys if frames[k] in seen}


def roll_parting(video, info, first, rotations, seen=None):
    """Witness of the degrees over which the solved roll drifts from the roll the
    single pictures show, within one shot. ReaderMissing without the model,
    RuntimeError when it cannot run.

    first: video frame of rotations[0]. One vertical is fitted to the shot, so a
    camera held tilted agrees with its pictures; only a change that the pictures
    do not show (or the other way round) counts. Nothing is corrected from this.
    seen: {video frame: Reading} kept between calls on one shot, so that a second
    camera of it costs no more pictures.

    Five pictures spread over the shot are read first, and no more when none of
    them shows a clear vertical. Otherwise 5 to 40 pictures a shot: 2.5 to 3 s each on two CPU threads, several
    times less on the card."""
    fewest, most = WITNESS_FRAMES
    count = int(np.clip(round(len(rotations) / info["fps"] * WITNESS_PER_SECOND), fewest, most))
    picks = np.unique(np.linspace(0, len(rotations) - 1, min(count, len(rotations))).round().astype(int))
    frames = [first + int(t) for t in picks]
    seen = {} if seen is None else seen
    probe = np.unique(np.linspace(0, len(picks) - 1, min(fewest, len(picks))).round().astype(int)).tolist()
    found = _read_at(video, frames, probe, seen)
    rest = [k for k in range(len(picks)) if k not in probe]
    if rest and any(_sure(reading) for reading in found.values()):
        found.update(_read_at(video, frames, rest, seen))
    else:
        rest = []
    looked = len(probe) + len(rest)
    keys = [k for k in sorted(found) if _sure(found[k])]
    if len(keys) < fewest:
        return Witness(None, len(keys), looked)
    heard = [(found[k], rotations[picks[k]]) for k in keys]
    read, solved = _rolls(*zip(*heard))
    # By what the pictures show only, which is the same for every camera of the
    # shot: a solve that flips past the limit is compared there, not let off.
    level = np.abs(read) <= LARGE_TILT_DEG
    compared = [k for k, kept in zip(keys, level) if kept]
    if len(compared) < fewest:
        return Witness(None, len(compared), looked)
    apart = (read - solved + 180) % 360 - 180
    apart = (apart - np.median(apart[level]) + 180) % 360 - 180
    # Roll loses its meaning towards straight up or down: there a small error of
    # the vertical reads as a large roll. Times cos(pitch) it is an angle again.
    apart = (apart * np.hypot(*np.array([reading.up[:2] for reading, _q in heard]).T))[level]
    # A running median drops single wild pictures, more of them in a long shot.
    window = max(3, int(len(apart) * WITNESS_WINDOW) | 1)
    middle = np.median(np.lib.stride_tricks.sliding_window_view(apart, window), axis=1)
    return Witness(float(np.ptp(middle)), len(compared), looked, (frames[compared[0]], frames[compared[-1]]),
                   compared[0] == 0 and compared[-1] == len(picks) - 1)


def looks(video, frames):
    """{video frame: Reading} of the frames whose picture shows where up is at all: a black one does not."""
    found = {frames[i]: reading for i, reading in _readings(video, list(frames)).items()}
    return {frame: reading for frame, reading in found.items() if reading.roll_unsure < WITNESS_UNSURE_DEG}


def estimate_fov(video, info, frames):
    """Vertical field of view (degrees) GeoCalib sees in each given frame, NaN
    where unreadable; None when it cannot run. A weak prior (several degrees of
    scatter on photos, meaningless on drawn art), mainly for shots that only turn."""
    found = _readings(video, list(frames))
    if not found:
        return None
    return np.array([found[i].fov_y if i in found else np.nan for i in range(len(frames))])
