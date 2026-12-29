"""Compare what a reader found in a file with what the document promises."""

from dataclasses import dataclass, field

import numpy as np

from clip2rig.interchange.readback import maths

# Largest error, in pixels at 1080p, that is still rounding and not a fault.
TOLERANCE = 1.


class ReadbackError(ValueError):
    """The written file does not hold the motion of the document."""


@dataclass
class Track:
    screen: np.ndarray                  # (Q, J, 2) over the moments of the promise
    shown: np.ndarray | None = None     # (Q,); None when the format cannot hide anyone
    want: np.ndarray | None = None      # what a lossy format promises instead of the document
    guessed: np.ndarray | None = None   # (T, J) 0/1 per video frame, NaN where the file has no place for it
    kept: np.ndarray | None = None      # (T,) frames the file says are held over a short gap


@dataclass
class Found:
    people: dict = field(default_factory=dict)      # id -> Track
    cameras: dict = field(default_factory=dict)     # where it is stored -> (position, rotation, fovY)
    extra: dict = field(default_factory=dict)       # label -> (got (Q, 2), want (Q, 2), person id)
    held: dict = field(default_factory=dict)        # id -> (half before each glide, frame before) (K, J, 2)

    def head(self, person, promise, centre, radius):
        """The head circle of a file: centre (Q, 2) and radius (Q,) in screen units."""
        self.extra[f"head centre of {person.id}"] = (centre, person.head[promise.of], person.id)
        if person.radius is not None:
            self.extra[f"head size of {person.id}"] = (
                np.stack([radius, np.zeros_like(radius)], 1),
                np.stack([person.radius[promise.of], np.zeros(len(promise.of))], 1), person.id)


@dataclass(frozen=True)
class Report:
    format: str
    largest: float      # pixels at 1080p
    p95: float
    camera: float       # the same for the camera alone
    frames: int
    people: int
    seconds: float = 0.

    def text(self):
        return (f"read back: largest offset {self.largest:.3f} px, 95% under {self.p95:.3f} px, camera "
                f"{self.camera:.3f} px (at 1080p; {self.people} people, {self.frames} frames, {self.seconds:.2f} s)")


def require(condition, message):
    if not condition:
        raise ReadbackError(message)


def close(got, want, what, tolerance=1e-6):
    got, want = np.asarray(got, float), np.asarray(want, float)
    require(got.shape == want.shape, f"{what}: got {got.shape}, need {want.shape}")
    off = ~(np.abs(got - want) <= tolerance)
    if off.any():
        at = tuple(int(i) for i in np.argwhere(off)[0])
        raise ReadbackError(f"{what}: wrong at {at}: {got[at]:.6g} instead of {want[at]:.6g}")


def marked(person, spans):
    """(T, J) from {joint index: [(first frame, frame after the last)]}."""
    out = np.zeros(person.guessed.shape)
    for j, found in spans.items():
        for start, end in found:
            out[start:end, j] = 1
    return out


def _pixels(got, want):
    error = np.linalg.norm(np.asarray(got, float) - want, axis=-1) * maths.PIXELS
    return np.where(np.isfinite(error), error, np.inf)


def _worst(error, mask, at):
    """(frame, column) of the largest judged error."""
    q, j = np.unravel_index(np.argmax(np.where(mask, error, -1)), error.shape)
    return f"{at[q]:g}", j


def _people(promise, found):
    errors = [np.zeros(0)]
    for person in promise.people:
        require(person.id in found.people, f"character {person.id} ({person.label}) is missing")
        track = found.people[person.id]
        shown = person.shown[promise.of]
        if track.shown is not None:
            wrong = np.flatnonzero(track.shown != shown)
            if wrong.size:
                q = wrong[0]
                raise ReadbackError(f"{person.id} frame {promise.at[q]:g}: should be "
                                    f"{'shown' if shown[q] else 'hidden'} but the file has it {'hidden' if shown[q] else 'shown'}")
        if track.kept is not None and not np.array_equal(track.kept, person.held):
            t = int(np.flatnonzero(track.kept != person.held)[0])
            raise ReadbackError(f"{person.id} frame {t}: wrong held mark")
        if track.guessed is not None:
            wrong = np.argwhere(~np.isnan(track.guessed) & (track.guessed != person.guessed))
            if wrong.size:
                t, j = wrong[0]
                raise ReadbackError(f"{person.id} frame {t}, joint {person.names[j]}: wrong guessed mark")
        want = person.screen[promise.of] if track.want is None else track.want
        require(track.screen.shape == want.shape, f"{person.id}: wrong joint count or frame count in the file")
        # A hidden character is judged only when the format cannot hide it either.
        judged = np.broadcast_to((shown if track.shown is not None else np.ones_like(shown))[:, None], want.shape[:2])
        error = _pixels(track.screen, want)
        if (error[judged] > TOLERANCE).any():
            frame, j = _worst(error, judged, promise.at)
            raise ReadbackError(f"{person.id} frame {frame}, joint {person.names[j]}: off by "
                                f"{np.max(error[judged]):.1f} px")
        errors.append(error[judged])
    require(len(found.people) == len(promise.people), "the file has a character that is not in the document")
    for label, (got, want, name) in found.extra.items():
        error = _pixels(got, want)[:, None]
        judged = next(p for p in promise.people if p.id == name).shown[promise.of][:, None]
        if (error[judged] > TOLERANCE).any():
            raise ReadbackError(f"{name} frame {_worst(error, judged, promise.at)[0]}, {label}: off by "
                                f"{np.max(error[judged]):.1f} px")
        errors.append(error[judged])
    return np.concatenate(errors)


def _held(promise, found):
    """Across a cut the camera goes on over, a character stays where it was until the cut."""
    for person in promise.people:
        if person.id not in found.held:
            continue
        error = _pixels(*found.held[person.id])
        judged = person.shown[promise.glides] & person.shown[promise.glides - 1]
        for cut, row, look in zip(promise.glides, error, judged):
            require(not look or row.max() <= TOLERANCE,
                    f"{person.id} frame {cut - .5:g}: slides across a cut ({row.max():.1f} px)")


def _cameras(promise, found):
    """Worst error of a camera in the file: where it draws points the right camera fills the picture with."""
    largest = 0.
    if promise.camera is None:
        return largest
    want = tuple(part[promise.of] for part in promise.camera)
    points = maths.probes(want, promise.aspect)
    screen = maths.project(points, want)
    for where, camera in found.cameras.items():
        error = _pixels(maths.project(points, camera), screen)
        if error.max() > TOLERANCE:
            q = int(np.argmax(error.max(1)))
            raise ReadbackError(f"camera ({where}) frame {promise.at[q]:g}: off by {error.max():.1f} px "
                                f"(fov {camera[2][q]:.2f} instead of {want[2][q]:.2f} degrees)")
        largest = max(largest, float(error.max()))
    return largest


def judge(key, promise, found, needs_camera):
    require(not needs_camera or promise.camera is None or promise.solved == 0 or found.cameras,
            "the file has no camera")
    errors = _people(promise, found)
    _held(promise, found)
    camera = _cameras(promise, found)
    return Report(key, float(errors.max(initial=0)), float(np.percentile(errors, 95)) if errors.size else 0.,
                  camera, promise.count, len(promise.people))
