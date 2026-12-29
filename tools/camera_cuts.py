"""Score shot detection on edits with known transitions.

    python -m tools.camera_cuts --seeds 1-6          # development
    python -m tools.camera_cuts --seeds 101-106      # held out

Single-take clips are cut together with hard cuts, punch-ins (a cut to a closer
framing of the same scene), dissolves, fades, straight and iris wipes, slides,
whip pans and zoom transitions, and disturbed by things that are not
transitions: flashes, shake, light changes, something passing in front of the
lens, a fast zoom, a jump cut of an actor before an unmoved camera, a camera
swinging fast with motion blur (as in games) and coloured stage lights. A found
transition counts when it lies within TOLERANCE frames of the true one.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from clip2rig.camera.shots import find_transitions
from tools.camera_bench import BENCH, video_info

SIZE = (320, 180)
TOLERANCE = 3
CLEAN = 6                  # frames of each shot no transition touches: no shot is shorter than a quarter second
SEGMENTS = 14
TRANSITIONS = {"cut": .3, "punch": .06, "dissolve": .18, "fade": .1, "wipe": .1, "iris": .05,
               "slide": .09, "whip": .06, "zoom": .06}
TRAPS = {None: .30, "flash": .11, "shake": .08, "light": .08, "occluder": .08, "rush": .06, "jump": .07,
         "swing": .14, "show": .08}
SHUTTER = 5                # positions averaged into one blurred frame of a swing


def sources():
    return [BENCH / c["video"] for c in json.loads((BENCH / "manifest.json").read_text(encoding="utf-8"))
            if c.get("groundTruth")]


def load(path, rng, length):
    capture = cv2.VideoCapture(str(path))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    length = min(length, total)
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(rng.integers(0, total - length + 1)))
    frames = []
    while len(frames) < length:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA))
    capture.release()
    return frames


def draw(frame):
    """A flat, outlined cartoon version of a frame."""
    flat = cv2.pyrMeanShiftFiltering(frame, 8, 28)
    edges = cv2.adaptiveThreshold(cv2.medianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 3), 255,
                                  cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 7, 5)
    return np.where(edges[..., None] > 0, flat, flat // 4)


def disturb(frames, trap, rng):
    if trap is None or len(frames) < 16:
        return frames
    low = max(5, min(30, len(frames) - 16))         # behind the transition that leads in, where there is room
    at, size = int(rng.integers(low, len(frames) - 9)), int(rng.integers(1, 5))
    out = list(frames)
    if trap == "flash":
        for k in range(size):
            out[at + k] = cv2.addWeighted(out[at + k], .12, np.full_like(out[at + k], 255), .88, 0)
    elif trap == "light":
        gain = rng.choice([.45, 1.7])
        out[at:] = [np.clip(f * gain, 0, 255).astype(np.uint8) for f in out[at:]]
    elif trap == "shake":
        for k in range(8):
            dx, dy = rng.normal(0, 14, 2)
            out[at + k] = cv2.warpAffine(out[at + k], np.float32([[1, 0, dx], [0, 1, dy]]), SIZE, borderMode=cv2.BORDER_REFLECT)
    elif trap == "rush":                            # the lens zooms in fast and stays there
        for k in range(at, len(out)):
            out[k] = zoomed(out[k], 1 + .8 * min(1., (k - at + 1) / 8))
    elif trap == "jump":                            # locked-off camera, the actor skips ahead
        colour = tuple(int(v) for v in rng.integers(0, 255, 3))
        still = frames[0]
        where = [40 + 2 * k + (130 if k >= at else 0) for k in range(len(out))]
        out = [cv2.ellipse(still.copy(), (x % SIZE[0], 115), (28, 55), 0, 0, 360, colour, -1) for x in where]
    elif trap == "swing":
        out = swung(out, at, rng)
    elif trap == "show":                            # beams of coloured light move over the stage
        x = np.linspace(0, 1, SIZE[0], dtype=np.float32)[None, :, None]
        for k in range(at, min(len(out), at + int(rng.integers(12, 40)))):
            if (k - at) % 6 == 0:
                beam, colour = rng.uniform(0, 1), rng.uniform(.4, 2., 3).astype(np.float32)
            gain = .55 + (colour - .55) * np.exp(-((x - beam) / .25) ** 2)
            out[k] = np.clip(out[k] * gain, 0, 255).astype(np.uint8)
    else:                                           # something large crosses the picture
        colour = tuple(int(v) for v in rng.integers(0, 90, 3))
        for k in range(8):
            x = int(np.interp(k, [0, 7], [-140, SIZE[0] + 140]))
            out[at + k] = cv2.ellipse(out[at + k].copy(), (x, 100), (110, 150), 0, 0, 360, colour, -1)
    return out


def swung(frames, at, rng):
    """The camera swings from frame `at` on, one to three picture widths in well
    under a second, turning and zooming, and stays where it arrives."""
    length = int(rng.integers(10, 30))
    angle = rng.uniform(0, 2 * np.pi)
    way = rng.uniform(1., 3.) * SIZE[0] * np.array([np.cos(angle), .6 * np.sin(angle)])
    roll, zoom = rng.uniform(-30, 30), rng.uniform(.8, 1.6)

    def view(frame, t):
        t = float(np.clip(t, 0, 1))
        eased = t * t * (3 - 2 * t)
        matrix = cv2.getRotationMatrix2D((SIZE[0] / 2, SIZE[1] / 2), roll * eased, zoom ** eased)
        matrix[:, 2] -= way * eased
        return cv2.warpAffine(frame, matrix, SIZE, borderMode=cv2.BORDER_REFLECT)

    out = list(frames[:at])
    for k in range(at, len(frames)):
        shutter = [view(frames[k], (k - at + s / SHUTTER) / length) for s in range(SHUTTER)]
        out.append(np.mean(shutter, axis=0).astype(np.uint8))
    return out


def zoomed(frame, factor):
    matrix = cv2.getRotationMatrix2D((SIZE[0] / 2, SIZE[1] / 2), 0, float(factor))
    return cv2.warpAffine(frame, matrix, SIZE, borderMode=cv2.BORDER_REFLECT)


def revealed(shape, t):
    """Pixels already showing the new picture at time t of a wipe or iris."""
    y, x = np.mgrid[0:SIZE[1], 0:SIZE[0]].astype(float)
    if shape.startswith("iris"):
        radius = np.hypot(x - SIZE[0] / 2, y - SIZE[1] / 2) / np.hypot(SIZE[0] / 2, SIZE[1] / 2)
        return radius < t if shape == "iris-open" else radius > 1 - t
    u, v = x / (SIZE[0] - 1), y / (SIZE[1] - 1)
    ramp = {"left": u, "right": 1 - u, "top": v, "bottom": 1 - v, "diagonal": (u + v) / 2,
            "antidiagonal": (1 - u + v) / 2}[shape]
    return ramp < t


def slid(old, new, direction, t):
    """Both pictures travel; the new one pushes the old one out."""
    axis = 0 if direction in ("top", "bottom") else 1
    size = old.shape[axis]
    x = int(round(t * size))
    both = np.concatenate([old, new] if direction in ("right", "bottom") else [new, old], axis)
    offset = x if direction in ("right", "bottom") else size - x
    return both.take(range(offset, offset + size), axis)


def mix(old, new, kind, shape, t):
    if kind == "dissolve":
        return cv2.addWeighted(old, 1 - t, new, t, 0)
    if kind == "fade":
        return (old * (1 - 2 * t) if t < .5 else new * (2 * t - 1)).astype(np.uint8)
    if kind == "slide":
        return slid(old, new, shape, t)
    return np.where(revealed(shape, t)[..., None], new, old)


def join(a, b, kind, rng, spare):
    """(frames replacing the overlap of a and b, overlap length); spare is the
    number of frames at the end of a that no earlier transition used."""
    if kind in ("cut", "punch"):
        return [], 0
    if kind == "whip":                              # both ends smeared sideways, hidden cut in the middle
        smear = [cv2.blur(f, (w, 1)) for f, w in zip([*a[-3:], *b[:3]], (15, 45, 95, 95, 45, 15))]
        return smear, 3
    if kind == "zoom":                              # rush into the old picture, settle out of the new one
        rush = [zoomed(f, z) for f, z in zip([*a[-4:], *b[:4]], (1.15, 1.45, 1.9, 2.5, 2.5, 1.9, 1.45, 1.15))]
        return [cv2.GaussianBlur(f, (0, 0), s) for f, s in zip(rush, (1, 2, 3, 4, 4, 3, 2, 1))], 4
    n = int(rng.integers(6, 13) if kind in ("slide", "wipe", "iris") else rng.integers(8, 31))
    n = min(n, spare - CLEAN, len(b) - CLEAN)
    if n < 6:                                       # no room for a transition: a hard cut
        return [], 0
    shape = {"wipe": ("left", "right", "top", "bottom", "diagonal", "antidiagonal"),
             "slide": ("left", "right", "top", "bottom"), "iris": ("iris-open", "iris-close")}.get(kind)
    shape = str(rng.choice(shape)) if shape else ""
    return [mix(old, new, kind, shape, (k + 1) / (n + 1)) for k, (old, new) in enumerate(zip(a[-n:], b[:n]))], n


def make(seed):
    """(frames, [(kind, first mixed frame, first clean frame)])"""
    rng = np.random.default_rng(seed)
    paths = [sources()[i] for i in rng.permutation(len(sources()))[:SEGMENTS]]
    drawn, twos = seed % 3 == 2, seed % 3 == 0
    film, truth, clean = [], [], 0                  # clean: where the last transition ended
    for index, path in enumerate(paths):
        frames = load(path, rng, int(rng.integers(24, 90)))
        previous, raw = (raw if index else []), frames
        frames = disturb(frames, rng.choice(list(TRAPS), p=list(TRAPS.values())), rng)
        if index:
            kind = rng.choice(list(TRANSITIONS), p=list(TRANSITIONS.values()))
            if kind == "punch":                     # the same moment on goes on, closer
                crop = float(rng.uniform(1.5, 2.2))
                frames = [zoomed(f, crop) for f in previous[::-1]]
            mixed, n = join(film, frames, kind, rng, len(film) - clean)
            film = film[:len(film) - n] if n else film
            if not mixed and kind != "punch":
                kind = "cut"
            truth.append((str(kind), len(film), len(film) + len(mixed)))
            film += mixed
            clean = len(film)
            frames = frames[n:]
        film += frames
    if drawn:
        film = [draw(f) for f in film]
    if twos:                                        # animation on twos: every picture shown twice
        film = [film[i // 2 * 2] for i in range(len(film))]
    return film, truth


def score(seed):
    path = BENCH / "cuts" / f"edit{seed}.mp4"
    note = path.with_suffix(".json")
    if not note.is_file():
        path.parent.mkdir(exist_ok=True)
        film, truth = make(seed)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, SIZE)
        for frame in film:
            writer.write(frame)
        writer.release()
        note.write_text(json.dumps(truth))
    truth = json.loads(note.read_text())
    found = find_transitions(path, video_info(path))
    free, rows = list(range(len(found))), []
    for kind, a, b in truth:
        near = [i for i in free if found[i][0] <= b + TOLERANCE and found[i][1] >= a - TOLERANCE]
        if near:
            best = min(near, key=lambda i: abs(sum(found[i]) - a - b))
            free.remove(best)
            rows.append((kind, a, b, found[best]))
        else:
            rows.append((kind, a, b, None))
    return seed, rows, [found[i] for i in free]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default="1-6")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    first, last = (int(v) for v in args.seeds.split("-"))
    hit, total, extra, widths = Counter(), Counter(), 0, []
    with ProcessPoolExecutor(args.workers) as pool:
        for seed, rows, false in pool.map(score, range(first, last + 1)):
            extra += len(false)
            for kind, a, b, got in rows:
                total[kind] += 1
                hit[kind] += got is not None
                if got is not None and b > a:
                    widths.append((abs(got[0] - a) + abs(got[1] - b)) / 2)
                if args.verbose and got is None:
                    print(f"  edit{seed}: missed {kind} {a}-{b}")
            if args.verbose and false:
                print(f"  edit{seed}: false {false}")
    for kind in TRANSITIONS:
        print(f"{kind:9s} {hit[kind]:3d}/{total[kind]:3d}")
    found, everything = sum(hit.values()), sum(total.values())
    print(f"recall {found / everything:.3f}  precision {found / max(1, found + extra):.3f}  false {extra}"
          + (f"  edge error {np.mean(widths):.1f} frames" if widths else ""))


if __name__ == "__main__":
    main()
