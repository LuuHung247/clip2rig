"""The rate a film was made at, inside a file that stores it at a higher one.

A 24 fps film in a 60 fps file shows each picture on three and two frames in
turn. Preparation undoes that once, so no stage ever sees a repeat.

Frame t of the file shows film frame n from t = ceil(n * step + phase), step
being file rate over film rate. A change of picture from one file frame to the
next therefore says where the phase is, to within one file frame; still and dark
parts say nothing. The rate is taken only when nearly every change in the file
agrees with it, a section at a time where an edit moved the phase. It is only
ever suggested: a person decides whether the file is stored at it.
"""

from collections import deque
from fractions import Fraction
import subprocess
import tempfile

import cv2
import numpy as np

from clip2rig import stop, upload_input

# The comparison runs on grey pictures of this size, averaged over blocks of BLOCK
# pixels: averaging removes noise, and a small thing that moved still fills a
# block.
WIDTH, HEIGHT, BLOCK = 480, 270, 4
# Grey levels. Below it nothing in the picture changed.
CHANGE_LEVEL = 8.
# Compression noise on a repeat can be far above that, on sharp edges and grain,
# but stays well under the changes around it: within NEAR frames either side, a
# change is at least this share of the largest one.
CONTRAST, NEAR = .25, 3
# Where no frame stands out, the picture either moves on every frame or only its
# noise does. Movement adds up: across FAR frames it is this much larger.
FAR, ADDS_UP = 4, 1.7
# Rates films and games are made at.
RATES = (Fraction(24000, 1001), Fraction(24), Fraction(25), Fraction(30000, 1001), Fraction(30))
# Below this many file frames per film frame the repeats are too rare to tell a
# cadence from a file that lost or doubled a frame now and then.
MIN_STEP = Fraction(6, 5)
# Seconds of moving film a section, and the whole file, must show to count.
SECTION_SECONDS, FILE_SECONDS = .25, 2.
# "Nearly the whole file": the share of changes that may disagree. Titles and
# dissolves made at the higher rate, noise that split one picture in two.
MAX_STRAYS = .1
# A change that does not fit is a stray when most of the next few still do.
AHEAD = 6
# A rate a thousandth below a whole one, 23.976 for 24, drifts one file frame
# from it in this many file frames. A shorter steady stretch cannot tell them.
TELLING = 1001
# Film frames without a change that count as a still part.
STILL = 24
BINS = 2400


# The second look asks whether a repeat shows movement. No level separates codec
# noise from faint real motion, so nothing is decided by it alone: a person
# decides. In every FINE_BLOCK square the change is split into what one small
# shift of the picture explains (Lucas and Kanade's least squares) and the rest; a
# square moved when the shift explains at least EXPLAINED of its change, by MOVED
# grey levels (root mean square) or more.
FINE_BLOCK, EXPLAINED, MOVED = 16, .5, 5.
# It looks only at WINDOWS stretches of WINDOW seconds spread evenly over the
# file, on the pictures the first pass decoded, so it costs the same few seconds
# whatever the length.
WINDOWS, WINDOW = 12, 2.
# A codec sharpening a still picture moves an edge now and then; real movement
# does so in IN_A_ROW repeats running. Runs APART seconds or less make one stretch.
IN_A_ROW, APART = 3, 1.
# A cadence says which frames repeat; the second look says how many of them
# really do (no block changed by CHANGE_LEVEL, or nothing in it moved). Fewer than
# MIXED of them is a mixed file, partly at its full rate.
MIXED = .8
# Seconds a picture of the copy may be from its own time.
LATE = 1 / 24 + .0005


def moved(picture, last):
    """Grey levels of change that movement explains, in the square where it is most."""
    before, after = np.float32(last), np.float32(picture)
    change = after - before
    if np.abs(change).max() < MOVED:
        return 0.
    middle = (before + after) / 2
    across = cv2.Sobel(middle, cv2.CV_32F, 1, 0, scale=1 / 8)
    down = cv2.Sobel(middle, cv2.CV_32F, 0, 1, scale=1 / 8)
    half = FINE_BLOCK // 2

    def mean(values):       # over squares that overlap by half
        return cv2.boxFilter(values, cv2.CV_32F, (FINE_BLOCK, FINE_BLOCK))[half::half, half::half]

    # One grey level of gradient is added, so flat squares explain nothing.
    xx, yy, xy = mean(across * across) + 1, mean(down * down) + 1, mean(across * down)
    xt, yt = mean(across * change), mean(down * change)
    explained = (yy * xt * xt - 2 * xy * xt * yt + xx * yt * yt) / (xx * yy - xy * xy)
    by_movement = explained[explained > EXPLAINED * mean(change * change)]
    return float(np.sqrt(by_movement.max())) if by_movement.size else 0.


def quarter(picture):
    return cv2.resize(picture, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)


def changed(picture, last):
    """The largest mean difference of any block of two grey pictures."""
    return float(cv2.blur(cv2.absdiff(picture, last).astype(np.float32), (BLOCK, BLOCK)).max())


def classify(near, far):
    """moved[t] from near[t], how much frame t differs from t - 1, and far[t],
    how much it differs from t - FAR."""
    found = np.zeros(len(near), bool)
    for t in range(len(near)):
        window = near[max(t - NEAR, 1):t + NEAR + 1]
        if t == 0 or near[t] < CHANGE_LEVEL:
            found[t] = t == 0
        elif window.min() < CONTRAST * window.max():
            found[t] = near[t] >= CONTRAST * window.max()
        else:
            found[t] = far[t] >= ADDS_UP * np.median(window)
    return found


def looked_at(total, rate):
    """The frame numbers the second look takes, the same for the same file."""
    length = round(WINDOW * float(rate))
    if total <= WINDOWS * length:
        return range(total)
    starts = np.linspace(0, total - length, WINDOWS).round().astype(int)
    return {int(t) for start in starts for t in range(start, start + length)}


def differences(video, filters, wanted=()):
    """(near, far, pictures) of every frame as ffmpeg delivers the video through
    `filters`; pictures holds the grey pictures of the frame numbers in `wanted`."""
    command = ["ffmpeg", "-nostdin", "-v", "error", *upload_input.OPTIONS, "-i", str(video), "-map", "0:V:0",
               "-vf", f"{filters},scale={WIDTH}:{HEIGHT}:flags=area,format=gray",
               "-fps_mode", "passthrough", *upload_input.TIME_LIMIT, "-f", "rawvideo", "-"]
    near, far, pictures, last = [], [], {}, deque(maxlen=FAR)
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process, stop.child(process), \
            upload_input.not_stalled(process) as moved:
        while len(data := process.stdout.read(WIDTH * HEIGHT)) == WIDTH * HEIGHT:
            stop.check()
            moved()
            picture = np.frombuffer(data, np.uint8).reshape(HEIGHT, WIDTH)
            if len(near) in wanted:
                pictures[len(near)] = picture
            near.append(changed(picture, last[-1]) if last else 0.)
            far.append(changed(picture, last[0]) if last else 0.)
            last.append(picture)
    stop.check()
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    return np.array(near), np.array(far), pictures


def repeats(total, rate, film, sections):
    """The file frames that the plan says repeat the picture before them."""
    step = float(Fraction(rate) / film)
    found = np.ones(total, bool)
    for i, (first, phase) in enumerate(sections):
        end = sections[i + 1][0] if i + 1 < len(sections) else total
        at = np.ceil(np.arange(np.floor((first - phase) / step), np.ceil((end - phase) / step)) * step + phase - 1e-6)
        found[at[(at >= first) & (at < end)].astype(int)] = False
    found[0] = False
    return found


def look(pictures, near, rate, asked):
    """(share of the frames `asked` marks that show something new, seconds at
    which a stretch of that begins), among those `pictures` holds."""
    found, seen, ordinal = [], 0, np.cumsum(asked)     # (frame, which repeat of the file it is)
    for t in sorted(pictures):
        if not asked[t] or t - 1 not in pictures:
            continue
        stop.check()
        seen += 1
        picture, before = pictures[t], pictures[t - 1]
        # a long step is a short one on the picture made smaller
        if near[t] >= CHANGE_LEVEL and (moved(picture, before) >= MOVED
                                        or moved(quarter(picture), quarter(before)) >= MOVED):
            found.append((t, int(ordinal[t])))
    groups = []     # [first frame, last frame]
    for i, (t, repeat) in enumerate(found[IN_A_ROW - 1:]):
        first, earlier = found[i]
        if repeat - earlier != IN_A_ROW - 1:
            continue
        if groups and first - groups[-1][1] <= APART * float(rate):
            groups[-1][1] = t
        else:
            groups.append([first, t])
    return len(found) / max(seen, 1), [round(first / float(rate), 1) for first, _last in groups]


def late(flags, rate, film, chosen):
    """Seconds by which the worst picture of the copy would be off its own time."""
    changes = np.flatnonzero(flags)
    began = changes[np.searchsorted(changes, chosen, side="right") - 1]
    first = np.r_[True, np.diff(began) != 0]
    return float(np.abs(np.arange(len(chosen)) / float(film) - began / float(rate))[first].max())


def lowest_rate():
    """A file below this rate has no room for a cadence."""
    return MIN_STEP * RATES[0]


def rewrite(decode, encode, chosen, film, progress=lambda _ratio: None):
    """Run `decode` (frames as yuv4mpegpipe on stdout) into `encode` (the same on
    stdin), each frame as often as `chosen` names it, stamped at `film` fps."""
    times = np.bincount(chosen)
    with tempfile.TemporaryFile() as errors, \
            subprocess.Popen(decode, stdout=subprocess.PIPE) as source, stop.child(source), \
            subprocess.Popen(encode, stdin=subprocess.PIPE, stderr=errors) as sink, stop.child(sink), \
            upload_input.not_stalled(source, sink) as moved:
        try:
            header = source.stdout.readline().split()
            size = {word[:1]: int(word[1:]) for word in header if word[:1] in (b"W", b"H")}
            length = len(b"FRAME\n") + size[b"W"] * size[b"H"] * 3 // 2
            stamp = b"F%d:%d" % (film.numerator, film.denominator)
            sink.stdin.write(b" ".join(stamp if word[:1] == b"F" else word for word in header) + b"\n")
            for t, count in enumerate(times):
                frame = source.stdout.read(length)
                if len(frame) != length:
                    raise subprocess.CalledProcessError(source.wait() or 1, decode)
                moved()
                for _ in range(count):
                    sink.stdin.write(frame)
                if t % 100 == 0:
                    progress(t / len(times))
            sink.stdin.close()
        except BrokenPipeError:
            pass    # the encoder left; its exit code says why
        finally:
            source.kill()
        stopped = sink.wait()
        stop.check()
        if stopped:
            errors.seek(0)
            raise subprocess.CalledProcessError(sink.returncode, encode, stderr=errors.read().decode(errors="replace"))


def _fits(step):
    """fits(t): the phases, bins of the circle 0..step, that a change at t allows."""
    phases = (np.arange(BINS) + .5) / BINS * step
    return lambda t: (t - phases) % step < 1


def _sections(changes, step, shortest):
    """[first change, possible phases, changes that fit] for every run of changes
    with one phase. Phases are bins of the circle 0..step."""
    fits = _fits(step)
    found, possible = [], None
    for i, t in enumerate(changes):
        arc = fits(t)
        if possible is not None:
            both = possible & arc
            if both.any():
                possible = found[-1][1] = both
                found[-1][2] += 1
                continue
            later, agree = possible, 0
            ahead = changes[i + 1:i + 1 + AHEAD]
            for other in ahead:
                narrowed = later & fits(other)
                if narrowed.any():
                    later, agree = narrowed, agree + 1
            if agree * 2 > len(ahead):
                continue
        possible = arc
        found.append([int(t), arc, 1])
    kept = []
    for first, possible, count in found:
        if count < shortest:
            continue
        if kept and (kept[-1][1] & possible).any():
            kept[-1][1] = kept[-1][1] & possible
            kept[-1][2] += count
        else:
            kept.append([first, possible, count])
    return kept


def _phase(possible, step):
    """The middle of the possible phases, which may wrap around the circle."""
    bins = np.flatnonzero(possible)
    angle = (bins + .5) / BINS * 2 * np.pi
    return float(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean()) / (2 * np.pi) % 1 * step)


def _longest(changes, step):
    """File frames of the longest stretch of moving film with one phase, single
    strays aside. A still part ends it: nothing says the phase held through it."""
    fits = _fits(step)
    longest, first, possible = 0, 0, None
    for i, t in enumerate(changes):
        arc = fits(t)
        if i and t - changes[i - 1] > STILL * step:
            possible = None
        if possible is not None and (possible & arc).any():
            possible = possible & arc
            longest = max(longest, int(t - first))
        elif possible is None or not (i + 1 < len(changes) and (possible & fits(changes[i + 1])).any()):
            possible, first = arc, t
    return longest


def find(flags, rate):
    """(film rate, [(first file frame, phase)]) of a video whose frames at `rate`
    changed as `flags` says, or None when there is no clear cadence below `rate`."""
    changes = np.flatnonzero(flags)[1:]     # frame 0 follows nothing
    found = {}
    for film in RATES:
        step = Fraction(rate) / film
        if step < MIN_STEP or len(changes) < FILE_SECONDS * film:
            continue
        sections = _sections(changes, float(step), round(SECTION_SECONDS * film))
        counts = np.array([count for _first, _possible, count in sections])
        fitting = int(counts.sum())
        if fitting < (1 - MAX_STRAYS) * len(changes) or fitting < FILE_SECONDS * film:
            continue
        plan = [(0 if i == 0 else first, _phase(possible, float(step)))
                for i, (first, possible, _count) in enumerate(sections)]
        found.setdefault(round(film), {})[film.denominator] = film, plan
    if not found:
        return None
    # A wrong rate breaks into far more sections than the right one.
    rates = min(found.values(), key=lambda family: min(len(plan) for _film, plan in family.values()))
    # 23.976 or 24, 29.97 or 30: decided once for the file, by its longest steady
    # stretch. The whole rate unless that stretch is long enough to tell.
    best = rates.get(1)
    if 1001 in rates:
        longest = _longest(changes, float(rate / rates[1001][0]))
        if best is None or longest >= TELLING and longest > _longest(changes, float(rate / best[0])):
            best = rates[1001]
    return best


def picks(flags, rate, film, sections):
    """The file frame that each frame of the copy at `film` fps shows. Each section
    is placed by its own phase, so the copy is never more than half a film frame
    and half a file frame from the file; a picture is left out or held only
    where the phase jumps."""
    step, total = float(Fraction(rate) / film), len(flags)
    chosen = np.full(max(1, round(total / step)), -1, np.int64)
    for i, (first, phase) in enumerate(sections):
        end = sections[i + 1][0] if i + 1 < len(sections) else total
        numbers = np.arange(np.floor((first - phase) / step) - 1, np.ceil((end - phase) / step) + 1)
        starts = np.ceil(numbers * step + phase - 1e-6)
        stops = np.ceil((numbers + 1) * step + phase - 1e-6)
        offset = round((phase + .5) / step)
        for n, start, stop in zip(numbers, starts, stops):
            low, high = int(max(start, first)), int(min(stop, end))
            k = int(n) + offset
            if low < high and 0 <= k < len(chosen):
                chosen[k] = low + (high - low - 1) // 2
    chosen[0] = max(chosen[0], 0)
    return np.maximum.accumulate(chosen)    # a place no section fills holds the picture before it
