"""The camera of a shot in an animator's words: size, angle, moves, steadiness.

Every signal is measured in screen units (half the image height is 1) and in
seconds, so the thresholds hold at any resolution and frame rate. A move is found
on the smoothed path; what the smoothing removes is hand shake.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from clip2rig.camera import geometry, gravity

# Elevation of the view, degrees. A hand-held eye-level camera usually looks a few
# degrees down, rarely up, hence the uneven limits.
ANGLE_LIMITS = ((-60., "bird's eye"), (-14., "high"), (6., "eye level"), (40., "low"), (90., "worm's eye"))
DUTCH_DEG = 6.              # smaller tilts of the horizon read as hand-held sloppiness
# Body height over frame height; a torso (neck to pelvis) is about 0.3 of a body
# and the shoulders about 0.25, whatever the legs do.
BODY_PER_TORSO, BODY_PER_SHOULDER = 3.3, 4.
SIZE_LIMITS = ((.25, "extreme wide"), (.55, "wide"), (1.05, "full"), (1.45, "medium wide"),
               (2.3, "medium"), (3.3, "medium close-up"), (6., "close-up"), (math.inf, "extreme close-up"))
FEET = ("left_hind_paw", "right_hind_paw")
# RMS of the shake in screen units: .0015 is under 1 px at 1080p (tracking noise),
# .006 (3 px) is just visible, .018 (10 px) is an obviously unsteady picture.
LOCKED_RMS, SMOOTH_RMS, HANDHELD_RMS = .0015, .006, .018

SIZE_WORDS = {"extreme wide": "extreme wide shot", "wide": "very wide shot", "full": "wide shot",
              "medium wide": "medium wide shot", "medium": "medium shot", "medium close-up": "medium close-up",
              "close-up": "close-up", "extreme close-up": "extreme close-up"}
ANGLE_WORDS = {"bird's eye": "bird's-eye view", "high": "high angle", "eye level": "eye level",
               "low": "low angle", "worm's eye": "worm's-eye view"}
STEADY_WORDS = {"locked": "", "smooth": "smooth movement", "handheld": "handheld with light shake", "shaky": "strong shake"}


SMOOTH_S = .15              # hand shake is faster than about 3 Hz; real moves survive this
SHAKE_S = .1                # shake is what is faster than about 2 Hz
SHAKE_WINDOW_S = 1.         # median of windows: one hit or jolt is not a shaky camera
MIN_MOVE_S = .3             # shorter than this is a bump, not a move
GAP_S = .25                 # one move with a hesitation in it
# A whip pan crosses about a frame width per second (3 screen units on 16:9),
# lasts an instant and must cover a quarter of the frame to be seen.
WHIP_SPEED, WHIP_SMOOTH_S, WHIP_S, WHIP_AMOUNT = 3., .04, .08, .8
ARC_RATIO, ARC_OVERLAP = (.5, 2.), .6    # travel cancels the turn around the subject
# Coming back less than this share of a move, and then going on, does not end it.
TURN_BACK = .25


@dataclass(frozen=True)
class Channel:
    name: str
    speed: float            # screen units (radians for roll) per second that count as moving
    amount: float           # total change below which nobody sees it
    up: str                 # label when the signal rises
    down: str


# Sideways: 2 % of the frame height per second, 4 % in all. Lens and distance:
# 2.5 %/s, 5 % in all. Roll: 1.5 deg/s, 3 deg in all.
CHANNELS = (Channel("pan", .04, .08, "pan right", "pan left"),
            Channel("tilt", .04, .08, "tilt up", "tilt down"),
            Channel("roll", math.radians(1.5), math.radians(3.), "roll", "roll"),
            Channel("zoom", .025, .05, "zoom in", "zoom out"),
            Channel("truck", .04, .08, "truck right", "truck left"),
            Channel("pedestal", .04, .08, "pedestal up", "pedestal down"),
            Channel("dolly", .025, .05, "dolly in", "dolly out"))


@dataclass(frozen=True)
class Run:
    """One move on one channel, rows [a, b] of the shot, signed change."""
    channel: str
    a: int
    b: int
    change: float
    weight: float           # change in multiples of the visible minimum
    whip: bool = False


def smooth(values, sigma):
    """Gaussian low-pass, sigma in samples. Ends are extended by point reflection,
    so a steady move keeps its speed up to the cut."""
    radius = min(int(3 * sigma + .5), len(values) - 1)
    if radius < 1:
        return np.asarray(values, float)
    kernel = np.exp(-.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    padded = np.pad(values, radius, mode="reflect", reflect_type="odd")
    return np.convolve(padded, kernel / kernel.sum(), mode="valid")


def shake(values, fps):
    """Per-frame size of what is left above the smoothing. The high-pass runs
    twice so the acceleration of an eased move is not mistaken for trembling."""
    rest = values - smooth(values, SHAKE_S * fps)
    return rest - smooth(rest, SHAKE_S * fps)


def _spans(mask):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return list(zip(edges[::2], edges[1::2] - 1))


def _joined(spans, gap):
    merged = []
    for a, b in spans:
        if merged and a - merged[-1][1] <= gap:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


def _runs(channel, values, fps, speed, sigma_s, shortest, amount):
    """Stretches that move one way faster than `speed`, long and far enough."""
    path = smooth(values, sigma_s * fps)
    velocity = np.gradient(path) * fps
    runs = []
    for sign in (1, -1):
        for a, b in _joined(_spans(sign * velocity > speed / 2), GAP_S * fps):
            peak = float(np.max(sign * velocity[a:b + 1]))
            if peak < speed:
                continue
            # Trim the tails smoothing added: keep where a quarter of the peak speed is.
            strong = np.flatnonzero(sign * velocity[a:b + 1] >= max(speed / 2, peak / 4))
            a, b = a + int(strong[0]), a + int(strong[-1])
            change = float(path[b] - path[a])
            if (b - a + 1) / fps >= shortest and sign * change >= amount:
                runs.append(Run(channel.name, int(a), int(b), change, abs(change) / amount))
    return runs


def _without(run, whips, fps, values):
    """What is left of a pan after cutting out its whip."""
    pieces = [(run.a, run.b)]
    for w in whips:
        pieces = [p for a, b in pieces for p in ((a, min(b, w.a - 1)), (max(a, w.b + 1), b))
                  if p[1] - p[0] + 1 >= MIN_MOVE_S * fps]
    if pieces == [(run.a, run.b)]:
        return [run]
    path = smooth(values, SMOOTH_S * fps)
    return [Run(run.channel, a, b, float(path[b] - path[a]), abs(float(path[b] - path[a])) / CHANNELS[0].amount)
            for a, b in pieces if abs(path[b] - path[a]) >= CHANNELS[0].amount]


def _channel_runs(channel, values, fps):
    def ordinary(path):
        return _runs(channel, path, fps, channel.speed, SMOOTH_S, MIN_MOVE_S, channel.amount)

    if channel.name != "pan":
        return ordinary(values)
    # A whip is found by its own, larger threshold but weighs like any other pan.
    whips = [Run(w.channel, w.a, w.b, w.change, abs(w.change) / channel.amount, True)
             for w in _runs(channel, values, fps, WHIP_SPEED, WHIP_SMOOTH_S, WHIP_S, WHIP_AMOUNT)]
    # A run is trimmed against its peak speed, so beside a whip the slower turn
    # before and after it would be lost: look for that with the whips held still.
    steps = np.diff(values)
    for w in whips:
        steps[w.a:w.b] = 0.
    rest = values[0] + np.concatenate([[0.], np.cumsum(steps)])
    return whips + [piece for r in ordinary(rest) for piece in _without(r, whips, fps, rest)]


def _arc_of(truck, pans):
    """The pan that turns back onto the subject while the camera travels."""
    for pan in pans:
        overlap = min(truck.b, pan.b) - max(truck.a, pan.a) + 1
        shorter = min(truck.b - truck.a, pan.b - pan.a) + 1
        ratio = abs(truck.change / pan.change)
        if truck.change * pan.change < 0 and overlap >= ARC_OVERLAP * shorter and ARC_RATIO[0] <= ratio <= ARC_RATIO[1]:
            return pan
    return None


def _entry(run, angles, aspect, start):
    channel = next(c for c in CHANNELS if c.name == run.channel)
    kind, unit = channel.up if run.change > 0 else channel.down, "frame"
    amount = abs(run.change)
    if run.channel == "roll":
        kind, amount, unit = "roll", math.degrees(run.change), "deg"
    elif run.channel in ("pan", "tilt") and angles is not None:
        amount, unit = abs(math.degrees(angles[run.channel][run.b] - angles[run.channel][run.a])), "deg"
    elif run.channel in ("pan", "truck"):
        amount /= 2 * aspect                        # fraction of the frame width
    elif run.channel in ("tilt", "pedestal"):
        amount /= 2                                 # fraction of the frame height
    elif run.channel == "zoom":
        amount, unit = math.exp(amount), "x"
    else:
        unit = "distance"                           # share of the starting distance
    if run.whip:
        kind = "whip pan"
        amount = math.copysign(amount, run.change)
    return {"type": kind, "amount": round(float(amount), 3), "unit": unit,
            "start": start + run.a, "end": start + run.b + 1}


def find_moves(signals, angles, fps, aspect, start):
    """Movement list of a shot, in time order; "static" when nothing moves."""
    count = len(signals["pan"])
    runs = [r for c in CHANNELS for r in _channel_runs(c, signals[c.name], fps)] if count > 2 else []
    pans = [r for r in runs if r.channel == "pan" and not r.whip]
    entries, used = [], []
    for truck in [r for r in runs if r.channel == "truck"]:
        pan = _arc_of(truck, [p for p in pans if p not in used])
        if pan is None:
            continue
        used += [truck, pan]
        entry = _entry(pan, angles, aspect, start)
        entry.update(type="arc", amount=math.copysign(entry["amount"], truck.change),
                     start=start + min(truck.a, pan.a), end=start + max(truck.b, pan.b) + 1)
        entries.append((pan.weight + truck.weight, entry))
    entries += [(r.weight, _entry(r, angles, aspect, start)) for r in runs if r not in used]
    if not entries:
        return [{"type": "static", "amount": 0., "unit": "", "start": start, "end": start + count}]
    # The weight is what the summary ranks by; the list itself is in time order.
    return sorted(({**e, "weight": w} for w, e in entries), key=lambda e: (e["start"], -e["weight"]))


MOVE_WORDS = {"static": "still camera", "pan left": "pan left", "pan right": "pan right",
              "tilt up": "tilt up", "tilt down": "tilt down", "roll": "camera roll",
              "zoom in": "zoom in", "zoom out": "zoom out", "dolly in": "dolly in",
              "dolly out": "dolly out", "truck left": "truck left",
              "truck right": "truck right", "pedestal up": "pedestal up",
              "pedestal down": "pedestal down", "arc": "arc around the person", "whip pan": "whip pan"}
SPOKEN_MOVES = 3            # a sentence, not a log; the list keeps everything


def _words(move):
    text = MOVE_WORDS[move["type"]]
    if move["type"] == "roll":
        text += " anticlockwise" if move["amount"] > 0 else " clockwise"
    if move["unit"] == "deg":
        return f"{text} {abs(move['amount']):.0f}°"
    if move["unit"] == "x":
        return f"{text} {move['amount']:.1f} times"
    return text


def _heading(move):
    """(channel, signed size) of a move; sizes of one channel and unit add.
    None for a move that stands on its own."""
    kind, amount = move["type"], move["amount"]
    if kind == "whip pan":
        return "pan", amount
    if kind == "roll":
        return "roll", amount
    size = math.log(amount) if move["unit"] == "x" else abs(amount)
    for channel in CHANNELS:
        if kind in (channel.up, channel.down):
            return channel.name, size if kind == channel.up else -size
    return None                 # static, arc


def _as_one(pieces):
    """Pieces of one move, [(signed size, move)], as the move a viewer sees."""
    if len(pieces) == 1:
        return pieces[0][1]
    total = sum(size for size, _ in pieces)
    moves = [m for _, m in pieces]
    named = next((m for size, m in pieces if m["type"] != "whip pan" and size * total > 0), None)
    channel = next(c for c in CHANNELS if c.name == _heading(moves[0])[0])
    kind = named["type"] if named else "whip pan" if all(m["type"] == "whip pan" for m in moves) \
        else channel.up if total > 0 else channel.down
    unit = moves[0]["unit"]
    amount = total if kind in ("roll", "whip pan") else math.exp(abs(total)) if unit == "x" else abs(total)
    return {"type": kind, "amount": amount, "unit": unit, "start": moves[0]["start"],
            "end": max(m["end"] for m in moves),
            "weight": sum(math.copysign(1, size * total) * m.get("weight", 0) for size, m in pieces)}


def _sweeps(found):
    """A move that pauses, speeds up or hesitates is still one move: join what
    goes the same way on a channel until the camera really turns back."""
    open_, back, done = {}, {}, []                  # per channel: the move, what went against it since
    for move in sorted(found, key=lambda m: m["start"]):
        heading = _heading(move)
        if heading is None:
            done.append(move)
            continue
        key, piece = (heading[0], move["unit"]), (heading[1], move)
        going = open_.get(key)
        if going is None:
            open_[key], back[key] = [piece], []
            continue
        total = sum(size for size, _ in going)
        if piece[0] * total > 0:
            going += [*back[key], piece]
            back[key] = []
            continue
        back[key].append(piece)
        if abs(sum(size for size, _ in back[key])) >= TURN_BACK * abs(total):
            done.append(_as_one(going))
            open_[key], back[key] = back[key], []
    for key, going in open_.items():
        done.append(_as_one(going))
        done += [_as_one([piece]) for piece in back[key]]
    return done


def phrase(found):
    heaviest = {}
    for m in sorted(_sweeps(found), key=lambda m: -m.get("weight", 0)):
        heaviest.setdefault((m["type"], m["amount"] > 0), m)       # say each move once
    text, end = "", None
    for move in sorted(list(heaviest.values())[:SPOKEN_MOVES], key=lambda m: m["start"]):
        if end is not None:
            # Mostly after the previous move: "then"; mostly alongside it: "while".
            after = move["start"] >= end - (move["end"] - move["start"]) / 2
            text += " then " if after else " combined with "
        text += _words(move)
        end = max(end or 0, move["end"])
    return text


def _level(rotations, up):
    """Rotations in a world whose +Y is the measured up, so a pan of a tilted
    camera stays a pan."""
    up = np.asarray(up, float) / np.linalg.norm(up)
    axis = np.cross(up, [0., 1., 0.])
    sine = np.linalg.norm(axis)
    if sine < 1e-9:
        return rotations
    half = math.atan2(sine, up[1]) / 2
    align = geometry.matrix_from_quat([math.cos(half), *(axis / sine * math.sin(half))])
    return [align @ r for r in rotations]


def _spatial_signals(frames, up):
    """Per-frame paths of a camera that turns or travels, screen units."""
    matrices = [geometry.matrix_from_quat(f["rotation"]) for f in frames]
    leveled = _level(matrices, up) if up is not None else matrices
    euler = np.unwrap(np.array([geometry.euler_from_matrix(m) for m in leveled]), axis=0)
    fov = np.radians([f["fovY"] for f in frames])
    distance = geometry.distance_for(frames[0]["fovY"])
    lens = 1 / np.tan(fov / 2)
    positions = np.array([f["position"] for f in frames], float)
    # Travel is read in the axes the camera has while it makes each step.
    local = np.array([matrices[i].T @ (positions[i + 1] - positions[i]) for i in range(len(frames) - 1)])
    travel = np.vstack([np.zeros(3), np.cumsum(local, axis=0)]) if len(frames) > 1 else np.zeros((1, 3))
    return {"pan": -euler[:, 0] * lens, "tilt": euler[:, 1] * lens, "roll": euler[:, 2],
            "zoom": np.log(lens / lens[0]), "truck": travel[:, 0], "pedestal": travel[:, 1],
            "dolly": -travel[:, 2] / distance}, {"pan": -euler[:, 0], "tilt": euler[:, 1]}


def _planar_signals(frames):
    """A 2D camera only pans, zooms and rolls. Screen motion is scale times view motion."""
    values = np.array([[f["planar"][k] for k in ("x", "y", "scale", "roll")] for f in frames], float)
    x, y, scale, roll = values.T
    mean = (scale[1:] + scale[:-1]) / 2
    pan, tilt = (np.concatenate([[0.], np.cumsum(np.diff(v) * mean)]) for v in (x, y))
    zero = np.zeros(len(frames))
    return {"pan": pan, "tilt": tilt, "roll": np.unwrap(roll), "zoom": np.log(scale / scale[0]),
            "truck": zero, "pedestal": zero, "dolly": zero}, None


def _fill(signals, valid):
    """Bridge the frames the solver marked invalid."""
    if valid.all() or not valid.any():
        return signals
    index = np.arange(len(valid))
    return {k: np.interp(index, index[valid], v[valid]) for k, v in signals.items()}


def _paths(shot, up):
    """(signals, pan/tilt angles in radians or None) of the shot's solved frames."""
    frames = shot["frames"]
    valid = np.array([f["valid"] for f in frames])
    if shot["kind"] in ("static", "planar"):
        signals, angles = _planar_signals(frames)
    else:
        signals, angles = _spatial_signals(frames, up)
    return _fill(signals, valid), angles and _fill(angles, valid)


def _view(shot, up):
    """(look, roll) medians in degrees, or (None, None)."""
    if up is None:
        return None, None
    rotations = [f["rotation"] for f in shot["frames"] if f["valid"]] or [f["rotation"] for f in shot["frames"]]
    angles = np.array([gravity.view_angles(up, q) for q in rotations])
    look, roll = np.median(angles, axis=0)
    return round(float(look), 1), round(float(roll), 1)


def angle_label(look):
    return next(label for limit, label in ANGLE_LIMITS if look <= limit)

def _body(joints, width, height):
    """(body height over frame height, feet cut off) of one person, or None."""
    seen = {k: (v["x"], v["y"]) for k, v in joints.items() if v.get("status") != "missing"}
    lengths = []
    if {"neck", "pelvis"} <= seen.keys():
        lengths.append(BODY_PER_TORSO * math.dist(seen["neck"], seen["pelvis"]))
    if {"left_shoulder", "right_shoulder"} <= seen.keys():
        lengths.append(BODY_PER_SHOULDER * math.dist(seen["left_shoulder"], seen["right_shoulder"]))
    if not lengths:
        return None
    inside = [k for k in FEET if k in seen and 0 <= seen[k][0] < width and seen[k][1] < .99 * height]
    return max(lengths) / height, not inside


def shot_size(shot, rigs):
    """Size label from the largest person of the shot, None without joints."""
    people = []
    for rig in rigs:
        frames = {f["frame"]: f for f in rig["frames"]}
        found = [_body(frames[n]["joints"], rig["width"], rig["height"])
                 for n in range(shot["start"], shot["end"])
                 if n in frames and frames[n].get("subjectPresence") != "unconfirmed"]
        found = [b for b in found if b]
        if found:
            people.append(np.median(np.array(found, float), axis=0))
    if not people:
        return None
    ratio, cut = max(people, key=lambda p: p[0])
    label = next(name for limit, name in SIZE_LIMITS if ratio < limit)
    # Feet out of frame: whatever the estimated height says, it is not a full shot.
    return "medium wide" if label == "full" and cut > .5 else label


def steadiness(signals, fps, moving):
    energy = sum(shake(signals[k], fps) ** 2 for k in ("pan", "tilt", "roll", "truck", "pedestal"))
    window = max(1, int(SHAKE_WINDOW_S * fps))
    rms = float(np.median([math.sqrt(energy[i:i + window].mean())
                           for i in range(0, max(1, len(energy) - window + 1), max(1, window // 4))]))
    if rms < LOCKED_RMS and not moving:
        return "locked"
    if rms < SMOOTH_RMS:
        return "smooth"
    return "handheld" if rms < HANDHELD_RMS else "shaky"


def summarize(size, look, roll, found, steady, flat=False):
    """One short sentence for the UI."""
    parts = [SIZE_WORDS[size]] if size else []
    if look is not None:
        parts.append(ANGLE_WORDS[angle_label(look)])
        if abs(roll) >= DUTCH_DEG:
            parts.append(f"frame rolled {abs(roll):.0f}°")
    parts += [phrase(found)] if found else []
    if STEADY_WORDS.get(steady):
        # Nobody holds the camera of a flat 2D scene.
        parts.append("light shake" if flat and steady == "handheld" else STEADY_WORDS[steady])
    text = ", ".join(parts) or "camera not described"
    return text[0].upper() + text[1:]


def describe_shot(shot, info, rigs=()):
    """{"size", "angle", "tilt", "roll", "movements", "steadiness", "summary"}."""
    size = shot_size(shot, rigs)
    if not shot["frames"]:
        return {"size": size, "angle": None, "tilt": None, "roll": None, "movements": [], "steadiness": None, "summary": "No camera movement to describe"}
    up = gravity.trusted_up(shot)       # without it no angle is named
    look, roll = _view(shot, up)
    signals, angles = _paths(shot, up)
    fps = float(info["fps"])
    found = find_moves(signals, angles, fps, info["width"] / info["height"], shot["start"])
    steady = steadiness(signals, fps, any(m["type"] != "static" for m in found))
    summary = summarize(size, look, roll, found, steady, shot["kind"] in ("static", "planar"))
    return {"size": size, "angle": None if look is None else angle_label(look), "tilt": look, "roll": roll,
            "movements": [{k: v for k, v in m.items() if k != "weight"} for m in found],
            "steadiness": steady, "summary": summary}
