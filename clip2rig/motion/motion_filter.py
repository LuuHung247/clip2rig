"""Offline jitter filtering and gap planning shared by preview and Moho export."""

import numpy as np

# min_cutoff (Hz) sets smoothing when a joint is still, beta raises the cutoff
# while it moves fast so quick swings keep their timing.
SMOOTH_LEVELS = {
    0: None,
    1: (2.4, .9),
    2: (1.2, .6),
    3: (.6, .35),
}
DEFAULT_SMOOTH = 2
EASE_SECONDS = .4


def _alpha(cutoff, rate):
    tau = 1 / (2 * np.pi * cutoff)
    return 1 / (1 + tau * rate)


def _one_euro_pass(values, rate, min_cutoff, beta, d_cutoff=1.):
    """values: (T, ..., D). The speed is measured on the last axis as a vector norm."""
    out = np.empty_like(values)
    out[0] = values[0]
    speed = np.zeros(values.shape[1:-1])
    d_alpha = _alpha(d_cutoff, rate)
    for t in range(1, len(values)):
        raw_speed = np.linalg.norm(values[t] - out[t - 1], axis=-1) * rate
        speed = speed + d_alpha * (raw_speed - speed)
        alpha = _alpha(min_cutoff + beta * speed, rate)[..., None]
        out[t] = out[t - 1] + alpha * (values[t] - out[t - 1])
    return out


def one_euro(values, rate, level):
    """Zero-phase One Euro filter: average a forward and a backward pass so the
    output has no lag. Level 0 returns the input unchanged."""
    params = SMOOTH_LEVELS.get(level)
    values = np.asarray(values, dtype=float)
    if params is None or len(values) < 3:
        return values.copy()
    squeeze = values.ndim == 1
    data = values[:, None] if squeeze else values
    forward = _one_euro_pass(data, rate, *params)
    backward = _one_euro_pass(data[::-1], rate, *params)[::-1]
    result = (forward + backward) / 2
    return result[:, 0] if squeeze else result


def lowpass(values, rate, cutoff):
    """Zero-phase first-order low-pass with a fixed cutoff in Hz."""
    values = np.asarray(values, dtype=float)
    if len(values) < 3:
        return values.copy()
    data = values[:, None] if values.ndim == 1 else values
    forward = _one_euro_pass(data, rate, cutoff, 0.)
    backward = _one_euro_pass(data[::-1], rate, cutoff, 0.)[::-1]
    result = (forward + backward) / 2
    return result[:, 0] if values.ndim == 1 else result


def parse_level(raw):
    try:
        level = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_SMOOTH
    return level if level in SMOOTH_LEVELS else DEFAULT_SMOOTH


def gap_plan(available, fps, cuts=()):
    """For every frame return (left, right, weight) so a hidden frame shows
    left * (1 - weight) + right * weight.

    A gap holds the last established pose, then eases into the next one during
    its final EASE_SECONDS. A shot cut inside the gap switches poses at the cut
    instead, so the rig never slides between two unrelated shots.
    """
    count = len(available)
    frames = np.arange(count)
    left, right, weight = frames.copy(), frames.copy(), np.zeros(count)
    valid = np.flatnonzero(available)
    if not len(valid):
        return left, right, weight
    cuts = sorted(int(c) for c in cuts if 0 < c < count)
    ease = max(1, round(fps * EASE_SECONDS))
    begin = 0
    while begin < count:
        if available[begin]:
            begin += 1
            continue
        end = begin
        while end < count and not available[end]:
            end += 1
        before = begin - 1 if begin > 0 else None
        after = end if end < count else None
        span = np.arange(begin, end)
        if before is None or after is None:
            anchor = after if before is None else before
            left[span] = right[span] = anchor
        else:
            cut = next((c for c in cuts if begin <= c <= end), None)
            left[span], right[span] = before, after
            if cut is not None:
                weight[span] = (span >= cut).astype(float)
            else:
                length = min(ease, end - begin + 1)
                progress = np.clip((span - (end - length)) / length, 0, 1)
                weight[span] = progress * progress * (3 - 2 * progress)
        begin = end
    return left, right, weight


def apply_plan(values, plan, angular=False):
    left, right, weight = plan
    first, second = values[left], values[right]
    shape = (-1,) + (1,) * (values.ndim - 1)
    w = weight.reshape(shape)
    if angular:
        delta = (second - first + np.pi) % (2 * np.pi) - np.pi
        return first + delta * w
    return first * (1 - w) + second * w
