"""Rotation maths and smoothing on stacks of 3x3 matrices (numpy only)."""

import numpy as np


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def between(a, b):
    """The smallest rotation taking direction a to direction b."""
    a, b = unit(a), unit(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -1 + 1e-9:       # opposite: half a turn about any perpendicular
        axis = unit(np.cross(a, [1., 0, 0] if abs(a[0]) < .9 else [0, 1., 0]))
        return 2 * np.outer(axis, axis) - np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def nearest(m):
    """The rotation nearest each matrix of a (..., 3, 3) stack."""
    u, _, vt = np.linalg.svd(m)
    u[..., :, 2] *= np.sign(np.linalg.det(u @ vt))[..., None]
    return u @ vt


def turn(a, b):
    """Degrees between rotations a and b (stacks broadcast)."""
    trace = np.einsum("...ij,...ij->...", a, b)
    return np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))


def to_zxy(m):
    """Degrees (z, x, y) with m = Rz(z) Rx(x) Ry(y), the BVH channel order."""
    x = np.arcsin(np.clip(m[..., 2, 1], -1, 1))
    locked = np.abs(m[..., 2, 1]) > 1 - 1e-9
    z = np.where(locked, np.arctan2(m[..., 1, 0], m[..., 0, 0]), np.arctan2(-m[..., 0, 1], m[..., 1, 1]))
    y = np.where(locked, 0., np.arctan2(-m[..., 2, 0], m[..., 2, 2]))
    return np.degrees(np.stack([z, x, y], -1))


def about(axis, degrees):
    """Rotation matrices about axis "x", "y" or "z"."""
    a = np.radians(degrees)
    c, s, o, i = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    rows = {"x": [i, o, o, o, c, -s, o, s, c], "y": [c, o, s, o, i, o, -s, o, c],
            "z": [c, -s, o, s, c, o, o, o, i]}[axis]
    return np.stack(rows, -1).reshape(*np.shape(a), 3, 3)


def from_zxy(angles):
    angles = np.asarray(angles, float)
    return about("z", angles[..., 0]) @ about("x", angles[..., 1]) @ about("y", angles[..., 2])


def fill(values, known):
    """Linear in time between known rows, held before the first and after the last."""
    values, known = np.asarray(values, float), np.asarray(known, bool)
    at, times = np.flatnonzero(known), np.arange(len(known))
    flat = values.reshape(len(values), -1)
    filled = np.stack([np.interp(times, at, column[at]) for column in flat.T], 1)
    return filled.reshape(values.shape)


def fill_rotations(rotations, known):
    """Rows of (T, ..., 3, 3) between known rows: blended and put back on the rotations."""
    filled = fill(rotations, known)
    gaps = ~np.asarray(known, bool)
    if gaps.any():
        filled[gaps] = nearest(filled[gaps])
    return filled


def smooth_rotations(rotations, fps=30, keep=25.):
    """(T, 3, 3) averaged over neighbouring frames. A neighbour counts less the
    further it is turned (keep: degrees), so a fast blow stays fast."""
    sigma, radius = fps / 30, max(int(round(fps / 15)), 1)       # seconds: 1/30 and 1/15
    out = np.empty_like(rotations)
    for t in range(len(rotations)):
        near = slice(max(0, t - radius), t + radius + 1)
        offsets = np.arange(near.start, near.start + len(rotations[near])) - t
        weight = np.exp(-.5 * (offsets / sigma) ** 2 - .5 * (turn(rotations[near], rotations[t]) / keep) ** 2)
        out[t] = (weight[:, None, None] * rotations[near]).sum(0)
    return nearest(out)


def median_filter(values, radius):
    values = np.asarray(values, float)
    return np.array([np.median(values[max(0, t - radius):t + radius + 1], 0) for t in range(len(values))])


def gaussian(values, sigma):
    """(T, ...) smoothed along time, ends weighted by what exists."""
    values = np.asarray(values, float)
    radius = int(3 * sigma + .5)
    kernel = np.exp(-.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    out = np.empty_like(values)
    for t in range(len(values)):
        lo, hi = max(0, t - radius), min(len(values), t + radius + 1)
        weight = kernel[lo - t + radius:hi - t + radius]
        out[t] = np.tensordot(weight, values[lo:hi], 1) / weight.sum()
    return out


def ranges(flags, first=0):
    """[[first, last]] of every run of true flags, numbered from `first`."""
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(flags, int), 0]))
    return [[int(a) + first, int(b) - 1 + first] for a, b in zip(edges[::2], edges[1::2])]


def shots(cuts, count):
    """[(a, b)] of the shots, b excluded; the whole clip without cuts."""
    return list(cuts) if cuts else [(0, count)]


def ranges_in(flags, cuts):
    """ranges() that end at every cut."""
    return [r for a, b in shots(cuts, len(flags)) for r in ranges(flags[a:b], a)]


def fill_by(values, known, cuts, rotations=False):
    """fill() within each shot; a shot without a known row holds the nearest known one of the clip."""
    values, known = np.asarray(values, float), np.asarray(known, bool)
    at = np.flatnonzero(known)
    out = values[at[np.argmin(np.abs(np.arange(len(known))[:, None] - at), 1)]]
    for a, b in shots(cuts, len(known)):
        if known[a:b].any():
            out[a:b] = (fill_rotations if rotations else fill)(values[a:b], known[a:b])
    return out
