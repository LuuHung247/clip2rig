"""Hardening: confidence-weighted, outlier-robust smoothing of bone directions.

A plain low-pass filter treats every frame alike, so one misread frame (a knee
read backwards, an arm snapping across the body) drags its neighbours with it
and the true pose shakes. Here each bone's direction over a run is the
Whittaker smoother solution

    minimise  sum_t w_t (theta_t - z_t)^2  +  lam * sum_t (second difference of theta)^2

where z are the measured directions and w their trust: measured joints pin the
curve, recovered ones pull weakly and unmeasured frames are bridged by the
smoothness term. Two stages:

1. a firm fit at a fixed cutoff, iteratively reweighted (Huber), finds the
   misread frames; each reading is moved to the angle branch nearest the curve,
   so a limb read half a turn off is an outlier rather than a full spin;
2. the final fit uses those weights with a smoothness that loosens where the
   firm curve moves fast (the One Euro idea), so a kick keeps its reach and a
   still limb loses its shake.

Frames whose readings were outvoted, or that go unmeasured too long, are
reported as uncertain. The solve is zero-phase (no lag) and O(T).

Measured on two films with fast dancing and fighting, level 2, against the
One Euro fixed rig: joint jitter p95 -36 % / -39 %, bone snaps over 45 degrees
per frame -64 % / -50 %, elbow/knee side flips -31 % / -26 %, median distance
to measured joints +4 % / +9 %. Flips left are mostly real fast turns
(somersaults) and blur the model cannot read.
"""

import numpy as np

# (cutoff at rest in Hz, extra Hz per rad/s of bone speed) of each smoothing
# level; the cutoff is where the smoother halves a motion's amplitude.
CUTOFF_HZ = {1: (2.4, .9), 2: (1.2, .6), 3: (.6, .35)}
# Cutoff (Hz) of the robust fit that finds misreads and measures bone speed.
FIRM_CUTOFF = {1: 6., 2: 3., 3: 1.5}
ROBUST_PASSES = 3
HUBER_K = 2.5
MIN_SIGMA = np.radians(4.)
# A measured bone whose robust weight ends below this is labelled uncertain.
UNCERTAIN_WEIGHT = .35
# A frame counts as uncertain when at least this many bones are.
UNCERTAIN_FRAME_BONES = 3
# Unmeasured stretches longer than this inside a visible run are uncertain too.
UNCERTAIN_GAP_SECONDS = .25
RIDGE = 1e-6
# Unmeasured samples pull weakly toward the held or interpolated pose, as the
# old filter showed them, so the curve cannot fly off by momentum in a gap.
PRIOR_WEIGHT = .05


def smoothing_lambda(cutoff, rate):
    """lam giving half amplitude at cutoff: the response is 1 / (1 + 16 lam sin^4(pi f / rate))."""
    cutoff = np.minimum(cutoff, rate / 2.5)
    return 1. / (16. * np.sin(np.pi * cutoff / rate) ** 4)


def solve_whittaker(weights, targets, lam):
    """Solve (W + D' L D) x = W z column by column, D the second difference and
    L the smoothness weight of each second difference: a scalar or (T - 2, K).
    weights, targets: (T, K). Banded Cholesky over time, vectorised over columns."""
    weights = np.asarray(weights, float) + RIDGE
    targets = np.asarray(targets, float)
    count, columns = targets.shape
    if count < 3:
        return targets.copy()
    lam = np.broadcast_to(np.asarray(lam, float), (count - 2, columns))
    padded = np.zeros((count + 2, columns))
    padded[2:count] = lam        # padded[i + 2] = lam[i]; zero outside 0..T-3
    before2, before1, here = padded[:count], padded[1:count + 1], padded[2:count + 2]
    a = weights + before2 + 4 * before1 + here
    b = -2 * before1[:-1] - 2 * here[:-1]  # A[i, i+1]
    c = here[:-2]                          # A[i, i+2]
    l0 = np.empty_like(a)
    l1 = np.zeros_like(a)
    l2 = np.zeros_like(a)
    y = np.empty_like(a)
    rhs = weights * targets
    for i in range(count):
        if i >= 2:
            l2[i] = c[i - 2] / l0[i - 2]
        if i >= 1:
            l1[i] = (b[i - 1] - (l2[i] * l1[i - 1] if i >= 2 else 0.)) / l0[i - 1]
        l0[i] = np.sqrt(np.maximum(a[i] - l1[i] ** 2 - l2[i] ** 2, 1e-12))
        y[i] = (rhs[i] - l1[i] * (y[i - 1] if i >= 1 else 0.) - l2[i] * (y[i - 2] if i >= 2 else 0.)) / l0[i]
    x = np.empty_like(a)
    for i in range(count - 1, -1, -1):
        value = y[i]
        if i + 1 < count:
            value = value - l1[i + 1] * x[i + 1]
        if i + 2 < count:
            value = value - l2[i + 2] * x[i + 2]
        x[i] = value / l0[i]
    return x


def adaptive_lambda(curve, rate, rest_cutoff, beta):
    """Per second-difference smoothness: the cutoff rises with the bone's
    angular speed (rad/s), as in the One Euro filter, so a still limb loses
    its shake while a fast kick keeps its reach."""
    speed = np.abs(curve[2:] - curve[:-2]) * rate / 2
    return smoothing_lambda(rest_cutoff + beta * speed, rate)


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def harden(targets, trust, rate, level):
    """targets: (T, K) unwrapped directions (any value where trust is 0),
    trust: (T, K) in [0, 1]. Returns (directions, robust weight per sample)."""
    targets = np.asarray(targets, float)
    trust = np.asarray(trust, float)
    if CUTOFF_HZ.get(level) is None or len(targets) < 3:
        return targets.copy(), np.ones_like(trust)
    rest, beta = CUTOFF_HZ[level]
    weights = lambda robust: np.where(trust > 0, trust * robust, PRIOR_WEIGHT)  # noqa: E731
    # 1. A firm robust fit at a fixed cutoff finds the misread frames and the
    #    true speed of each bone; readings off by a half turn join the branch
    #    nearest the curve, so they count as large residuals, not as a full turn.
    robust = np.ones_like(trust)
    firm = smoothing_lambda(FIRM_CUTOFF[level], rate)
    result = targets
    for _ in range(ROBUST_PASSES):
        result = solve_whittaker(weights(robust), targets, firm)
        targets = result + wrap(targets - result)
        robust = huber(targets - result, trust)
    # 2. The final fit loosens where that curve moves fast, as One Euro does, so
    #    a kick keeps its reach while a still limb loses its shake.
    result = solve_whittaker(weights(robust), targets, adaptive_lambda(result, rate, rest, beta))
    return result, np.where(trust > 0, robust, 0.)


def huber(residual, trust):
    """Huber weights from residuals scaled by each bone's robust spread."""
    residual = np.abs(residual)
    measured = trust > 0
    sigma = np.array([1.4826 * np.median(residual[measured[:, k], k]) if measured[:, k].any() else MIN_SIGMA
                      for k in range(residual.shape[1])])
    limit = HUBER_K * np.maximum(sigma, MIN_SIGMA)
    return np.minimum(1., limit / np.maximum(residual, 1e-9))


def uncertain_mask(trust, robust, rate):
    """(T, K): measured samples the robust passes distrusted, plus long
    unmeasured stretches the smoother had to invent."""
    doubtful = (trust > 0) & (robust < UNCERTAIN_WEIGHT)
    longest = max(1, round(rate * UNCERTAIN_GAP_SECONDS))
    for k in range(trust.shape[1]):
        unmeasured = trust[:, k] <= 0
        start = None
        for t, value in enumerate([*unmeasured, False]):
            if value and start is None:
                start = t
            elif not value and start is not None:
                if t - start > longest:
                    doubtful[start:t, k] = True
                start = None
    return doubtful


def harden_run(angles, trust, rate, level):
    """A visible run of wrapped bone directions (T, K) and their trust: unwrap
    along the readings, then smooth. Returns (directions, uncertain mask)."""
    part = np.array(angles, float)
    for k in range(part.shape[1]):
        known = np.flatnonzero(trust[:, k] > 0)
        if len(known):
            part[:, k] = np.interp(np.arange(len(part)), known, np.unwrap(part[known, k]))
        else:
            part[:, k] = np.unwrap(part[:, k])
    directions, robust = harden(part, trust, rate, level)
    return directions, uncertain_mask(trust, robust, rate)
