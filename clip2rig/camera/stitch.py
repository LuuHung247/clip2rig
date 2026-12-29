"""Joining the two sides of a stretch point tracks could not cross.

planar.py registers frames on tracks; where those are too blurred or too few,
a direct picture match (joins.py) overrules them: the far side is moved onto it,
the blind rows are interpolated and the pair is held together in the refinement.
Also the 2D similarity arithmetic both modules share (solver units: pixels at
1080p height, origin at the image centre, y up).
"""

import numpy as np

UNIT = 540.                # pixels per screen unit at 1080p height
SEQUENTIAL_LIMIT = 4.      # first-pass inlier threshold; blurred frames only match to a few pixels
LINK_TOLERANCE = 15.       # pixels; a path closer than this to a picture match is left alone
LOST_SHARE = .65           # of a row's tracks reaching the next one; fewer means blur
BLUR_SHARE = .6            # of the shot's usual sharpness
MARGIN = 1.35              # a link must align this much more than the tracked path does


def apply(params, points):
    """params (..., 4) = a, b, tx, ty of p' = [[a, -b], [b, a]] p + t."""
    a, b, tx, ty = np.moveaxis(params, -1, 0)
    x, y = points[..., 0], points[..., 1]
    return np.stack([a * x - b * y + tx, b * x + a * y + ty], -1)


def invert(params, points):
    a, b, tx, ty = params
    x, y = points[..., 0] - tx, points[..., 1] - ty
    return np.stack([a * x + b * y, -b * x + a * y], -1) / (a * a + b * b)


def compose(second, first):
    """The similarity that applies `first`, then `second`."""
    a, b = second[0], second[1]
    shift = apply(second, first[2:])
    return np.array([a * first[0] - b * first[1], b * first[0] + a * first[1], *shift])


def link_motion(link, info):
    """A joins.Link (source pixels, y down) as a similarity in solver units."""
    to_pixels = pixel_frame(info)
    m = np.linalg.inv(to_pixels) @ link.matrix @ to_pixels
    return np.array([m[0, 0], m[1, 0], m[0, 2], m[1, 2]])


def pixel_frame(info):
    """3x3 taking solver units to source pixels."""
    unit = info["height"] / (2 * UNIT)
    return np.array([[unit, 0, info["width"] / 2], [0, -unit, info["height"] / 2], [0, 0, 1.]])


def link_entry(link, info):
    """(a, blind stretch, motion, overrules): overrules(path motion) is true when
    the pictures clearly prefer the link to what the tracks said."""
    to_pixels = pixel_frame(info)

    def overrules(path):
        if link.judge is None:
            return True
        a, b, tx, ty = path
        matrix = to_pixels @ np.array([[a, -b, tx], [b, a, ty], [0, 0, 1.]]) @ np.linalg.inv(to_pixels)
        return link.share >= MARGIN * link.judge(matrix)

    return link.a, link.blind, link_motion(link, info), overrules


def disagreement(before, after, motion):
    """Pixels between where the path and the picture match take the screen."""
    grid = np.stack(np.meshgrid([-700., 0., 700.], [-350., 0., 350.]), -1).reshape(-1, 2)
    return float(np.median(np.linalg.norm(apply(after, invert(before, grid)) - apply(motion, grid), axis=1)))


def inverse(params):
    """The similarity that undoes `params`."""
    a, b = params[0], params[1]
    return np.array([a / (a * a + b * b), -b / (a * a + b * b), *invert(params, np.zeros(2))])


def blurred_rows(sharp, visible):
    """Rows whose own place cannot be trusted: a blurred picture, or most
    tracks gone."""
    kept = (visible[1:] & visible[:-1]).sum(1) / np.maximum(1, visible[:-1].sum(1))
    lost = np.r_[False, kept < LOST_SHARE]
    if sharp is not None and len(sharp) == len(visible):
        lost |= sharp < BLUR_SHARE * np.median(sharp)
    return lost


def blind_span(blind, t, blurred):
    """(first, settled): rows [first, settled) are blind, so their place is
    interpolated; rows from `settled` to t hang together and move as one."""
    low, high = blind
    weak = low + 1 + np.flatnonzero(blurred[low + 1:high + 1])
    return (int(weak[0]), int(min(weak[-1] + 1, t))) if len(weak) else (low + 1, high)


def rejoin(t, link, state, points, visible, blurred):
    """Take the picture match's word for row t: place it relative to its row a,
    move the rows that hang together with t along, place again the points born
    in between, and follow the layer the match follows."""
    params, scene, known, score = state
    a, blind, motion = link
    first, settled = blind_span(blind, t, blurred)
    target = compose(motion, params[a])
    correction = compose(inverse(params[t]), target)
    for r in range(settled, t):
        params[r] = compose(params[r], correction)
    params[t] = target
    share = ((np.arange(first, settled) - first + 1) / (settled - first + 1))[:, None]
    params[first:settled] = params[first - 1] + share * (params[settled] - params[first - 1])
    born = np.argmax(visible, axis=0)
    late = np.flatnonzero((born >= first) & (born <= t))
    for column in late:
        row = t if visible[t, column] else born[column]
        scene[column] = invert(params[row], points[row, column])
    known[late], score[late] = True, .5
    both = np.flatnonzero(visible[a] & visible[t] & known)
    if len(both):
        agree = np.linalg.norm(apply(motion, points[a, both]) - points[t, both], axis=1) < 2 * SEQUENTIAL_LIMIT
        score[both] = np.where(agree, 1., .2)
        scene[both[agree]] = invert(params[a], points[a, both[agree]])


def with_joins(points, visible, joins):
    """Extra two-frame tracks that hold each rejoined pair together."""
    if not joins:
        return points, visible
    grid = np.stack(np.meshgrid(np.linspace(-800, 800, 10), np.linspace(-420, 420, 6)), -1).reshape(-1, 2)
    extra = np.full((len(points), len(grid) * len(joins), 2), np.nan, np.float32)
    for k, (a, b, motion) in enumerate(joins):
        columns = slice(k * len(grid), (k + 1) * len(grid))
        extra[a, columns], extra[b, columns] = grid, apply(motion, grid)
    return np.concatenate([points, extra], 1), np.concatenate([visible, np.isfinite(extra[..., 0])], 1)
