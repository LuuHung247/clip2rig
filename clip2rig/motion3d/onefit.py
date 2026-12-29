"""Where the people and the camera of one shot are, by one robust least-squares fit.

Unknown: the view angle, which way is up, how far under the camera the floor is, how long one unit of the camera's
path is, one size per person, how far off every person is in every frame, and the height of what is not the floor but
stood on. All evidence enters at once, each with its own uncertainty.

Evidence must not grow by what the fit chooses. So people are judged in units of their own size, and moves in the
proportions the picture gives them whatever the lens (Shot.proportions): a shorter lens makes every depth shorter, and
would make everybody steadier. What is one thing or another (one floor or two, a reading right or wrong) is fitted both
ways, and the cheaper one is kept. numpy only. The evidence of a real shot is gathered in evidence.py.
"""

import itertools
import math

import numpy as np

from clip2rig.motion3d import maths, pin, skeleton, sway

index = skeleton.NAMES.index
FEET = [[index(side + joint) for joint in ("Foot", "ToeBase")] for side in ("Left", "Right")]

# Why the numbers are what they are: docs/motion3d/MEASURED.md
# Student t of evidence that is hardly ever or seldom far wrong, and that at times is of something else altogether
HARDLY, SELDOM, AT_TIMES = 5., 3., 1.
# Priors. Relative ones are logarithms; lengths are cm of a person of the size they were read at.
SIZE = .05              # adults differ in height by so much
VIEW, VIEW_SPREAD = 40., .25    # degrees, vertical: the lenses films use
FLOOR_UNDER, FLOOR_SPREAD = 150., 300.  # a camera at a standing person's height, or on a crane; a stage as well
STEP = 50.              # cm from one level people stand on to the next: a stair, a chair, seldom a stage
PATH_UNIT, UNIT_SPREAD = 200., 1.5      # cm: a solve's unit is of the order of its subject's distance
WRONG_UP = 10.          # degrees a reading of the vertical is off when it is wrong
DEPTH = .005            # share a read depth is off at least; else as far as its two ways to it part
SHOWN = 1.5             # a foot's speed over the one the film shows
FLAT, FLAT_SPREAD = 1.25, .25   # the reading flattens a step along the ray: true over read, and how that varies
FOOT, ANYBODY = 3., 10.         # cm a foot at rest is off its spot and the floor; anybody's lowest point off the floor
LASTS = 1.              # seconds such a height stays off alike
PLANE = .08             # of the floor's depth under the camera, read off the solve's scene points
LEVEL = np.log(STEP / FOOT)             # log likelihood that a level costs: its height was free and is told to FOOT
# The search: most steps of one, the log likelihood gained by a last one, and unknowns this near are one answer
STEPS, ENDED, SAME = 40, 1e-3, .02


def tangent(up):
    """(3, 2) two directions across `up`."""
    first = maths.unit(np.cross(up, [0, 0, 1.] if abs(up[2]) < .9 else [1., 0, 0]))
    return np.stack([first, np.cross(up, first)], 1)


def stretches(height, lasts):
    """[(a, b)] of the runs that `height` (T,) keeps to one level, by the levels that explain it with the fewest steps.
    lasts: frames one error stays."""
    count, every = len(height), max(int(lasts / 10), 1)
    cells = [height[a:a + every] for a in range(0, count, every)]
    value, weight = np.array([np.median(c) for c in cells]), np.array([len(c) for c in cells]) / lasts
    sums = [np.r_[0., np.cumsum(weight * value ** k)] for k in (0, 1, 2)]
    best, since = np.r_[0., np.full(len(value), np.inf)], np.zeros(len(value) + 1, int)
    for b in range(1, len(value) + 1):
        w, m, q = (v[b] - v[:b] for v in sums)
        cost = best[:b] + .5 * np.maximum(q - m ** 2 / w, 0) / pin.BODY ** 2 + LEVEL
        since[b] = cost.argmin()
        best[b] = cost[since[b]]
    ends = [len(value)]
    while ends[-1]:
        ends.append(since[ends[-1]])
    ends = [min(e * every, count) for e in reversed(ends)]
    return list(zip(ends, ends[1:]))


def aimed(ray, ratio):
    """(T, 3, 3) how a body read with one focal length turns when the lens is `ratio` times as long: it keeps
    facing the line of sight as it did. ray (T, 2): its place in the picture, x and y over depth."""
    ratio = np.broadcast_to(ratio, len(ray))
    return np.array([maths.between(np.r_[u, -1.], np.r_[u / k, -1.]) for u, k in zip(ray, ratio)])


class Rows:
    """Sum of residual rows: cost, gradient and normal matrix. A row is d numbers under one robust weight."""

    def __init__(self, count, honest=False):
        """honest: a row counts for no more than one of its kind tells on average (Fisher information); near its middle
        a Student t is steeper than it is narrow."""
        self.count, self.cost, self.parts, self.honest = count, 0., [], honest

    def add(self, at, slope, off, tail=None, weight=1.):
        """at (m, k) unknowns, slope (m, d, k), off (m, d), in standard deviations. tail: degrees of freedom of a
        Student t, None for a Gaussian."""
        square, d = (off ** 2).sum(1), off.shape[1]
        trust = np.full(len(off), float(weight))
        if tail is None:
            self.cost += .5 * float((trust * square).sum())
        else:
            self.cost += .5 * float((trust * (tail + d) * np.log1p(square / tail)).sum())
            each = (tail + d) / (tail + square)
            trust = trust * (np.minimum(each, (tail + d) / (tail + d + 2)) if self.honest else each)
        self.parts.append(((at[:, :, None] * self.count + at[:, None, :]).ravel(),
                           np.einsum("m,mdi,mdj->mij", trust, slope, slope).ravel(), at.ravel(),
                           np.einsum("m,mdi,md->mi", trust, slope, off).ravel()))

    def one(self, at, off, sigma, tail=None):
        self.add(np.array([[at]]), np.array([[[1 / sigma]]]), np.array([[off / sigma]]), tail)

    def close(self):
        cells, square, rows, slope = (np.concatenate(v) for v in zip(*self.parts))
        self.matrix = np.bincount(cells, square, self.count ** 2).reshape(self.count, self.count)
        self.gradient = np.bincount(rows, slope, self.count)
        self.parts = []
        return self


# the unknowns: log lens ratio, up (2, about the present one), floor (metres), log cm per unit, log sizes, log depths
LENS, UP, FLOOR, UNIT, SIZES = 0, slice(1, 3), 3, 4, 5


class Shot:
    """The rows of one shot; see fit() for `given`. An answer is x, `up`, and what the fit has to choose between:
    `stands` (P, T), the level each person is on (0: the floor), and `ups`, how far each vertical is believed."""

    def __init__(self, given):
        self.given, self.people = given, given["persons"]
        self.fps, self.turns, self.zoom = given["fps"], given["turns"], given["zoom"]
        self.frames, self.persons = len(self.turns), len(self.people)
        self.path, self.lasts = given.get("path"), max(LASTS * self.fps, 1.)
        self.levels = SIZES + self.persons * (1 + self.frames)       # unknowns but the heights of levels 1.. (metres)
        self.stands, self.ups = np.zeros((self.persons, self.frames), int), []
        self.logs = [self._depths(one) for one in self.people]
        self.rel, self.flat = [one["rel"] for one in self.people], FLAT
        self.paces = [SHOWN * self._trunk(one) for one in self.people]     # cm/s for each trunk length a second
        self.pushes = [self._push(self.start(), p) for p in range(self.persons)]

    @property
    def count(self):
        return self.levels + self.stands.max(initial=0)

    def depth_at(self, p, t):
        return SIZES + self.persons + p * self.frames + t

    @staticmethod
    def _trunk(one):
        """Cm of the length the speeds of the feet are told in."""
        middle = lambda joint: one["rel"][:, [index("Left" + joint), index("Right" + joint)]].mean(1)
        return float(np.median(np.linalg.norm(middle("Arm") - middle("UpLeg"), axis=1)[one["read"]]))

    def _depths(self, one):
        """(two logs of the depth (T,), their sigma): FAB's own, and the one that fits its picture points best."""
        read = one["read"]
        first, second = (maths.fill(np.log(np.maximum(one[key], 1.) * self.zoom), read) for key in ("depth", "depth2d"))
        apart = np.abs(first - second - np.median((first - second)[read]))
        second = second + np.median((first - second)[read])
        return first, second, float(np.hypot(DEPTH, 1.48 * np.median(apart[read])))

    def _push(self, x, p):
        """How hard the person speeds up across the ray (cm/s2 a direction), which the picture shows: along it they do
        the same. Half a second of sway.PUSH beside it."""
        lag, read = max(int(round(sway.PUSH_FOR * self.fps)), 1), self.people[p]["read"]
        t = np.arange(lag, max(self.frames - lag, lag))
        t = t[read[t] & read[t - lag] & read[t + lag]]
        if not len(t):
            return sway.PUSH
        before, now, after = (self.place(x, p, t + d, np.zeros(len(t), int))[0] for d in (-lag, 0, lag))
        change, ray = (before - 2 * now + after) * (self.fps / lag) ** 2, self.ray(p)[t]
        across = np.linalg.norm(change - (change * ray).sum(1)[:, None] * ray, axis=1)
        share = len(t) / (len(t) + .5 * self.fps)
        return np.sqrt(share * np.median(across) ** 2 / np.log(4) + (1 - share) * sway.PUSH ** 2)

    def start(self):
        x = np.zeros(self.levels)
        if not self.given.get("tied") and self.given["view"]:
            x[LENS] = self.given["view"][0][0]
        for p in range(self.persons):
            x[self.depth_at(p, np.arange(self.frames))] = x[LENS] + maths.median_filter(self.logs[p][0],
                                                                              max(int(.75 * pin.HOLD * self.fps), 1))
        x[FLOOR] = FLOOR_UNDER / 100
        if self.path is not None:
            x[UNIT] = np.log(PATH_UNIT)
        return x

    def low(self, x, up):
        """(P, T) height of everybody's lowest foot against the camera's start, NaN where not read."""
        low = np.full((self.persons, self.frames), np.nan)
        for p, one in enumerate(self.people):
            t = np.flatnonzero(one["read"])
            low[p, t] = np.min([self.place(x, p, t, np.full(len(t), j))[0] @ up for side in FEET for j in side], 0)
        return low

    def stand(self, x, up, stands, grown=None):
        """(x with the heights of its levels, those levels) for `stands` (P, T) told by any numbers.
        grown: this person's size is right, and all are on their floor at the size that takes."""
        if not self.persons:
            return x, stands
        x, low = x[:self.levels].copy(), self.low(x, up)
        if grown is not None:
            own = np.nanmedian(low, 1)
            more = np.log(own[grown] / own)
            x[SIZES:SIZES + self.persons] += more
            x[self.depth_at(np.arange(self.persons)[:, None], np.arange(self.frames))] += more[:, None]
            low = low * np.exp(more)[:, None]
        names, number = np.unique(stands, return_inverse=True)
        high = np.array([np.nanmedian(low[stands == name]) for name in names]) / 100
        x[FLOOR] = -high[0]
        return ranked(np.r_[x, high[1:] - high[0]], number.reshape(stands.shape), self.levels)

    def aim(self, x):
        """The bodies turned to the line of sight of the present lens."""
        self.rel = [np.einsum("tij,tkj->tki", aimed(one["ray"], self.zoom * np.exp(x[LENS])), one["rel"])
                    for one in self.people]

    def ray(self, p):
        """(T, 3) lines of sight to a person: through any lens the same in proportions()."""
        return maths.unit(np.einsum("tij,tj->ti", self.turns, np.c_[self.people[p]["ray"] / self.zoom[:, None],
                                                                     -np.ones(self.frames)]))

    def proportions(self, x, t):
        """(m, 3, 3) that make the world's depth, as the camera sees it, as short as its lens ratio L makes it long:
        there a reading looks the same whatever the lens."""
        back = self.turns[t][:, :, 2]
        return np.eye(3) + (np.exp(-x[LENS]) - 1) * back[:, :, None] * back[:, None, :]

    def place(self, x, p, t, joint):
        """(place (m, 3) of a joint in the shot's world, its slope (m, 3, 4) by lens, unit, size and depth)."""
        turn = lambda v: np.einsum("mij,mj->mi", self.turns[t], v)
        ray = self.people[p]["ray"][t] / (self.zoom[t] * np.exp(x[LENS]))[:, None]
        far = np.exp(x[self.depth_at(p, t)])[:, None]
        root, body = turn(far * np.c_[ray, -np.ones(len(t))]), turn(np.exp(x[SIZES + p]) * self.rel[p][t, joint])
        eye = np.zeros((len(t), 3)) if self.path is None else np.exp(x[UNIT]) * self.path[t]
        lens = turn(np.c_[-far * ray, np.zeros(len(t))])
        return root + body + eye, np.stack([lens, eye, body, root], 2)

    def columns(self, p, *frames):
        """Unknowns of place(), the depth once per given frame array."""
        m = len(frames[0])
        return np.stack([np.full(m, LENS), np.full(m, UNIT), np.full(m, SIZES + p),
                         *(self.depth_at(p, t) for t in frames)], 1)

    def rows(self, x, up, honest=False):
        rows = Rows(self.count, honest)
        self._shared(rows, x, up)
        for p in range(self.persons):
            self._depth(rows, x, p)
            self._smooth(rows, x, p)
            self._still(rows, x, p, up)
            self._heights(rows, x, p, up)
        for k in range(self.levels, self.count):
            step = x[k] - (x[k - 1] if k > self.levels else 0.)
            slope = np.array([[[1. if k > self.levels else 0., 1.]]]) * [-1, 1]
            rows.add(np.array([[k - 1, k]]), slope * 100 / STEP, np.array([[step * 100 / STEP]]), AT_TIMES)
        return rows.close()

    def _shared(self, rows, x, up):
        given = self.given
        rows.one(LENS, x[LENS] - given["middle"], VIEW_SPREAD, SELDOM)
        if given.get("tied"):
            rows.one(LENS, x[LENS], given["tied"])
        for value, sigma in given["view"]:
            rows.one(LENS, x[LENS] - value, sigma, SELDOM)
        for direction, sigma, tail in self.ups:
            off = tangent(up).T @ (up - maths.unit(direction)) / np.radians(sigma)
            rows.add(np.array([[1, 2]]), np.eye(2)[None] / np.radians(sigma), off[None], tail)
        rows.one(FLOOR, x[FLOOR] - FLOOR_UNDER / 100, FLOOR_SPREAD / 100)
        for at, (size, sigma, tail) in enumerate(given.get("sizes") or [(0., SIZE, HARDLY)] * self.persons, SIZES):
            rows.one(at, x[at] - size, sigma, tail)
        if self.path is None:
            rows.one(UNIT, x[UNIT], 1.)
            return
        rows.one(UNIT, x[UNIT] - np.log(PATH_UNIT), UNIT_SPREAD, SELDOM)
        if given.get("plane"):          # the floor under the solve's scene points is the floor under the feet
            per = 100 / given["plane"] / np.exp(x[UNIT]) / PLANE
            rows.add(np.array([[UNIT, FLOOR]]), np.array([[[per * x[FLOOR], -per]]]),
                     np.array([[1 / PLANE - per * x[FLOOR]]]), AT_TIMES)

    def _depth(self, rows, x, p):
        t = np.flatnonzero(self.people[p]["read"])
        first, second, sigma = self.logs[p]
        at = np.stack([np.full(len(t), LENS), np.full(len(t), SIZES + p), self.depth_at(p, t)], 1)
        for told in (first, second):
            rows.add(at, np.tile(np.array([-1., -1, 1]) / sigma, (len(t), 1, 1)),
                     ((x[at[:, 2]] - told[t] - x[LENS] - x[SIZES + p]) / sigma)[:, None], SELDOM,
                     .5 / max(sway.WRONG_FOR * self.fps, 1.))

    def _smooth(self, rows, x, p):
        """The root speeds up along the ray as hard as across it."""
        m = np.arange(1, self.frames - 1)
        if not len(m):
            return
        sigma = self.pushes[p] * np.sqrt(max(sway.PUSH_FOR * self.fps, 1.)) / self.fps ** 2 * np.exp(x[SIZES + p])
        back, short = self.turns[m][:, :, 2], self.proportions(x, m)
        ray = np.einsum("mij,mj->mi", short, self.ray(p)[m]) / sigma
        parts = [self.place(x, p, m + d, np.zeros(len(m), int)) for d in (-1, 0, 1)]
        change = parts[0][0] - 2 * parts[1][0] + parts[2][0]
        off = (change * ray).sum(1)
        each = [share * np.einsum("mdk,md->mk", slope, ray) for share, (_, slope) in zip((1., -2., 1.), parts)]
        total = sum(e[:, :3] for e in each)
        total[:, 0] -= (change * back).sum(1) * (back * ray).sum(1)
        total[:, 2] -= off
        rows.add(self.columns(p, m - 1, m, m + 1), np.concatenate([total, *(e[:, 3:] for e in each)], 1)[:, None],
                 off[:, None], SELDOM)

    def _still(self, rows, x, p, up):
        """A foot moves over the ground no faster than the film shows. The picture shows that across the ray; along
        it only as steeply as the ray meets the floor."""
        one, half = self.people[p], max(int(round(pin.HOLD / 2 * self.fps)), 1)
        middle = np.arange(half, max(self.frames - half, half))
        middle = middle[one["read"][middle - half] & one["read"][middle + half]]
        size, last = np.exp(x[SIZES + p]), 2 * half / self.fps
        for side, k in np.ndindex(2, 2):
            joint, speed = FEET[side][k], one["speed"][:, side, k]
            t = middle[np.isfinite(speed[middle])]
            if not len(t):
                continue
            (a, slope_a), (b, slope_b) = (self.place(x, p, t + d, np.full(len(t), joint)) for d in (-half, half))
            ray, back, short = self.ray(p)[t], self.turns[t][:, :, 2], self.proportions(x, t)
            step = (self.rel[p][t + half, joint] - self.rel[p][t - half, joint])[:, 2]
            missing = ((self.flat - 1) * size * step)[:, None] * back
            floor = maths.unit(up + np.expm1(x[LENS]) * (back @ up)[:, None] * back)
            move = self.paces[p] * speed[t] * last
            across = np.hypot(move, FOOT) * size
            along = np.linalg.norm([move / np.maximum(np.abs((floor * ray).sum(1)), 1e-6), FLAT_SPREAD * step,
                                    np.full(len(t), pin.BODY)], axis=0) * size
            seen = ray[:, :, None] * ray[:, None, :]
            scale = (np.eye(3) - seen) / across[:, None, None] + seen / along[:, None, None]
            whole, moved = scale @ short, b - a + missing
            off = np.einsum("mij,mj->mi", whole, moved)
            first, second = -whole @ slope_a, whole @ slope_b
            total = first[:, :, :3] + second[:, :, :3]
            total[:, :, 0] -= np.einsum("mij,mj->mi", scale, back) * ((back * moved).sum(1) / np.exp(x[LENS]))[:, None]
            total[:, :, 2] += np.einsum("mij,mj->mi", whole, missing) - off
            rows.add(self.columns(p, t - half, t + half),
                     np.concatenate([total, first[:, :, 3:], second[:, :, 3:]], 2), off, AT_TIMES, 1 / (2 * half))

    def _heights(self, rows, x, p, up):
        """Feet at rest are on their level, nobody is under the floor, and somebody's lowest point is mostly on it."""
        one, high = self.people[p], np.r_[0., 100 * x[self.levels:]]
        read, lean = np.flatnonzero(one["read"]), self.turns[:, :, 2] @ up
        size = np.exp(x[SIZES + p]) * np.sqrt(1 + np.expm1(2 * x[LENS]) * lean ** 2)
        tall = np.einsum("tij,tkj->tki", self.turns, self.rel[p]) @ up      # of every joint over the root

        def add(t, joint, sigma, tail, level):
            """level (T,): the one the joint is on, or None: it may be anywhere over the floor."""
            place, slope = self.place(x, p, t, joint)
            on = np.zeros(len(t), int) if level is None else level[t]
            height = place @ up + 100 * x[FLOOR] - high[on]
            use = np.flatnonzero(height < (0 if level is None else np.inf))
            if not len(use):
                return
            t, place, slope, on, sigma = t[use], place[use], slope[use], on[use], (sigma * size[t])[use]
            off = height[use] / sigma
            total = np.c_[np.einsum("mdk,d->mk", slope, up), place @ tangent(up), np.full(len(t), 100.),
                          np.where(on, -100., 0.)] / sigma[:, None]
            total[:, 2] -= off
            shared = np.tile([1, 2, FLOOR], (len(t), 1))
            at = np.c_[self.columns(p, t), shared, np.where(on, self.levels + on - 1, FLOOR)]
            rows.add(at, total[:, None], off[:, None], tail, 1 / self.lasts)

        for side in (0, 1):
            speed = one["speed"][:, side].min(1)
            t = read[np.isfinite(speed[read])]
            lower = np.array(FEET[side])[tall[t][:, FEET[side]].argmin(1)]
            add(t, lower, np.hypot(FOOT, pin.HOLD / 2 * self.paces[p] * speed[t]), AT_TIMES, self.stands[p])
        lowest = tall[read].argmin(1)
        add(read, lowest, ANYBODY, SELDOM, None)        # surer than that and it would lift resting feet
        add(read, lowest, ANYBODY, AT_TIMES, self.stands[p])


def ranked(x, stands, levels):
    """(x, stands) with the levels numbered from the lowest, which is the floor."""
    high = np.r_[0., x[levels:]]
    order = np.argsort(high, kind="stable")
    x, high = x.copy(), high[order]
    x[levels:], x[FLOOR] = high[1:] - high[0], x[FLOOR] - high[0]
    return x, np.argsort(order)[stands]


def fit(given):
    """The fit of one shot, `given` being

    fps; turns (T, 3, 3) of the camera, to the axes it had when the shot began; zoom (T,) its focal length over the
    one the readings were made with; path (T, 3) of a travelling camera in the solve's units, or None;
    persons  [{rel (T, J, 3) joints from the root as the camera sees them, cm; ray (T, 2) the root's x and y over its
             depth; depth, depth2d (T,) two readings of that depth; read (T,); speed (T, 2 feet, ankle and toe)}],
             each read somewhere
    view     [(log of the focal length over the one used, sigma)]; middle: the same for a lens of VIEW degrees
    tied     sigma of the same log about 0, where turns or path only fit the film with the lens they were solved with
    ups      [(name, direction, sigma in degrees, its Student t, chance that it is of something else; else 0)]
    plane    units of the path that the floor lies under the camera's start, or None
    sizes    (log size, sigma) per person where known already: kept, whatever this shot says

    Returns lens (ratio; the bodies are to be turned to it with aimed()), up, floor (cm under the camera's start),
    unit (cm), sizes, depth (P, T); levels, cm over that floor, that people stand on as well; either: whether somebody's
    size and a step they stand on cannot be told apart; and sure, the standard deviations: lens, unit, sizes and wander
    as shares; infinite, and settled False, where the search did not come to an end."""
    known = given.get("sizes")
    shot, tries = Shot({**given, "sizes": known and [(size, 1e-3, None) for size, _ in known]}), []
    for ups, price in _believed(given["ups"]):
        up = maths.unit(np.sum([maths.unit(way) / sigma ** 2 for way, sigma, _ in ups], 0))
        shot.aim(shot.start())
        for stands, grown in layouts(shot, up):
            x, stands = shot.stand(shot.start(), up, stands, grown)
            tries.append(_search(shot, {"x": x, "up": up, "stands": stands, "ups": ups, "odds": price}))
    tries = _apart(shot, tries + _lowered(shot, min(tries, key=lambda one: one["price"])))
    best = tries[0]
    x = best["x"]
    spread = _spread(shot, tries, known)
    sure = np.sqrt(np.diag(spread)) if best["settled"] else np.full(shot.levels, np.inf)
    people = slice(SIZES, SIZES + shot.persons)
    frames = [shot.depth_at(p, np.arange(shot.frames)) for p in range(shot.persons)]
    moves = shot.path is not None
    return {"lens": float(np.exp(x[LENS])), "up": best["up"], "floor": float(100 * x[FLOOR]),
            "unit": float(np.exp(x[UNIT])) if moves else None, "sizes": np.exp(x[people]),
            "depth": np.array([np.exp(x[at]) for at in frames]).reshape(shot.persons, shot.frames),
            "levels": 100 * x[shot.levels:],
            "either": any(np.abs(one["x"][people] - x[people]).max(initial=0) > 2 * SIZE for one in tries
                          if best["price"] - one["price"] > np.log(.01)),
            "settled": best["settled"],
            "sure": {"lens": float(sure[LENS]), "up": float(np.degrees(sure[UP]).max()), "floor": float(100 * sure[FLOOR]),
                     "unit": float(sure[UNIT]) if moves else None, "sizes": sure[people],
                     "wander": [_wander(spread[np.ix_(at, at)]) for at in frames]}}


def _believed(ups):
    """[(the verticals as (direction, sigma, tail), what it costs to believe so)]: each reading that may be of something
    else right or wrong."""
    for wrong in itertools.product(*((False, True) if chance else (False,) for *_, chance in ups)):
        yield ([(way, *((WRONG_UP, AT_TIMES) if bad else (sigma, tail)))
                for (_, way, sigma, tail, _), bad in zip(ups, wrong)],
               -sum(np.log(chance if bad else 1 - chance) for (*_, chance), bad in zip(ups, wrong)))


def layouts(shot, up):
    """[(stands, grown)] of Shot.stand() to start from: one floor for all, everybody on a level of their own, a level
    for every height somebody keeps to for a while, and one floor with one person's size right."""
    one = np.zeros((shot.persons, shot.frames), int)
    each, kept = one.copy(), []
    low = shot.low(shot.start(), up)
    for p, height in enumerate(low):
        read = np.flatnonzero(np.isfinite(height))
        kept += [(np.median(height[read[a:b]]), p, read[a] if a else 0) for a, b in stretches(height[read], shot.lasts)]
    high = np.sort([k[0] for k in kept])
    for value, p, a in sorted(kept, key=lambda k: k[1:]):
        each[p, a:] = np.count_nonzero(np.diff(high[high <= value]) > ANYBODY)
    own = np.nanmedian(low, 1)
    return [(one, None)] + [(one + np.arange(shot.persons)[:, None], None)] * (shot.persons > 1) \
        + [(each, None)] * bool((each != each[:, :1]).any()) \
        + [(one, p) for p in range(shot.persons) if shot.persons > 1 and (own / own[p] > 0).all()]


def _search(shot, start):
    """An answer followed to its least cost. price: that cost and what its choices cost, a log likelihood."""
    x, up, settled = start["x"], start["up"], True
    shot.stands, shot.ups = start["stands"], start["ups"]
    shot.aim(x)
    for _ in range(1 + shot.count - shot.levels):
        x, shot.stands = ranked(x, shot.stands, shot.levels)
        x, up, cost, ended = _descend(shot, x, up)
        settled &= ended
        if (x[shot.levels:] >= 0).all():
            break
    steps, moments = (shot.stands[:, 1:] != shot.stands[:, :-1]).sum(1), math.ceil(shot.frames / shot.lasts)
    choice = start["odds"] + (shot.count - shot.levels) * LEVEL \
        + sum(math.log(math.comb(max(moments, k), k)) for k in map(int, steps))
    return {**start, "x": x, "up": up, "settled": settled, "price": cost + choice, "stands": shot.stands,
            "rel": shot.rel}


def _lowered(shot, best):
    """The answers that put a level of the best one on the floor, one after the other."""
    found, k = [], 1
    while k <= best["stands"].max(initial=0):
        stands = np.where(best["stands"] == k, 0, best["stands"])
        one = _search(shot, {**best, "x": np.delete(best["x"], shot.levels + k - 1), "stands": stands - (stands > k)})
        found.append(one)
        best, k = (one, k) if one["price"] < best["price"] else (best, k + 1)
    return found


def _shift(one, other, count):
    """The first `count` unknowns of `other` less those of `one`, up about that of `one`."""
    shift = other["x"][:count] - one["x"][:count]
    shift[UP] = tangent(one["up"]).T @ other["up"]
    return shift


def _apart(shot, tries):
    """The tries, best first, without those that ended where a better one did."""
    kept = []
    for one in sorted(tries, key=lambda one: one["price"]):
        if all(one["ups"] is not other["ups"] or np.abs(_shift(other, one, SIZES + shot.persons)).max() > SAME
               for other in kept):
            kept.append(one)
    return kept


def _spread(shot, tries, known):
    """Covariance of the unknowns but the levels' heights over all answers, each as likely as its price says. Those
    that believe the same verticals are taken to be equally sure."""
    odds, total, found = np.exp([tries[0]["price"] - one["price"] for one in tries]), 0., []
    for one, share in zip(tries, odds / odds.sum()):
        shift = _shift(tries[0], one, shot.levels)
        own = next((spread for ups, spread in found if ups is one["ups"]), None)
        if own is None and share > .01:
            own = _own_spread(shot, one, known)
            found.append((one["ups"], own))
        total = total + share * (np.outer(shift, shift) + (0. if own is None else own))
    return total


def _own_spread(shot, one, known):
    """Covariance of one answer: the evidence's own noise, and a reader that flattens this shot's steps by another share
    than usual, which every frame suffers alike."""
    shot.stands, shot.rel, shot.ups = one["stands"], one["rel"], one["ups"]
    rows = shot.rows(one["x"], one["up"], True)
    spread = np.linalg.inv(rows.matrix + 1e-9 * np.eye(shot.count))
    shot.flat = FLAT + FLAT_SPREAD
    shift = spread @ (shot.rows(one["x"], one["up"], True).gradient - rows.gradient)
    shot.flat = FLAT
    spread += np.outer(shift, shift)
    for at, (_, sigma) in enumerate(known or [], SIZES):
        spread += (sigma ** 2 / spread[at, at] - 1) * np.outer(spread[at], spread[at]) / spread[at, at]
    return spread[:shot.levels, :shot.levels]


def _wander(spread):
    """Standard deviation (T,) of a person's log depth about its mean over the shot: what size and lens leave out."""
    row = spread.mean(1)
    return np.sqrt(np.maximum(np.diag(spread) - 2 * row + row.mean(), 0))


def _solve(shot, matrix, right):
    """np.linalg.solve(matrix, right), each person's distances on their own: they meet only in the other unknowns."""
    rest = np.r_[:SIZES + shot.persons, shot.levels:shot.count]
    small, short, out, each = matrix[np.ix_(rest, rest)], right[rest], np.zeros(shot.count), []
    for p in range(shot.persons):
        own = slice(shot.depth_at(p, 0), shot.depth_at(p, shot.frames))
        side = matrix[own, rest]
        solved = np.linalg.solve(matrix[own, own], np.c_[side, right[own]])
        small, short = small - side.T @ solved[:, :-1], short - side.T @ solved[:, -1]
        each.append((own, solved))
    out[rest] = np.linalg.solve(small, short)
    for own, solved in each:
        out[own] = solved[:, -1] - solved[:, :-1] @ out[rest]
    return out


def _descend(shot, x, up):
    """(x, up, cost, whether it came to an end) at the least cost near x: Gauss-Newton, damped."""
    rows, damping = shot.rows(x, up), 1e-3
    for _ in range(STEPS):
        gain = 0.
        while damping < 1e6:
            move = -_solve(shot, rows.matrix + np.diag(damping * np.diag(rows.matrix) + 1e-9), rows.gradient)
            tried, turned = x + move, maths.unit(up + tangent(up) @ move[UP])
            tried[UP] = 0
            found = shot.rows(tried, turned) if np.abs(move).max() < 3 else None
            if found is not None and found.cost < rows.cost:
                gain, x, up, rows = rows.cost - found.cost, tried, turned, found
                damping = max(damping / 10, 1e-9)
                break
            damping *= 10
        if gain < ENDED:
            return x, up, rows.cost, True
    return x, up, rows.cost, False
