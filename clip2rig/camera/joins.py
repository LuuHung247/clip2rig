"""Direct picture-to-picture links between sharp frames of a shot.

Point tracks die, or follow the wrong thing, through a whip pan. A sharp frame
from before and one from after still overlap, so they are matched as pictures.
Several motions usually fit some part of the picture (scenery, a character, a
left-over overlay); each is judged by how much of the overlap it really aligns,
and a link is only made when one of them clearly wins.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial

import cv2
import numpy as np

ANCHOR_GAP = 8             # frames per window; its sharpest frame is the anchor
HISTORY = 8                # anchors kept: an older one may see past what hid the scene
SURE_SHARE = .6            # a match this good with the previous anchor needs no second opinion
SHARP_SHARE = .6           # of the usual sharpness, below it a window is blurred and skipped
FEATURES = 2000
MIN_MATCHES = 12
MODELS_TRIED = 4           # motions peeled off the matches one after another
PEAKS = 5                  # translations taken from the phase correlation
SCORE_WIDTH = 320          # alignment is judged on a small picture
BLOCK = 9                  # its local correlation window
AGREE = .7                 # local correlation of aligned content
TEXTURE = 6.               # grey deviation below which a window says nothing
EDGE_BAND = .2             # scenery surrounds the subject: the picture's edge counts double
MIN_OVERLAP = .15          # of the picture that both frames must see
MIN_SHARE = .4             # of the overlap the winner must align
MARGIN = 1.35              # over the best motion that differs from it
CONFIRM = 12.              # work pixels between two routes to the same place
PROPOSALS = 200            # recent matches kept as witnesses

_polishers = ThreadPoolExecutor(PEAKS, thread_name_prefix="polish")   # OpenCV releases the GIL


class View:
    """ORB description of a keyframe, for large jumps and for coming back."""
    orb = None

    def __init__(self, grey, mask):
        if View.orb is None:
            View.orb = cv2.ORB_create(1200, fastThreshold=7)
        self.keys, self.descriptors = View.orb.detectAndCompute(grey, mask)

    def similarity_to(self, other):
        """2x3 similarity taking this view's pixels to the other's, and its inliers."""
        if self.descriptors is None or other.descriptors is None:
            return None, 0
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(self.descriptors, other.descriptors)
        if len(pairs) < 8:
            return None, 0
        source = np.float32([self.keys[m.queryIdx].pt for m in pairs])
        target = np.float32([other.keys[m.trainIdx].pt for m in pairs])
        matrix, inliers = cv2.estimateAffinePartial2D(source, target, ransacReprojThreshold=3.)
        return matrix, 0 if matrix is None else int(inliers.sum())


def jump_guesses(previous, grey, mask, points):
    """Where the points may be after a jump too large for plain optical flow."""
    matrix, inliers = View(previous, mask).similarity_to(View(grey, mask))
    if inliers >= 10:
        yield (points @ matrix[:, :2].T + matrix[:, 2]).astype(np.float32)
    size = (grey.shape[1] // 4, grey.shape[0] // 4)
    usable = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) > 0
    small = [cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.float32)
             for image in (previous, grey)]
    for image in small:                       # hidden parts must not vote for "no motion"
        image -= image[usable].mean() if usable.any() else image.mean()
        image[~usable] = 0
    shift, _ = cv2.phaseCorrelate(*small, cv2.createHanningWindow(size, cv2.CV_32F))
    yield (points + np.multiply(shift, 4)).astype(np.float32)


@dataclass
class Link:
    """Picture at row b = matrix applied to picture at row a (source pixels, edge coords)."""
    a: int
    b: int
    matrix: np.ndarray     # 3x3
    share: float           # of the overlap aligned
    blind: tuple           # (a row, b row): the unlinked stretch before b
    judge: object = None   # 3x3 matrix (source pixels) -> share of the pictures it aligns


def sharpness(grey, mask):
    """Background detail in the weaker direction: a pan blurs only along itself,
    and overlays stay sharp while the scene blurs."""
    small = cv2.GaussianBlur(grey, (3, 3), 0)[::2, ::2]
    usable = mask[::2, ::2] > 0
    if not usable.any():
        return 0.
    return min(float(np.mean(cv2.Sobel(small, cv2.CV_32F, dx, 1 - dx)[usable] ** 2)) for dx in (0, 1))


def candidates(first, second):
    """Similarities (3x3, work pixels) that explain some group of feature matches."""
    found = [np.eye(3)]
    if first[1] is None or second[1] is None:
        return found
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(first[1], second[1])
    if len(pairs) < MIN_MATCHES:
        return found
    source = np.float32([first[0][m.queryIdx].pt for m in pairs])
    target = np.float32([second[0][m.trainIdx].pt for m in pairs])
    left = np.ones(len(pairs), bool)
    for _ in range(MODELS_TRIED):
        if left.sum() < MIN_MATCHES:
            break
        matrix, inliers = cv2.estimateAffinePartial2D(source[left], target[left], ransacReprojThreshold=2.)
        if matrix is None or inliers.sum() < MIN_MATCHES:
            break
        found.append(np.vstack([matrix, [0, 0, 1]]))
        left[np.flatnonzero(left)[inliers[:, 0] > 0]] = False
    return found


def shifts(first, second):
    """Translations at the strongest peaks of the phase correlation: found even
    when the shared strip is too small or too repetitive for features."""
    (image_a, mask_a, scale), (image_b, mask_b, _) = first, second
    size = (2 * image_a.shape[0], 2 * image_a.shape[1])      # no wrap-around
    spectra = []
    for image, mask in ((image_a, mask_a), (image_b, mask_b)):
        detail = image - cv2.blur(image, (BLOCK, BLOCK))
        spectra.append(np.fft.rfft2(np.where(mask > 0, detail, 0), size))
    cross = spectra[1] * np.conj(spectra[0])
    surface = np.fft.irfft2(cross / (np.abs(cross) + 1e-3), size).astype(np.float32)
    for _ in range(PEAKS):
        y, x = np.unravel_index(int(surface.argmax()), size)
        dy, dx = (y - size[0] if y > size[0] // 2 else y), (x - size[1] if x > size[1] // 2 else x)
        cv2.circle(surface, (int(x), int(y)), BLOCK // 2, 0, -1)
        yield np.array([[1, 0, dx / scale], [0, 1, dy / scale], [0, 0, 1.]])


def local_stats(image):
    """Local mean and standard deviation."""
    mean = cv2.blur(image, (BLOCK, BLOCK))
    return mean, np.sqrt(np.maximum(cv2.blur(image * image, (BLOCK, BLOCK)) - mean * mean, 0))


def aligned_share(first, second, matrix):
    """Share of the textured overlap that `matrix` brings into agreement."""
    small_first, mask_first, scale = first
    small_second, mask_second, _ = second
    shrink = np.diag([scale, scale, 1.])
    warp = (shrink @ matrix @ np.linalg.inv(shrink))[:2]
    size = small_second.shape[::-1]
    warped = cv2.warpAffine(small_first, warp, size)
    seen = cv2.warpAffine(mask_first, warp, size, flags=cv2.INTER_NEAREST) & mask_second
    seen = cv2.erode(seen, np.ones((BLOCK, BLOCK), np.uint8)) > 0
    if seen.mean() < MIN_OVERLAP:
        return 0.
    (mean_a, spread_a), (mean_b, spread_b) = local_stats(warped), local_stats(small_second)
    textured = seen & (np.maximum(spread_a, spread_b) > TEXTURE)
    covariance = cv2.blur(warped * small_second, (BLOCK, BLOCK)) - mean_a * mean_b
    score = covariance / np.maximum(spread_a * spread_b, 1e-3)
    weight = np.full(small_second.shape, 2.)
    dy, dx = int(size[1] * EDGE_BAND), int(size[0] * EDGE_BAND)
    weight[dy:-dy, dx:-dx] = 1.
    total = weight[textured].sum()
    return float(weight[textured & (score > AGREE)].sum() / total) if total else 0.


def apart(first, second, size):
    """How far two motions put the picture's corners and centre from each other."""
    width, height = size
    points = np.array([[0, 0, 1], [width, 0, 1], [0, height, 1], [width, height, 1],
                       [width / 2, height / 2, 1]], float).T
    return float(np.linalg.norm((first @ points - second @ points)[:2], axis=0).max())


def polish(first, second, matrix):
    """Sharpen a coarse motion with optical flow between the aligned pictures."""
    grey_first, grey_second, mask = first["grey"], second["grey"], second["mask"]
    size = grey_second.shape[::-1]
    warped = cv2.warpAffine(grey_first, matrix[:2], size)
    seen = cv2.warpAffine(first["mask"], matrix[:2], size, flags=cv2.INTER_NEAREST) & mask
    corners = cv2.goodFeaturesToTrack(warped, 400, .01, 7, mask=seen)
    if corners is None:
        return matrix
    moved, status, _ = cv2.calcOpticalFlowPyrLK(warped, grey_second, corners, None, winSize=(21, 21), maxLevel=2)
    good = status[:, 0] == 1
    if good.sum() < MIN_MATCHES:
        return matrix
    fine, inliers = cv2.estimateAffinePartial2D(corners[good], moved[good], ransacReprojThreshold=1.)
    if fine is None or inliers.sum() < MIN_MATCHES:
        return matrix
    return np.vstack([fine, [0, 0, 1]]) @ matrix


def match(first, second):
    """(work-pixel 3x3, share, clear) taking first to second, or None when too
    little aligns. clear: no other motion explains nearly as much."""
    size = first["grey"].shape[::-1]
    found = candidates(first["features"], second["features"])
    found += _polishers.map(partial(polish, first, second), shifts(first["small"], second["small"]))
    scored = sorted(((aligned_share(first["small"], second["small"], m), m) for m in found),
                    reverse=True, key=lambda item: item[0])
    share, best = scored[0]
    rival = next((s for s, m in scored[1:] if apart(m, best, size) > CONFIRM), 0.)
    return None if share < MIN_SHARE else (best, share, share >= MARGIN * rival)


def judge_motion(first, second, to_source, matrix):
    """Share aligned by a motion someone else proposes, after letting optical
    flow sharpen it, so a nearly right path is not marked down. Flow that walks
    far from the proposal has found its own answer, which is not the path's."""
    scale = first[2]
    shrink = np.diag([scale, scale, 1.])
    work = np.linalg.inv(to_source) @ matrix @ to_source
    pictures = [{"grey": image.astype(np.uint8), "mask": mask} for image, mask, _ in (first, second)]
    sharpened = np.linalg.inv(shrink) @ polish(*pictures, shrink @ work @ np.linalg.inv(shrink)) @ shrink
    share = aligned_share(first, second, work)
    if apart(sharpened, work, pictures[0]["grey"].shape[::-1]) > CONFIRM:
        return share
    return max(share, aligned_share(first, second, sharpened))


class Anchors:
    """Collects the sharpest frame of each window and links it to the previous one."""

    def __init__(self, source_size, work_size):
        ratio = np.divide(source_size, work_size)
        self.to_source = np.diag([*ratio, 1.])
        self.orb = cv2.ORB_create(FEATURES, fastThreshold=7)
        self.best, self.history, self.usual, self.links = None, [], [], []
        self.sharp = []          # every row, to tell where the picture is blurred
        self.groups = 0
        self.proposals = []      # unconfirmed or used placements of one group in another

    def offer(self, row, grey, mask):
        """grey must be the untouched work-size picture."""
        score = sharpness(grey, mask)
        self.sharp.append(score)
        if self.best is None or score > self.best[0]:
            self.best = (score, row, grey, mask)
        if (row + 1) % ANCHOR_GAP == 0:
            self.close()

    def close(self):
        if self.best is None:
            return
        score, row, grey, mask = self.best
        self.best = None
        if self.usual and score < SHARP_SHARE * np.median(self.usual[-8:]):
            return
        self.usual.append(score)
        scale = SCORE_WIDTH / grey.shape[1]
        small = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(mask, small.shape[::-1], interpolation=cv2.INTER_NEAREST)
        anchor = {"row": row, "grey": grey, "mask": mask,
                  "features": self.orb.detectAndCompute(grey, mask),
                  "small": (small.astype(np.float32), small_mask, scale)}
        self.link(anchor)
        self.history = [*self.history, anchor][-HISTORY:]

    def link(self, anchor):
        """Match the previous anchor, or an older one when that is unclear. A
        group of anchors cut off from earlier ones keeps trying to reach back."""
        previous = self.history[-1]["row"] if self.history else anchor["row"]
        self.groups += 1
        anchor.update(group=self.groups, cut=(previous, anchor["row"]), pose=np.eye(3))
        best = self.search(anchor, self.history, SURE_SHARE)
        if best is None:
            return
        other, (matrix, share) = best
        anchor.update(group=other["group"], cut=other["cut"], pose=matrix @ other["pose"])
        older = [o for o in self.history if o["group"] < other["group"]]
        bridge = self.search(anchor, older, MIN_SHARE) if older else None
        if bridge is not None:                      # the whole cut-off group is reachable now
            blind, (other, (matrix, share)) = other["cut"], bridge
            self.merge(anchor, other, matrix @ other["pose"])
        else:
            blind = (previous, anchor["row"])
        matrix = self.to_source @ matrix @ np.linalg.inv(self.to_source)
        judge = partial(judge_motion, other["small"], anchor["small"], self.to_source)
        self.links.append(Link(other["row"], anchor["row"], matrix, share, blind, judge))

    def merge(self, anchor, older, pose):
        """Move the anchor's group into the older group's frame."""
        change = np.linalg.inv(anchor["pose"]) @ pose
        for member in [o for o in self.history if o["group"] == anchor["group"]]:
            member.update(group=older["group"], cut=older["cut"], pose=member["pose"] @ change)
        anchor.update(group=older["group"], cut=older["cut"], pose=pose)

    def search(self, anchor, others, enough):
        """(other, (matrix, share)) of the best trusted match, or None."""
        best = None
        for other in reversed(others):
            found = match(other, anchor)
            if found is None:
                continue
            matrix, share, clear = found
            confirmed = self.confirmed(anchor, other, matrix @ other["pose"])
            trusted = clear and (confirmed or other is self.history[-1])
            if trusted and (best is None or share > best[1][1]):
                best = other, (matrix, share)
            if best is not None and best[1][1] >= enough:
                break
        return best

    def confirmed(self, anchor, other, pose):
        """Has another pair of frames implied the same place? A match that skips
        anchors needs that. The other pair must be apart in time on at least one
        side: neighbours on both sides can share a mistake (a character holding
        its pose). The witness may be ambiguous by itself, the match may not."""
        size = anchor["grey"].shape[::-1]
        key = (anchor["group"], other["group"])
        agreed = any(seen == key and apart(anchor["pose"] @ change, pose, size) < CONFIRM
                     and max(abs(old - other["row"]), abs(new - anchor["row"])) >= ANCHOR_GAP
                     for seen, change, old, new in self.proposals)
        self.proposals.append((key, np.linalg.inv(anchor["pose"]) @ pose, other["row"], anchor["row"]))
        del self.proposals[:-PROPOSALS]
        return agreed
