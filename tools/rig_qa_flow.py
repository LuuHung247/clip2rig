"""Does the limb on screen move the way the picture under it moves?

Textured points along a forearm or shin are followed over a few frames with
Lucas-Kanade, forward and back, and the joint at its end must have moved as
they did. A wrist that stays behind, a leg folded where nothing is, an arm
drawn swinging while the picture stands still all disagree. A true fast limb
mostly blurs, its points fail the way back and nothing is said. Hidden limbs
and a side that is wrong for a whole shot cannot be seen this way, and a
reading that rides along with another thing is believed. A warning only: a
viewer decides.
"""

import cv2
import numpy as np

from tools.rig_qa_common import findings, frames, ranges

# How long a point is followed, how long one joint must disagree to be told (two
# chains at least: one is a single reading), within what time of each other.
FOLLOW_SECONDS, CHAIN_SECONDS, SPREAD_SECONDS = .125, .08, .25
# Disagreement as a share of the body size. Set on the test clips, where planted
# faults are seen and fast punches and kicks are not; no independent ground.
APART = .3
# Under this share of limbs followed in a window, the limbs were not checked.
SEEN_SHARE, SEEN_SECONDS = .5, 1.
LISTED = 8                   # stretches written out in a note
FLOW_WIDTH, BACK_ERROR, MIN_POINTS = 960, 1., 5
ENDS = {f"{end}_{side}": (f"{parent}_{side}", f"{half} {word}")
        for end, parent, word in (("wrist", "elbow", "wrist"), ("ankle", "knee", "ankle"))
        for side, half in (("L", "left"), ("R", "right"))}
ALONG, ACROSS, ACROSS_SHARE = (0., .12, .25, .4), (-1, 0, 1), .012


def gray_of(frame):
    """(small gray picture, its scale to the frame)."""
    zoom = min(1., FLOW_WIDTH / frame.shape[1])
    small = frame if zoom == 1 else cv2.resize(frame, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), small.shape[1] / frame.shape[1]


def _points(character, t, end, parent):
    """Video pixels along the bone, from its end towards its middle."""
    a, b = (character.xy[t, character.names.index(n)] * character.to_video for n in (end, parent))
    bone = b - a
    side = np.array([-bone[1], bone[0]]) / max(1e-6, np.linalg.norm(bone))
    width = ACROSS_SHARE * character.size[t] * character.to_video[1]
    return [a + bone * u + side * v * width for u in ALONG for v in ACROSS]


class Follow:
    """Feed consecutive frames; .out[(character index, joint)][s] is how far the
    joint's move from frame s over FOLLOW_SECONDS is from the picture's, in body
    sizes."""

    def __init__(self, characters, fps):
        self.characters, self.out, self.chains = characters, {}, []
        self.length = frames(FOLLOW_SECONDS, fps)
        # Where a chain dies before that, what it showed at half the span counts.
        self.short = frames(FOLLOW_SECONDS / 2, fps)
        self.previous = self.t = None

    def add(self, t, gray, zoom, wanted=None):
        """wanted: may a chain of this character start here? (character, t) -> bool."""
        if self.t is not None and t == self.t + 1 and self.chains:
            self._advance(gray)
        elif t - 1 != self.t:
            self.chains = []
        self._finish(t, zoom)
        for character in self.characters:
            if t < len(character.shown) and character.shown[t] and (wanted is None or wanted(character, t)):
                for end, (parent, _word) in ENDS.items():
                    if end in character.names and parent in character.names:
                        start = np.array(_points(character, t, end, parent), np.float32) * zoom
                        self.chains.append([t, character, end, start, start, np.ones(len(start), bool), None])
        self.previous, self.t = gray, t

    def _advance(self, gray):
        points = np.concatenate([chain[4] for chain in self.chains])
        ahead, ok, _ = cv2.calcOpticalFlowPyrLK(self.previous, gray, points, None, winSize=(15, 15), maxLevel=3)
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(gray, self.previous, ahead, None, winSize=(15, 15), maxLevel=3)
        good = (ok.ravel() == 1) & (ok_back.ravel() == 1) & (np.linalg.norm(back - points, axis=1) < BACK_ERROR)
        first = 0
        for chain in self.chains:
            span = slice(first, first + len(chain[4]))
            chain[4], chain[5] = ahead[span], chain[5] & good[span]
            first = span.stop

    def _finish(self, t, zoom):
        keep = []
        for chain in self.chains:
            s, character, end, _start, now, good, _early = chain
            if t - s == self.short < self.length:
                chain[6] = (t, now, good)
            if t - s < self.length:
                keep.append(chain)
            elif not self._compare(chain, t, now, good, zoom) and chain[6] is not None:
                self._compare(chain, *chain[6], zoom)
        self.chains = keep

    def _compare(self, chain, t, now, good, zoom):
        """Store how the drawn joint and the picture moved up to frame t, if the
        points lasted that long."""
        s, character, end, start = chain[:4]
        if good.sum() < MIN_POINTS or t >= len(character.shown) or not character.shown[t]:
            return False
        moved = np.median((now - start)[good], axis=0) / zoom
        j = character.names.index(end)
        drawn = (character.xy[t, j] - character.xy[s, j]) * character.to_video
        size = character.size[s] * character.to_video[1]
        self.out.setdefault((character.index, end), {})[s] = float(np.linalg.norm(drawn - moved) / size)
        return True


def check_flow(characters, apart, shots, fps, size):
    """apart: Follow.out of the whole video; size: (width, height) of it."""
    out, blind = [], []
    follow, chains = frames(FOLLOW_SECONDS, fps), frames(CHAIN_SECONDS, fps, 2)
    for character in characters:
        for end, (_parent, word) in ENDS.items():
            values = np.zeros(len(shots))
            for s, value in apart.get((character.index, end), {}).items():
                if s + follow < len(shots) and shots[s] == shots[s + follow]:
                    values[s] = value
            for item in findings("flow_mismatch", character.id, values > APART, "medium", values, shots,
                                 note=f"{word}: the joint moves differently from the picture under it",
                                 bridge=frames(SPREAD_SECONDS, fps) - 1):
                if (values[item["start"]:item["end"] + 1] > APART).sum() >= chains:
                    item["end"] += follow
                    out.append({**item, "fact": end})
        blind += _unmeasured(character, apart, shots, fps, size)
    return out + _note(blind)


def limbs_followed(characters, apart, shots, fps, size):
    """(followed, possible): limb chains of all people that could be judged."""
    totals = np.zeros(2, int)
    for character in characters:
        followed, possible = _chains(character, apart, shots, fps, size)
        totals += followed.sum(), possible.sum()
    return int(totals[0]), int(totals[1])


def _chains(character, apart, shots, fps, size):
    """(T,) limbs followed from each frame, (T,) limbs in the picture there."""
    count, follow = len(shots), frames(FOLLOW_SECONDS, fps)
    followed, possible = np.zeros(count, int), np.zeros(count, int)
    inside = np.zeros(count, bool)
    inside[:max(0, count - follow)] = shots[:max(0, count - follow)] == shots[follow:]
    for end, (parent, _word) in ENDS.items():
        if end not in character.names or parent not in character.names:
            continue
        points = character.xy[:, [character.names.index(end), character.names.index(parent)]] * character.to_video
        there = inside & character.shown & np.all((points >= 0) & (points < size), axis=(1, 2))
        done = np.zeros(count, bool)
        done[[s for s in apart.get((character.index, end), {}) if s < count]] = True
        possible += there
        followed += done & there
    return followed, possible


def _note(blind):
    """One item for the whole clip from what _unmeasured said of each person.
    It is about the check, not about frames: one question, so the verdict and
    who may dismiss it are those of any medium finding."""
    if not blind:
        return []
    # Only who is asked about is named: an answer given about them alone still fits.
    asked = [b for b in blind if b["severity"] == "medium"] or blind
    return [{"check": "flow_unmeasured", "person": "+".join(b["person"] for b in asked),
             "start": min(b["start"] for b in asked), "end": max(b["end"] for b in asked),
             "severity": asked[0]["severity"], "value": max(b["value"] for b in asked), "whole": True,
             "of": [{key: b[key] for key in ("person", "start", "end")} for b in asked],
             "note": "no motion flow could be measured, so whether arms/legs follow the picture is not checked: "
                     + "; ".join(f"{b['person']} {b['note']}" for b in blind)}]


def _unmeasured(character, apart, shots, fps, size):
    """What one person's limbs could not be checked on, for the stretches where most limbs could not be
    followed (flat drawing, blur, dark): nothing was compared, which is not the
    same as nothing wrong. It asks a viewer when that is most of the person, or
    SEEN_SECONDS or longer in one piece."""
    followed, possible = _chains(character, apart, shots, fps, size)
    half = frames(SEEN_SECONDS / 2, fps)
    blind = np.zeros(len(shots), bool)
    for t in np.flatnonzero(possible):
        near = slice(max(0, t - half), t + half + 1)
        same = shots[near] == shots[t]
        blind[t] = followed[near][same].sum() < SEEN_SHARE * possible[near][same].sum()
    stretches = ranges(blind, shots, bridge=0)
    if not stretches:
        return []
    share = 1 - followed.sum() / possible.sum()
    listed = ", ".join(f"{a + 1}-{b + 1}" for a, b in stretches[:LISTED])
    if len(stretches) > LISTED:
        listed += f" and {len(stretches) - LISTED} more stretches"
    longest = max(b - a + 1 for a, b in stretches)
    visible = share > 1 - SEEN_SHARE or longest >= frames(SEEN_SECONDS, fps)
    return [{"check": "flow_unmeasured", "person": character.id, "start": stretches[0][0], "end": stretches[-1][1],
             "severity": "medium" if visible else "low", "value": round(float(share), 3),
             "note": f"{share:.0%} of samples could not be followed on the picture, film frames {listed}"}]
