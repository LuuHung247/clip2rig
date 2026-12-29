"""A reading that names the left leg the right one, for a frame or two."""

import numpy as np

SECONDS = .085      # longest stretch looked for: two frames of 24 fps film
JUMP = .25          # leg lengths the exchange must save between two frames
HALF = .5           # and leave at most this share of the jump


def swaps(left, right, read, fps, frames=None):
    """(T,) True where the two legs are to be exchanged.

    left, right: (T, K, 3) each leg's joints relative to its own hip, in leg
    lengths. Between two neighbouring frames the labels are exchanged when the
    exchanged legs continue and the given ones jump. Jumps no further apart than
    SECONDS belong together: an even number of them begins and ends with the same
    labels, so what is exchanged in between is turned back. An odd number cannot
    be decided and stays. Legs that really cross are close to each other then, so
    exchanging them saves nothing."""
    frames = np.arange(len(read)) if frames is None else frames     # film frame of each row
    reach = max(1, int(round(fps * SECONDS)))

    def apart(a, b):
        return float(np.linalg.norm(a - b, axis=-1).mean())

    jumps = []
    for t in range(1, len(read)):
        if not (read[t - 1] and read[t]) or frames[t] - frames[t - 1] != 1:
            continue
        kept = apart(left[t], left[t - 1]) + apart(right[t], right[t - 1])
        turned = apart(left[t], right[t - 1]) + apart(right[t], left[t - 1])
        if kept - turned > JUMP and turned < HALF * kept:
            jumps.append(t)
    groups = []
    for t in jumps:
        if groups and t - groups[-1][-1] <= reach and read[groups[-1][-1]:t].all():
            groups[-1].append(t)
        else:
            groups.append([t])
    flipped = np.zeros(len(read), bool)
    for group in groups:
        if len(group) % 2 == 0:
            for a, b in zip(group[::2], group[1::2]):
                flipped[a:b] = True
    return flipped
