"""Per shot: the camera held still, or turned as the solve measured.

The judge is the background: points outside the people, followed through the
film, must land where the camera puts them. Heights of feet cannot see a pan
and the solve's own confidence is not evidence. Where neither camera explains
the background the film camera travels, which the export does not follow, and
that is said.
"""

# pixels of a 1080-line picture after half a second
EXPLAINED = 6.          # a background this close is where the camera says
SHARE = .15             # or this small a part of what it moves with the camera held
BETTER, LEAST = .8, 1.  # the solved camera is taken only when at most this share, and this much closer

LOST = "travelling, not followed"


def judge(held, solved):
    """(take the solved camera, verdict) from how far off each leaves the background."""
    if held is None:
        return False, "no background to judge: held"
    take = solved is not None and solved <= BETTER * held and held - solved >= LEAST
    off = solved if take else held
    if off > max(EXPLAINED, SHARE * held):
        return take, LOST
    return take, "the background agrees with the solved camera" if take else "the camera stands still"
