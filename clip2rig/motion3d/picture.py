"""What the picture and the film say of a body as read: its size there, its legs as exchanged."""

import numpy as np

# a frame's status as tools/motion3d_read.py wrote it
NOT_READ, READ, GUESSED = 0, 1, 2



def torso_pixels(raw, read):
    """The person's trunk length in the picture, median over the read frames."""
    asked = raw["asked"].tolist()
    middle = lambda part: (raw["served"][:, asked.index(f"left_{part}")]
                           + raw["served"][:, asked.index(f"right_{part}")]) / 2
    return float(np.median(np.linalg.norm(middle("shoulder") - middle("hip"), axis=1)[read]))


# MHR70 picture points of the left and of the right leg: hip, knee, ankle, big toe, small toe, heel
PICTURE_LEGS = [9, 11, 13, 15, 16, 17], [10, 12, 14, 18, 19, 20]


def exchange_legs(raw, seen, person, swapped):
    """(raw, seen) with a person's two legs exchanged in the picture too, on the frames the pose had them
    exchanged: the picture points and the film patches followed from them."""
    left, right = PICTURE_LEGS
    kp2d, moved, followed = raw["kp2d"].copy(), seen["moved"].copy(), seen["followed"].copy()
    for t in np.flatnonzero(swapped):
        kp2d[t, left + right] = kp2d[t, right + left]
        moved[t, person], followed[t, person] = moved[t, person, ::-1].copy(), followed[t, person, ::-1].copy()
    return {**raw, "kp2d": kp2d}, {**seen, "moved": moved, "followed": followed}


def cut_raw(raw, a, b):
    return {**raw, "kp2d": raw["kp2d"][a:b]}


def cut_seen(seen, a, b):
    """The film evidence of frames [a, b): its last step leads over the cut and is not used."""
    return {**seen, **{k: seen[k][a:b] for k in ("background", "moved", "followed")}}
