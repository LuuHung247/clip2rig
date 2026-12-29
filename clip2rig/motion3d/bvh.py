"""BVH with a moving root: channels Zrotation Xrotation Yrotation, position on the root only."""

import numpy as np

from clip2rig.motion3d import maths


ROTATIONS = "Zrotation Xrotation Yrotation"


def _channels(root):
    return f"CHANNELS 6 Xposition Yposition Zposition {ROTATIONS}" if root else f"CHANNELS 3 {ROTATIONS}"


def _numbers(values):
    return " ".join(f"{v:.6f}" for v in values)


def write(names, parents, offsets, root, rotations, fps):
    """names and parents (parent before child, root first, -1); offsets (J, 3) from
    the parent; root (T, 3) world position; rotations (T, J, 3, 3) local."""
    lines, order = ["HIERARCHY"], []

    def joint(j, depth):
        order.append(j)
        pad, inside = "  " * depth, "  " * (depth + 1)
        lines.extend([f"{pad}{'ROOT' if parents[j] < 0 else 'JOINT'} {names[j]}", pad + "{",
                      f"{inside}OFFSET {_numbers((0, 0, 0) if parents[j] < 0 else offsets[j])}",
                      inside + _channels(parents[j] < 0)])
        children = [c for c, p in enumerate(parents) if p == j]
        for child in children:
            joint(child, depth + 1)
        if not children:
            end = offsets[j] / max(np.linalg.norm(offsets[j]), 1e-9) * min(np.linalg.norm(offsets[j]), 10.)
            lines.extend([inside + "End Site", inside + "{", f"{inside}  OFFSET {_numbers(end)}", inside + "}"])
        lines.append(pad + "}")

    joint(0, 0)
    angles = maths.to_zxy(rotations)
    lines.extend(["MOTION", f"Frames: {len(root)}", f"Frame Time: {1 / fps:.8f}"])
    lines.extend(_numbers(np.r_[root[t], angles[t, order].ravel()]) for t in range(len(root)))
    return "\n".join(lines) + "\n"


def read(text):
    """{names, parents, offsets, root, rotations (T, J, 3, 3), fps} of a file from write().
    Channels in another order than write()'s are refused: the numbers would be taken for other turns."""
    head, motion = text.split("MOTION")
    names, parents, offsets, stack, last, end = [], [], [], [], -1, False
    for line in head.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] in ("ROOT", "JOINT"):
            names.append(words[1])
            parents.append(stack[-1] if stack else -1)
            offsets.append(None)
            last = len(names) - 1
        elif words[0] == "End":
            end = True
        elif words[0] == "{":
            stack.append(None if end else last)
        elif words[0] == "}":
            if stack.pop() is None:
                end = False
        elif words[0] == "CHANNELS" and words != _channels(parents[stack[-1]] < 0).split():
            raise ValueError(f"{names[stack[-1]]}: {' '.join(words)}; "
                             f"only {_channels(parents[stack[-1]] < 0)} is read")
        elif words[0] == "OFFSET" and not end:
            offsets[stack[-1]] = [float(v) for v in words[1:]]
    rows = motion.strip().splitlines()
    fps = 1 / float(rows[1].split()[-1])
    table = np.array([row.split() for row in rows[2:]], float)
    angles = table[:, 3:].reshape(len(table), len(names), 3)
    return {"names": names, "parents": parents, "offsets": np.array(offsets), "root": table[:, :3],
            "rotations": maths.from_zxy(angles), "fps": fps}


def forward(parents, offsets, root, rotations):
    """World (positions (T, J, 3), rotations (T, J, 3, 3)) of every joint."""
    at = np.zeros((len(root), len(parents), 3))
    turned = np.zeros_like(rotations)
    for j, p in enumerate(parents):
        if p < 0:
            at[:, j], turned[:, j] = root, rotations[:, j]
        else:
            at[:, j] = at[:, p] + turned[:, p] @ offsets[j]
            turned[:, j] = turned[:, p] @ rotations[:, j]
    return at, turned
