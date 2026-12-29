"""No shared background: keep the main person at one constant height.

A shot's person is measured in shot units from body joints (the job's rigs, else
a pose read on the key frames: shoulder-hip, eyes-shoulders or shoulder width,
which work when the picture edge cuts the body) or from detector boxes of
someone standing wholly in view. Only the same measure is compared between two
shots, so the odd proportions of drawn characters cancel out. The person stands at the depth the 3D network sees (3D shots)
or on the shot's reference plane (2D shots). Two shots are then scaled so the
heights agree and offset so the feet stay where they were across the cut.
"""

from dataclasses import dataclass

import numpy as np

from clip2rig.camera import geometry
from clip2rig.camera.gravity import trusted_up
from clip2rig.camera.world_place import Transform, plane_depth

# Each measure as a share of standing height. TORSO survives jumps, crouches and
# lying down; the head tilts and the shoulders turn, so they come after it.
TORSO, HEAD, SHOULDERS = .29, .12, .23
SHOULDER_HEIGHT = .82    # where the anchor point (between the shoulders) stands
SOURCES = ("torso", "box", "head", "shoulders")    # most trusted first
MAX_SPREAD = 1.6         # height samples further apart than this measure nothing
JOINT_SCORE = .5         # RTMPose score of a joint that is used
EDGE_PX = .012           # a box this close to the edge (share of height) is cut
UPRIGHT = 1.4            # a box taller than this times its width is someone standing
TYPICAL = 75             # percentile of the measured heights: poses only shorten


@dataclass(frozen=True)
class Person:
    height: float            # shot units
    source: str              # one of SOURCES
    frame: int               # video frame the anchor was read on
    feet: np.ndarray         # shot space
    spread: float = 1.       # largest / smallest height sample


def unproject(frame, pixel, size, depth=None):
    """The shot space point under a pixel, at a depth along the view axis
    (default: the reference plane)."""
    screen = geometry.pixels_to_screen(pixel, *size)
    depth = depth or plane_depth(frame)
    local = np.array([*(screen * depth / geometry.distance_for(frame["fovY"])), -depth])
    return geometry.matrix_from_quat(frame["rotation"]) @ local + frame["position"]


def units_per_pixel(frame, height, depth=None):
    return 2 * (depth or plane_depth(frame)) / geometry.distance_for(frame["fovY"]) / height


def rig_samples(rig, frames, size):
    """(frame, torso length px, anchor pixel, torso box) from one rig on some frames."""
    scale = np.array([size[0] / rig["width"], size[1] / rig["height"]])
    rows = {row["frame"]: row["joints"] for row in rig["frames"]}
    out = []
    for frame in frames:
        joints = {name: np.array([j["x"], j["y"]]) * scale for name, j in (rows.get(frame) or {}).items()
                  if j.get("status") != "missing"}
        if not {"left_shoulder", "right_shoulder", "left_hip", "right_hip"} <= joints.keys():
            continue
        shoulders = (joints["left_shoulder"] + joints["right_shoulder"]) / 2
        torso = float(np.linalg.norm(shoulders - (joints["left_hip"] + joints["right_hip"]) / 2))
        body = np.array([joints[n] for n in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")])
        out.append((frame, torso, shoulders, [*body.min(0), *body.max(0)]))
    return out


# COCO keypoints of the pose model
NOSE, EYES, SHOULDER_PAIR, HIPS = 0, (1, 2), (5, 6), (11, 12)


def pose_samples(poses, size):
    """{source: [(frame, standing height px, anchor pixel, region)]} from the
    joints of the main person. poses: {frame: ((17, 2) pixels, (17,) scores)}.
    A joint near the picture edge is a guess of the model, not a measurement."""
    edge = EDGE_PX * size[1]
    out = {}
    for frame, (points, scores) in sorted(poses.items()):
        points = np.asarray(points, float)
        seen = (np.asarray(scores) >= JOINT_SCORE) & (points >= edge).all(1) & (points <= np.subtract(size, edge)).all(1)
        if not seen[list(SHOULDER_PAIR)].all() or not seen[[NOSE, *EYES]].any():
            continue
        shoulders = points[list(SHOULDER_PAIR)].mean(0)
        found = {"shoulders": (np.linalg.norm(points[5] - points[6]) / SHOULDERS, list(SHOULDER_PAIR))}
        if seen[list(EYES)].all():
            found["head"] = np.linalg.norm(points[list(EYES)].mean(0) - shoulders) / HEAD, [*EYES, *SHOULDER_PAIR]
        if seen[list(HIPS)].all():
            found["torso"] = (np.linalg.norm(points[list(HIPS)].mean(0) - shoulders) / TORSO,
                              [*SHOULDER_PAIR, *HIPS])
        for source, (height, used) in found.items():
            if height > 1:
                out.setdefault(source, []).append(
                    (frame, float(height), shoulders, [*points[used].min(0), *points[used].max(0)]))
    return out


def box_samples(boxes, size):
    """(frame, height px or None, feet pixel or None, head pixel or None, box) of
    the largest box per frame.
    boxes: {frame: (N, 4)} detector boxes in the pixels of `size`."""
    width, height = size
    edge = EDGE_PX * height
    out = []
    for frame, found in sorted(boxes.items()):
        if not len(found):
            continue
        x0, y0, x1, y1 = max(found, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        top, bottom = y0 > edge, y1 < height - edge
        standing = y1 - y0 >= UPRIGHT * (x1 - x0)
        whole = top and bottom and x0 > edge and x1 < width - edge
        middle = (x0 + x1) / 2
        out.append((frame, y1 - y0 if whole and standing else None,
                    np.array([middle, y1]) if bottom else None, np.array([middle, y0]) if top else None,
                    [x0, y0, x1, y1]))
    return out


def _person(source, samples, shot, frames, size, toward_end, depth_of):
    """Person from [(frame, standing height px, anchor pixel, region, lift)]:
    lift is how high the anchor stands, as a share of the height."""
    if not samples:
        return None

    def depth(n, box):
        return depth_of(n, box) if depth_of else None

    heights = [px * units_per_pixel(frames[n], size[1], depth(n, box)) for n, px, _, box, _ in samples]
    height = float(np.percentile(heights, TYPICAL))
    frame, _, pixel, box, lift = (max if toward_end else min)(samples, key=lambda s: s[0])
    up = trusted_up(shot)
    up = geometry.matrix_from_quat(frames[frame]["rotation"])[:, 1] if up is None else up
    feet = unproject(frames[frame], pixel, size, depth(frame, box)) - lift * height * up
    return Person(height, source, frame, feet, float(max(heights) / max(min(heights), 1e-9)))


def measure(shot, rigs, boxes, size, toward_end, depth_of=None, poses=None):
    """{source: Person} of a shot, anchored on the frame nearest its end
    (toward_end) or its start. boxes: {frame: (N, 4)}. poses: {frame: joints of
    the main person} when a pose model ran (see pose_samples). depth_of(frame,
    box) -> distance of what is in the box, shot units."""
    frames = {f["frame"]: f for f in shot["frames"]}
    order = sorted(boxes)
    samples = {}
    for rig in rigs:
        found = rig_samples(rig, order, size)
        if found:
            samples["torso"] = [(n, px / TORSO, at, box, SHOULDER_HEIGHT) for n, px, at, box in found]
            break
    for source, found in pose_samples(poses or {}, size).items():
        samples.setdefault(source, [(*s, SHOULDER_HEIGHT) for s in found])
    # with a pose model, a box only counts as a person where joints were read
    believed = None if poses is None else {s[0] for found in pose_samples(poses, size).values() for s in found}
    samples["box"] = [(n, px, np.array([(box[0] + box[2]) / 2, box[3]]), box, 0.)
                      for n, px, _, _, box in box_samples(boxes, size)
                      if px is not None and (believed is None or n in believed)]
    people = {source: _person(source, found, shot, frames, size, toward_end, depth_of)
              for source, found in samples.items()}
    return {source: person for source, person in people.items() if person}


def rotation_between(a, b):
    """Smallest rotation taking unit vector a onto b."""
    axis, cosine = np.cross(a, b), float(a @ b)
    if cosine < -.999:
        return np.eye(3)     # upside down is a broken estimate, not a place to stand
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + skew + skew @ skew / (1 + cosine)


def subject_link(shot_a, people_a, shot_b, people_b):
    """(Transform B -> A, confidence) or None when the two have no common measure."""
    source = next((s for s in SOURCES if s in people_a and s in people_b
                   and max(people_a[s].spread, people_b[s].spread) <= MAX_SPREAD), None)
    if source is None:
        return None
    a, b = people_a[source], people_b[source]
    scale = a.height / b.height
    ups = trusted_up(shot_a), trusted_up(shot_b)
    both = all(u is not None for u in ups)
    rotation = rotation_between(ups[1], ups[0]) if both else np.eye(3)
    transform = Transform(float(scale), rotation, a.feet - scale * rotation @ b.feet)
    if not transform.plausible():
        return None
    return transform, "medium" if source == "torso" and both else "low"
