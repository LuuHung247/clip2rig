"""What the film itself shows, for the camera choice and the foot contacts (OpenCV, CPU).

    python -m tools.motion3d_film --raw DIR

Writes DIR/film.npz beside the readings:
  background  (T, N, 2) tracks of points outside the people, pixels, NaN unseen
  moved       (T, P, 2 feet, 3 points, 2) how far the picture patch under each
              ankle, big toe and heel went to the next frame, pixels
  followed    (T, P, 2, 3) whether that patch could be followed
  view_frames (N,) single pictures GeoCalib was asked about, view_fov (N,) their vertical view angle in degrees,
              view_up (N, 3) up in the camera's axes; missing where GeoCalib cannot run
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clip2rig.camera import gravity, tracks  # noqa: E402
from clip2rig.camera.lk import flow, normalise  # noqa: E402
from clip2rig.motion3d import film, floor  # noqa: E402
from tools import motion3d  # noqa: E402

# MHR70 keypoints: ankle, big toe, heel of the left and of the right foot
FOOT_POINTS = ((13, 15, 17), (14, 18, 20))
LOOKS, LOOKS_IN_ALL = 5, 16     # pictures GeoCalib reads per shot and per clip: 7 s each without a graphics card


class Outside:
    """Everything but the people, with a margin around them."""

    def __init__(self, people, first):
        self.people, self.first = people, first

    def background(self, index, size):
        t = min(max(index - self.first, 0), len(self.people) - 1)
        inside = cv2.resize(self.people[t].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        inside = cv2.dilate(inside, np.ones((9, 9), np.uint8))
        return np.where(inside, 0, 255).astype(np.uint8)


def looked_at(parts):
    """Frames spread over every shot [(a, b, ...)], the same number in each; with too many shots, one in each of the
    longest."""
    each = max(min(LOOKS, LOOKS_IN_ALL // len(parts)), 1)
    longest = sorted(sorted(parts, key=lambda part: part[0] - part[1])[:LOOKS_IN_ALL], key=lambda part: part[0])
    middle = lambda a, b: [(a + b - 1) / 2] if each == 1 else np.linspace(a, b - 1, min(each, b - a))
    return [int(t) for a, b, *_ in longest for t in np.unique(np.round(middle(a, b)))]


def views(video, first, parts):
    """The view_* arrays of film.npz, or nothing."""
    found = gravity.looks(video, [first + t for t in looked_at(parts)])
    if not found:
        return {}
    return {"view_frames": np.array(list(found)) - first, "view_fov": np.array([r.fov_y for r in found.values()]),
            "view_up": np.stack([r.up for r in found.values()])}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--progress", action="store_true", help="print PROGRESS lines for the app")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    readings = motion3d.load_all(args.raw)
    raws = list(readings.values())
    meta = raws[0]["meta"]
    count, first = len(raws[0]["status"]), meta["first"]
    info = {k: meta[k] for k in ("width", "height", "fps")}
    people = np.logical_or.reduce([r["masks"] for r in raws])
    say = (lambda ratio, detail: print(f"PROGRESS {ratio} {detail}", flush=True)) if args.progress else lambda *_: None
    say(.1, "following the background")
    found = tracks.track_background(Path(meta["video"]), info, first, first + count, Outside(people, first))

    size = tracks.work_size(info)
    scale = np.array([info["width"] / size[0], info["height"] / size[1]], np.float32)
    moved = np.zeros((count, len(raws), 2, 3, 2), np.float32)
    followed = np.zeros(moved.shape[:-1], bool)
    before = None
    say(.4, "following the ground under the feet")
    for index, image in tracks.read_frames(Path(meta["video"]), info, [(first, first + count)], size):
        grey, t = normalise(image), index - first
        if before is not None:
            points = np.concatenate([r["kp2d"][t - 1][list(FOOT_POINTS[side])] for r in raws
                                     for side in (0, 1)]).astype(np.float32) / scale - .5
            after, ok = flow(before, grey, points, points, levels=3)
            moved[t - 1] = ((after - points) * scale).reshape(len(raws), 2, 3, 2)
            followed[t - 1] = ok.reshape(len(raws), 2, 3)
        before = grey
    parts = floor.segments(motion3d.solved_camera(readings), first, count)
    say(.6, "reading the view angle")
    seen = views(Path(meta["video"]), first, parts)
    np.savez_compressed(Path(args.raw) / "film.npz", background=found.xy.astype(np.float32), moved=moved,
                        followed=followed, people=list(readings), **seen,
                        stamp=json.dumps(film.stamp(readings)))
    print(args.raw, "frames", count, "background tracks", found.xy.shape[1], "feet followed",
          round(float(followed.mean()), 2), "pictures with a view angle", len(seen.get("view_frames", ())))


if __name__ == "__main__":
    main()
