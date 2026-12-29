"""Cast file of rig_qa (--cast): who must be rigged and what to ignore.

  {"version": 1,
   "rig":    [{"id": "P1", "note": "Dancer: black cap, black T-shirt"}],
   "ignore": [{"who": "spectators at the back", "area": [0, 0, 1, 0.45], "frames": [0, 120]}]}

id is the character id in motion.json. A rig entry may carry "frames": [first,
last] when that person is in the picture only then; without it they are
expected from start to end. area is [left, top, right, bottom] as a
share of the picture, frames is optional and inclusive. A detected person is
ignored when the centre of their box lies in an area, but only while every
listed character already has a rig on a detected person: an ignore area can
never hide a listed person who is missing.

  python -m tools.rig_qa_cast manifest.json OUT_DIR     drafts one file per clip
"""

import json
import sys
from pathlib import Path


class CastError(ValueError):
    pass


def validate(cast):
    if not isinstance(cast, dict) or cast.get("version") != 1:
        raise CastError("The cast file must have version 1.")
    ids = [entry.get("id") for entry in cast.get("rig", [])]
    if not ids or not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids):
        raise CastError("The cast needs a non-empty list of rigs with different ids.")
    for entry in cast["rig"]:
        frames = entry.get("frames", [0, 0])
        if not (isinstance(frames, list) and len(frames) == 2 and 0 <= frames[0] <= frames[1]):
            raise CastError(f"Frame range is not valid: {entry}.")
    for entry in cast.get("ignore", []):
        area = entry.get("area")
        if not (isinstance(area, list) and len(area) == 4 and 0 <= area[0] < area[2] <= 1 and 0 <= area[1] < area[3] <= 1):
            raise CastError(f"Ignored area is not valid: {entry}.")
    return cast


def load(path):
    return validate(json.loads(Path(path).read_text(encoding="utf-8")))


def required(cast, frame=None):
    """Listed ids; with a frame, those expected in the picture at that frame."""
    return [entry["id"] for entry in cast["rig"]
            if frame is None or entry.get("frames", (0, frame))[0] <= frame <= entry.get("frames", (0, frame))[1]]


def ignored(cast, box, frame, size):
    """Is this detected box inside an ignore area at this frame?"""
    x, y = (box[0] + box[2]) / 2 / size[0], (box[1] + box[3]) / 2 / size[1]
    for entry in cast.get("ignore", []):
        first, last = entry.get("frames", (0, float("inf")))
        left, top, right, bottom = entry["area"]
        if first <= frame <= last and left <= x <= right and top <= y <= bottom:
            return True
    return False


def draft(clip):
    """A cast from one manifest.json entry. Areas need a person's eye, so the
    notes are kept and no area is invented. Notes past the number of people are
    remarks about the clip, not one more person."""
    notes = clip["people_notes"][:clip.get("people")]
    return {"version": 1, "rig": [{"id": f"P{i + 1}", "note": note} for i, note in enumerate(notes)],
            "ignore": []}


def main(argv=None):
    manifest, out = argv or sys.argv[1:]
    Path(out).mkdir(parents=True, exist_ok=True)
    for clip in json.loads(Path(manifest).read_text(encoding="utf-8")):
        path = Path(out) / f"{clip['id']}.json"
        path.write_text(json.dumps(validate(draft(clip)), ensure_ascii=False, indent=1), encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
