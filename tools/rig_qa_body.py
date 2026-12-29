"""Two rigs on one body, judged by the person masks tracking kept.

Every member of a scene is tracked alone and its job keeps the mask of the
person it followed. A rig most of whose joints lie on another member's mask,
where that member's own rig also is, and not on a body of its own, is drawn on
the other person. Overlapping boxes and near joints alone say nothing: people
pass in front of each other and embrace. A person almost wholly hidden behind
another looks the same as this fault and is shown to the viewer too.
"""

import json
from pathlib import Path

import numpy as np

from clip2rig.job_cache import old_caches, video_key
from clip2rig.tracking.mask_pose import GRID, REACH, MaskStore
from tools.rig_qa_common import findings, frames, grouped, ranges

MOST = .5                    # "most" of a rig's joints; also of the smaller mask
MIN_JOINTS = 6               # in the picture, to judge where a rig lies
# A rig shown beside another with no mask this long was not checked.
UNSEEN_SECONDS, LISTED = .5, 8
VISIBLE_SECONDS = 1.         # in one piece, it must be seen by the viewer


def job_of(raw_path):
    """The job folder of a rig.json: its own, or for the masked copy of a scene
    member (<scene>.owned/<member>/rig.json) the job the scene names."""
    folder = Path(raw_path).resolve().parent
    if (folder / "preview.mp4").is_file():
        return folder
    owned = folder.parent
    if not owned.name.endswith(".owned"):
        return None
    scene = owned.parent / f"{owned.name[:-len('.owned')]}.json"
    if not scene.is_file():
        return None
    members = json.loads(scene.read_text(encoding="utf-8"))["members"]
    job = next((m["job"] for m in members if m["id"] == folder.name), None)
    return owned.parent.parent / "jobs" / job if job else None


def masks_of(raw_path):
    """{frame: Mask} of the person that rig.json follows; {} for a rig.json of no
    job; None when its job should have masks and none is found. Masks an earlier
    tracker version made of this same video still say where the person was."""
    job = job_of(raw_path)
    if job is None or not (job / "preview.mp4").is_file():
        return {}
    video = job / "preview.mp4"
    kept = list((job / "cache").glob(f"masks-v*-{video_key(video)}.json"))
    # A job not given its content names yet: those of the preview's own time.
    kept = kept or [path for path in old_caches(video)[0] if path.name.startswith("masks-v")]
    if not kept:
        return None
    newest = max(kept, key=lambda path: path.stat().st_mtime_ns)
    return MaskStore.decode(json.loads(newest.read_text(encoding="utf-8"))).masks


def _raster(mask, scale=.5):
    x0, y0, x1, y1 = mask.box * scale
    width, height = max(1, round(x1 - x0)), max(1, round(y1 - y0))
    return round(x0), round(y0), mask.grid[np.ix_(np.arange(height) * GRID // height,
                                                  np.arange(width) * GRID // width)]


def overlap(first, second):
    """Shared pixels of two masks as a share of the smaller one."""
    (ax, ay, a), (bx, by, b) = _raster(first), _raster(second)
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + a.shape[1], bx + b.shape[1]), min(ay + a.shape[0], by + b.shape[0])
    if x1 <= x0 or y1 <= y0 or not min(a.sum(), b.sum()):
        return 0.
    both = a[y0 - ay:y1 - ay, x0 - ax:x1 - ax] & b[y0 - by:y1 - by, x0 - bx:x1 - bx]
    return float(both.sum() / min(a.sum(), b.sum()))


def _on(points, mask):
    return float(np.mean(mask.covers(points, REACH)))


def _inside(character, raw, t, size):
    """Joints of the served rig in the pixels of the raw rig, those in the picture."""
    picture = np.array([raw["width"], raw["height"]], float)
    points = character.xy[t] * (picture / size)
    return points[np.all((points >= 0) & (points < picture), axis=1)]


def check_bodies(characters, raw_of, shots, fps, size):
    """raw_of: {character index: raw rig with "masks"}; size: of the document."""
    size, count, out = np.array(size, float), len(shots), []
    masks = [raw_of.get(c.index, {}).get("masks") or {} for c in characters]
    missing = np.zeros((len(characters), count), bool)
    beside = np.zeros((len(characters), count), bool)
    onto = {}                                   # (rig, whose body) -> share per frame
    for t in range(count):
        here = [i for i, c in enumerate(characters) if c.shown[t]]
        if len(here) < 2:
            continue
        for i in here:
            beside[i, t], missing[i, t] = True, t not in masks[i]
        judged = {i: _inside(characters[i], raw_of[characters[i].index], t, size) for i in here if not missing[i, t]}
        judged = {i: p for i, p in judged.items() if len(p) >= MIN_JOINTS}
        own = {i: _on(p, masks[i][t]) for i, p in judged.items()}
        for n, i in enumerate(judged):
            for j in list(judged)[n + 1:]:
                found = []
                for rig, body in ((i, j), (j, i)):
                    share = _on(judged[rig], masks[body][t])
                    if (share > MOST and own[body] > MOST
                            and (own[rig] <= MOST or overlap(masks[rig][t], masks[body][t]) >= MOST)):
                        found.append((masks[body][t].area, rig, body, share))
                if found:                       # one body: the larger mask's
                    _area, rig, body, share = max(found)
                    onto.setdefault((rig, body), np.zeros(count))[t] = share
    places = []
    for (rig, body), share in sorted(onto.items()):
        a, b = characters[rig], characters[body]
        pair = "+".join(c.id for c in sorted((a, b), key=lambda c: c.index))
        places += [{**place, "way": f"{a.id}>{b.id}"} for place in findings(
            "two_on_body", pair, share > 0, "medium", share, shots,
            note=f"skeleton {a.id} lies on the body of {b.id}", bridge=frames(UNSEEN_SECONDS / 4, fps))]
    out += _one_item(characters, places)
    for i, character in enumerate(characters):
        lost = raw_of.get(character.index, {}).get("masks", {}) is None
        out += _unmeasured(character.id, missing[i], beside[i], shots, fps, lost)
    return out


def _one_item(characters, places):
    """Every such place of the clip as one item, the longest and then the fullest
    first: the masks cannot tell a wrong rig from a person hidden behind."""
    if not places:
        return []
    ranked = sorted(places, key=lambda i: (i["start"] - i["end"], -i["value"], i["start"], i["person"]))
    order = {c.id: c.index for c in characters}
    names = sorted({n for i in ranked for n in i["person"].split("+")}, key=order.get)
    item = grouped("two_on_body", "+".join(names), ranked, "medium",
                   f"{len(ranked)} places where two people's skeletons are on one person; someone hidden behind another "
                   f"looks the same, check whether the skeleton there is a guess; worst first")
    return [{**item, "value": max(i["value"] for i in ranked)}]


def _unmeasured(name, missing, beside, shots, fps, lost=False):
    long = [(a, b) for a, b in ranges(missing, shots) if b - a + 1 >= frames(UNSEEN_SECONDS, fps)]
    if not long:
        return []
    share = float(missing.sum() / beside.sum())
    listed = ", ".join(f"{a + 1}-{b + 1}" for a, b in long[:LISTED]) + (", ..." if len(long) > LISTED else "")
    return [{"check": "body_unmeasured", "person": name, "start": long[0][0], "end": long[-1][1],
             "severity": "medium" if share > MOST or max(b - a + 1 for a, b in long) >= frames(VISIBLE_SECONDS, fps) else "low", "value": round(share, 3),
             "note": ("saved masks of the job not found: " if lost else "")
             + f"no person mask for {share:.0%} of the frames next to another person, film frames {listed}"}]
