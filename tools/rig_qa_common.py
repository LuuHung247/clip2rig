"""Frame ranges and findings shared by the checks of rig_qa."""

import numpy as np


# Every check: can it mean that a drawing is rigged wrongly? False where it is about
# the cast, the cuts, the camera or the files, or only says that something was not
# measured: none of those is answered by looking at a pose. A new check is added here.
ABOUT_POSE = {
    "readers_disagree": True, "flow_mismatch": True, "off_body": True, "unmeasured": True,
    "lost_measured": True, "root_jump": True, "limb_jump": True, "size_jump": True, "swap": True,
    "flicker_on": True, "flicker_off": True, "held_over": True, "duplicate": True, "two_on_body": True,
    "wrong_person": True, "identity_unsure": True, "person_without_rig": True, "rig_without_person": True,
    "people_unmatched": True, "foot_slide": True, "world_jump": True,
    "cast": False, "missing_character": False, "extra_people": False, "detector_blind": False,
    "mismatch": False, "reprojection": False, "cut_mismatch": False, "camera_drift": False,
    "camera_jump": False, "camera_halved": False, "camera_roll": False, "camera_unmeasured": False,
    "flow_unmeasured": False, "foot_unmeasured": False, "body_unmeasured": False, "mask_unmeasured": False,
}


def shot_ids(cuts, count):
    return np.searchsorted(np.asarray(cuts, int), np.arange(count), side="right")


def frames(seconds, fps, least=1):
    """A duration as a count of frames, so a limit means the same at any rate."""
    return max(least, int(seconds * fps + .5))


def spans(item):
    """[(start, end)] a finding speaks of: a grouped one lists its own."""
    return [(r["start"], r["end"]) for r in item.get("ranges", [item])]


def grouped(check, person, places, severity, note):
    """Places of one question as one item, in the order given: each is decided on
    its own, and the item is closed when all are."""
    keys = ("start", "end", "person", "note", "value", "way", "boxes", "fact")
    return {"check": check, "person": person, "about": note, "start": min(p["start"] for p in places),
            "end": max(p["end"] for p in places), "severity": severity,
            "ranges": [{k: p[k] for k in keys if k in p} for p in places],
            "note": f"{note}: film frames " + ", ".join(
                f"{p['start'] + 1}-{p['end'] + 1}" + (f" ({p['note']})" if p.get("note") else "") for p in places)}


def ranges(mask, shots=None, bridge=1):
    """[(start, end inclusive)] of true runs; gaps up to `bridge` frames join."""
    found = []
    for t in np.flatnonzero(mask):
        same = found and t - found[-1][1] <= bridge + 1 and (shots is None or shots[t] == shots[found[-1][1]])
        if same:
            found[-1][1] = int(t)
        else:
            found.append([int(t), int(t)])
    return [tuple(pair) for pair in found]


def findings(check, person, mask, severity, values=None, shots=None, note="", bridge=1):
    """One finding per range; severity is a name or a per-frame array of levels."""
    out = []
    for start, end in ranges(mask, shots, bridge):
        span = slice(start, end + 1)
        level = severity
        if not isinstance(severity, str):
            level = {3: "high", 2: "medium", 1: "low"}[int(np.max(severity[span][mask[span]]))]
        item = {"check": check, "person": person, "start": start, "end": end, "severity": level}
        if values is not None:
            item["value"] = round(float(np.max(values[span][mask[span]])), 3)
        if note:
            item["note"] = note
        out.append(item)
    return out


# A picture is read by an agent, whose tools count frames from 0, and by a person,
# for whom the web counts from 1: it says both.
def frame_label(t):
    """The person's number first, the tools' own after it (without diacritics: cv2 draws it)."""
    return f"frame {t + 1} (f{t})"


def frames_label(item):
    return f"{item['start']}-{item['end']} (web {item['start'] + 1}-{item['end'] + 1})"
