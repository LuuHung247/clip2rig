"""Everything after the readings of `tools.motion3d read` and `tools.motion3d_film`: the BVH and camera files, their
check, one Blender script of all of it and a page of text on what is a guess (numpy, Pillow, ffmpeg).

    python -m tools.motion3d_blender --raw DIR --name clip --out OUT [--people '{"P1": "Ann"}'] [--video-root OLD=NEW]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clip2rig.motion3d import blender  # noqa: E402
from tools import motion3d, motion3d_check  # noqa: E402

LICENCE = "FAB weights: non-commercial. The poses were read with them; docs/fab.md and THIRD_PARTY.md have the terms."


def spans(ranges):
    """Ranges of the files, joined where they touch, in Blender's numbers."""
    joined = []
    for a, b in sorted(ranges):
        if joined and a <= joined[-1][1] + 1:
            joined[-1][1] = max(b, joined[-1][1])
        else:
            joined.append([a, b])
    return ", ".join(f"{a + 1}-{b + 1}" if b > a else str(a + 1) for a, b in joined)


def within(ranges, a, b):
    return [[max(x, a), min(y, b)] for x, y in ranges if x <= b and y >= a]


def person_lines(person, n):
    """What the script holds of one person in shot n: a word on the version, then what is guessed or wrong."""
    (a, b), name, shot = person.taken[n]
    if name == blender.HIDDEN:
        return ["hidden, " + ("not in this shot" if person.absent[a:b + 1].all() else shot["why"] or "no pose in this shot")]
    entry = person.entries[name]
    lines = [name + (f", as stage is not usable: {person.entries['stage']['verdict'][n]['why']}" if name == "film" else "")]
    wrong = {}
    for bad in shot["bad"]:
        wrong.setdefault(f"BAD ({bad['why']})", []).append(bad["range"])
    for title, ranges in {"hidden, out of the picture": entry["absent"],
                          "hidden, pose by hand": [gap["range"] for gap in entry["needsPose"]],
                          "guessed from the joints still seen": [*entry["fitted"], *entry["interpolated"]],
                          "legs not seen, a guess": [part["range"] for part in entry["unseen"]], **wrong}.items():
        if here := within(ranges, a, b):
            lines.append(f"    {title}: {spans(here)}")
    return lines


def unsure_line(shot, people):
    sure = shot["unsure"]
    if not sure:
        return "  how sure: nothing, the fit of this shot did not come to an end"
    each = "".join(f"; {p.label} {sure['depthCm'][p.who]:g} cm in depth, {sure['size'][p.who]:.0%} in size"
                   for p in people if sure["depthCm"].get(p.who) is not None and sure["size"].get(p.who) is not None)
    return (f"  may be off by (1 sigma): camera height {sure['floorCm']:g} cm, vertical {sure['upDeg']:g} deg, "
            f"view angle {sure['fovY']:g} deg{each}")


def page(name, versions, people, labels, report):
    """The text. labels: {P1: name} of everybody asked for, also of who could not be written."""
    document, count = versions["film"], len(versions["film"]["frames"])
    labels = {**{person.who: person.label for person in people}, **labels}
    lines = [f"{name} in 3D: {count} frames, {document['fps']:.5g} a second. Frames here count from 1, as in Blender.",
             f"Blender 5 or newer: blender --python {name}-blender.py   (metres, z up, floor at 0)",
             f"{name}-film.mp4 beside the script shows behind the camera. {name}.mp4: film, rig over it, side view.",
             "BVH and camera files: centimetres, y up, frames from 0. " + ", ".join(
                 f"{person.label} = {person.file}" for person in people), LICENCE,
             "stage: true to the floor. film: true to the picture, feet may be above or under the floor.", ""]
    for n, shot in enumerate(document["floor"]["shots"]):
        a, b = shot["range"]
        lines.append(f"Shot {n + 1}, frames {a + 1}-{b + 1}, camera {document['cameraChoice'][n]['chosen']}"
                     if n < len(document["cameraChoice"]) else f"Shot {n + 1}, frames {a + 1}-{b + 1}")
        alike = {}
        for person in people:
            alike.setdefault("\n".join(person_lines(person, n)), []).append(person.label)
        lines += [f"  {', '.join(who)}: {said}" for said, who in alike.items()]
        shown = [person for person in people if person.taken[n][1] != blender.HIDDEN]
        lines += [unsure_line(shot, shown)] if shown else []
        lines += [f"  doubt: {doubt}" for doubt in shot["doubts"]]
    lines += ["", "Rig over the film (film version), pixels of a joint, half of the frames / 95 of 100:"]
    for who, row in report.items():
        error = row["reprojectionTorso"]
        moved = versions["stage"]["stage"]["persons"][who]["movedFromFilmTorso"]
        lines.append(f"  {labels[who]}: {error['median'] * row['torsoPx']:.0f} / {error['p95'] * row['torsoPx']:.0f}; "
                     f"the stage version is {moved['median'] * row['torsoPx']:.0f} / {moved['p95'] * row['torsoPx']:.0f} further off")
    lines += [f"  MISSING {labels.get(one['person'], one['person'])}: {one['why']}"
              + "".join(f" ({who} is {label})" for who, label in labels.items() if one["why"].endswith(f"as {who}"))
              for one in document["missingPersons"]]
    lines += ["", "Weak: depth. People drift towards and away from the camera, and hands that touch come apart.",
              "BAD frames are in the scene, keyed 1 in the armature's property \"bad\": pose them by hand or hide them."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--people", type=json.loads, default={}, help="JSON: the name of each P1, P2 ... in Blender")
    parser.add_argument("--video-root", help="container path=host path")
    parser.add_argument("--progress", action="store_true", help="print PROGRESS lines for the app")
    args = parser.parse_args()
    say = (lambda ratio, detail: print(f"PROGRESS {ratio} {detail}", flush=True)) if args.progress else lambda *_: None
    say(0, "placing the people and the camera on one floor")
    motion3d.write(argparse.Namespace(raw=args.raw, name=args.name, out=args.out, no_clean=False, camera="choose", stage=True))
    say(.4, "checking the rig against the film")
    document, raws, people, report = motion3d_check.figures(args)
    first = next(iter(raws.values()))["meta"]["first"]
    versions, shown = blender.export(args.out, args.name, args.people, first)
    text = page(args.name, versions, shown, args.people, report)
    (Path(args.out) / f"{args.name}.txt").write_text(text)
    say(.8, "drawing the check video")
    motion3d_check.video(args, document, raws, people)
    print(text)


if __name__ == "__main__":
    main()
