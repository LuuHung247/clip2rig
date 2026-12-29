"""Advice after a stretch was corrected: where the drawn rig moves in a way worth a second look.

It compares the served rig with itself, frame to frame, and with the served automatic reading over
the same pair. Steps are in torso lengths, each joint against the hips. There is no pass mark: the
borders of a stretch are always listed, everything else is ranked, and a short list proves nothing
about whether a point sits on its joint.
"""

import json
import math

from clip2rig.motion import guess
from clip2rig.worklist import ASKED, SHOWN, shot_bounds

TOP = 10
SHOWN_PER_PAIR = 3
USUAL = 95      # percentile of the clip's own automatic steps; below it a step adds nothing to a rank
PLACED_WITHOUT_SIGHT = (*guess.UNSEEN, guess.GUESS, guess.OLD, "review_path", "hint_flow")
BESIDE = 2      # untouched frames on each side of a stretch that give its trunk a measure
# Trunk points apart, in torso lengths (shoulder middle to hip middle), measured on 14 jobs, upright and
# facing or away.
SHOULDERS, HIPS = (.56, .79), (.27, .45)
TRUNK_NOTE = ("Facing the camera or away, on an upright body, the shoulder points are about 0.6-0.75 of the torso "
              "(shoulder middle to hip middle) apart and the hip points about 0.3-0.4, so the hips are about half as "
              "wide as the shoulders. Both narrow as the body turns side-on. Cartoon bodies vary: then use a sound "
              "neighbour.")
HIDDEN_NOTE = ("In a long hidden run, answer the elbow or knee with a guess on a few drawings: from far away the "
               "clean-up can bend it to the wrong side.")
TRUNK = ("torso", "shoulders", "hips")
LIMBS = (("shoulders", "shoulder"), ("elbows", "elbow"), ("wrists", "front_paw"), ("hips", "hip"),
         ("knees", "knee"), ("ankles", "hind_paw"))
NOTE = ("FOR REFERENCE ONLY. A short or empty list is not a pass: the report only sees motion, not whether a "
        "point is on the right joint. Look again at each frame pair named. Unit: torso length, joints against the hips.")


def point(joints, name):
    return joints[name]["x"], joints[name]["y"]


def middle(joints, left, right):
    (ax, ay), (bx, by) = point(joints, left), point(joints, right)
    return (ax + bx) / 2, (ay + by) / 2


def sizes(joints):
    """Trunk of one frame, in pixels."""
    return {"torso": math.dist(middle(joints, "left_shoulder", "right_shoulder"),
                               middle(joints, "left_hip", "right_hip")),
            "shoulders": math.dist(point(joints, "left_shoulder"), point(joints, "right_shoulder")),
            "hips": math.dist(point(joints, "left_hip"), point(joints, "right_hip"))}


def shown(frame):
    return frame.get("available", True)


def relative(frame, name):
    x, y = point(frame["joints"], name)
    hx, hy = middle(frame["joints"], "left_hip", "right_hip")
    return x - hx, y - hy


def steps(data, pair, unit):
    """{joint: step} between two frames; "hips" is how far the hips themselves go."""
    first, second = (data["frames"][index] for index in pair)
    if not (shown(first) and shown(second)):
        return {}
    found = {SHOWN.get(name, name): math.dist(relative(first, name), relative(second, name)) / unit
             for name in ASKED if name in first["joints"]}
    found["hips"] = math.dist(middle(first["joints"], "left_hip", "right_hip"),
                              middle(second["joints"], "left_hip", "right_hip")) / unit
    return found


def usual_steps(data, shots, unit):
    """{joint: the step this clip's automatic reading stays under USUAL percent of the time}."""
    seen = {}
    for start, end in zip(shots, shots[1:]):
        for index in range(start, end - 1):
            for joint, step in steps(data, (index, index + 1), unit).items():
                seen.setdefault(joint, []).append(step)
    return {joint: sorted(values)[math.ceil(len(values) * USUAL / 100) - 1] for joint, values in seen.items()}


def corrected(frame):
    return bool(frame.get("reviewed")) or any(
        str(joint.get("source", "")).startswith("review_") or guess.GUESS in joint
        for joint in frame["joints"].values())


def stretches(data, shots, frames, seen=()):
    """[(first, last, shot start, shot end)] of the corrected runs that hold one of `frames`; seen:
    frames somebody agreed with, which count as corrected."""
    wanted, found = set(frames), []

    def done(index):
        return index in seen or corrected(data["frames"][index])

    for start, end in zip(shots, shots[1:]):
        index = start
        while index < end:
            last = index
            if done(index):
                while last + 1 < end and done(last + 1):
                    last += 1
                if wanted.intersection(range(index, last + 1)):
                    found.append((index, last, start, end))
            index = last + 1
    return found


def unsighted(served, reviewed, index, joint):
    name = next((key for key, value in SHOWN.items() if value == joint), joint)
    read = reviewed["frames"][index]["joints"][name]
    return (read.get("source") in PLACED_WITHOUT_SIGHT or guess.GUESS in read
            or served["frames"][index]["joints"][name].get("status", "tracked") != "tracked")


def crossed(data, pair, unit):
    """Limbs whose two sides moved less if swapped than as named."""
    first, second = (data["frames"][index] for index in pair)
    if not (shown(first) and shown(second)):
        return
    for limb, joint in LIMBS:
        left, right = f"left_{joint}", f"right_{joint}"
        if left not in first["joints"] or right not in first["joints"]:
            continue
        a, b, c, d = (relative(frame, name) for frame, name in
                      ((first, left), (first, right), (second, left), (second, right)))
        straight, swapped = math.dist(a, c) + math.dist(b, d), math.dist(a, d) + math.dist(b, c)
        if swapped < straight:
            yield {"pair": list(pair), "limb": limb, "straight": round(straight / unit, 2),
                   "swapped": round(swapped / unit, 2)}


def proportions(found):
    torso = max(1e-6, found["torso"])
    return {"shoulders_of_torso": round(found["shoulders"] / torso, 2), "hips_of_torso": round(found["hips"] / torso, 2)}


def contradicts(found):
    """What in a trunk cannot be, by the measured ranges. Only too wide: narrower is what a body turned
    side-on looks like."""
    torso = max(1e-6, found["torso"])
    return [f"{name} {found[key] / torso:.2f} torso, measured range {low}-{high}"
            for name, key, (low, high) in (("shoulders", "shoulders", SHOULDERS), ("hips", "hips", HIPS))
            if found[key] / torso > high]


def trunk_against(served, reviewed, run, seen=()):
    """The stretch's trunk against the untouched frames on each side of it, each side on its own: a
    broken neighbour must not hide in a median of both."""
    first, last, start, end = run

    def median(indices):
        found = {}
        for key in TRUNK:
            values = sorted(sizes(served["frames"][index]["joints"])[key] for index in indices)
            found[key] = (values[(len(values) - 1) // 2] + values[len(values) // 2]) / 2
        return found

    inside = [index for index in range(first, last + 1) if shown(served["frames"][index])]
    if not inside:
        return None
    mine, sides = median(inside), []
    for side, span in (("before", range(max(start, first - BESIDE), first)),
                       ("after", range(last + 1, min(end, last + 1 + BESIDE)))):
        beside = [i for i in span if shown(served["frames"][i]) and i not in seen and not corrected(reviewed["frames"][i])]
        if not beside:
            continue
        theirs = median(beside)
        sides.append({"side": side, "frames": beside, **{key: round(theirs[key]) for key in TRUNK},
                      **proportions(theirs), "contradicts": contradicts(theirs),
                      "against": {key: round(mine[key] / max(1e-6, theirs[key]) - 1, 2) for key in TRUNK}})
    return {"stretch": [first, last], **{key: round(mine[key]) for key in TRUNK}, **proportions(mine),
            "contradicts": contradicts(mine), "sides": sides}


def call_warnings(drawings, held, span=None):
    """What one call's answers say about themselves. held: [(start, end)] of the drawings; span: the
    range (end not included) the call is meant for."""
    said, frames = [], sorted({d["frame"] for d in drawings})
    for start, end in held:
        answers = {}
        for drawing in drawings:
            if start <= drawing["frame"] < end:
                for joint, answer in drawing["joints"].items():
                    answers.setdefault(joint, {})[drawing["frame"]] = answer
        for joint, given in answers.items():
            if len({json.dumps(answer) for answer in given.values()}) > 1:
                said.append(f"frames {', '.join(map(str, sorted(given)))} are the same drawing but {joint} got "
                            "different answers: answer each drawing once.")
    if span:
        start, end = span
        outside = [f for f in frames if not start <= f < end]
        if outside:
            said.append(f"outside {start}-{end - 1}: frame {', '.join(map(str, outside))}.")
        missed = [a for a, b in held if b > start and a < end and not any(a <= f < b for f in frames)]
        if missed:
            said.append(f"inside {start}-{end - 1} the drawing is not answered yet on frame {', '.join(map(str, missed))}.")
    return said


def report(served, reviewed, untouched, frames, seen=()):
    """served: the rig as drawn now; reviewed: rig.json, for who placed what; untouched: the served
    automatic reading; frames: any frames of the stretches to report on; seen: frames agreed with."""
    shots = shot_bounds(reviewed)
    torsos = sorted(sizes(frame["joints"])["torso"] for frame in untouched["frames"] if shown(frame))
    unit = max(1., torsos[len(torsos) // 2]) if torsos else 1.
    usual = usual_steps(untouched, shots, unit)
    runs = stretches(reviewed, shots, frames, seen)

    def joints_of(pair):
        now, before = steps(served, pair, unit), steps(untouched, pair, unit)
        return [{"joint": joint, "step": round(step, 2), "untouched": round(before.get(joint, 0), 2),
                 "usual": round(usual.get(joint, 0), 2)} for joint, step in now.items()]

    edges, inside, unseen, swaps = [], [], [], []
    for first, last, start, end in runs:
        borders = [(first - 1, first)] * (first > start) + [(last, last + 1)] * (last + 1 < end)
        for pair in borders:
            rows = joints_of(pair)
            if not rows:
                continue
            outer, inner = pair if pair[1] == first else pair[::-1]
            old, new = (sizes(served["frames"][index]["joints"]) for index in (outer, inner))
            edges.append({"pair": list(pair), "corrected": inner,
                          "joints": sorted(rows, key=lambda r: r["untouched"] - r["step"])[:SHOWN_PER_PAIR],
                          "trunk_change": {key: round(new[key] / max(1e-6, old[key]) - 1, 2) for key in TRUNK}})
        within = [(index, index + 1) for index in range(first, last)]
        for pair in within:
            rows = joints_of(pair)
            above = sum(max(0, row["step"] - row["usual"]) for row in rows)
            if above > 0:
                inside.append({"pair": list(pair), "above_usual": round(above, 2),
                               "joints": sorted(rows, key=lambda r: r["usual"] - r["step"])[:SHOWN_PER_PAIR]})
        for pair in (*borders, *within):
            swaps += crossed(served, pair, unit)
            unseen += [{"pair": list(pair), "joint": row["joint"], "step": row["step"], "usual": row["usual"]}
                       for row in joints_of(pair) if row["joint"] != "hips" and row["step"] > 0
                       and any(unsighted(served, reviewed, index, row["joint"]) for index in pair)]
    not_drawn = [index for index in sorted(set(frames)) if 0 <= index < len(served["frames"])
                 and not shown(served["frames"][index])]
    return {"note": NOTE, "not_drawn": not_drawn, "stretches": [[first, last] for first, last, _start, _end in runs], "edges": edges,
            "trunk_against_neighbours": [row for run in runs if (row := trunk_against(served, reviewed, run, seen))],
            "hidden_or_guessed": sorted(unseen, key=lambda r: -r["step"])[:TOP],
            "crossed": sorted(swaps, key=lambda r: r["swapped"] - r["straight"])[:TOP],
            "inside": sorted(inside, key=lambda r: -r["above_usual"])[:TOP]}


def _pair(pair):
    return f"{pair[0]}-{pair[1]}"


def _moved(row):
    return f"{row['joint']} {row['step']:.2f} (unfixed {row['untouched']:.2f}, usual {row['usual']:.2f})"


def _trunk(row):
    said = (f"torso {row['torso']} shoulders {row['shoulders']} ({row['shoulders_of_torso']}) "
            f"hips {row['hips']} ({row['hips_of_torso']})")
    return said + "".join(f" !! {line}" for line in row["contradicts"])


def _unseen(found):
    return ("!! Frame " + ", ".join(map(str, found["not_drawn"])) + " has no drawn skeleton: the points there are "
            "saved but not shown. Give both shoulders and both hips and that frame gets a skeleton.")


def text(found):
    """The report as lines to read."""
    if not found["stretches"]:
        return "\n".join([found["note"], *([_unseen(found)] if found["not_drawn"] else []),
                          "No fixed stretch on these frames."])
    lines = [found["note"], *([_unseen(found)] if found["not_drawn"] else []),
             "fixed stretches: " + ", ".join(map(_pair, found["stretches"])),
             "Torso size (pixels; shoulders and hips relative to the torso), each side compared alone. The picture outranks the neighbour frame:"]
    for row in found["trunk_against_neighbours"]:
        lines.append(f"  stretch {_pair(row['stretch'])}: {_trunk(row)}")
        for side in row["sides"]:
            against = " ".join(f"{key} {side['against'][key]:+.0%}" for key in TRUNK)
            lines.append(f"    {'before' if side['side'] == 'before' else 'after'} "
                         f"(frame {', '.join(map(str, side['frames']))}): {_trunk(side)} | stretch against this side: {against}")
        if not row["sides"]:
            lines.append("    (no unfixed frame next to it to compare with)")
    lines.append("The two ends of each stretch (always listed):")
    for edge in found["edges"]:
        trunk = " ".join(f"{key} {value:+.0%}" for key, value in edge["trunk_change"].items())
        lines.append(f"  edge {_pair(edge['pair'])} (fixed frame {edge['corrected']}): "
                     + "; ".join(map(_moved, edge["joints"])) + f" | torso change: {trunk}")
    parts = (("Hidden or guessed joints that move most:", "hidden_or_guessed",
              lambda r: f"{r['joint']} {r['step']:.2f} (usual {r['usual']:.2f})"),
             ("Left/right may be mixed up (swapping the names moves less):", "crossed",
              lambda r: f"{r['limb']} keeping names {r['straight']:.2f}, swapped {r['swapped']:.2f}"),
             (f"Inside the stretch, up to {TOP} pairs furthest above usual:", "inside",
              lambda r: f"+{r['above_usual']:.2f} · " + "; ".join(map(_moved, r["joints"]))))
    for heading, key, say in parts:
        lines.append(heading)
        lines += [f"  {_pair(row['pair'])}: {say(row)}" for row in found[key]] or ["  (none; not yet a pass)"]
    return "\n".join(lines)
