"""Score world.link_shots against videos whose shared world is known.

    python -m tools.camera_world --groups 2d,negatives        # no GPU needed
    python -m tools.camera_world --groups gap,tum             # joint 3D runs
    python -m tools.camera_world --groups gap --solved        # real solves (GPU, cached)
    python -m tools.camera_world --groups 2d --subject        # scene links off

Errors of shot B against shot A (both placed by link_shots): rotation in
degrees, camera position as a share of A's scene distance, and the scale ratio
(the size jump on screen; 1 is exact). A "scene" link between different places
is a false link, the worst outcome.
"""

import argparse
import math
import time

import numpy as np

from clip2rig.camera import extract, geometry, world
from clip2rig.camera.world_place import Transform
from tools import camera_world_cases as cases_

GOOD_ROTATION, GOOD_POSITION, GOOD_SCALE = 5., .15, 1.15
PATH_RESIDUAL = .3       # a solved path this close to the true one gives the units of its shot


def placed(shot):
    record = shot["world"]
    return Transform(record["scale"], geometry.matrix_from_quat(record["rotation"]), record["position"])


def real_solve(video, info, shots):
    """extract.py on the known shot boundaries."""
    spans = [{"start": s["start"], "end": s["end"], "blank": s["kind"] == "blank"} for s in shots]
    solvers = extract.Solvers(shots=lambda *_args: spans)
    return extract.extract_camera(video, info, solvers=solvers)


def path_scale(solved, exact, rotation):
    """(scale, offset, residual) that lays a solved camera path, turned by
    rotation, onto the true centres of the same frames."""
    a, b = solved @ rotation.T, exact
    centre_a, centre_b = a.mean(0), b.mean(0)
    a, b = a - centre_a, b - centre_b
    if not (a ** 2).sum() or not (b ** 2).sum():
        return None, None, math.inf
    scale = float((a * b).sum() / (a ** 2).sum())
    residual = float(np.linalg.norm(b - scale * a) / np.linalg.norm(b))
    return scale, centre_b - scale * centre_a, residual if scale > 0 else math.inf


def real_truth(case, doc, shot, index):
    """(truth Transform of a really solved shot, whether its scale was measured).
    The orientation comes from the first frame, the units from the camera path: a
    solver does not promise where its reference plane lies. A shot whose camera
    does not travel falls back to the scene depth, which is only a guess."""
    frames = [s for s in case.doc["shots"] if s["frames"]][index]["frames"]
    exact, truth = {f["frame"]: f for f in frames}, case.truth[index]
    frame = shot["frames"][0]
    facing = truth.rotation @ geometry.matrix_from_quat(exact[frames[0]["frame"]]["rotation"])
    rotation = facing @ geometry.matrix_from_quat(frame["rotation"]).T
    pairs = [(f["position"], truth.apply(exact[f["frame"]]["position"])) for f in shot["frames"] if f["frame"] in exact]
    solved, true = (np.array(x, float) for x in zip(*pairs))
    scale, offset, residual = path_scale(solved, true, rotation)
    if residual <= PATH_RESIDUAL:
        return Transform(scale, rotation, offset), True
    scale = truth.scale * case.depth[index] / cases_.distance_for(frame["fovY"])
    centre = truth.apply(frames[0]["position"])
    return Transform(scale, rotation, centre - scale * rotation @ frame["position"]), False


def errors(case, doc, a, b, shot_a, shot_b, truth_a, truth_b):
    estimate = placed(shot_a).inverse().after(placed(shot_b))
    exact = truth_a.inverse().after(truth_b)
    turn = (np.trace(estimate.rotation.T @ exact.rotation) - 1) / 2
    camera = shot_b["frames"][0]["position"]
    distance = cases_.distance_for(shot_a["frames"][0]["fovY"])
    return {"rotation": float(np.degrees(np.arccos(np.clip(turn, -1, 1)))),
            "position": float(np.linalg.norm(estimate.apply(camera) - exact.apply(camera)) / distance),
            "scale": float(estimate.scale / exact.scale)}


def good(row):
    """Rotation alone where the true units of a shot could not be measured."""
    if not row.get("measured", True):
        return row["rotation"] <= GOOD_ROTATION
    return (row["rotation"] <= GOOD_ROTATION and row["position"] <= GOOD_POSITION
            and max(row["scale"], 1 / row["scale"]) <= GOOD_SCALE)


def cut_errors(case, out, shots, truth):
    """What a viewer sees at the cut into shot 1: the camera step from the last
    frame before to the first after, placed by the link against the truth."""
    frames = [[s for s in case.doc["shots"] if s["frames"]][i]["frames"] for i in (0, 1)]
    to_truth = truth[0].after(placed(shots[0]).inverse())
    pose = []
    for shot, end in ((shots[0], -1), (shots[1], 0)):
        frame = shot["frames"][end]
        outer = to_truth.after(placed(shot))
        pose.append((outer.apply(frame["position"]), outer.rotation @ geometry.matrix_from_quat(frame["rotation"])))
    exact = [(truth_.apply(f["position"]), truth_.rotation @ geometry.matrix_from_quat(f["rotation"]))
             for truth_, f in ((case.truth[0], frames[0][-1]), (case.truth[1], frames[1][0]))]
    turn = (np.trace((pose[0][1].T @ pose[1][1]).T @ (exact[0][1].T @ exact[1][1])) - 1) / 2
    step = (pose[1][0] - pose[0][0]) - (exact[1][0] - exact[0][0])
    return {"cutRotation": float(np.degrees(np.arccos(np.clip(turn, -1, 1)))),
            "cutPosition": float(np.linalg.norm(step) / (case.depth[0] * case.truth[0].scale))}


def score_links(case, out, solve_for_real):
    """Rows of one linked document against the truth of its case."""
    shots = [s for s in out["shots"] if s["kind"] != "blank"]
    if not case.truth:          # negatives: every pair in one group by scene is false
        groups = {}
        for shot in shots:
            record = shot.get("world")
            if record and record["method"] == "scene":
                groups.setdefault(record["group"], []).append(shot["index"])
        pairs = len(shots) * (len(shots) - 1) // 2
        return [{"case": case.name, "method": "negative", "pairs": pairs,
                 "false": sum(len(g) * (len(g) - 1) // 2 for g in groups.values()), "groups": list(groups.values())}]
    rows = []
    truth = [real_truth(case, out, s, i) if solve_for_real and "world" in s else (case.truth[i], True)
             for i, s in enumerate(shots)]
    truth, measured = [t for t, _ in truth], [m for _, m in truth]
    for b in range(1, len(shots)):
        first, second = shots[0], shots[b]
        row = {"case": case.name, "shot": b}
        if "world" not in first or "world" not in second:
            rows.append({**row, "method": "failed"})
            continue
        linked = first["world"]["group"] == second["world"]["group"]
        row["method"] = second["world"]["method"] if linked else "none"
        if linked:
            row.update(grade=second["world"]["confidence"], measured=measured[0] and measured[b],
                       **errors(case, out, 0, b, first, second, truth[0], truth[b]))
            if len(shots) == 2:
                row.update(cut_errors(case, out, shots, truth))
        rows.append(row)
    return rows


def run_case(case, solve_for_real, joint):
    doc = cases_.solved(case, real_solve) if solve_for_real else case.doc
    start = time.time()
    out = world.link_shots(case.video, case.info, doc, joint=joint)
    seconds = time.time() - start
    return [{**row, "seconds": seconds} for row in score_links(case, out, solve_for_real)]


def summary(group, rows):
    if group == "negatives":
        return f"{group}: {sum(r['false'] for r in rows)} false scene links in {sum(r['pairs'] for r in rows)} pairs"
    lines = [f"{group}: {len(rows)} links"]
    for method in ("scene", "subject", "none", "failed"):
        mine = [r for r in rows if r["method"] == method]
        if not mine:
            continue
        line = f"  {method}: {len(mine)}"
        if method in ("scene", "subject"):
            scale = [max(r["scale"], 1 / r["scale"]) for r in mine]
            line += (f", correct {sum(map(good, mine))}, median rot {np.median([r['rotation'] for r in mine]):.2f} deg,"
                     f" pos {np.median([r['position'] for r in mine]):.3f}, scale x{np.median(scale):.3f};"
                     f" worst rot {max(r['rotation'] for r in mine):.1f}, pos {max(r['position'] for r in mine):.2f},"
                     f" scale x{max(scale):.2f}")
        lines.append(line)
    for grade in ("high", "medium", "low"):
        mine = [r for r in rows if r.get("grade") == grade and r["method"] in ("scene", "subject")]
        if mine:
            lines.append(f"  grade {grade}: {sum(map(good, mine))}/{len(mine)} correct")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--groups", default="2d,negatives")
    parser.add_argument("--only", default="", help="case names containing this")
    parser.add_argument("--solved", action="store_true", help="solve the cases for real first")
    parser.add_argument("--subject", action="store_true", help="switch scene links off")
    parser.add_argument("--no-joint", action="store_true", help="never run the 3D network")
    args = parser.parse_args()
    if args.subject:
        world.relations = lambda *_args: []
    for group in args.groups.split(","):
        rows = []
        for case in cases_.cases(group):
            if args.only not in case.name:
                continue
            for row in run_case(case, args.solved, False if args.no_joint else None):
                rows.append(row)
                print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
        print(summary(group, rows), flush=True)


if __name__ == "__main__":
    main()
