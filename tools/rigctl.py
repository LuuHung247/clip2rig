#!/usr/bin/env python3
"""rigctl: drive clip2rig from a shell, for people and AI agents (Claude Code,
Codex, Antigravity). Standard library only; talks to the running API.

  rigctl.py list [--all]
  rigctl.py upload VIDEO [--name NAME] [--film-rate]
  rigctl.py track JOB [--add FRAME:X,Y ...] [--box FRAME:X1,Y1,X2,Y2 ...] [--keep-auto|--keep-main|--fresh] [--person]
                                           --keep-auto: the same run again, with the marks it has (new code reads it)
                                           recorded as an agent's run, which cannot take away a person's anchor;
                                           --person only when a person types the command
  rigctl.py status JOB
  rigctl.py report JOB [--json]
  rigctl.py shots JOB
  rigctl.py candidates JOB [FRAME]          -> numbered boxes + annotated image path; no FRAME: the one that shows
                                           most people in full
  rigctl.py frame JOB FRAME                 -> source image in original pixel coordinates
  rigctl.py review JOB (FRAMES | --shot N | --weak) [--fixed|--bones MODE]  -> contact sheet path
                                           (--weak covers weak shots and the longest gaps)
  rigctl.py triage JOB [--json]              -> ranked defects and evidence for the top defect
  rigctl.py triage JOB --task N --json       -> one defect and at most three images side by side
  rigctl.py refine JOB HINTS.json            -> old form: at most 12 points, replaces the whole set
  rigctl.py worklist JOB [--mode all|doubtful] [--start F] [--end F] [--limit N] [--offset N] [--done]
                                           -> drawings to correct, one picture each, and the data version
                                           --end is exclusive: frames 10 to 20 are --start 10 --end 21
  rigctl.py worklist JOB --frame F [--zoom X1,Y1,X2,Y2]  -> one drawing, closer
  rigctl.py worklist JOB --start F --end F --sheet  -> to pose a stretch: its drawings large and two untouched
                                           ones on each side, served rig on each, their trunk sizes; --out DIR;
                                           --overview: only the overview pages (to look again, cheaper).
                                           Put "range": [start, end] in ANSWERS.json to have --check name
                                           what is outside it or not answered
  rigctl.py correct JOB ANSWERS.json --check -> the report that call would give; nothing is saved
  rigctl.py jumps JOB --start F --end F     -> advice on the borders and jumps of the corrected stretches there
                                           (also printed after `correct`); a short list is not a pass
  rigctl.py correct JOB ANSWERS.json         -> add corrections: {"version": V, "drawings":
                                           [{"frame": F, "joints": {"left_wrist": [x, y], "head": "ok",
                                           "left_knee": {"guess": [x, y]},
                                           "right_knee": "hidden", "right_ankle": "unsure"}}]}
                                           guess = where it must be, though not seen: drawn dashed, teaches
                                           nothing. Give a plain [x, y] only for what you can see; where you can only
                                           infer it use guess, and 'unsure' when you cannot tell (nothing is
                                           bridged across it). In a long hidden run, answer the elbow or knee
                                           with a guess on a few drawings: from far away the clean-up can bend
                                           it to the wrong side.
                                           "ok" = right as drawn: recorded, not a point, changes nothing
                                           unless the call moves what carries that joint (then pinned)
  rigctl.py correct JOB --undo --version V   -> the corrections as before the last call
  rigctl.py cast SCENE [--no-wait]           -> shots where a member has no anchor, three candidate pictures each
  rigctl.py cast-answer SCENE ID N|not_here|unsure --reason TEXT|other|undo [--person] -> pick candidate N (adds an anchor and tracks
                                           again); undo takes the id of a notHere entry of "cast"
  rigctl.py point SCENE --out DIR [--limit N] [--no-wait]  -> pictures asking where each member is: task.txt,
                                           references.jpg, one picture per unanswered shot, pages.json
  rigctl.py point-answer SCENE DIR/answers.json [--run] [--person]  -> the boxes become anchors; the members are
                                           tracked again when every shot is answered, or with --run
  rigctl.py point-answer SCENE --run [--person]  -> no new answer: track from what is stored (a person's
                                           answers that wait)
  rigctl.py point-confirm SCENE SHOT:MEMBER ... --person   -> a person says yes to open questions
                                           exit codes as the route (--help): 3 while anything is
                                           to be answered or run, 5 when what is left waits for a person
  rigctl.py queue JOB                        -> what the agent must decide: one JSON line + one image
  rigctl.py answer JOB '{"t1": 0, "t2": "skip", "c1": "ok"}'  -> apply all answers, re-run if needed
                                                (c1 "wrong": the rig is on somebody else, take it off there)
  rigctl.py head-size JOB                    -> the head size marks of this video
  rigctl.py head-size JOB --sheet [--out F.jpg]  -> one clear frame per shot size with today's circle drawn
  rigctl.py head-size JOB --set FRAME R [--centre X Y] [--everywhere] [--person]
                                           -> the head is R pixels in radius in the shot of FRAME; --everywhere also
                                           scales every shot without a mark by the same ratio
  rigctl.py head-size JOB (--remove ID | --clear | --undo) [--person]
  rigctl.py download JOB --out FILE.moho [--fixed|--bones MODE] [--stage] [--smooth N] [--no-vector]
  rigctl.py camera JOB [--mode auto|planar|3d] [--show] [--no-wait]  -> solve the camera, one line per shot; a scene of several people is
                                           solved after they are named (asking by name solves it now)
  rigctl.py camera JOB --cancel [--person]  -> call off the solve; one a person asked for only they can
  rigctl.py camera-export JOB --format blender --out FILE [--shot N]
  rigctl.py motion-export JOB --format blender --out FILE [--scene] [--no-camera] [--smooth N] [--stretch]
                                           -> characters (and the solved camera) in one file
  rigctl.py blender3d SCENE|JOB --out DIR    -> 3D for Blender: one script, BVH files, what is a guess (needs FAB)
  rigctl.py quality JOB [--scene] [--member P1] [--cast FILE] [--recheck] [--pictures N|all]
                                           -> quality gate: verdict, open items, pictures of the 3 worst
  rigctl.py quality-review JOB DECISIONS.json [--motion SHA] [--scene] [--member P1] [--person]
                                           -> [{"id", "decision": "confirmed|dismissed", "reason"}]

Images are written to .runtime/agent/ (or --out) and their paths printed, so an
agent with vision can open them. RIG_API overrides http://127.0.0.1:5173.
Every command that starts or watches work also takes --wait SECONDS and --no-wait (see the route above).
"""

import argparse
import json
from pathlib import Path
import sys
import time
from urllib.parse import quote, urlencode

try:
    from tools import rig_route, rig_route_words
except ImportError:     # run as a script: tools/ is on the path, its parent is not
    import rig_route
    import rig_route_words
try:
    from tools import rigctl_server, rigctl_scene, rigctl_results
except ImportError:     # run as a script
    import rigctl_server
    import rigctl_scene
    import rigctl_results

LISTED = 10     # videos, the newest


def cmd_list(args):
    found = rigctl_server.call("/api/products")["products"]
    for item in found if args.all else found[:LISTED]:
        media = item.get("media") or {}
        waits = "  · " + rig_route.how_far(item) if item.get("queuePlace") or item.get("note") else ""
        print(f"{item['id']}  {item['status']:9s} {media.get('frameCount', '?'):>6} frame  {item.get('method') or '-':22s} {item['name']}{waits}")
    if len(found) > LISTED and not args.all:
        print(f"{len(found) - LISTED} older: list --all")


def cmd_upload(args):
    path = Path(args.video)
    name = args.name or path.name
    created = rigctl_server.call("/api/videos", "POST", path.read_bytes(),
                   {"Content-Type": "application/octet-stream", "X-Video-Name": quote(name),
                    **({"X-Film-Rate": "film"} if args.film_rate else {})})
    print(f"job {created['id']}")
    if args.no_wait:
        print(f"Not waiting (--no-wait). See: rigctl.py status {created['id']}", file=sys.stderr)
        print(created["id"])
        return
    state = rigctl_server.wait(created["id"], {"ready", "complete", "error"})
    if args.film_rate and state["status"] != "error":
        media = state.get("media") or {}
        print(f"brought to {media['fps']:.3g} frames per second" if "cadence" in media else
      f"frame rate NOT changed (no sure film rate found), kept {media.get('fps'):.3g} frames per second")
    print(created["id"])


def parse_anchor(text):
    frame, _, point = text.partition(":")
    x, _, y = point.partition(",")
    return int(frame), [float(x), float(y)]


def cmd_track(args):
    state = rigctl_server.job(args.job)
    if state.get("sceneWarning"):
        print(f"WARNING: {state['sceneWarning']}", file=sys.stderr)
    anchors = {} if args.fresh else {
        a["frame"]: {key: a[key] for key in ("frame", "points", "box") if key in a}
        for a in state.get("subjectAnchors") or []
        if args.keep_auto or (args.keep_main and a.get("main")) or not a.get("auto")}
    for frame in args.remove or []:
        anchors.pop(frame, None)
    for text in args.add or []:
        frame, point = parse_anchor(text)
        anchors[frame] = {"frame": frame, "points": [point]}
    for text in args.box or []:
        frame, _, coords = text.partition(":")
        x1, y1, x2, y2 = map(float, coords.split(","))
        frame = int(frame)
        anchors[frame] = {"frame": frame, "points": [[(x1 + x2) / 2, (y1 + y2) / 2]],
                          "box": [x1, y1, x2, y2]}
    mode = args.mode or (args.keep_auto and state.get("mode")) or "subject"      # --keep-auto: the same run again
    payload = {"mode": mode, "anchors": [anchors[index] for index in sorted(anchors)],
               **({"anchoredShotsOnly": True} if args.keep_auto and anchors and state.get("anchoredShotsOnly") else {}),
               "by": rigctl_server.who(args), **({"rerun": True} if args.keep_auto else {}),
               **({"anchorsVersion": state["anchorsVersion"]} if "anchorsVersion" in state else {}),
               **({key: value for key, value in rigctl_server.counted(args.job, state).items() if key == "fps"})}
    if count := state.get("correctedPoints"):
        print(f"WARNING: a successful new run drops {count} fixed joints (kept in the history, not placed again by itself)")
    print(f"running {mode} with {len(anchors)} marks: {sorted(anchors) or 'the main character is picked automatically'}")
    if mode != "subject" and state.get("subjectAnchors"):
        print(f"mode {mode} will delete {len(state['subjectAnchors'])} person marks; they remain in removedAnchors")
    started = rigctl_server.call(f"/api/videos/{args.job}/track", "POST", json.dumps(payload).encode(),
                   {"Content-Type": "application/json"})
    if started.get("warning"):
        print(f"WARNING: {started['warning']}", file=sys.stderr)
    count = started.get("correctionsWillSetAside")
    if count:
        print(rig_route.will_line(args.job, count))
    if not args.no_wait:
        state = rigctl_server.wait(args.job, {"complete"})
        rigctl_server.print_report(rigctl_server.call(f"/api/videos/{args.job}/report"))
        if count:
            print(rig_route.after_line(args.job, args.job, count, state))


def cmd_status(args):
    state = rigctl_server.job(args.job)
    print(f"{state['name']}: {rig_route.how_far(state)} {state.get('error') or ''}")
    for stage in state.get("stages", []):
        spent = (stage.get("endedAt") or time.time()) - stage["startedAt"] if stage.get("startedAt") else 0
        print(f"  {stage['label']:28s} {stage['status']:8s} {round(spent):5d}s  {stage.get('detail') or ''}")
    rigctl_server.print_stopped(state)
    if "pointsNote" in state:
        print(f"  {state['pointsNote']}")


def cmd_report(args):
    report = rigctl_server.call(f"/api/videos/{args.job}/report")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=1))
    else:
        rigctl_server.print_report(report)


def shots_of(job):
    """The shots of a job; a video nobody has searched yet is searched first."""
    while True:
        found = rigctl_server.call(f"/api/videos/{job}/shots")
        if found.get("status") != "running":
            return found["shots"]
        print("finding cuts…", file=sys.stderr)
        rigctl_server.pause(min(5, rigctl_server.POLL_SECONDS * 2))


def cmd_shots(args):
    for shot in shots_of(args.job):
        print(f"shot {shot['shot']:3d}  frame {shot['start']:6d}-{shot['end']:6d}  {shot['seconds'][0]:7.2f}-{shot['seconds'][1]:7.2f}s")


def cmd_candidates(args):
    found = rigctl_server.call(f"/api/videos/{args.job}/candidates" + ("" if args.frame is None else f"?frame={args.frame}"))
    args.frame = found.get("frame", args.frame)
    for item in found["candidates"]:
        print(f"  #{item['index']}  centre {item['centre']}  score {item['score']}  box {item['box']}")
    if not found["candidates"]:
        print("  nobody is surely detected on this frame")
    path = rigctl_server.save(rigctl_server.call(found["image"], raw=True), f"{args.job}-frame{args.frame}.jpg", args.out)
    print(f"picture: {path}")
    size, width = found.get("videoSize"), found.get("width")
    if size and width < size[0]:
        print(f"X,Y are video pixels ({size[0]}x{size[1]}): what you read off this picture times {size[0] / width:.4g}")


def cmd_frame(args):
    rigctl_server.looked(args.job)
    data = rigctl_server.call(f"/api/videos/{args.job}/frame.jpg?{urlencode({'frame': args.frame})}", raw=True)
    print(rigctl_server.save(data, f"{args.job}-source-{args.frame}.jpg", args.out))


def evenly(start, end, count):
    span = max(1, end - start)
    return sorted({start + span * k // count for k in range(count)})


def cmd_review(args):
    rigctl_server.looked(args.job)
    if args.shot is not None:
        shot = shots_of(args.job)[args.shot]
        frames = evenly(shot["start"], shot["end"], 12)
    elif args.weak:
        report = rigctl_server.call(f"/api/videos/{args.job}/report")
        frames = []
        for shot in report["weak_shots"][:9]:
            frames += evenly(shot["start"], shot["end"], 4)
        for gap in report.get("gaps", [])[:9]:
            frames += evenly(gap["start"], gap["end"], 3)
    else:
        frames = [int(v) for v in args.frames.split(",")]
    query = urlencode({"frames": ",".join(map(str, frames[:36])), **({"fixed": "1"} if args.fixed else {}),
                       **({"bones": args.bones} if args.bones else {})})
    name = f"{args.job}-review-{'shot' + str(args.shot) if args.shot is not None else 'weak' if args.weak else frames[0]}.jpg"
    saved = rigctl_server.save_sheets(f"/api/videos/{args.job}/review.jpg?{query}", name, args.out)
    print(f"frame: {frames[:36]}")
    print(*rigctl_server.picture_lines(saved), "(grey = raw reading, colour = the exported rig)", sep="\n")


def cmd_triage(args):
    report = rigctl_server.call(f"/api/videos/{args.job}/report")
    queue = report["review_queue"]
    if args.task is not None:
        if not 1 <= args.task <= len(queue["tasks"]):
            sys.exit("The number of the faulty stretch is outside the queue.")
        queue = {**queue, "tasks": [queue["tasks"][args.task - 1]], "identity_checks": []}
    checks = queue.get("identity_checks", []) if args.identity else []
    evidence = (queue["tasks"] if args.all else queue["tasks"][:1]) + checks
    frames = sorted({index for task in evidence for index in task["sample_frames"]})
    saved = []
    if frames:      # the server draws 36 frames at most in one request
        for n, start in enumerate(range(0, len(frames), 36)):
            query = urlencode({"frames": ",".join(map(str, frames[start:start + 36]))})
            name = f"{args.job}-triage{f'-part{n + 1}' if n else ''}.jpg"
            out = args.out and (str(Path(args.out).with_stem(f"{Path(args.out).stem}-part{n + 1}")) if n else args.out)
            saved += rigctl_server.save_sheets(f"/api/videos/{args.job}/review.jpg?{query}", name, out)
    result = {"job": args.job, "fps": report["fps"], "image_size": report.get("image_size"),
              "needs_agent": bool(queue["tasks"]), "evidence_frames": frames,
              "evidence_image": str(saved[0][0]) if saved else None,
              "evidence_images": [str(path) for path, _size in saved], **queue}
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return
    print(f"{len(queue['tasks'])}/{queue['total']} priority stretches")
    for task in queue["tasks"]:
        print(f"  frame {task['start']}–{task['end'] - 1}  {task['reason']}  {task['action']}")
    for check in checks:
        print(f"  frame {check['frame']}  {check['action']}")
    for line in rigctl_server.picture_lines(saved):
        print(line)


def cmd_refine(args):
    warning = rigctl_server.job(args.job).get("sceneWarning")
    if warning:
        print(f"WARNING: {warning}", file=sys.stderr)
    hints = json.loads(Path(args.hints).read_text(encoding="utf-8"))
    payload = {"mode": "subject", "jointHints": hints, **rigctl_server.counted(args.job)}
    rigctl_server.call(f"/api/videos/{args.job}/track", "POST", json.dumps(payload).encode(),
         {"Content-Type": "application/json"})
    if args.no_wait:
        return
    rigctl_server.wait(args.job, {"complete"})
    report = rigctl_server.call(f"/api/videos/{args.job}/report")
    rigctl_server.print_report(report)


def cmd_worklist(args):
    base = f"/api/videos/{args.job}/corrections"
    if args.sheet:
        return print_sheet(args, base)
    if args.frame is not None:
        query = f"?{urlencode({'zoom': args.zoom})}" if args.zoom else ""
        image = rigctl_server.call(f"{base}/{args.frame}.jpg{query}", raw=True)
        print(f"picture: {rigctl_server.save(image, f'{args.job}-{args.frame}.jpg', args.out)}")
        return
    query = {"mode": args.mode, "limit": args.limit, "offset": args.offset,
             **({} if args.start is None else {"start": args.start}),
             **({} if args.end is None else {"end": args.end}), **({"done": "1"} if args.done else {})}
    found = rigctl_server.call(f"{base}/worklist?{urlencode(query)}")
    print(json.dumps({key: value for key, value in found.items() if key != "drawings"}, ensure_ascii=False))
    for item in found["drawings"]:
        image = rigctl_server.call(item.pop("picture"), raw=True)
        print(json.dumps(item, ensure_ascii=False))
        name = f"{args.job}-{item['frame']}.jpg"
        print(f"picture: {rigctl_server.save(image, name, args.out and Path(args.out) / name)}")


def print_sheet(args, base):
    if args.start is None or args.end is None:
        sys.exit("--sheet needs --start and --end (--end not included).")
    found = rigctl_server.call(f"{base}/sheet?{urlencode({'start': args.start, 'end': args.end})}")
    if "split" in found:
        print(f"long stretch: {len(found['split'])} sheets, one answer file and one correct per sheet")
        for start, end in found["split"]:
            print_sheet(argparse.Namespace(**{**vars(args), "start": start, "end": end}), base)
        return
    print(json.dumps({"version": found["version"], "range": [args.start, args.end],
                      "points_are": found["points_are"]}, ensure_ascii=False))
    print(found["trunk_note"])
    print(found["hidden_note"])

    def fetch(url, size, name):
        path = rigctl_server.save(rigctl_server.call(url, raw=True), name, args.out and Path(args.out) / name)
        print(f"  {size[0]}x{size[1]}\npicture: {path}")

    print("whole stretch (look before and after fixing):")
    for number, page in enumerate(found["overview"], 1):
        fetch(page["url"], page["size"], f"{args.job}-sheet-{args.start}-{args.end}-{number}.jpg")
    shot = None
    for row in found["drawings"]:
        if row["shot"] != shot:
            shot = row["shot"]
            print(f"-- shot frame {shot[0]}-{shot[1]} (poses are not compared across cuts) --")
        mark = "UNTOUCHED" if row["role"] == "untouched" else row["role"]
        sizes = " ".join(f"{key} {row['trunk'][key]}" for key in
                         ("torso", "shoulders", "hips", "neck_above_shoulders", "shoulders_of_torso",
                          "hips_of_torso")) if row["trunk"] else \
            "nothing read here: the film keeps the skeleton of the frames around" if row.get("kept") else "no skeleton here"
        sizes += "".join(f" !! {line} (look at the picture, do not follow)" for line in (row["trunk"] or {}).get("contradicts", ()))
        print(f"frame {row['frame']} (held {row['held'][0]}-{row['held'][1]}) · {mark} · far side {row['far_side']} "
              f"· {sizes}")
        if row["role"] != "untouched" and not args.overview:      # neighbours are in the overview and the strips
            fetch(row["picture"], row["size"], f"{args.job}-pose-{row['frame']}.jpg")


def frames_of(payload):
    return ",".join(str(drawing["frame"]) for drawing in payload.get("drawings") or ())


def cmd_jumps(args):
    query = urlencode({"start": args.start, "end": args.end})
    print(rigctl_server.call(f"/api/videos/{args.job}/corrections/jumps?{query}")["text"])


def answers_file(path):
    """The answers of a correct call, or a plain word on what is wrong with the file."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as error:
        sys.exit(f"Could not read {path}: {error.strerror}.")
    except ValueError as error:
        sys.exit(f"{path} is not valid JSON ({error}).")
    if not isinstance(payload, dict):
        sys.exit(f'{path}: the JSON must be an object {{"version": .., "drawings": [..]}}.')
    if not payload.get("version") or not payload.get("drawings"):
        sys.exit(f"{path} lacks version or drawings (the version is written in worklist or sheet).")
    return payload


def cmd_correct(args):
    if args.undo:
        if not args.version:
            sys.exit("--undo needs --version (see worklist).")
        payload = {"version": args.version, "undo": True, **({"step": args.step} if args.step else {})}
    else:
        if not args.answers:
            sys.exit("An ANSWERS.json file or --undo is needed.")
        payload = answers_file(args.answers)
    payload = {**rigctl_server.counted(args.job), **payload, "by": rigctl_server.who(args)}
    if args.check:
        if args.undo:
            sys.exit("--check does not go with --undo.")
        print(rigctl_server.call(f"/api/videos/{args.job}/corrections/check", "POST", json.dumps(payload).encode(),
                   {"Content-Type": "application/json"})["text"])
        return
    saved = rigctl_server.call(f"/api/videos/{args.job}/corrections", "POST", json.dumps(payload).encode(),
                 {"Content-Type": "application/json"}) or {}
    for line in saved.get("warnings", ()):
        print(f"!! {line}")
    if saved.get("seen"):
        print(f"ok: {saved['seen']} joints recorded as seen (not new points)")
    if saved.get("kept"):
        print("pinned because the joint that carries them was fixed: " + "; ".join(f"{k['frame']} {k['joint']} ({k['x']:.0f},{k['y']:.0f})" for k in saved["kept"]))
    if args.no_wait:
        return
    rigctl_server.wait(args.job, {"complete"})
    now = rigctl_server.call(f"/api/videos/{args.job}/corrections")
    print(json.dumps({"version": now["version"], "points": len(now["points"]), "undo": now["undo"]}))
    if frames := frames_of(payload):
        print(rigctl_server.call(f"/api/videos/{args.job}/corrections/jumps?frames={frames}")["text"])


ONLY_MARK = ('the only mark of the video: answer "ok", the box number of the right person, or ask the user '
             '("wrong" cannot be the answer)')


def cmd_queue(args):
    queue = rigctl_server.call(f"/api/videos/{args.job}/agent")
    tiles = [{"id": t["id"], "kind": t["kind"], "frame": t["frame"],
              **({"seconds": t["seconds"]} if "seconds" in t else {}),
              **({"sheet": t["sheet"]} if len(queue.get("images") or []) > 1 else {}),
              **({"at": t["origin"], "size": t["size"]} if t["kind"] == "look" and "origin" in t else {}),
              "boxes": [c["index"] for c in t["candidates"]],
              **({"only": ONLY_MARK} if t.get("only") else {})} for t in [*queue["tasks"], *queue["checks"]]]
    brief = {key: queue[key] for key in ("visible_ratio", "round", "stop", "skipped_without_people")}
    brief.update({key: queue[key] for key in ("missing", "correctedJoints") if queue.get(key)})
    print(json.dumps({**brief, "tiles": tiles}, ensure_ascii=False))
    if images := queue.get("images"):
        for line in rigctl_server.picture_lines(rigctl_server.save_sheets(images[0]["url"], f"{args.job}-agent.jpg", args.out,
                                              [image["size"] for image in images])):
            print(line)


def cmd_answer(args):
    answers = json.loads(args.answers)
    result = rigctl_server.call(f"/api/videos/{args.job}/agent", "POST", json.dumps({"answers": answers, **rigctl_server.counted(args.job)}).encode(),
                  {"Content-Type": "application/json"})
    print(json.dumps(result, ensure_ascii=False))
    count = result.get("correctionsWillSetAside")
    if count:
        print(rig_route.will_line(args.job, count), file=sys.stderr)
    if result.get("started") and not args.no_wait:
        state = rigctl_server.wait(args.job, {"complete"})
        rigctl_server.print_report(rigctl_server.call(f"/api/videos/{args.job}/report"))
        if count:
            print(rig_route.after_line(args.job, args.job, count, state), file=sys.stderr)


def cmd_run_again(args):
    """Run a stopped request again, as it was sent. --drop throws it away."""
    left = next((item for item in rigctl_server.job(args.job).get("stopped", []) if item["id"] == args.request), None)
    if left is None:
        sys.exit("This request is gone.")
    if "repeat" not in left and not args.person:
        sys.exit(left.get("ask") or rig_route.PERSONS_REQUEST)
    if args.drop:
        rigctl_server.call(f"/api/requests/{args.request}", "DELETE", json.dumps({"by": rigctl_server.who(args)}).encode(),
             {"Content-Type": "application/json"})
        print("dropped")
        return
    rigctl_server.call(f"/api/requests/{args.request}", "POST", json.dumps({"by": rigctl_server.who(args)}).encode(),
         {"Content-Type": "application/json"})
    if not args.no_wait:
        rigctl_server.wait(args.job, {"complete"})
        rigctl_server.print_report(rigctl_server.call(f"/api/videos/{args.job}/report"))


def parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list")
    listing.add_argument("--all", action="store_true", help=f"not only the {LISTED} newest")
    listing.set_defaults(run=cmd_list)
    upload = sub.add_parser("upload")
    upload.add_argument("video")
    upload.add_argument("--name")
    upload.add_argument("--film-rate", action="store_true",
                        help="a film repeated in the file is stored at its own rate (faster; small fast "
                             "effects made at the file's rate are lost); without it the file is kept")
    upload.set_defaults(run=cmd_upload)
    track = sub.add_parser("track")
    track.add_argument("job")
    track.add_argument("--add", action="append", metavar="FRAME:X,Y")
    track.add_argument("--box", action="append", metavar="FRAME:X1,Y1,X2,Y2")
    track.add_argument("--remove", action="append", type=int, metavar="FRAME")
    track.add_argument("--keep-auto", action="store_true", help="keep the automatic marks like hand marks")
    track.add_argument("--keep-main", action="store_true", help="keep the confirmed main person mark")
    track.add_argument("--fresh", action="store_true", help="drop all old marks")
    rigctl_server.add_who(track)
    track.add_argument("--mode", choices=("subject", "human", "creature"))
    track.add_argument("--no-wait", action="store_true")
    track.set_defaults(run=cmd_track)
    for name, run in (("status", cmd_status), ("shots", cmd_shots)):
        command = sub.add_parser(name)
        command.add_argument("job")
        command.set_defaults(run=run)
    report = sub.add_parser("report")
    report.add_argument("job")
    report.add_argument("--json", action="store_true")
    report.set_defaults(run=cmd_report)
    triage = sub.add_parser("triage")
    triage.add_argument("job")
    triage.add_argument("--json", action="store_true")
    triage.add_argument("--task", type=int)
    triage.add_argument("--all", action="store_true", help="save pictures for every stretch in the queue")
    triage.add_argument("--identity", action="store_true", help="add pictures to check the person marks")
    triage.add_argument("--out")
    triage.set_defaults(run=cmd_triage)
    refine = sub.add_parser("refine")
    refine.add_argument("job")
    refine.add_argument("hints")
    refine.set_defaults(run=cmd_refine)
    todo = sub.add_parser("worklist")
    todo.add_argument("job")
    todo.add_argument("--mode", default="all", choices=("all", "doubtful"))
    todo.add_argument("--start", type=int)
    todo.add_argument("--end", type=int, help="the frame right AFTER the range to look at (not included): 10..20 is --start 10 --end 21")
    todo.add_argument("--limit", type=int, default=6)
    todo.add_argument("--offset", type=int, default=0)
    todo.add_argument("--done", action="store_true", help="answered drawings too")
    todo.add_argument("--frame", type=int)
    todo.add_argument("--zoom", metavar="X1,Y1,X2,Y2")
    todo.add_argument("--out", help="folder for pictures (one file with --frame)")
    todo.add_argument("--sheet", action="store_true", help="large pictures of the whole --start..--end range for placing joints")
    todo.add_argument("--overview", action="store_true", help="with --sheet: only the overview pages (looking back, cheap)")
    todo.set_defaults(run=cmd_worklist)
    moves = sub.add_parser("jumps")
    moves.add_argument("job")
    moves.add_argument("--start", type=int, required=True)
    moves.add_argument("--end", type=int, required=True, help="not included, as in worklist")
    moves.set_defaults(run=cmd_jumps)
    correct = sub.add_parser("correct", description=(
        'joints: {"left_wrist": [x, y], "left_knee": {"guess": [x, y]}, "head": "ok", "right_knee": "hidden", '
        '"right_ankle": "unsure"}. Give a plain [x, y] only for what you can see; where you can only infer it use '
        "guess, and 'unsure' when you cannot tell (nothing is bridged across it). In a long hidden run, answer "
        "the elbow or knee with a guess on a few drawings: from far away the clean-up can bend it to the "
        "wrong side."))
    correct.add_argument("job")
    correct.add_argument("answers", nargs="?")
    correct.add_argument("--undo", action="store_true")
    correct.add_argument("--step", help="with --undo: undo only if this step is still the last one")
    correct.add_argument("--version")
    correct.add_argument("--check", action="store_true", help="show the report, save nothing")
    rigctl_server.add_who(correct)
    correct.set_defaults(run=cmd_correct)
    people = sub.add_parser("cast")
    people.add_argument("scene")
    people.add_argument("--no-wait", action="store_true")
    people.add_argument("--out", help="folder for pictures")
    people.set_defaults(run=rigctl_scene.cmd_cast)
    reply = sub.add_parser("cast-answer")
    reply.add_argument("scene")
    reply.add_argument("id")
    reply.add_argument("answer", help="candidate number, not_here, unsure (the agent cannot decide: hand to a person), other, undo, or drop (id is JOB:FRAME, a person drops their own answer)")
    rigctl_server.add_who(reply)
    reply.add_argument("--reason", help="with unsure: what the picture does not show (12 to 500 characters)")
    reply.set_defaults(run=rigctl_scene.cmd_cast_answer)
    point = sub.add_parser("point")
    point.add_argument("scene")
    point.add_argument("--out", help="folder for pictures and task.txt")
    point.add_argument("--limit", type=int, help="shots per round")
    point.add_argument("--no-wait", action="store_true")
    point.set_defaults(run=rigctl_scene.cmd_point)
    checking = sub.add_parser("point-check")
    checking.add_argument("scene")
    checking.add_argument("--out")
    checking.add_argument("--limit", type=int, help="check picture rows per round")
    checking.add_argument("--no-wait", action="store_true")
    checking.set_defaults(run=rigctl_scene.cmd_point_check)
    told = sub.add_parser("point-checked")
    told.add_argument("scene")
    told.add_argument("checked")
    told.add_argument("--run", dest="run_now", action="store_true")
    rigctl_server.add_who(told)
    told.set_defaults(run=rigctl_scene.cmd_point_checked)
    pointed = sub.add_parser("point-answer")
    pointed.add_argument("scene")
    pointed.add_argument("answers", nargs="?", help="answers.json in the folder of the point command; "
                     "leave empty with --run: track from the stored answers")
    pointed.add_argument("--version", help="by default read from version.txt next to answers.json")
    pointed.add_argument("--run", dest="run_now", action="store_true", help="track now even with shots unanswered")
    rigctl_server.add_who(pointed)
    pointed.set_defaults(run=rigctl_scene.cmd_point_answer)
    uncut = sub.add_parser("point-uncut")
    uncut.add_argument("scene")
    uncut.add_argument("frame", type=int, help="the frame added as a cut (see \"changes\" of point)")
    uncut.add_argument("--drop-answers", action="store_true",
                       help="person only (--person): drop all answers and questions of the two parts, in every scene of the video")
    rigctl_server.add_who(uncut)
    uncut.set_defaults(run=rigctl_scene.cmd_point_uncut)
    yes = sub.add_parser("point-confirm")
    yes.add_argument("scene")
    yes.add_argument("question", nargs="+", help="SHOT:MEMBER, for example 12:P2")
    rigctl_server.add_who(yes)
    yes.set_defaults(run=rigctl_scene.cmd_point_confirm)
    queue = sub.add_parser("queue")
    queue.add_argument("job")
    queue.add_argument("--out")
    queue.set_defaults(run=cmd_queue)
    answer = sub.add_parser("answer")
    answer.add_argument("job")
    answer.add_argument("answers", help='JSON, for example {"t1": 0, "t2": "skip", "c1": "ok"}')
    answer.add_argument("--no-wait", action="store_true")
    answer.set_defaults(run=cmd_answer)
    again = sub.add_parser("run-again", help="run again the answer a stopped run still holds")
    again.add_argument("job")
    again.add_argument("request")
    again.add_argument("--drop", action="store_true", help="drop it, when the server refuses to run the old one again")
    again.add_argument("--no-wait", action="store_true")
    rigctl_server.add_who(again)
    again.set_defaults(run=cmd_run_again)
    cand = sub.add_parser("candidates")
    cand.add_argument("job")
    cand.add_argument("frame", type=int, nargs="?", help="empty: the frame that shows most people in full")
    cand.add_argument("--out")
    cand.set_defaults(run=cmd_candidates)
    frame = sub.add_parser("frame")
    frame.add_argument("job")
    frame.add_argument("frame", type=int)
    frame.add_argument("--out")
    frame.set_defaults(run=cmd_frame)
    rev = sub.add_parser("review")
    rev.add_argument("job")
    rev.add_argument("frames", nargs="?")
    rev.add_argument("--shot", type=int)
    rev.add_argument("--weak", action="store_true")
    rev.add_argument("--fixed", action="store_true")
    rev.add_argument("--bones", choices=("fixed", "foreshortened", "measured"))
    rev.add_argument("--out")
    rev.set_defaults(run=cmd_review)
    down = sub.add_parser("download")
    down.add_argument("job")
    down.add_argument("--out", required=True)
    down.add_argument("--fixed", action="store_true")
    down.add_argument("--bones", choices=("fixed", "foreshortened", "measured"))
    down.add_argument("--stage", action="store_true")
    down.add_argument("--smooth", type=int, default=2)
    down.add_argument("--no-vector", action="store_true")
    down.set_defaults(run=rigctl_results.cmd_download)
    head = sub.add_parser("head-size")
    head.add_argument("job")
    what = head.add_mutually_exclusive_group()
    what.add_argument("--set", nargs=2, metavar=("FRAME", "RADIUS"))
    what.add_argument("--remove", metavar="ID")
    what.add_argument("--undo", action="store_true")
    what.add_argument("--clear", action="store_true", help="remove all head size marks")
    what.add_argument("--sheet", action="store_true")
    head.add_argument("--centre", nargs=2, type=float, metavar=("X", "Y"))
    head.add_argument("--everywhere", action="store_true", help="scale shots not set yet by the same ratio")
    head.add_argument("--out")
    rigctl_server.add_who(head)
    head.set_defaults(run=rigctl_results.cmd_head_size)
    camera = sub.add_parser("camera")
    camera.add_argument("job")
    camera.add_argument("--mode", default="auto", choices=("auto", "planar", "3d"))
    camera.add_argument("--show", action="store_true", help="only show the existing result, do not solve again")
    camera.add_argument("--no-wait", action="store_true")
    camera.add_argument("--cancel", action="store_true", help="cancel the waiting or running solve")
    rigctl_server.add_who(camera)
    camera.set_defaults(run=rigctl_results.cmd_camera)
    motion = sub.add_parser("motion-export")
    motion.add_argument("job", help="job id, or scene id with --scene")
    motion.add_argument("--scene", action="store_true")
    motion.add_argument("--format", required=True)
    motion.add_argument("--out", required=True)
    motion.add_argument("--no-camera", action="store_true")
    motion.add_argument("--smooth", type=int, default=2)
    motion.add_argument("--stretch", action="store_true", help="bones stretch with the video")
    motion.set_defaults(run=rigctl_results.cmd_motion_export)
    solid = sub.add_parser("blender3d", help="3D of everybody for Blender: a script with armatures, camera and floor, BVH files, what "
                           "is a guess. Run again after a cut-off it goes on")
    solid.add_argument("job", metavar="SCENE", help="scene id, or the job id of one person")
    solid.add_argument("--out", required=True, help="folder for the files")
    solid.add_argument("--cancel", action="store_true", help="call off the run")
    solid.set_defaults(run=rigctl_results.cmd_blender3d)
    for name, run in (("quality", rigctl_results.cmd_quality), ("quality-review", rigctl_results.cmd_quality_review)):
        command = sub.add_parser(name)
        command.add_argument("job", help="job id, or scene id with --scene")
        if name == "quality-review":
            command.add_argument("decisions", help="JSON file with the list of decisions")
            command.add_argument("--motion", help="motionSha256 printed by quality; required for an agent")
            command.add_argument("--person", action="store_true",
                                 help="a person's decision, only when a person runs this command; "
     "without it it is recorded as an agent's")
        else:
            command.add_argument("--cast", help="cast file: who needs a skeleton (tools/rig_qa_cast.py)")
            command.add_argument("--recheck", action="store_true")
        command.add_argument("--pictures", type=rigctl_results.pictures_asked, default=rig_route_words.PICTURES_SHOWN, metavar="N|all",
                             help="pictures at a time, worst first (3); all: every one, with the passed checks and the overview")
        command.add_argument("--scene", action="store_true")
        command.add_argument("--member")
        command.add_argument("--scope", choices=("all", "characters", "camera"),
                             help="what to ask about: rig only, camera only, or both (default)")
        command.set_defaults(run=run)
    export = sub.add_parser("camera-export")
    export.add_argument("job")
    export.add_argument("--format", required=True)
    export.add_argument("--out", required=True)
    export.add_argument("--shot", type=int)
    export.set_defaults(run=rigctl_results.cmd_camera_export)
    rig_route.register(parser, sub, sys.modules[__name__])
    return parser


def main():
    if sys.argv[1:] in ([], ["--help"], ["-h"]):        # every command: --help all
        print(rig_route_words.EVERYDAY)
        sys.exit(0 if sys.argv[1:] else rig_route.USAGE)
    if sys.argv[1:] == ["--help", "all"]:
        sys.argv.pop()
    command_line = parser()
    args, extra = command_line.parse_known_args()
    if extra:       # with the usage of the command that was called, not of all of them
        command_line.commands[args.command].error(f"unrecognized arguments: {' '.join(extra)}")
    if args.command == "review" and args.shot is None and not args.weak and not args.frames:
        command_line.error("review needs FRAMES, --shot N or --weak")
    code = args.run(args)
    if args.command != "list":
        # on stderr, so that JSON output stays JSON
        print("(rigctl frame numbers count from 0)", file=sys.stderr)
    if code:        # the codes are listed in --help (tools/rig_route.py)
        sys.exit(code)


if __name__ == "__main__":
    main()
