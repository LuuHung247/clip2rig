"""rigctl's commands about who is who in a scene: cast, pointing and their answers."""

import json
from pathlib import Path
import sys
import time

try:
    from tools import rig_route, rigctl_server
except ImportError:     # run as a script
    import rig_route
    import rigctl_server


def cmd_cast(args):
    url = f"/api/scenes/{args.scene}/cast?for=agent"
    found = rigctl_server.call(url)
    while found["status"] == "running" and not args.no_wait:
        rigctl_server.pause()
        found = rigctl_server.call(url)
    print(json.dumps({key: value for key, value in found.items() if key != "questions"}, ensure_ascii=False))
    for question in found["questions"]:
        print(json.dumps(question, ensure_ascii=False))
        for candidate in question["candidates"]:
            name = f"cast-{args.scene[:8]}-{question['id']}-{candidate['n']}.jpg"
            image = rigctl_server.call(candidate["picture"], raw=True)
            print(f"picture {candidate['n']}: {rigctl_server.save(image, name, args.out and Path(args.out) / name)}")


def cmd_point(args):
    url = f"/api/scenes/{args.scene}/point" + (f"?limit={args.limit}" if args.limit else "")
    found = rigctl_server.call(url)
    deadline = time.monotonic() + args.wait
    while found["status"] == "running" and not args.no_wait and time.monotonic() < deadline:
        time.sleep(rigctl_server.POLL_SECONDS)
        found = rigctl_server.call(url)
    if found["status"] == "running":
        print(json.dumps(found, ensure_ascii=False))
        return
    print(json.dumps({key: value for key, value in found.items() if key not in ("task", "shots", "questions")},
                     ensure_ascii=False))
    # the folder the task text speaks of
    out = Path(args.out) if args.out else rigctl_server.OUT / f"point-{args.scene[:8]}"
    if found["shots"]:
        save_shots(found, out)
    open_questions(found, out)


def open_questions(found, out=None):
    """List what waits for a person and save its pictures. The route (tools/rig_route.py) says the
    exit code and the next command."""
    asked = found.get("questions") or []
    for question in asked:
        print("open question: " + json.dumps({k: v for k, v in question.items() if k not in ("picture", "seen")},
                                          ensure_ascii=False))
    for url, size in sorted({(q["picture"], tuple(q.get("size", ()))) for q in asked if "picture" in q}) if out else []:
        name = url.rsplit("/", 1)[-1]
        print(*rigctl_server.picture_lines([(rigctl_server.save(rigctl_server.call(url, raw=True), name, out / name), "x".join(map(str, size)))]))
    if unrun := found.get("unrun"):
        print(f"answers stored, not run yet: {', '.join(unrun)}", file=sys.stderr)
    if found.get("followUnchecked"):
        print("the two checks for two skeletons following one person are not done (waiting until everyone is tracked).",
              file=sys.stderr)
    if asked:
        print(f"{rig_route.counted(len(asked), 'question')} waiting for a person.", file=sys.stderr)


def save_shots(found, out):
    rigctl_server.save(found["task"].encode(), "task.txt", out / "task.txt")
    rigctl_server.save(found["version"].encode(), "version.txt", out / "version.txt")
    pictures = [(found["references"], "references.jpg", found.get("referencesSize", ())),
                *((url, url.rsplit("/", 1)[-1], shot.get("size", ())) for shot in found["shots"]
                  for url in shot.get("pictures", [shot["picture"]]))]
    for url, name, size in pictures:
        print(*rigctl_server.picture_lines([(rigctl_server.save(rigctl_server.call(url, raw=True), name, out / name), "x".join(map(str, size)))]))
    pages = [{**shot, "picture": shot["picture"].rsplit("/", 1)[-1],
              **({"pictures": [url.rsplit("/", 1)[-1] for url in shot["pictures"]]} if "pictures" in shot else {})}
             for shot in found["shots"]]
    rigctl_server.save(json.dumps(pages).encode(), "pages.json", out / "pages.json")
    print(f"folder: {out}  (read task.txt, write answers.json there)")
    if found.get("pictures"):
        print(f"{found['pictures']} shot pictures left to look at (about 1500 tokens each).")
    for far in found.get("farApart") or []:
        print(f"shot {far['shot']} is too long: two frames are {far['seconds']} seconds apart, someone may be missed in between.")


def cmd_point_check(args):
    """The agent's answers drawn back on their frames, to be looked at before anything is tracked."""
    url = f"/api/scenes/{args.scene}/point/check" + (f"?limit={args.limit}" if args.limit else "")
    found = rigctl_server.call(url)
    deadline = time.monotonic() + args.wait
    while found["status"] == "running" and not args.no_wait and time.monotonic() < deadline:
        time.sleep(rigctl_server.POLL_SECONDS)
        found = rigctl_server.call(url)
    if found["status"] == "running" or not found["shots"]:
        print(json.dumps(found, ensure_ascii=False))
        return
    out = Path(args.out) if args.out else rigctl_server.OUT / f"point-{args.scene[:8]}"
    rigctl_server.save(found["how"].encode(), "check.txt", out / "check.txt")
    for page in found["pages"]:
        name = page["picture"].rsplit("/", 1)[-1]
        print(*rigctl_server.picture_lines([(rigctl_server.save(rigctl_server.call(page["picture"], raw=True), name, out / name), "x".join(map(str, page["size"])))]))
    template = {"version": found["version"],
                "checked": {shot: {"code": said["code"]} for shot, said in found["shots"].items()}}
    rigctl_server.save(json.dumps(template, indent=1).encode(), "checked.json", out / "checked.json")
    rigctl_server.save(json.dumps({shot: said["members"] for shot, said in found["shots"].items()}).encode(), "boxes.json", out / "boxes.json")
    for shot, said in found["shots"].items():
        print(f"shot {shot}: {shot_line(said)}")
    if not found["detector"]:
        print("this machine has no body detector: the check picture marks nothing extra.")
    print(f"{found['open']} shots not checked, this picture is about {sum(p['tokens'] for p in found['pages'])} tokens. "
      f"folder: {out}  (read check.txt, fill in checked.json; best if someone other than who answered reads it; "
      "the boxes as numbers: boxes.json)")


def shot_line(said):
    """What a check page shows of a shot, in words: who is not boxed as a whole body, and what the detector doubts."""
    words = [f"{name} {boxes}" for name, boxes in said["members"].items() if isinstance(boxes, str)]
    words += [f"no body? {', '.join(said['noBody'])}"] if said["noBody"] else []
    words += [f"{name} frame {one['frame']} {one['box']}" + (f" (mostly {one['same']}'s box)" if "same" in one else "")
              for name, one in said["unnamed"].items()]
    words += [f"same boxes as shot {said['copied']}"] if "copied" in said else []
    return " | ".join(words) or "everybody boxed"


def cmd_point_checked(args):
    said = json.loads(Path(args.checked).read_text(encoding="utf-8"))
    post_point(args.scene, {"version": said["version"], "checked": said["checked"], "by": rigctl_server.who(args),
                            **({"run": True} if args.run_now else {})}, Path(args.checked).parent)


def run_stored(args):
    """No new answer: track the members from what is already stored."""
    if not args.run_now:
        sys.exit("point-answer needs answers.json, or --run to track from the stored answers.")
    found = rigctl_server.call(f"/api/scenes/{args.scene}/point")
    deadline = time.monotonic() + args.wait
    while found["status"] == "running" and not args.no_wait and time.monotonic() < deadline:
        time.sleep(rigctl_server.POLL_SECONDS)
        found = rigctl_server.call(f"/api/scenes/{args.scene}/point")
    if found["status"] != "ready":
        sys.exit(f"Busy ({found.get('detail')}), try again later.")
    post_point(args.scene, {"version": args.version or found["version"], "answers": {}, "by": rigctl_server.who(args),
                            "run": True})


def cmd_point_answer(args):
    if not args.answers:
        return run_stored(args)
    path = Path(args.answers)
    version = args.version or (path.parent / "version.txt").read_text(encoding="utf-8").strip()
    body = {"version": version, "answers": json.loads(path.read_text(encoding="utf-8")), "by": rigctl_server.who(args),
            **({"run": True} if args.run_now else {})}
    post_point(args.scene, body)


WHY_IGNORED = {"person_answered": "a person answered, their answer stays",
               "open_question": "this question is waiting for a person",
               "person_unfinished": "a person answered and that answer is not applied yet"}


def post_point(scene, body, folder=None):
    found = rigctl_server.call(f"/api/scenes/{scene}/point", "POST", json.dumps(body).encode(),
                 {"Content-Type": "application/json"})
    print(json.dumps({k: v for k, v in found.items() if k != "questions"}, ensure_ascii=False))
    if taken := found.get("correctionsWillSetAside"):
        members = {m["id"]: m for m in rigctl_server.call(f"/api/scenes/{scene}")["members"]}
        for member, count in taken.items():
            print(rig_route.will_line(members[member]["label"], count), file=sys.stderr)
    for answer in found.get("ignored") or []:
        print(f"ignored: shot {answer['shot']} {answer['member']} ({answer['label']}): {WHY_IGNORED[answer['why']]}",
              file=sys.stderr)
    for item in found.get("changedByCheck") or []:
        print(f"the check changed: shot {item['shot']} {item['member']} ({item['label']}): {item['was']} -> {item['now']}",
              file=sys.stderr)
    for item in found.get("split") or []:
        print(f"shot {item['shot']} cut at frame {item['at']}: get a new picture with point and answer the two parts. "
      f"Wrong cut and nothing in the two parts yet: point-uncut {scene} {item['at']}", file=sys.stderr)
    stale_said(found)
    for item in found.get("between") or []:
        out = (folder or rigctl_server.OUT / f"point-{scene[:8]}") / item["picture"].rsplit("/", 1)[-1]
        print(f"shot {item['shot']}: where does the shot change between frame {item['frames'][0]} and {item['frames'][1]}? See "
      f"{rigctl_server.save(rigctl_server.call(item['picture'], raw=True), out.name, out)} then answer "
      f'{{"{item["shot"]}": {{"changes_at": FIRST_FRAME_OF_NEW_SHOT, "saw": "how the two sides differ"}}}} '
      '(or "changes_between": [a, b] to look closer).',
              file=sys.stderr)
    for held in found.get("kept") or []:
        if held.get("why") == "no sure answer":
            print(f"{held['member']}: the current skeleton is kept, the question stays open (kept: no sure answer)", file=sys.stderr)
    open_questions(found)


def stale_said(found):
    if old := found.get("staleCamera"):
        print(f"the current camera was solved before the cut was changed (frame {old['frames']}): solve again with camera {old['job']}",
              file=sys.stderr)
    if found.get("unseen"):
        print(f"note: shot {found['unseen']} was answered and its check picture was never loaded.", file=sys.stderr)
    for left in found.get("stale") or []:
        print(f"{left['label']}: the current rig does not follow the cut at frame {left['frames']}. After answering the two parts, "
      f"point-answer --run tracks again, or: track {left['job']}"
      + (f" (only a person can run it: {left['ask']})" if "ask" in left else ""), file=sys.stderr)


def cmd_point_uncut(args):
    body = {"frame": args.frame, "by": rigctl_server.who(args), **({"drop": True} if args.drop_answers else {})}
    found = rigctl_server.call(f"/api/scenes/{args.scene}/point/uncut", "POST", json.dumps(body).encode(),
                 {"Content-Type": "application/json"})
    print(json.dumps(found, ensure_ascii=False))
    stale_said(found)


def cmd_point_confirm(args):
    if not args.person:
        sys.exit("point-confirm is for a person only (--person).")
    found = rigctl_server.call(f"/api/scenes/{args.scene}/point")
    if found["status"] != "ready":
        sys.exit(f"Busy ({found.get('detail')}), try again later.")
    wanted = [{"shot": int(shot), "member": member} for shot, _, member in (q.partition(":") for q in args.question)]
    post_point(args.scene, {"version": found["version"], "answers": {}, "confirm": wanted, "by": "user"})


def cmd_cast_answer(args):
    answer = int(args.answer) if args.answer.isdigit() else args.answer
    found = rigctl_server.call(f"/api/scenes/{args.scene}/cast", "POST", json.dumps({"id": args.id, "answer": answer, "by": rigctl_server.who(args),
                             **({"reason": args.reason} if answer == "unsure" else {})}).encode(),
                 {"Content-Type": "application/json"})
    print(json.dumps(found, ensure_ascii=False))
