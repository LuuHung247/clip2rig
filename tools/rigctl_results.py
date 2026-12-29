"""rigctl's commands about what was made: quality, head size, downloads, camera and motion export."""

from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import re
import shlex
import sys
import zipfile
from urllib.parse import urlencode

try:
    from tools import rig_route, rig_route_state, rig_route_words, rigctl_server
except ImportError:     # run as a script
    import rig_route
    import rig_route_state
    import rig_route_words
    import rigctl_server


SCOPE_NAMES = {"all": "rig + camera", "characters": "rig only", "camera": "camera only"}


def quality_urls(args):
    base = f"/api/{'scenes' if args.scene else 'videos'}/{args.job}/motion/quality"
    query = {**({"member": args.member} if args.member else {}), **({"scope": args.scope} if args.scope else {})}
    query = f"?{urlencode(query)}"
    return base, query


STATUS_WORDS = {"PASS": "passed", "LOOK": "needs a look", "NOT_APPLICABLE": "not applicable"}
ALL_PICTURES = "all"


def said_of(part):
    """What a finding, or one place of it, has been answered; a group is answered by its places."""
    if places := part.get("ranges"):
        count = Counter("for a person" if place.get("unsure") else place["decision"] or "" for place in places)
        return f"{count['']} of {len(places)} places not reviewed" if count[""] else \
            ", ".join(f"{count[word]} {word}" for word in ("confirmed", "for a person", "dismissed") if count[word])
    if part.get("unsure"):
        return f"agent not sure ({part['unsure']['reason']})"
    return part["decision"] or "not reviewed"


def pictures_asked(text):
    return text if text == ALL_PICTURES else int(text)


def print_quality(args, found):
    if found.get("motionSha256"):
        print(f"motionSha256: {found['motionSha256']}")
    print(f"VERDICT: {found['verdict']} ({found['label']}), {rig_route.counted_line(found)} left, "
      f"{found.get('confirmed', 0)} confirmed faults" + (f" [{found['reason']}]" if found.get("reason") else ""))
    if found.get("unchecked"):
        print(f"  {found['unchecked']}")
    if scopes := found.get("scopes"):
        own = lambda item: item.get("unchecked") if item.get("unchecked") != found.get("unchecked") else None     # noqa: E731
        lacking = rig_route_state.camera_missing(found.get("cameraShots") or [])
        print("  " + " · ".join(f"{SCOPE_NAMES[scope]}: {own(item) or item['label']}" + (f" ({item['reason']})" if item["reason"] else "")
                                + (f" on {lacking}" if lacking and scope == "camera" else "") for scope, item in scopes.items()))
    for item in found.get("blockers", []):
        print(f"  BLOCKED {item['name']}: {item.get('fault') or item['rule']} {item['detail']}".rstrip()
      + (" (agent not sure: waits for a person)" if item.get("waits") else ""))
    everything = args.pictures == ALL_PICTURES
    if everything or not rig_route.split(found)[0]:
        for item in rig_route_words.looked_at(found):
            if item["status"] not in ("FAIL", "NOT_CHECKED"):
                print(f"  looked at {item['name']}: {STATUS_WORDS[item['status']]}, {item['detail']}")
    print_findings(args, found, None if everything else args.pictures)
    for name in found.get("pictures", []) if everything else ():
        if name.startswith("sheet_"):
            print(f"  overview sheet: {quality_picture(args, name)}")


def quality_picture(args, name):
    base, query = quality_urls(args)
    data = rigctl_server.call(f"{base}/{name}{query}&width={rig_route_words.PICTURE_WIDTH}", raw=True)
    return rigctl_server.save(data, f"{args.job}-qa-{name}")


def print_findings(args, found, limit):
    """What the agent may answer with its pictures, at most `limit` of them; the rest in one line each."""
    short = rig_route_words.short_ids(found)
    mine, theirs, settled = rig_route_words.sorted_findings(found)
    shown, names = rig_route_words.with_pictures(mine, limit)
    if mine:
        print(f" YOU (agent) MAY ANSWER (quality-review), worst first{f', {len(shown)} of {len(mine)}' if len(shown) < len(mine) else ''}:")
    drawn = set()
    if shown and not names and limit is not None and found.get("pictures"):      # nothing drawn for them: the overview
        print(f"  picture: {quality_picture(args, found['pictures'][0])}")
    for item in shown:
        note = re.sub(r"((?:worst|longest) first): .*", r"\1", item.get("note") or "")
        places = item.get("ranges")
        print(f"  {item['name'] if places else short[item['id']] + '  ' + item['name']}" + (f" ({note})" if note else "")
              + (" [high]" if item["severity"] == "high" else ""))
        for part in places or ():
            if not part["decision"]:
                print(f"      {short[part['id']]}" + ("  (agent not sure)" if part.get("unsure") else ""))
        if item["picture"] in names and item["picture"] not in drawn:
            drawn.add(item["picture"])
            print(f"      picture: {quality_picture(args, item['picture'])}")
    if len(shown) < len(mine):
        flag = " --scene" if args.scene else ""
        print(f"  {len(mine) - len(shown)} more come after these are answered (all at once: quality {args.job}{flag} --pictures all)")
    if theirs:
        print(" WAITING FOR A PERSON (on the web):")
        for item in theirs:
            ids = ", ".join(short[part["id"]] for part in item.get("ranges") or [item] if not part["decision"])
            print(f"  {ids}  {item['name']} ({said_of(item)})"
                  + (f": {item['note']}" if item.get("note") and not item.get("ranges") else ""))
    for word, ids in settled.items():
        if ids:
            print(f" {word}: " + ", ".join(short[one] for one in ids))
    for item in found.get("findings", ()) if limit is None else ():
        if item["picture"] and item["picture"] not in drawn:
            drawn.add(item["picture"])
            print(f"  picture of {item['name']}: {quality_picture(args, item['picture'])}")


def cmd_quality(args):
    base, query = quality_urls(args)
    found = rigctl_server.call(base + query)
    # A check that has begun does not see this cast or a new run: after it. An
    # automatic one, waiting or not, gives way to what is asked for.
    idle = lambda job: job["state"] != "running" or job.get("waiting") or job.get("automatic")     # noqa: E731
    while (args.recheck or args.cast) and not idle(found["job"]):
        rigctl_server.pause()
        found = rigctl_server.call(base + query)
    if idle(found["job"]) and (args.recheck or args.cast or found["verdict"] == "UNCHECKED"):
        body = {"cast": json.loads(Path(args.cast).read_text(encoding="utf-8"))} if args.cast else {}
        found = rigctl_server.call(base + query, "POST", json.dumps(body).encode(), {"Content-Type": "application/json"})
    shown = None
    while found["job"]["state"] == "running" and not (args.recheck and found["job"].get("waiting")):
        line = f"{round(found['job']['progress'] * 100)}% {found['job']['detail']}"
        if line != shown:
            print(line, flush=True)
            shown = line
        rigctl_server.pause()
        found = rigctl_server.call(base + query)
    if found["job"]["error"]:
        sys.exit(f"Error: {found['job']['error']}")
    print_quality(args, found)


def cmd_head_size(args):
    url = f"/api/videos/{args.job}/head-size"
    if args.sheet:
        found = rigctl_server.call(f"{url}/sheet")
        for shot in found["shots"]:
            print(f"frame {shot['frame']}  radius {shot['radius']} px"
                  + ("" if shot["clear"] else "  (head not clear: look again)"))
        if found["picture"]:
            print(rigctl_server.save(rigctl_server.call(found["picture"], raw=True), f"{args.job}-head-size.jpg", args.out))
        return
    change = None
    if args.set:
        frame, radius = args.set
        change = {"frame": int(frame), "radius": float(radius), "everywhere": args.everywhere,
                  **({"centre": args.centre} if args.centre else {})}
    elif args.remove:
        change = {"remove": args.remove}
    elif args.undo:
        change = {"undo": True}
    elif args.clear:
        change = {"clear": True}
    if change is None:
        found = rigctl_server.call(url)
    else:
        change["by"] = "user" if args.person else "agent"
        found = rigctl_server.call(url, "POST", json.dumps(change).encode(), {"Content-Type": "application/json"})
    print(json.dumps(found, ensure_ascii=False))


def cmd_quality_review(args):
    base, query = quality_urls(args)
    decisions = json.loads(Path(args.decisions).read_text(encoding="utf-8"))
    if decisions:
        decisions = rig_route_words.with_full_ids(decisions, rigctl_server.call(base + query))
    answer = {"decisions": decisions, "by": "person" if args.person else "agent",
              **({"motionSha256": args.motion} if args.motion else {})}
    found = rigctl_server.call(f"{base}/review{query}", "POST", json.dumps(answer).encode(),
                 {"Content-Type": "application/json"})
    print_quality(args, found)


def say_quality(base, query):
    """Every download says whether what was saved passed the gate."""
    found = rigctl_server.call(f"{base}/motion/quality?{urlencode(query)}")
    print(f"quality: {found['verdict']} ({found['label']})")
    if found.get("unchecked"):
        print(f"  {found['unchecked']}")
    return found


def cmd_download(args):
    query = {"smooth": str(args.smooth)}
    if args.fixed:
        query["fixed"] = "1"
    if args.bones:
        query["bones"] = args.bones
    if args.stage:
        query["framing"] = "stage"
    if args.no_vector:
        query["vector"] = "0"
    path = rigctl_server.save(rigctl_server.call(f"/api/videos/{args.job}/moho?{urlencode(query)}", raw=True), "", args.out)
    print(f"saved {path} ({path.stat().st_size // 1024} KB)")
    bones = args.bones or ("fixed" if args.fixed else None)
    found = say_quality(f"/api/videos/{args.job}", {"scope": "characters", "smooth": str(args.smooth),
                                                    **({"bones": bones} if bones else {})})
    rigctl_server.save(json.dumps(found, ensure_ascii=False).encode(), "", f"{path}.quality.json")


def print_camera(view):
    if view.get("error"):
        sys.exit(f"Error: {view['error']}")
    doc = view.get("camera")
    if not doc:
        sys.exit("The camera of this video is not solved.")
    for shot in doc["shots"]:
        quality = shot.get("quality") or {}
        print(f"shot {shot['index']:3d}  frame {shot['start']:6d}-{shot['end']:6d}  {shot['kind']:8s}  "
      f"confidence {shot['confidence']:6s}  error {quality.get('residualPx', '-')} px")
        for warning in shot.get("warnings", []):
            print(f"      ! {warning}")


def cmd_camera(args):
    path = f"/api/videos/{args.job}/camera"
    if args.cancel:
        view = rigctl_server.call(path, "DELETE", json.dumps({"by": rigctl_server.who(args)}).encode(), {"Content-Type": "application/json"})
        print(f"camera solve cancelled (now: {view['status']})")
        return
    if not args.show:
        rigctl_server.call(path, "POST", json.dumps({"mode": args.mode, "by": rigctl_server.who(args)}).encode(),
             {"Content-Type": "application/json"})
    shown = None
    while True:
        view = rigctl_server.call(path)
        if view["status"] != "running" or args.no_wait or view.get("held"):
            break
        line = f"{round(view['progress'] * 100)}% {view.get('detail') or ''}"
        if line != shown:
            print(line, flush=True)
            shown = line
        rigctl_server.pause()
    if view.get("held"):
        print(view["detail"])
    elif view["status"] == "running":
        print(f"solving {round(view['progress'] * 100)}%")
    else:
        print_camera(view)


def cmd_camera_export(args):
    query = {"format": args.format, **({} if args.shot is None else {"shot": str(args.shot)})}
    path = rigctl_server.save(rigctl_server.call(f"/api/videos/{args.job}/camera/export?{urlencode(query)}", raw=True), "", args.out)
    print(f"saved {path} ({path.stat().st_size // 1024} KB)")
    found = say_quality(f"/api/videos/{args.job}", {"scope": "camera"})
    rigctl_server.save(json.dumps(found, ensure_ascii=False).encode(), "", f"{path}.quality.json")


def cmd_motion_export(args):
    query = {"format": args.format, "fixed": "0" if args.stretch else "1", "smooth": str(args.smooth),
             **({"camera": "0"} if args.no_camera else {})}
    base = "scenes" if args.scene else "videos"
    data = rigctl_server.call(f"/api/{base}/{args.job}/motion/export?{urlencode(query)}", raw=True)
    path = rigctl_server.save(data, "", rig_route_words.container(args.out, data))
    if path != Path(args.out):
        print("the file is a .zip (one .bvh per person, with the list of guessed bones if any): rename it to .zip")
    print(f"saved {path} ({path.stat().st_size // 1024} KB)")
    found = say_quality(f"/api/{base}/{args.job}",
                        {key: query[key] for key in ("format", "camera", "fixed", "smooth") if key in query})
    rigctl_server.save(json.dumps(found, ensure_ascii=False).encode(), "", f"{path}.quality.json")


def motion3d_of(item):
    """(address, state) of the 3D files of a scene id, else of a job id."""
    try:
        url = f"/api/scenes/{item}/motion3d"
        return url, rigctl_server.call(url)
    except rig_route.Refusal as error:
        if error.status != 404:
            raise
    url = f"/api/videos/{item}/motion3d"
    return url, rigctl_server.call(url)


def cmd_blender3d(args):
    url, found = motion3d_of(args.job)
    busy = lambda now: now["state"] in ("waiting", "running")     # noqa: E731
    if args.cancel:
        rigctl_server.call(url, "DELETE")
        print("called off; what was read is kept for the next run")
        return
    if not busy(found) and found["state"] != "done":
        rigctl_server.call(url, "POST", b"{}", {"Content-Type": "application/json"})

    def line(now):      # one line per step and tenth of the way, not one per frame
        return f"waiting, after {now['behind']}" if now["state"] == "waiting" else \
            f"{int(now['progress'] * 10) * 10}% {now['detail'].partition(',')[0]}"

    found = rig_route.watch(lambda: rigctl_server.call(url), busy, line, rig_route_words.say, args.wait)
    if found["state"] != "done":
        why = found.get("error") or "the server started again, or the rig changed, before the end"
        sys.exit(f"Error: {why}\nThe same command again goes on from what is read already.")
    folder, name = Path(args.out), found["name"]
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BytesIO(rigctl_server.call(f"{url}/files", raw=True))) as archive:
        for entry in archive.namelist():
            (folder / Path(entry).name).write_bytes(archive.read(entry))
    rigctl_server.save(rigctl_server.call(f"/api/videos/{found['video']}/video", raw=True), "", folder / f"{name}-film.mp4")
    print((folder / f"{name}.txt").read_text(encoding="utf-8"))
    print(f"saved in {folder}: {name}-blender.py, {name}.txt (the lines above), {name}.mp4 (look at it), BVH and camera files")
    print(f"NEXT: blender --python {shlex.quote(f'{folder / name}-blender.py')}")
