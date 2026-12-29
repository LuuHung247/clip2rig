"""The MCP tools about what was made: export, quality and camera."""

import base64
import json
from pathlib import Path
import time
from urllib.parse import quote, urlencode

try:
    from tools import rig_route_state, rig_route_words, rig_mcp_server
except ImportError:     # run as a script
    import rig_route_state
    import rig_route_words
    import rig_mcp_server


# What a file of each format may be called; several people in one that holds a single person come as a .zip.
EXTENSIONS = {"moho": ".moho", "json": ".json", "gltf": ".glb", "blender": ".py", "bvh": ".bvh", "spine": ".json",
              "aftereffects": ".jsx", "csv": ".csv", "nuke": ".chan", "film": ".mp4"}


def place(out, data, key):
    """The path an export is written to: named as its format is, and never over a file that is not an export.
    An export is known by the quality.json beside it, which is therefore written first."""
    path = rig_route_words.container(Path(out).expanduser(), data)
    extension, suffix = EXTENSIONS.get(key), path.suffix.lower()
    if suffix != extension and not (suffix == ".zip" and data[:2] == b"PK" and key != "moho"):
        raise rig_mcp_server.ToolError(f"out must be a {extension} path")
    if path.exists() and not beside_of(path).is_file():
        raise rig_mcp_server.ToolError(f"{path} exists and is not a file exported by clip2rig, so it is not overwritten. Choose another name.")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def beside_of(path):
    return path.with_name(path.name + ".quality.json")


def rig_export(job, out, fixed=True, stage=False, smooth=2, bones=None):
    query = {"smooth": str(int(smooth))}
    # Without a mode the server's default (foreshortened bones) applies.
    if bones:
        query["bones"] = bones
    elif not fixed:
        query["fixed"] = "0"
    if stage:
        query["framing"] = "stage"
    warnings = []
    data = rig_mcp_server.call(f"/api/videos/{job}/moho?{urlencode(query)}", raw=True, warnings=warnings)
    asked = {key: value for key, value in query.items() if key in ("smooth", "bones", "fixed")}
    asked["scope"] = "characters"
    return saved(place(out, data, "moho"), data, warnings, f"/api/videos/{job}", asked)


def saved(path, data, warnings, base, query):
    verdict = beside(path, base, query)
    path.write_bytes(data)
    return rig_mcp_server.text({"saved": str(path), "kb": len(data) // 1024, **verdict,
                 **({"warning": " ".join(warnings)} if warnings else {})})


def beside(path, base, query):
    """quality.json next to a saved export, and the verdict for the answer.
    query says what was saved (scope, or format and camera), so it is the
    verdict of what the file holds."""
    found = rig_mcp_server.call(f"{base}/motion/quality?{urlencode(query)}")
    found.pop("job", None)
    side = beside_of(path)
    side.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    said = {"unchecked": found["unchecked"]} if found.get("unchecked") else {}
    return {"verdict": found["verdict"], "label": found["label"], **said, "scope": found.get("scope"),
            "quality_file": str(side)}


def quality_base(job, scene):
    if bool(job) == bool(scene):
        raise rig_mcp_server.ToolError("Exactly one of job or scene is needed.")
    return f"/api/scenes/{scene}" if scene else f"/api/videos/{job}"


PICTURES_SHOWN = 4      # questions of who is who, drawings: at a time


def scene_or_job(base):
    """The id in "/api/scenes/ID" or "/api/videos/ID"."""
    return base.rstrip("/").rsplit("/", 1)[-1]


def quality_answer(base, query, found):
    """The verdict, what is still open, and the pictures to look at."""
    short, limit = rig_route_words.short_ids(found), rig_route_words.PICTURES_SHOWN
    open_ones, waiting, settled = rig_route_words.sorted_findings(found)
    shown, names = rig_route_words.with_pictures(open_ones, limit)
    names = names or (found.get("pictures", [])[:1] if shown else [])       # nothing drawn for them: the overview
    brief = {key: found[key] for key in ("verdict", "label", "unchecked", "scope", "reason", "scopes", "open",
                                         "confirmed", "motionSha256") if found.get(key) is not None}
    if lacking := rig_route_state.camera_missing(found.get("cameraShots") or []):
        brief["camera"] = lacking
    brief["blockers"] = found.get("blockers", [])
    said = lambda f: {**{k: f[k] for k in ("name", "note", "meaning", "severity", "decision", "unsure", "picture") if f.get(k)},  # noqa: E731
                      **({"id": short[f["id"]]} if "ranges" not in f else
                         {"answer_each": [short[part["id"]] for part in f["ranges"] if not part["decision"]]})}
    brief["items"] = [said(f) for f in (*shown, *waiting)]
    brief["pictures_shown"] = names
    if not open_ones:
        brief["checks"] = rig_route_words.looked_at(found)
    brief["settled"] = {word: [short[one] for one in ids] for word, ids in settled.items() if ids}
    if len(shown) < len(open_ones):
        brief["more_after_these"] = len(open_ones) - len(shown)
    mine, theirs = rig_route_state.split(found)
    here = {part["id"] for f in shown for part in f.get("ranges") or [f]}
    brief.update(answer_yourself=[short[one] for one in mine if one in here], waiting_for_person=[short[one] for one in theirs])
    blocked = not mine and not (found.get("open") and not theirs) and rig_route_state.blocking(found)
    tried = blocked and (found.get("mend") or {}).get("tried")
    if tried:
        blocked = False
        brief["state"] = "failed"
        why = found["mend"].get("why")
        brief["note"] = (f"The output does not pass and {f'it is not run again ({why})' if why else 'redoing it changed nothing'}: "
                         + "; ".join(found["mend"]["faults"])
                         + (f". Not run again: {'; '.join(found['mend']['left'])}. " if found["mend"].get("left") else
                            ". " if why else ". Do not run again. ") + "It can be exported (its quality.json says so); tell the user what is wrong, with who and when.")
    elif blocked and found.get("mend"):
        _command, tool, arguments = rig_route_state.mend_step(found, scene_or_job(base), "/scenes/" in base)
        brief["note"] = (f"Data faults remain: {'; '.join(found['mend']['faults'])}. Try once: {tool} {json.dumps(arguments)}"
                         + ", then rig_quality with recheck."
                         + (f" Not run again: {'; '.join(found['mend']['left'])}." if found["mend"].get("left") else "") + (" A person's questions also wait, on the web." if theirs else ""))
    elif blocked:
        brief["note"] = ("Faults you can fix remain (blockers, confirmed faults): fix the data, then rig_quality with "
                         "recheck." + (" A person's questions also wait, on the web." if theirs else ""))
    elif theirs and not mine and not tried:
        brief["note"] = rig_route_state.for_person(len(theirs))
    brief["next"] = ("rig_quality_review" if mine or found.get("open") and not theirs
                     else "rig_quality" if blocked else "rig_motion_export")
    content = rig_mcp_server.text(brief)
    for name in names:
        data = rig_mcp_server.call(f"{base}/motion/quality/{name}?{urlencode({**query, 'width': rig_route_words.PICTURE_WIDTH})}", raw=True)
        content.append({"type": "image", "data": base64.b64encode(data).decode(), "mimeType": "image/jpeg"})
    return content


def asked_about(member, scope):
    return {**({"member": member} if member else {}), **({"scope": scope} if scope else {})}


def rig_quality(job=None, scene=None, member=None, cast=None, recheck=False, seconds=None, scope=None):
    base, query = quality_base(job, scene), asked_about(member, scope)
    url = f"{base}/motion/quality?{urlencode(query)}"
    found = rig_mcp_server.call(url)
    deadline = time.monotonic() + rig_mcp_server.wait_limit(seconds)
    # A check that has begun does not see this cast or a new run: after it. An
    # automatic one, waiting or not, gives way to what is asked for.
    idle = lambda job: job["state"] != "running" or job.get("waiting") or job.get("automatic")     # noqa: E731
    while (cast or recheck) and not idle(found["job"]) and time.monotonic() < deadline:
        time.sleep(rig_mcp_server.POLL_SECONDS)
        found = rig_mcp_server.call(url)
    if idle(found["job"]) and (recheck or cast or found["verdict"] == "UNCHECKED"):
        found = rig_mcp_server.post_json(url, {} if cast is None else {"cast": cast})
    while found["job"]["state"] == "running" and time.monotonic() < deadline:
        time.sleep(rig_mcp_server.POLL_SECONDS)
        found = rig_mcp_server.call(url)
    state = found["job"]
    if state["state"] == "running":
        return rig_mcp_server.text({"status": f"running {round(state['progress'] * 100)}% {state['detail']}", "next": "rig_quality"})
    if state["error"]:
        raise rig_mcp_server.ToolError(state["error"])
    return quality_answer(base, query, found)


def rig_quality_review(decisions, motionSha256, job=None, scene=None, member=None, scope=None):
    base, query = quality_base(job, scene), asked_about(member, scope)
    if decisions:
        decisions = rig_route_words.with_full_ids(decisions, rig_mcp_server.call(f"{base}/motion/quality?{urlencode(query)}"))
    found = rig_mcp_server.post_json(f"{base}/motion/quality/review?{urlencode(query)}", {"decisions": decisions, "by": "agent", "motionSha256": motionSha256})
    return quality_answer(base, query, found)


def rig_camera_solve(job=None, video=None, mode="auto", cancel=False):
    if cancel:
        if not job:
            raise rig_mcp_server.ToolError("cancel needs job.")
        view = rig_mcp_server.call(f"/api/videos/{job}/camera", "DELETE", json.dumps({"by": "agent"}).encode(),
                    {"Content-Type": "application/json"})
        return rig_mcp_server.text({"job": job, "status": view["status"], "cancelled": True, "next": "rig_scene"})
    if not job:
        path = Path(video or "").expanduser()
        if not path.is_file():
            raise rig_mcp_server.ToolError("An existing job, or a video that is an existing file path, is needed.")
        created = rig_mcp_server.call("/api/videos", "POST", path.read_bytes(),
                       {"Content-Type": "application/octet-stream", "X-Video-Name": quote(path.name)})
        job = created["id"]
        state, _done = rig_mcp_server.poll(job, {"ready", "complete", "error"}, 900)
        if state["status"] not in ("ready", "complete"):
            raise rig_mcp_server.ToolError(state.get("error") or "The video is not prepared yet.")
    view = rig_mcp_server.post_json(f"/api/videos/{job}/camera", {"mode": mode, "by": "agent"})
    return rig_mcp_server.text({"job": job, "status": view["status"], "next": "rig_camera_read"})


def camera_shot(shot, fps):
    lens = [frame["fovY"] for frame in shot["frames"]]
    return {"shot": shot["index"], "frames": [shot["start"], shot["end"]],
            "seconds": [round(shot["start"] / fps, 2), round(shot["end"] / fps, 2)],
            "kind": shot["kind"], "confidence": shot["confidence"], "quality": shot.get("quality"),
            "description": shot.get("description"), "fovY_first_last": [lens[0], lens[-1]] if lens else None,
            "warnings": shot.get("warnings")}


def rig_camera_read(job, seconds=None):
    deadline = time.monotonic() + rig_mcp_server.wait_limit(seconds)
    while True:
        view = rig_mcp_server.call(f"/api/videos/{job}/camera")
        if view["status"] != "running" or view.get("held") or time.monotonic() >= deadline:
            break
        time.sleep(rig_mcp_server.POLL_SECONDS)
    if view.get("held"):
        return rig_mcp_server.text({"job": job, "status": "held", "detail": view["detail"], "next": "rig_scene"})
    if view["status"] == "running":
        return rig_mcp_server.text({"job": job, "status": f"running {round(view['progress'] * 100)}% {view.get('detail') or ''}",
                     "next": "rig_camera_read"})
    if view["status"] != "complete":
        raise rig_mcp_server.ToolError(view.get("error") or "The camera is not solved. Call rig_camera_solve first.")
    doc = view["camera"]
    return rig_mcp_server.text({"job": job, "status": "complete", "fps": doc["fps"], "size": [doc["width"], doc["height"]],
                 "shots": [camera_shot(shot, doc["fps"]) for shot in doc["shots"]],
                 "next": "rig_camera_export"})


def rig_camera_export(job, format, out, shot=None):
    query = {"format": format, **({} if shot is None else {"shot": str(int(shot))})}
    warnings = []
    data = rig_mcp_server.call(f"/api/videos/{job}/camera/export?{urlencode(query)}", raw=True, warnings=warnings)
    return saved(place(out, data, format), data, warnings, f"/api/videos/{job}", {"scope": "camera"})


def rig_motion_export(format, out, job=None, scene=None, camera=None, fixed=True, smooth=2):
    if bool(job) == bool(scene):
        raise rig_mcp_server.ToolError("Exactly one of job or scene is needed.")
    query = {"format": format, "fixed": "1" if fixed else "0", "smooth": str(int(smooth)),
             **({} if camera is None else {"camera": "1" if camera else "0"})}
    base = f"/api/scenes/{scene}" if scene else f"/api/videos/{job}"
    warnings = []
    data = rig_mcp_server.call(f"{base}/motion/export?{urlencode(query)}", raw=True, warnings=warnings)
    asked = {key: query[key] for key in ("format", "camera", "fixed", "smooth") if key in query}
    return saved(place(out, data, format), data, warnings, base, asked)
