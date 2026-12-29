"""The MCP tools that start, track and correct: poses, the queue, pointing and who is who."""

import base64
import json
from pathlib import Path
import time
from urllib.parse import quote, urlencode

try:
    from tools import rig_mcp_server, rig_mcp_results
except ImportError:     # run as a script
    import rig_mcp_server
    import rig_mcp_results


def rig_start(video, name=None, film_rate=False):
    path = Path(video).expanduser()
    if not path.is_file():
        raise rig_mcp_server.ToolError(f"Video not found {path}")
    created = rig_mcp_server.call("/api/videos", "POST", path.read_bytes(),
                   {"Content-Type": "application/octet-stream", "X-Video-Name": quote(name or path.name),
                    **({"X-Film-Rate": "film"} if film_rate else {})})
    job = created["id"]
    rig_mcp_server.poll(job, {"ready", "complete"}, 900)
    rig_mcp_server.post_json(f"/api/videos/{job}/track", {"mode": "subject", "anchors": [], "by": "agent", **rig_mcp_server.counted(job)})
    converted = {"filmRateApplied": "cadence" in (rig_mcp_server.call(f"/api/videos/{job}").get("media") or {})} if film_rate else {}
    return rig_mcp_server.text({"job": job, "status": "running", "next": "rig_wait", **converted})


def rig_wait(job, seconds=None):
    state, done = rig_mcp_server.poll(job, {"complete"}, rig_mcp_server.wait_limit(seconds))
    if not done:
        return rig_mcp_server.text({"job": job, "status": rig_mcp_server.running_line(state), "next": "rig_wait"})
    said = rig_mcp_server.summary(job)
    if taken := rig_mcp_server.call(f"/api/videos/{job}").get("setAside"):      # a run took corrected joints: and how back
        said["setAside"] = taken
        if taken["restorable"]:
            said["undo_set_aside"] = (
                "only a person can: rigctl.py correct " + f"{job} --undo --step {taken['step']} --version "
                f"{taken['version']} --person" if taken["by"] == "user" else
                f"rig_correct job={job} undo=true step={taken['step']} version={taken['version']}")
    return rig_mcp_server.text(said)


def rig_track(job):
    """The job's last run again, with every mark it has: what `rigctl track JOB --keep-auto` sends."""
    state = rig_mcp_server.call(f"/api/videos/{job}")
    started = rig_mcp_server.post_json(f"/api/videos/{job}/track", {
        "rerun": True, "mode": state.get("mode") or "subject", "by": "agent", "anchoredShotsOnly": bool(state.get("anchoredShotsOnly")),
        "anchors": [{key: a[key] for key in ("frame", "points", "box") if key in a}
                    for a in state.get("subjectAnchors") or []],
        **({"anchorsVersion": state["anchorsVersion"]} if "anchorsVersion" in state else {}), **rig_mcp_server.counted(job)}) or {}
    done = rig_wait(job)
    if count := started.get("correctionsWillSetAside"):
        said = json.loads(done[0]["text"])
        if said["status"] != "complete":        # not over: nothing is known to be gone
            said["correctionsWillSetAside"] = count
        elif taken := said.get("setAside"):
            said["correctionsSetAside"] = taken["joints"]
        done[0]["text"] = json.dumps(said, ensure_ascii=False)
    return done


def rig_queue(job):
    queue = rig_mcp_server.call(f"/api/videos/{job}/agent")
    images = [rig_mcp_server.call(image["url"], raw=True) for image in queue.get("images") or []]
    keep = ("visible_ratio", "round", "stop", "skipped_without_people", "skips_remembered")
    brief = {key: queue[key] for key in keep}
    brief.update({key: queue[key] for key in ("missing", "correctedJoints") if queue.get(key)})
    brief["tiles"] = [{"id": t["id"], "kind": t["kind"], "frame": t["frame"],
                       **({"seconds": t["seconds"]} if "seconds" in t else {}),
                       **({"sheet": t["sheet"]} if len(images) > 1 else {}),
                       **({"at": t["origin"], "size": t["size"]} if t["kind"] == "look" and "origin" in t else {}),
                       "boxes": [c["index"] for c in t["candidates"]],
                       **({"only": "the video's only mark: \"ok\", the box number of the subject, or ask the user; "
                                   "\"wrong\" is refused"} if t.get("only") else {})}
                      for t in [*queue["tasks"], *queue["checks"]]]
    if queue["stop"]:
        brief["next"] = "rig_export" if not brief["tiles"] else "answer once more or rig_export"
    else:
        brief["next"] = "rig_answer"
    if images:
        brief["sheets"] = [image["size"] for image in queue["images"]]
    content = [{"type": "text", "text": json.dumps(brief, ensure_ascii=False)}]
    for image in images:
        content.append({"type": "image", "data": base64.b64encode(image).decode(), "mimeType": "image/jpeg"})
    return content


def rig_worklist(job, mode="all", start=None, end=None, limit=4, offset=0, done=False,
                 frame=None, zoom=None, sheet=False, overview=False):
    base = f"/api/videos/{job}/corrections"
    if sheet:
        return posing_sheet(base, start, end, int(limit), int(offset), overview)
    if frame is not None:
        query = f"?{urlencode({'zoom': ','.join(str(int(v)) for v in zoom)})}" if zoom else ""
        found, pictures = {"frame": frame}, [f"{base}/{int(frame)}.jpg{query}"]
    else:
        query = {"mode": mode, "limit": max(1, min(int(limit), rig_mcp_results.PICTURES_SHOWN * 2)), "offset": int(offset),
                 **({} if start is None else {"start": int(start)}), **({} if end is None else {"end": int(end)}),
                 **({"done": "1"} if done else {})}
        found = rig_mcp_server.call(f"{base}/worklist?{urlencode(query)}")
        pictures = [item.pop("picture") for item in found["drawings"]]
        found["next"] = "rig_correct" if pictures else "nothing left: rig_quality or rig_export"
    content = rig_mcp_server.text(found)
    for url in pictures:
        content.append({"type": "image", "data": base64.b64encode(rig_mcp_server.call(url, raw=True)).decode(),
                        "mimeType": "image/jpeg"})
    return content


def posing_sheet(base, start, end, limit, offset, overview=False):
    """The overview pages, and the large pictures of `limit` drawings from `offset`."""
    if start is None or end is None:
        raise rig_mcp_server.ToolError("sheet needs start and end (end not included).")
    found = rig_mcp_server.call(f"{base}/sheet?{urlencode({'start': int(start), 'end': int(end)})}")
    if "split" in found:
        return rig_mcp_server.text({"split": found["split"], "note": "Long stretch: each range is its own sheet, one rig_correct each.",
                     "next": "rig_worklist"})
    asked = [row for row in found["drawings"] if row["role"] != "untouched"]
    rows = [] if overview else asked[offset:offset + max(1, limit)]
    pictures = [*([page["url"] for page in found["overview"]] if not offset else []), *[r.pop("picture") for r in rows]]
    for row in found["drawings"]:
        row.pop("picture", None)
    found["shown"] = [row["frame"] for row in rows]
    more = not overview and offset + len(rows) < len(asked)
    found["next"] = f"rig_worklist sheet offset {offset + len(rows)}" if more else "rig_correct with check"
    content = rig_mcp_server.text(found)
    for url in pictures:
        content.append({"type": "image", "data": base64.b64encode(rig_mcp_server.call(url, raw=True)).decode(),
                        "mimeType": "image/jpeg"})
    return content


def rig_correct(job, version, drawings=None, undo=False, check=False, step=None):
    base = f"/api/videos/{job}/corrections"
    if check:
        if undo:
            raise rig_mcp_server.ToolError("check does not go with undo.")
        found = rig_mcp_server.post_json(f"{base}/check", {"version": version, "drawings": drawings, **rig_mcp_server.counted(job), "by": "agent"})
        return [{"type": "text", "text": found["text"]}]
    saved = rig_mcp_server.post_json(base, {"version": version, **({"undo": True, **({"step": step} if step else {})} if undo
                                                    else {"drawings": drawings}),
                             **rig_mcp_server.counted(job), "by": "agent"}) or {}
    state, done = rig_mcp_server.poll(job, {"complete"}, rig_mcp_server.wait_limit(None))
    if not done:
        return rig_mcp_server.text({"job": job, "status": rig_mcp_server.running_line(state), "next": "rig_wait"})
    now = rig_mcp_server.call(base)
    done = rig_mcp_server.text({"job": job, "version": now["version"], "points": len(now["points"]), "undo": now["undo"],
                 **{key: saved[key] for key in ("kept", "seen", "warnings") if saved.get(key)}, "next": "rig_worklist"})
    if frames := ",".join(str(drawing["frame"]) for drawing in drawings or ()):
        done.append({"type": "text", "text": rig_mcp_server.call(f"{base}/jumps?frames={frames}")["text"]})
    return done


def rig_point(scene, limit=None):
    url = f"/api/scenes/{scene}/point" + (f"?limit={int(limit)}" if limit else "")
    deadline = time.monotonic() + rig_mcp_server.wait_limit(None)
    found = rig_mcp_server.call(url)
    while found["status"] == "running" and time.monotonic() < deadline:
        time.sleep(rig_mcp_server.POLL_SECONDS)
        found = rig_mcp_server.call(url)
    if found["status"] == "running":
        return rig_mcp_server.text({**found, "state": "running", "next": "rig_point"})
    brief = {key: value for key, value in found.items() if key not in ("references", "shots")}
    brief["shots"] = [{**{k: s[k] for k in ("shot", "frames", "farApart") if k in s}, "size": s.get("size"),
                       "pictures": len(s.get("pictures") or [s["picture"]])} for s in found["shots"]]
    brief["next"] = "rig_point_answer" if found["shots"] else (
        "rig_point_check: nothing is tracked before the answers were looked at" if found.get("toCheck")
        else "answers stored, not run: rig_point_answer with {} and run" if found.get("unrun")
        else "show a person the open questions" if found.get("questions")
        else "follow check not finished: rig_wait on the members, then rig_point" if found.get("followUnchecked")
        else "nothing left to point at")
    brief["state"] = ("done" if brief["next"] == "nothing left to point at"
                      else "waiting_for_person" if brief["next"] == "show a person the open questions"
                      else "running" if brief["next"].startswith("follow check") else "needs_answer")
    content = rig_mcp_server.text(brief)
    # the references first, then the pictures of each shot, in the order of "shots"
    if found["shots"]:
        urls = [url for s in found["shots"] for url in s.get("pictures") or [s["picture"]]]
        content += jpegs([found["references"], *urls])
    return content


def rig_point_uncut(scene, frame):
    result = rig_mcp_server.post_json(f"/api/scenes/{scene}/point/uncut", {"frame": int(frame), "by": "agent"})
    return rig_mcp_server.text({**result, "next": "rig_point", "state": "needs_answer"})


def jpegs(urls):
    return [{"type": "image", "data": base64.b64encode(rig_mcp_server.call(url, raw=True)).decode(), "mimeType": "image/jpeg"}
            for url in urls]


def rig_point_check(scene, limit=None):
    url = f"/api/scenes/{scene}/point/check" + (f"?limit={int(limit)}" if limit else "")
    deadline = time.monotonic() + rig_mcp_server.wait_limit(None)
    found = rig_mcp_server.call(url)
    while found["status"] == "running" and time.monotonic() < deadline:
        time.sleep(rig_mcp_server.POLL_SECONDS)
        found = rig_mcp_server.call(url)
    if found["status"] == "running":
        return rig_mcp_server.text({**found, "state": "running", "next": "rig_point_check"})
    brief = {key: value for key, value in found.items() if key != "pages"}
    brief["pages"] = [{"shots": page["shots"], "tokens": page["tokens"]} for page in found["pages"]]
    brief["next"] = "rig_point_checked" if found["shots"] else "rig_point"
    brief["state"] = "needs_answer" if found["shots"] else "done"
    return [*rig_mcp_server.text(brief), *jpegs([page["picture"] for page in found["pages"]])]


def rig_point_checked(scene, version, checked, run=None):
    return pointed(scene, {"version": version, "checked": checked, "by": "agent",
                           **({} if run is None else {"run": bool(run)})})


def rig_point_answer(scene, version, answers, run=None):
    return pointed(scene, {"version": version, "answers": answers, "by": "agent",
                           **({} if run is None else {"run": bool(run)})})


def pointed(scene, body):
    result = rig_mcp_server.post_json(f"/api/scenes/{scene}/point", body)
    between = result.get("between") or []
    result["next"] = ("rig_wait on each member's job" if result.get("started")
                      else "rig_point_answer: where the scene changes, {shot: {\"changes_at\": first frame of the new "
                      "scene, \"saw\": what differs}} or {\"changes_between\": [a, b]} to look closer" if between
                      else "rig_point" if result.get("split")
                      else "rig_point_check" if result.get("toCheck") else "rig_point") + (
        "; then show a person the open questions" if result.get("questions") else "")
    if result.get("ignored"):
        result["next"] += "; the answers in \"ignored\" were not stored: do not send them again, ask the person"
    result["state"] = "failed" if result.get("failed") else "running" if result.get("started") \
        else "failed" if result.get("ignored") \
        else "needs_answer" if any(result.get(k) for k in ("open", "unrun", "toCheck", "between", "split")) \
        else "waiting_for_person" if result.get("questions") else "done"
    return [*rig_mcp_server.text(result), *jpegs([item["picture"] for item in between])]


def rig_answer(job, answers):
    result = rig_mcp_server.post_json(f"/api/videos/{job}/agent", {"answers": answers, **rig_mcp_server.counted(job)})
    result["next"] = "rig_wait" if result.get("started") else "rig_queue or rig_export"
    return rig_mcp_server.text(result)
