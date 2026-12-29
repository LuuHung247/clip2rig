"""The scene route in the MCP server: upload -> rig_people -> rig_build -> rig_scene, then the existing
quality and export tools, which also take the film, every format and the who-is-who questions.
register() is called by rig_mcp.py; the logic is that of rig_route."""

import base64
import json
from pathlib import Path
import time
from urllib.parse import quote, urlencode

try:
    from tools import rig_route, rig_route_words
except ImportError:
    import rig_route
    import rig_route_words


TAKEN_NOTE = ("not asked, and the member has no rig there: every body in the shot is another member's. If those marks "
              "are right: rig_answer with scene and {id: \"not_here\"}. A mark with by \"agent\" on the wrong place: "
              "rig_answer with scene and {its job: {\"at\": [its frame, x, y]}}. A mark with by \"user\" is a "
              "person's: ask them.")


def register(rm):
    """rm: the rig_mcp module; its call, post_json and ToolError are used, its TOOLS extended."""
    tools = rm.TOOLS
    job_type, seconds_type = {"type": "string"}, {"type": "integer"}

    def picture(url):
        return {"type": "image", "data": base64.b64encode(rm.rig_mcp_server.call(url, raw=True)).decode(), "mimeType": "image/jpeg"}

    def tried(path):
        """None where there is nothing (ABSENT); any other refusal stays one."""
        try:
            return rm.rig_mcp_server.call(path)
        except rm.rig_mcp_server.ToolError as error:
            if error.status in rig_route.ABSENT:
                return None
            raise

    def guarded(run):
        def guarded_run(**arguments):
            try:
                return run(**arguments)
            except rig_route.Wrong as error:
                raise rm.rig_mcp_server.ToolError(str(error)) from None
        return guarded_run

    def add(name, run, description, properties, required):
        tools[name] = (guarded(run), description, properties, required)

    # ---- upload, people, build --------------------------------------------

    start, start_text, start_properties, start_required = tools["rig_start"]

    def rig_start(video, name=None, film_rate=False, track=True):
        if track:
            return start(video, name, film_rate)
        path = Path(video).expanduser()
        if not path.is_file():
            raise rm.rig_mcp_server.ToolError(f"Video not found {path}")
        job = rm.rig_mcp_server.call("/api/videos", "POST", path.read_bytes(),
                      {"Content-Type": "application/octet-stream", "X-Video-Name": quote(name or path.name),
                       **({"X-Film-Rate": "film"} if film_rate else {})})["id"]
        state, _done = rm.rig_mcp_server.poll(job, {"ready", "complete", "error"}, 900)
        if state["status"] == "error":
            raise rm.rig_mcp_server.ToolError(state.get("error") or "The video could not be prepared.")
        media = state.get("media") or {}
        suggested = ({"filmRate": media["filmRate"], "filmRate_note": "a person's choice (rig_people rate='film'); "
                      "with nobody to ask, keep the file's rate"} if "filmRate" in media else {})
        return rm.rig_mcp_server.text({"job": job, **{k: media.get(k) for k in ("fps", "frameCount", "width", "height")},
                        **suggested, "next": "rig_people"})

    add("rig_start", rig_start, "Upload a video. For a scene of chosen people (the normal route) pass track=false, "
        "then rig_people, rig_build, rig_scene. With track=true (default) the main character alone is rigged: then "
        "rig_wait, rig_queue.", {**start_properties, "track": {"type": "boolean", "default": True}}, start_required)

    def rig_people(job, frame=None, rate=None):
        if rate:
            rm.rig_mcp_server.post_json(f"/api/videos/{job}/film-rate", {"rate": rate})
            rig_route.watch(lambda: rm.rig_mcp_server.call(f"/api/videos/{job}"), lambda s: s["status"] == "preparing",
                            lambda s: "", lambda _line: None, rm.rig_mcp_server.wait_limit(None))
        found = rm.rig_mcp_server.call(f"/api/videos/{job}/candidates" + ("" if frame is None else f"?frame={int(frame)}"))
        frame = found.get("frame", frame)
        media = rm.rig_mcp_server.call(f"/api/videos/{job}").get("media") or {}
        return [*rm.rig_mcp_server.text({"job": job, "frame": frame, "frame_in_films": frame + 1, "fps": media.get("fps"),
                          "frameCount": media.get("frameCount"),
                          "people": [{"index": c["index"], "box": c["box"]} for c in found["candidates"]], "shots": found.get("shots"),
                          "next": "rig_build with people [{name, frame, box}]; nobody or someone missing: rig_people "
                                  "at another frame"}), picture(found["image"])]

    add("rig_people", rig_people, "Who is in the video: one frame with a numbered box on every person found. Frames "
        "count from 0. rate='film' or 'file' first changes the stored frame rate (only right after upload; a "
        "person's choice).",
        {"job": job_type, "frame": {"type": "integer", "description": "empty: the frame that shows most people in full"}, "rate": {"type": "string", "enum": ["film", "file"]}},
        ["job"])

    def rig_build(job, people=None, scene=None, retry=None, drop=None, cancel=False, fps=None, seconds=None):
        deadline = time.monotonic() + rm.rig_mcp_server.wait_limit(seconds)      # one for the build and what follows it
        left = lambda: max(0, deadline - time.monotonic())     # noqa: E731
        if people:
            asked = []
            for person in people:
                if not isinstance(person, dict) or not {"name", "frame"} <= set(person) or not {"box", "point"} & set(person):
                    raise rm.rig_mcp_server.ToolError("Each person needs {name, frame, box} (the number on the rig_people picture) or {name, frame, point}.")
                asked.append(person)
            view = rm.rig_mcp_server.post_json("/api/scene-builds", {
                "video": job, "people": rig_route_words.placed(rm.rig_mcp_server.call, job, asked), "by": "agent",
                **({"scene": scene} if scene else {}), **({"fps": fps} if fps else rm.rig_mcp_server.counted(job))})
        else:
            view = rig_route_words.latest_build(rm.rig_mcp_server.call, job)
            if view is None:
                raise rm.rig_mcp_server.ToolError("This video has no scene build yet: rig_people, then rig_build with people.")
            if retry or drop or cancel:
                if view.get("by") == "user" and not retry:
                    raise rm.rig_mcp_server.ToolError("A person started this build: only a person can cancel it or remove people.")
                url = f"/api/scene-builds/{view['id']}"
                drop_it = lambda path: rm.rig_mcp_server.call(path, "DELETE", json.dumps({"by": "agent"}).encode(),     # noqa: E731
                                               {"Content-Type": "application/json"})
                if cancel:
                    drop_it(url)
                    return rm.rig_mcp_server.text({"cancelled": view["id"], "next": "rig_people"})
                person = next((p for p in view["people"] if p["name"] == (retry or drop)), None)
                if person is None:
                    raise rm.rig_mcp_server.ToolError(f"There is no such person; there are: {', '.join(p['name'] for p in view['people'])}.")
                if retry:
                    view = rm.rig_mcp_server.post_json(f"{url}/people/{person['job']}", {"by": "agent"})
                else:
                    drop_it(f"{url}/people/{person['job']}")
                    view = rig_route_words.latest_build(rm.rig_mcp_server.call, job)
                    if view is None:
                        return rm.rig_mcp_server.text({"dropped": drop, "next": "rig_people"})
        try:
            if view["pending"]:
                url = f"/api/scene-builds/{view['id']}"
                view = rig_route.watch(lambda: rm.rig_mcp_server.call(url), rig_route_words.building, rig_route_words.build_lines,
                                       lambda _line: None, left())
        except rig_route.Unfinished:
            view = rm.rig_mcp_server.call(f"/api/scene-builds/{view['id']}")
        brief = [{k: p[k] for k in ("name", "job", "state", "error", "stage", "count", "left", "place") if p.get(k) is not None}
                 for p in view["people"]]
        said = {"job": job, "scene": view.get("scene"), "people": brief,
                "next": "rig_build" if view["pending"] or not view.get("scene") else "rig_scene"}
        if any(p["state"] == "failed" for p in view["people"]):
            said["failed"] = "rig_build with retry=NAME (same click), or drop=NAME and then add them again with a point"
        if view.get("scene") and not view["pending"]:
            for _ in range(3):      # the server asks for the camera just after it names the scene
                if tried(f"/api/videos/{view['video']}/camera") != {"status": "none"}:
                    break
                time.sleep(rig_route.POLL_SECONDS)
            said.update(scene_state(rig_route.settle(tried, view["scene"], lambda _line: None, left())))
        else:
            said["state"] = "failed" if "failed" in said else "running"
        return rm.rig_mcp_server.text(said)

    add("rig_build", rig_build, "Track the chosen people and make the scene. people = [{name, frame, box}] with the "
        "number on the rig_people picture, or {name, frame, point: [x, y]} in video pixels. Pass the fps rig_people "
        "returned. Waits; call again with only job to keep waiting. scene: add people to an existing scene. retry / "
        "drop: a failed person by name; cancel: the whole build.",
        {"job": job_type, "people": {"type": "array", "items": {"type": "object"}}, "scene": job_type,
         "retry": job_type, "drop": job_type, "cancel": {"type": "boolean"}, "fps": {"type": "number"},
         "seconds": seconds_type}, ["job"])

    def rig_declare(job, people, name=None):
        if not all(isinstance(p, dict) and {"name", "frame", "box"} <= set(p) for p in people):
            raise rm.rig_mcp_server.ToolError("Each person needs {name, frame, box} (the number on the rig_people picture).")
        found = rig_route_words.declared(rm.rig_mcp_server.call, rm.rig_mcp_server.post_json, lambda path, body: rm.rig_mcp_server.call(path, "DELETE", json.dumps(body).encode(), {"Content-Type": "application/json"}), rm.rig_mcp_server.counted, job,
                                   people, name, "agent")
        return rm.rig_mcp_server.text({"scene": found["id"], "people": [m["label"] for m in found["members"]], "tracked": False,
                        "next": "rig_point"})

    add("rig_declare", rig_declare, "A scene from marks alone, nobody tracked yet: for a film of several shots, "
        "which is pointed at first (rig_point). people = [{name, frame, box}] with the number on the rig_people "
        "picture; a name given twice is one person marked twice.",
        {"job": job_type, "people": {"type": "array", "items": {"type": "object"}}, "name": job_type},
        ["job", "people"])

    # ---- a scene ------------------------------------------------------------

    def scene_state(state):
        """state (done | needs_answer | failed | running), everything open, and the call to make."""
        calls = lambda items: [{"tool": tool, "arguments": arguments, "why": why}    # noqa: E731
                               for why, _cli, tool, arguments in items]
        items = [] if rig_route.busy(state) else [item[1:] for item in rig_route.open_items(state)]
        return {"state": rig_route.STATE_WORDS[rig_route.exit_code(state)], "open": calls(items),
                "next": calls(rig_route.steps_of(state)),
                **({"waiting_for_person": waiting} if (waiting := rig_route.persons_lines(state)) else {})}

    def rig_scene(scene=None, name=None, seconds=None, member=None, rename=None, remove=False):
        if not scene:
            found = [{"scene": p["id"], "name": p["name"], "people": [m["label"] for m in p["people"]],
                      "quality": (p.get("quality") or {}).get("text"), "web": rm.rig_mcp_server.BASE + p["url"]}
                     for p in rm.rig_mcp_server.call("/api/outputs?view=list")["products"]
                     if p["kind"] == "scene" and (name or "").lower() in p["name"].lower()]
            return rm.rig_mcp_server.text({"scenes": found, "removing": "only a person removes a scene, on the web page"})
        if member:
            if bool(rename) == bool(remove):
                raise rm.rig_mcp_server.ToolError("With member, exactly one of rename or remove is needed.")
            members = rig_route_words.change_member(
                rm.rig_mcp_server.call, lambda path, body: rm.rig_mcp_server.call(path, "PUT", json.dumps(body).encode(),
                                                    {"Content-Type": "application/json"}),
                scene, member, rename, remove)
            return rm.rig_mcp_server.text({"scene": scene, "people": [m["label"] for m in members], "next": "rig_scene"})
        state = rig_route.settle(tried, scene, lambda _line: None, rm.rig_mcp_server.wait_limit(seconds))
        said = scene_state(state)
        build = state.pop("build")
        if build:
            state["still_adding"] = rig_route_words.build_lines(build)
        state.pop("holes"), state.pop("failed")
        return rm.rig_mcp_server.text({**state, **said})

    add("rig_scene", rig_scene, "State of a finished or building scene, after waiting for what is running: people and "
        "their jobs, camera per shot, who-is-who, quality verdict, film; `state` (done, needs_answer, failed, "
        "running, waiting_for_person), `open` (everything waiting for you, in order) and `next`. Without scene: lists scenes (name "
        "filters). With member (name or P1): rename=NEW or remove=true, only for people no person set.",
        {"scene": job_type, "name": job_type, "seconds": seconds_type, "member": job_type, "rename": job_type,
         "remove": {"type": "boolean"}}, [])

    # ---- who is who, in the queue tools -----------------------------------

    queue, queue_text, queue_properties, _ = tools["rig_queue"]

    def rig_queue(job=None, scene=None):
        if bool(job) == bool(scene):
            raise rm.rig_mcp_server.ToolError("Exactly one of job (one person's gaps) or scene (who is who) is needed.")
        if job:
            return queue(job)
        url = f"/api/scenes/{scene}/cast?for=agent"
        try:
            found = rig_route.watch(lambda: rm.rig_mcp_server.call(url), lambda f: f["status"] == "running", lambda f: "",
                                    lambda _line: None, rm.rig_mcp_server.wait_limit(None))
        except rig_route.Unfinished:
            return rm.rig_mcp_server.text({"status": "running", "next": "rig_queue"})
        if found["status"] == "error":
            raise rm.rig_mcp_server.ToolError(f"{found.get('error')} Call again to scan again.")
        shown = found["questions"][:rm.rig_mcp_results.PICTURES_SHOWN]
        brief = [{**{k: q[k] for k in ("id", "label", "job", "start", "end")},
                  "candidates": [c["n"] for c in q["candidates"]]} for q in shown]
        content = rm.rig_mcp_server.text({"scene": scene, "questions": brief, "open": len(found["questions"]),
                           **({"failedPicks": found["failedPicks"]} if found.get("failedPicks") else {}),
                           **{key: found[key] for key in ("notRigged", "asked", "unsure", "correctedJoints")
                              if found.get(key)},
                           "pictures": "in the order of questions, then of their candidates",
                           **({"taken": found["taken"], "taken_note": TAKEN_NOTE} if found.get("taken") else {}),
                           "next": "rig_answer" if shown or found.get("taken") else "rig_scene"})
        return content + [picture(c["picture"]) for q in shown for c in q["candidates"]]

    def stands(plain):
        """A pointing tool that would say "done" says how the scene stands instead."""
        def tool(**arguments):
            content = plain(**arguments)
            said = json.loads(content[0]["text"])
            if said.get("state") != "done":
                return content
            state = rig_route.settle(tried, arguments["scene"], lambda _line: None, 0)
            said["state"] = rig_route.STATE_WORDS[rig_route.exit_code(state)]
            if waiting := rig_route.persons_lines(state):
                said["waiting_for_person"] = waiting
            if said["state"] != "done":
                said["next"] = "rig_scene"
            return [*rm.rig_mcp_server.text(said), *content[1:]]
        return tool

    for name in ("rig_point", "rig_point_answer", "rig_point_check", "rig_point_checked"):
        plain, plain_text, plain_properties, plain_required = tools[name]
        add(name, stands(plain), plain_text, plain_properties, plain_required)

    add("rig_queue", rig_queue, queue_text + " With scene instead of job: who is who, i.e. shots where a person of "
        "the scene is not identified, with candidate pictures.", {**queue_properties, "scene": job_type}, [])

    answer, answer_text, answer_properties, _ = tools["rig_answer"]

    def rig_answer(answers, job=None, scene=None):
        if bool(job) == bool(scene):
            raise rm.rig_mcp_server.ToolError("Exactly one of job or scene is needed.")
        if job:
            return answer(job, answers)
        url = f"/api/scenes/{scene}/cast"
        said = [one_answer(key, value) for key, value in answers.items()]
        if len(said) == 1:
            found = rm.rig_mcp_server.post_json(url, {**said[0], "by": "agent"})
            return rm.rig_mcp_server.text({"answered": [{"id": said[0]["id"], "result": found.get("recorded") or found.get("status")
                                          or found, **{k: found[k] for k in ("correctionsWillSetAside",) if k in found}}],
                            "next": "rig_scene"})
        found = rm.rig_mcp_server.post_json(url, {"answers": said, "by": "agent"})
        refused = [result for result in found["results"] if "error" in result]
        return rm.rig_mcp_server.text({"answered": [result for result in found["results"] if "error" not in result],
                        **({"refused": refused} if refused else {}),
                        **({"notStarted": found["notStarted"]} if found.get("notStarted") else {}), "runs": found["runs"], "next": "rig_scene"})

    def one_answer(key, value):
        if isinstance(value, dict) and len(value.get("at", [])) == 3:
            frame, x, y = value["at"]
            return {"id": key, "answer": "at", "frame": frame, "point": [x, y], **rm.rig_mcp_server.counted(key)}
        if isinstance(value, dict) and "unsure" in value:
            return {"id": key, "answer": "unsure", "reason": value["unsure"]}
        return {"id": key, "answer": value}

    add("rig_answer", rig_answer, answer_text + " With scene instead of job: {question id: candidate number | "
        "\"not_here\" | \"undo\" | {\"unsure\": \"what the pictures do not show\"}: cannot tell, said once, then a "
        "person's} ({\"last\": \"undo_last\"} takes the newest answer back), or {member job: {\"at\": [frame, x, y]}}. Send every answer "
        "you have in one call: each person picked is tracked again once, however many of theirs there are. A "
        "refused answer is returned in refused with the reason; the others are kept. rig_scene says what runs.",
        {**answer_properties, "scene": job_type}, ["answers"])

    def rig_run_again(job, request, drop=False):
        left = next((item for item in rm.rig_mcp_server.call(f"/api/videos/{job}").get("stopped", []) if item["id"] == request), None)
        if left is None:
            raise rm.rig_mcp_server.ToolError("This request is gone.")
        if "repeat" not in left:
            raise rm.rig_mcp_server.ToolError(left.get("ask") or rig_route.PERSONS_REQUEST)
        if drop:
            rm.rig_mcp_server.call(f"/api/requests/{request}", "DELETE", json.dumps({"by": "agent"}).encode(),
                    {"Content-Type": "application/json"})
            return rm.rig_mcp_server.text({"dropped": request, "next": "rig_scene"})
        rm.rig_mcp_server.post_json(f"/api/requests/{request}", {"by": "agent"})
        return rm.rig_mcp_server.text({"started": request, "job": job, "next": "rig_wait"})

    add("rig_run_again", rig_run_again, "Run again, as it was sent, an answer whose run was stopped (card busy, server "
        "killed): rig_scene names it. drop=true throws it away, when the server refuses the old one.",
        {"job": job_type, "request": job_type, "drop": {"type": "boolean"}}, ["job", "request"])

    # ---- quality, film, every format ---------------------------------------

    check, check_text, check_properties, check_required = tools["rig_quality"]

    def rig_quality(**arguments):
        content = check(**arguments)
        said = json.loads(content[0]["text"])
        if said.get("verdict") in (None, "PASS"):
            return content
        ident = arguments.get("scene") or arguments.get("job")
        query = urlencode(rm.rig_mcp_results.asked_about(arguments.get("member"), arguments.get("scope")))
        found = rm.rig_mcp_server.call(f"{rm.rig_mcp_results.quality_base(arguments.get('job'), arguments.get('scene'))}/motion/quality?{query}")
        advice = rig_route_words.quality_advice(found, ident, bool(arguments.get("scene")))
        return [*content, *rm.rig_mcp_server.text({"advice": advice, "advice_note": "rigctl wording; the tools of the same names "
                                    "(rig_quality_review, rig_motion_export, rig_scene) do the same"})]

    add("rig_quality", rig_quality, check_text, check_properties, check_required)

    export, export_text, export_properties, export_required = tools["rig_motion_export"]

    def rig_motion_export(format, out, job=None, scene=None, camera=None, fixed=True, smooth=2):
        if format not in ("all", "film"):
            return export(format, out, job, scene, camera, fixed, smooth)
        base = rm.rig_mcp_results.quality_base(job, scene)
        path = Path(out).expanduser()
        if format == "film":
            try:
                rig_route_words.film(rm.rig_mcp_server.call, rm.rig_mcp_server.post_json, base, lambda _line: None, rm.rig_mcp_server.wait_limit(None))
            except rig_route.Unfinished:
                return rm.rig_mcp_server.text({"status": "drawing", "next": "rig_motion_export film again"})
            data = rm.rig_mcp_server.call(f"{base}/motion/film/video", raw=True)
            path = rm.rig_mcp_results.place(path, data, format)
            rm.rig_mcp_results.beside(path, base, {})
            path.write_bytes(data)
            return rm.rig_mcp_server.text({"saved": str(path), "kb": len(data) // 1024, "note": "frames in the film count from 1"})
        files = []
        path.mkdir(parents=True, exist_ok=True)
        for key, extension in rig_route_words.formats_for(rm.rig_mcp_server.call, base, camera is not False):
            query = {"format": key, "fixed": "1" if fixed else "0", "smooth": str(int(smooth)),
                     **({} if camera is None else {"camera": "1" if camera else "0"})}
            data = rm.rig_mcp_server.call(f"{base}/motion/export?{urlencode(query)}", raw=True)
            target = rm.rig_mcp_results.place(path / rig_route_words.export_name(key, extension, data), data, key)
            verdict = rm.rig_mcp_results.beside(target, base, query)
            target.write_bytes(data)
            files.append({"format": key, "file": str(target), "verdict": verdict["verdict"]})
        return rm.rig_mcp_server.text({"saved": files})

    add("rig_motion_export", rig_motion_export, export_text + " format='all' with out a folder: every format that "
        "fits; format='film' with out an .mp4: the comparison film to watch.", export_properties, export_required)
