#!/usr/bin/env python3
"""clip2rig MCP server (stdio, standard library only).

Lets any MCP client (Claude Code, Codex, Antigravity...) run the video -> rig
loop with as few calls as possible:

A scene of chosen people (tools/rig_route_mcp.py):
  rig_start(track=false) -> rig_people -> rig_build -> rig_scene -> rig_queue / rig_answer (who is who)
  -> rig_quality -> rig_motion_export (a format, all, or film)

One character, chosen by the app:
  rig_start  -> rig_wait -> rig_queue -> rig_answer -> rig_wait -> ... -> rig_export

Before anything is handed over, the quality gate (tools/rig_qa in the app):

  rig_quality -> look at the pictures -> rig_quality_review -> export

The camera of a video (no rigging needed):

  rig_camera_solve -> rig_camera_read -> ... -> rig_camera_export

Characters and camera in one file, for one job or a whole scene: rig_motion_export.

The agent only decides what the pipeline cannot: which person is the subject in
holes where nobody has a rig yet. It talks to the running API (RIG_API, default
http://127.0.0.1:5173); no model API key is needed.
"""

import json
import sys
import time

try:
    from tools import rig_route_mcp, rig_route_state, rig_route_words
except ImportError:     # run as a script: tools/ is on the path, its parent is not
    import rig_route_words
    import rig_route_mcp
    import rig_route_state
try:
    from tools import rig_mcp_server, rig_mcp_posing, rig_mcp_results
except ImportError:     # run as a script
    import rig_mcp_server
    import rig_mcp_posing
    import rig_mcp_results

PROTOCOL = "2025-06-18"
NAME, VERSION = "clip2rig", "1.0.0"
FRAMES_FROM_ZERO = ("Frame numbers here and the f… on pictures count from 0, as the tools take them; numbers written as "
                    "'film frames' or after 'web' count from 1 and are for people.")


ANSWER_HELP = ("Map tile id to a choice. Tile tN kind 'pick': the number of the green box on the "
               "subject (compare with the REF tile), or \"skip\" if the subject is not there. Kind "
               "'look': {\"point\": [x, y], \"size\": [w, h]} or \"skip\": w h are the tile's `size` (its large "
               "picture), x y the subject in pixels of that picture, i.e. the position read on sheet `sheet` minus "
               "the tile's `at`. Tile cN "
               "kind 'check': \"ok\" if the magenta rig is on the subject, the box number of the subject "
               "if it is on somebody else, or \"wrong\" if it is on somebody else and the subject is not in the "
               "picture (the rig is taken off that shot; nothing is placed). Example: {\"t1\": 0, \"t2\": \"skip\", \"c1\": \"ok\"}.")

TOOLS = {
    "rig_start": (rig_mcp_posing.rig_start, "Upload a video and start rigging with no anchors (the main character "
                  "is chosen automatically). Returns the job id; then call rig_wait.",
                  {"video": {"type": "string", "description": "Local path of the video file"},
                   "name": {"type": "string"},
                   "film_rate": {"type": "boolean", "description": "Store a film repeated in the file at its "
                                 "own rate (faster; small fast effects at the file's rate are lost)"}}, ["video"]),
    "rig_wait": (rig_mcp_posing.rig_wait, "Wait for a running job until it ends or stands still (`seconds`: a limit). When done, "
                 "returns coverage; otherwise the running stage, call again.",
                 {"job": {"type": "string"}, "seconds": {"type": "integer"}}, ["job"]),
    "rig_track": (rig_mcp_posing.rig_track, "Track a job again with the marks it has, automatic ones included. Only when "
                  "rig_quality names it: it reads the joints anew.", {"job": {"type": "string"}}, ["job"]),
    "rig_queue": (rig_mcp_posing.rig_queue, "What the agent must decide, as one JSON line and one image. The image "
                  "shows REF (the subject), then tiles tN for holes with people on screen but no rig "
                  "and cN to check automatic anchors. If `stop` is true and no tiles, call rig_export.",
                  {"job": {"type": "string"}}, ["job"]),
    "rig_point": (rig_mcp_posing.rig_point, "Point at the members of a scene, shot by shot, before or after tracking. Returns the "
                  "task text (follow it exactly), the members' own crops (first image) and one picture per shot not "
                  "answered yet (the next images, in the order of \"shots\"). Call again after answering: a long film "
                  "comes in several calls.",
                  {"scene": {"type": "string"}, "limit": {"type": "integer"}}, ["scene"]),
    "rig_point_answer": (rig_mcp_posing.rig_point_answer, "Answer the pictures of rig_point: answers = {shot: {member: {\"seen\": "
                         "[[frame, x1, y1, x2, y2, whole]], \"sure\": bool, \"screen\": true when only a copy on a "
                         "screen}}}, every member on every shot, as the task text says (whole=false, only a hand or a foot: not tracked). The boxes become agent "
                         "anchors; a person's anchor is never changed. An answer with sure=false, and one body given to "
                         "two members, is not applied: it stays in \"questions\" for a person, and you cannot confirm it. "
                         "Nothing is tracked until the answers were looked at: rig_point_check. Leave run out: tracking "
                         "starts once every shot has an answer; run=false starts nothing. A shot whose pictures "
                         "are not one scene: {shot: {\"changes\": [picture number before, after]}}, then {shot: "
                         "{\"changes_at\": F, \"saw\": \"what differs on the two sides\"}}.",
                         {"scene": {"type": "string"}, "version": {"type": "string"}, "answers": {"type": "object"},
                          "run": {"type": "boolean"}}, ["scene", "version", "answers"]),
    "rig_point_check": (rig_mcp_posing.rig_point_check, "Your pointing answers drawn back on the frames they were given for, many "
                        "shots to a page, before anything is tracked. Follow \"how\" exactly. Best read by a fresh agent "
                        "that did not write the answers.",
                        {"scene": {"type": "string"}, "limit": {"type": "integer"}}, ["scene"]),
    "rig_point_checked": (rig_mcp_posing.rig_point_checked, "Say of every shot on the check pages: checked = {shot: {\"code\", "
                          "\"right\": true}} or {\"code\", \"answer\": {every member}}, with \"nobody\": true when a "
                          "?n body is on purpose nobody in the cast. Then tracking starts.",
                          {"scene": {"type": "string"}, "version": {"type": "string"}, "checked": {"type": "object"},
                           "run": {"type": "boolean"}}, ["scene", "version", "checked"]),
    "rig_point_uncut": (rig_mcp_posing.rig_point_uncut, "Take back a shot change added while pointing (\"changes\" of rig_point lists "
                        "them). Only while nothing is answered or asked beside it, else it stays: answer both halves. A "
                        "person's is not yours to take back.",
                        {"scene": {"type": "string"}, "frame": {"type": "integer"}}, ["scene", "frame"]),
    "rig_answer": (rig_mcp_posing.rig_answer, "Answer every tile at once. " + ANSWER_HELP + " Re-runs tracking when "
                   "a subject was picked (then call rig_wait); skips are remembered.",
                   {"job": {"type": "string"}, "answers": {"type": "object"}}, ["job", "answers"]),
    "rig_worklist": (rig_mcp_posing.rig_worklist, "Not a normal step: only when the user asks, or a limb clearly visible in the "
                     "picture is missing or drawn short; never for a low quality verdict alone. The drawings "
                     "to correct. Each picture shows the drawing with a grid in source pixels (left), the same "
                     "with the present rig (right, magenta = character's left, cyan = right) and the keys before "
                     "and after. mode 'all' (default) lists every drawing, 'doubtful' only those a check distrusts, the ones with the most reasons first. "
                     "end is exclusive: frames 10 to 20 are start 10, end 21. "
                     "frame + zoom [x1,y1,x2,y2] shows one drawing closer. Then call rig_correct with the "
                     "returned version. sheet true with start and end: to pose a stretch, its drawings large and two "
                     "untouched ones on each side with the served rig and trunk sizes (limit/offset page the large "
                     "pictures; overview true: only the overview pages).",
                     {"job": {"type": "string"}, "mode": {"type": "string", "enum": ["doubtful", "all"]},
                      "sheet": {"type": "boolean"}, "overview": {"type": "boolean"},
                      "start": {"type": "integer"}, "end": {"type": "integer"},
                      "limit": {"type": "integer", "default": 4}, "offset": {"type": "integer", "default": 0},
                      "done": {"type": "boolean"}, "frame": {"type": "integer"},
                      "zoom": {"type": "array", "items": {"type": "integer"}}}, ["job"]),
    "rig_correct": (rig_mcp_posing.rig_correct, "Not refused does not mean checked: read the distances check=true reports. "
                    "Add or replace corrected joints; earlier ones are kept. drawings = [{frame, "
                    "joints: {name: answer}}]; names: head, left_/right_ shoulder, elbow, wrist, hip, knee, "
                    "ankle (the character's own left and right; neck and pelvis follow). answer: [x, y] in "
                    "source pixels, {\"guess\": [x, y]} (not visible, but you can tell where it is: drawn dashed, never used as a reading), 'hidden', 'ok' (right as drawn: recorded as looked at, not a point, changes nothing; it pins the joint only where the call moves what carries it), 'unsure', or 'remove'. A held "
                    "drawing is answered once. Answer every drawing of the stretch under review: ok for the "
                    "joints that are right, a point for the wrong ones. A drawing left out keeps the model's "
                    "reading (only one skipped drawing between two answered ones is filled in). Give a plain [x, y] only for what you can see; where you can only infer it use guess, and 'unsure' when you cannot tell (nothing is bridged across it). Example: \"left_knee\": {\"guess\": [x, y]}. In a long hidden run, answer the elbow or knee with a guess on a few drawings: from far away the clean-up can bend it to the wrong side. version comes from rig_worklist; stale calls are refused. undo=true restores the "
                    "set before the last call. Send one call per stretch, not one per drawing. check=true returns the "
                    "report the call would give and saves nothing. After saving, the advice on borders and jumps "
                    "follows; a short list is not a pass.",
                    {"job": {"type": "string"}, "version": {"type": "string"},
                     "drawings": {"type": "array", "items": {"type": "object"}},
                     "undo": {"type": "boolean"}, "check": {"type": "boolean"}, "step": {"type": "string"}},
                    ["job", "version"]),
    "rig_quality": (rig_mcp_results.rig_quality, "Quality gate of a job or scene: runs the check when the current data has "
                    "none (or recheck/cast), waits, returns the verdict (PASS, LOOK, FAIL), the open items and "
                    "their pictures. scope says what you ask about: characters (rig only, for BVH/Spine or "
                    "when no camera is wanted), camera (camera only, no cast or rig needed) or all (default); "
                    "one check covers all three and `scopes` gives each verdict. cast lists who must be rigged: {version: 1, rig: [{id: 'P1'}]}. Without "
                    "it the verdict is at best LOOK. Call again while it says running.",
                    {"job": {"type": "string"}, "scene": {"type": "string"}, "member": {"type": "string"},
                     "cast": {"type": "object"}, "recheck": {"type": "boolean"},
                     "scope": {"type": "string", "enum": ["all", "characters", "camera"]},
                     "seconds": {"type": "integer"}}, []),
    "rig_quality_review": (rig_mcp_results.rig_quality_review, "Store your decision per item after looking at its pictures: "
                           "decisions = [{id, decision: 'confirmed' (real fault) or 'dismissed' (false alarm), "
                           "reason (12+ characters, what you saw)}]. Only medium items (grouped ones by the ids in their ranges) and high ones marked decidable; other high ones must be fixed. "
                           "A confirmed fault makes the verdict FAIL. Never dismiss what you did not look at. "
                           "If the pictures cannot decide it: decision 'unsure' with the reason, once, also on a high one; the "
                           "item then waits for a person and stays counted. "
                           "Stored as an agent's: an item a person decided is refused. motionSha256: the one "
                           "rig_quality returned with the items you looked at.",
                           {"job": {"type": "string"}, "scene": {"type": "string"}, "member": {"type": "string"},
                            "scope": {"type": "string", "enum": ["all", "characters", "camera"]},
                            "decisions": {"type": "array", "items": {"type": "object"}},
                            "motionSha256": {"type": "string"}}, ["decisions", "motionSha256"]),
    "rig_export": (rig_mcp_results.rig_export, "Save the Moho file. fixed=true for a character rig with fixed bone "
                   "lengths; stage=true keeps the camera still.",
                   {"job": {"type": "string"}, "out": {"type": "string", "description": "Path ending in .moho"},
                    "fixed": {"type": "boolean", "default": True}, "stage": {"type": "boolean", "default": False},
                    "smooth": {"type": "integer", "default": 2}}, ["job", "out"]),
    "rig_camera_solve": (rig_mcp_results.rig_camera_solve, "Solve the camera of every shot. Give an existing job, or a local "
                         "video path (uploaded without rigging). Then call rig_camera_read. cancel=true calls off "
                         "the solve of job that waits or runs; one a person asked for only they can.",
                         {"job": {"type": "string"}, "video": {"type": "string"}, "cancel": {"type": "boolean"},
                          "mode": {"type": "string", "enum": ["auto", "planar", "3d"], "default": "auto"}}, []),
    "rig_camera_read": (rig_mcp_results.rig_camera_read, "Wait for the camera solve (up to `seconds`) and return one summary "
                        "per shot: kind, confidence, quality and warnings. Check low or failed shots.",
                        {"job": {"type": "string"}, "seconds": {"type": "integer"}}, ["job"]),
    "rig_camera_export": (rig_mcp_results.rig_camera_export, "Save the solved camera. format: blender, gltf, moho, "
                          "aftereffects, nuke, csv or json. Omit shot for the whole video.",
                          {"job": {"type": "string"}, "format": {"type": "string"}, "out": {"type": "string"},
                           "shot": {"type": "integer"}}, ["job", "format", "out"]),
    "rig_motion_export": (rig_mcp_results.rig_motion_export, "Save the characters, and the camera when solved, in one file. "
                          "Give job, or scene for all its people. format: blender, json (tool-neutral "
                          "motion.json) or another key of /motion/formats. camera=false leaves it out.",
                          {"format": {"type": "string"}, "out": {"type": "string"}, "job": {"type": "string"},
                           "scene": {"type": "string"}, "camera": {"type": "boolean"},
                           "fixed": {"type": "boolean", "default": True},
                           "smooth": {"type": "integer", "default": 2}}, ["format", "out"]),
}


rig_route_mcp.register(sys.modules[__name__])


def tool_list():
    return [{"name": name, "description": description,
             "inputSchema": {"type": "object", "properties": properties, "required": required}}
            for name, (_run, description, properties, required) in TOOLS.items()]


# tools that wait for work on the server
WAITING = {"rig_point", "rig_point_answer", "rig_point_check", "rig_point_checked", "rig_start", "rig_people", "rig_wait", "rig_queue", "rig_answer", "rig_correct", "rig_build", "rig_scene",
           "rig_quality", "rig_export", "rig_camera_read", "rig_motion_export"}


LOOKS = {"rig_point", "rig_point_check", "rig_wait", "rig_queue", "rig_scene", "rig_quality", "rig_camera_read"}


def waits_until(name, arguments):
    """None for a call that only asks once: it says at once that the server is away."""
    listing = name == "rig_scene" and (not arguments.get("scene") or arguments.get("member"))
    one_file = name == "rig_motion_export" and arguments.get("format") != "film"
    if name not in WAITING or listing or one_file:
        return None
    seconds = arguments.get("seconds")
    if seconds is None:
        return time.monotonic() + rig_mcp_server.MAX_WAIT
    return time.monotonic() + rig_mcp_server.wait_limit(seconds) if isinstance(seconds, (int, float)) else None


def after_write(name, arguments):
    """What was sent and the call that reads what it started; never one that sends it again."""
    job = next((found["id"] for path, found in rig_mcp_server.WROTE if path == "/api/videos"), arguments.get("job"))
    said = {key: value for key, value in (("job", job), ("scene", arguments.get("scene"))) if value}
    sent = lambda end: any(path.endswith(end) for path, _ in rig_mcp_server.WROTE)     # noqa: E731
    if name == "rig_start":
        following = "rig_wait" if sent("/track") else (
            "the video is uploaded, tracking was NOT sent: when the server answers, rig_people then rig_build on this job")
        return {**said, "track_sent": sent("/track"), "next": following}
    if name == "rig_camera_solve":
        following = "rig_camera_read" if sent("/camera") else "rig_camera_solve with this job (do not pass the video again)"
    elif name == "rig_build":
        following = "rig_build with job only (no people) to see the build"
    elif name in ("rig_quality", "rig_motion_export", "rig_quality_review"):
        following = "rig_scene" if arguments.get("scene") else "rig_wait"
    else:
        following = "rig_wait"
    return {**said, "next": following}


def handle(message):
    method, params = message.get("method"), message.get("params") or {}
    if method == "initialize":
        return {"protocolVersion": params.get("protocolVersion", PROTOCOL),
                "capabilities": {"tools": {}}, "serverInfo": {"name": NAME, "version": VERSION}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": tool_list()}
    if method == "tools/call":
        name = params.get("name")
        if name not in TOOLS:
            raise LookupError(f"Unknown tool {name}")
        run, _description, properties, _required = TOOLS[name]
        arguments = {k: v for k, v in (params.get("arguments") or {}).items() if k in properties}
        rig_mcp_server.PATIENCE = waits_until(name, arguments)
        rig_mcp_server.FOLLOWS = {"seen": {}, "at": time.monotonic() + rig_route_state.STILL_SECONDS} \
            if name in WAITING and arguments.get("seconds") is None else None
        rig_mcp_server.WAITS = name in LOOKS or name == "rig_build" and not arguments.get("people")
        rig_mcp_server.WROTE.clear()
        try:
            return {"content": [*run(**arguments), {"type": "text", "text": FRAMES_FROM_ZERO}], "isError": False}
        except rig_route_state.Silence as error:
            said = {"state": "running", "note": str(error), **(after_write(name, arguments) if rig_mcp_server.WROTE else {"next": name})}
            return {"content": rig_mcp_server.text(said), "isError": False}
        except rig_route_state.Unfinished:
            note = (f"Unchanged for {rig_route_state.STILL_SECONDS // 60} minutes: the work is still running, "
                    "not done.")
            said = {"state": "running", "note": note, **(after_write(name, arguments) if rig_mcp_server.WROTE else {"next": name})}
            return {"content": rig_mcp_server.text(said), "isError": False}
        except (rig_mcp_server.ToolError, TypeError) as error:
            sent = rig_mcp_server.text(after_write(name, arguments)) if rig_mcp_server.WROTE else []
            return {"content": [{"type": "text", "text": str(error)}, *sent], "isError": True}
    # server/discover and anything else: unknown, so modern clients fall back to initialize.
    raise LookupError(f"Method not found: {method}")


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
            print(json.dumps(reply), flush=True)
            continue
        if "id" not in message:  # notification
            continue
        try:
            reply = {"jsonrpc": "2.0", "id": message["id"], "result": handle(message)}
        except LookupError as error:
            reply = {"jsonrpc": "2.0", "id": message["id"], "error": {"code": -32601, "message": str(error)}}
        except Exception as error:  # keep the server alive; report the failure to the client
            print(f"rig_mcp: {error!r}", file=sys.stderr, flush=True)
            reply = {"jsonrpc": "2.0", "id": message["id"], "error": {"code": -32603, "message": str(error)}}
        print(json.dumps(reply, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
