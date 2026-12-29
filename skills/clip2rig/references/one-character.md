# The single-job loop: one character

Holes with nobody on screen, short holes and wrong joints on a tracked subject are not your job here.

## With the MCP server (preferred)

`.mcp.json` registers `clip2rig` (`python3 tools/rig_mcp.py`, stdlib
only, no API key). The plugin (README) brings it along, for Claude Code and Codex.

1. `rig_start {video}` → job id. `rig_wait {job}` until it returns coverage
   (call again while it returns a running stage; a 4 min 1080p60 clip takes ~17 min).
2. `rig_queue {job}` → one JSON line + one or more images (`sheets` gives the true size of each; a tile's
   `sheet` says which one it is on). Tiles:
   - `REF`: the subject.
   - `tN pick`: a hole; green numbered boxes are detected people.
   - `tN look`: a long hole where no person was detected; the whole frame.
   - `cN check`: an automatic anchor; magenta is the exported rig.
3. `rig_answer {job, answers}` once, for every tile:
   - pick: box number on the subject, or `"skip"`;
   - look: `{"point": [x, y], "size": [w, h]}`, or `"skip"` if the subject is not in the picture (titles,
     black frames, nobody there). `size` is the tile's own `size`, its large picture; `at` is where that
     picture starts on the sheet, so x y = position read on the sheet minus `at`. A point without the
     tile's `size` is refused;
   - check: `"ok"` if the rig is on the subject, the subject's box number if it is on somebody else, or
     `"wrong"` if it is on somebody else and the subject is not in the picture. `"wrong"` takes the app's own
     anchor away and, when the shot has no other, keeps the search by appearance out of that shot until a mark is
     put in it. It never removes a person's mark, and it is refused when it would leave the video without any.
   Example `{"t1": "skip", "t2": 0, "t3": {"point": [235, 55], "size": [853, 480]}, "c1": "ok"}`.
   Skips are remembered. If a subject was picked, tracking re-runs: `rig_wait`.
4. Repeat 2–3 until `stop` is true (at most 2 rounds), then
   `rig_export {job, out: "NAME.moho"}` (`fixed` character rig by default,
   `stage: true` for a still camera).

Typical cost: 2 images, 6–8 tool calls per video.

## Without MCP

Same loop with `python3 tools/rigctl.py`: `upload VIDEO` then
`track JOB --fresh`, `queue JOB` (prints the JSON and the image path to open),
`answer JOB '{"t1": 0, ...}'` (waits and prints the new report),
`download JOB --fixed --out NAME.moho`.

Anchors have three levels of trust: a person's, an agent's, the app's own. What
you send through `rigctl.py` or MCP is stored as yours. A person's anchor is changed, moved or removed only
by a person: send it back as it is, and ask them if it looks wrong. A build a person started is cancelled only
by them. A joint point a person removed is not set again by you, on that frame or another of the same
drawing (409): ask them. Never pass `--person`; it is for a person
typing the command.
