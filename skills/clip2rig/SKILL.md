---
name: clip2rig
description: Turn a video into editable rigs on this machine with clip2rig. Video to rig, video to BVH motion capture, markerless mocap from one video with one or several people, 2D rig or 3D skeleton, extract camera movement (pan, tilt, zoom) from a video, export to Blender, glTF, BVH, Spine, After Effects, Moho, CSV. Use when the user has a film, clip or dance video and wants its motion, skeleton, poses or camera; when they want a rig from it corrected, checked or exported; or when a person in such a rig has no skeleton or the wrong one.
---

# clip2rig

The server follows people, reads joints, solves the camera and checks itself. You decide what it cannot: **who the people
are**, and whether the result is good enough. You run commands and look at a few pictures. Do not read frames one by one.

Work in the clip2rig repository folder the server was started from. Installed as a plugin and you do not see that folder? Ask the user
where it is; do not start a server from the plugin's own copy. `rigctl` means `python3 tools/rigctl.py` (no packages needed). If `rigctl list` fails,
start the server: `RIG_UID=$(id -u) RIG_GID=$(id -g) docker compose -f compose.yaml -f compose.gpu.yaml up -d --wait`.

## The route

| Step | Command | You decide |
|---|---|---|
| 1 | `rigctl upload VIDEO --name NAME` → JOB id | Exit code 3: a film frame rate is suggested. That is the user's choice; nobody to ask: keep the file's |
| 2 | `rigctl candidates JOB` → picture, its frame F | Which numbered box is which person. Someone missing: `candidates JOB OTHER_FRAME` |
| 3 | one shot: `rigctl build JOB Ann=F:1 Ben=F:0` → SCENE id | `NAME=FRAME:NUMBER`, or `NAME=FRAME:X,Y` on the body. Name people by what you see. Waits for all of it |
| 3 | several shots: `rigctl declare JOB Ann=F:1 Ben=F:0` → SCENE id | The same, but nobody is tracked before step 4 |
| 4 | several shots: `rigctl point SCENE --out DIR` | Where each person is, shot by shot. Read [references/pointing.md](references/pointing.md) first |
| 5 | `rigctl cast SCENE`, `rigctl cast-answer SCENE ID N [ID N ...]` | Is this the same person? `N`, `not_here`, or `unsure --reason "..."`. All answers in one call |
| 6 | `rigctl queue JOB`, `rigctl answer JOB '{"t1": 0, "t2": "skip"}'` | Only for people listed as open. Which box is the person. Two rounds at most |
| 7 | `rigctl quality SCENE --scene` | Open the pictures: the 3 worst doubts at a time. Then `rigctl quality-review SCENE decisions.json --motion SHA --scene`, which shows the next 3 |
| 8 | `rigctl film SCENE --scene` → mp4 | Look at it: right person, no missing stretch, head circles fit (`head-size JOB --sheet`) |
| 9 | `rigctl motion-export SCENE --scene --format all --out DIR` | Or one: `blender`, `gltf`, `bvh`, `json`, `spine`, `aftereffects`, `moho`, `csv` with `--out FILE` |

**Flat or 3D.** Every format of step 9, `blender` too, is flat: the joints in 2D, as seen through the film's camera. 3D is one command more,
`rigctl blender3d SCENE --out DIR`: [references/3d.md](references/3d.md).

After each command do what it prints after `NEXT:`. Steps 5 and 6 only when something is listed after `STILL OPEN:`. `rigctl scene SCENE` shows that list again at any time.

`decisions.json`: `[{"id": "...", "decision": "confirmed", "reason": "what you saw, 12+ characters"}]`. `confirmed` = a real fault,
`dismissed` = false alarm, `unsure` = the picture does not decide it. The verdict: `PASS` export; `LOOK` doubts are open; `FAIL` or `BLOCKED`
(blocking) fix the data first, once, as it says. An export that did not pass still works; the `.quality.json` beside it says so.

**Exit codes**: `0` done (not the same as good) · `1` failed or refused, do not repeat · `2` wrong command line · `3` needs your answer ·
`4` still running, run it again · `5` the rest is for a person: tell the user and stop.

**Waiting**: every command waits until its work ends, or gives up after 30 minutes without a change. Do not poll. If your shell kills long commands, run it in the background or
give `--wait SECONDS` and repeat on exit code 4.

## Load only what you need

| When | Page |
|---|---|
| A question or refusal you do not understand; who may answer what; undo; retry; MCP names | [references/route.md](references/route.md) |
| The film has several shots | [references/pointing.md](references/pointing.md) |
| The user wants **3D** in Blender, a new camera angle, or 3D BVH | [references/3d.md](references/3d.md) (non-commercial weights) |
| One character, app picks the subject | [references/one-character.md](references/one-character.md) |
| Head circles too big or small | [references/head-size.md](references/head-size.md) |
| The user asks to correct joints, or a clearly visible limb is missing | [references/posing.md](references/posing.md) |

Only the camera: `upload`, `rigctl camera JOB`, `rigctl camera-export JOB --format blender --out FILE` (also `gltf`, `nuke`, `aftereffects`,
`moho`, `csv`, `json`).

## Rules

- Decide from the picture. Not sure: `skip` or `unsure`, with the reason. Never dismiss a doubt you did not look at.
- Never pass `--person`; it is for a person typing. An answer a person gave is not yours to change.
- Never edit `rig.json`, `motion.json`, exports or caches by hand, and never open them: they are large. Give the user the path.
- Frames count from 0 in commands, from 1 in films and on the web page.
- Hard for the tool: floor work, people upside down, wrestling, drawn fights, close-ups of parts of a body. Say so early.

## Report

Who you rigged, what you picked or skipped, the verdict, what is still open, the file paths. If FAB is installed
(`.runtime/fab/weights`), say that the result is for non-commercial use only.
