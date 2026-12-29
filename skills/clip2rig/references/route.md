# The scene route: every step and question

`rigctl` is `python3 tools/rigctl.py`, run in the clip2rig repository.

**Frames count from 0** in commands and data, from 1 in films and on the web page.

Before you call a command, know what it starts. **card**: work on the graphics card (one job at a time, may wait
in line). **server**: work without the card. **reads**: looks or watches. **records**: stores your answer only.

| Step | Command | What you decide | Starts |
|---|---|---|---|
| 1 upload | `rigctl upload VIDEO --name NAME` → job id | If it says a film frame rate is suggested: a person's choice. Nobody to ask: keep it. `rigctl film-rate JOB film` (undo: `file`), only before anyone is chosen | card |
| 2 see people | `rigctl candidates JOB [FRAME]` → open the picture | Without FRAME: the one of 12 that shows most people in full; it is named. Which numbered box is which person. Someone missing: another frame (`rigctl shots JOB`) | card |
| 3 build | one shot: `rigctl build JOB Ann=F:1 Ben=F:0`; several shots: `rigctl declare` with the same people (nobody tracked yet), then step 5 | `NAME=FRAME:NUMBER`, or `NAME=FRAME:X,Y` (video pixels) on the person's body. Name by what you see. It is the one wait of this step: tracking, camera, who-is-who scan and checks, then everything still open under `STILL OPEN:` | card |
| 4 state | `rigctl scene SCENE` | The same state and open list again, after any step | reads |
| 5 point | films with several shots: `rigctl point SCENE --out DIR` → pictures; `rigctl point-answer SCENE DIR/answers.json`; then `rigctl point-check SCENE --out DIR` and `rigctl point-checked SCENE DIR/checked.json` | Where each person is, shot by shot, before the who-is-who questions. See [pointing.md](pointing.md) | card |
| 6 who | `rigctl cast SCENE` → pictures; `rigctl cast-answer SCENE ID N [ID N ...]` (`N` or `not_here`) | Same person as the member? Send all you can judge in one call: each member is tracked again once, a refused answer is named and the others are kept. It waits for those runs only, then prints what is open and what still runs (camera, scan, checks). A question keeps its id and numbers, also after other answers. A shot where you may pick nobody (every body is another member's on a person's or an agent's mark, and this member was never followed there) is not asked: it is listed as not asked, with the command that moves or takes off a wrong agent mark and the one that says the member is not there; `scene` stays at `3` until one of them is done. A shot with an open `point` question is a person's and is not listed here | card |
| 7 holes | per person listed as open: `rigctl queue JOB` → `rigctl answer JOB '{"t1": 0, "t2": "skip", "c1": "ok"}'` | Tiles are explained in [one-character.md](one-character.md); at most 2 rounds | card |
| 8 camera | `rigctl camera JOB --show` (without `--show` it solves again, `--mode planar` or `3d` to force) | Read the confidence and `!` warnings of each shot | reads with `--show`, else card |
| 9 quality | `rigctl quality SCENE --scene`; `rigctl quality-review SCENE decisions.json --motion SHA --scene` | See below | server; review records |
| 10 film | `rigctl film SCENE --scene` → mp4 | Watch it all: the right person in each skeleton, no missing stretch, camera follows | server |
| 11 head size | `rigctl head-size JOB --sheet` (per person; `film` prints the command) | Watching the film: head circle too big or small? See [Head size](head-size.md); then film and `quality ... --recheck` again | reads; `--set` records |
| 12 export | `rigctl motion-export SCENE --scene --format all --out DIR`, or `--format blender --out FILE` | Formats: blender (the main one), gltf, bvh, json, aftereffects, spine, moho, csv. Each file gets `.quality.json` | server |
| later | `rigctl scenes [--name TEXT]`, `rigctl scene SCENE` | Removing a scene is a person's action: ask them | reads |

`scene` starts nothing you asked for, but once nothing runs it may make the server scan who-is-who for shots not
scanned yet and draw each person's queue picture (card, briefly).

**Who may answer what.** Agent = you; person = only the human (on the web, or typing `--person` themselves).

| Item | Who answers |
|---|---|
| film frame rate suggested | person; nobody to ask: keep the file's |
| open `point` question (unsure, two members on one body) | person |
| who-is-who pick whose run failed | whoever made it |
| who-is-who question, `undo_last` | agent; never over a person's answer |
| who-is-who question you cannot decide from the pictures | `cast-answer SCENE ID unsure --reason "..."` (MCP `rig_answer {scene, answers: {ID: {"unsure": "..."}}}`), once; then a person's (exit `5`), who sees the reason |
| queue tile (`pick`, `look`, `check`) | agent; not on a frame that holds a person's mark |
| joint corrections (`worklist` / `correct`) | agent, only on request or for a visible limb missing or drawn short; see [Posing a stretch](posing.md) |
| quality finding, medium | agent `confirmed` or `dismissed` |
| quality `person_without_rig` (1 s or longer, in a scene) and `extra_people`: who has to be rigged | person; an agent may `confirmed`, never `dismissed` (409) |
| quality finding a person confirmed before, or answered | person |
| quality finding, high (`BLOCKED`) | nobody waves it away: fix the data. One marked decidable: agent |
| quality finding, medium or high, that the pictures do not decide | agent `unsure` with the reason, once; then a person's. The verdict does not improve; it is shown to them as unsure and is gone when the measured data changes |
| head size | agent; a mark a person set: person |
| rename / remove a member | agent, unless a person has said anything about them (403) |
| remove a scene; cancel or drop in a person's build | person |

`quality` and `scene` print the two groups apart (`YOU (agent) MAY ANSWER`, `WAITING FOR A PERSON`; MCP:
`answer_yourself`, `waiting_for_person`). When only a person's are left they say `agent's part done, N questions left for a
person`: stop there and tell the user. The exit code is then `5` (MCP: `state` `waiting_for_person`), for quality
findings a person judges, open `point` questions and picks of theirs that failed alike.
A file downloaded from the web page then has `-not-passed` in its name; `motion-export` keeps the name you gave and says it in
the `.quality.json` beside it.

**Undo and names.** `rigctl cast-answer SCENE last undo_last` takes back the newest who-is-who answer (not a
person's). `rigctl member SCENE NAME --rename NEW` or `--remove` changes a person of a built scene. The server
refuses an agent (403) when a person named them, placed a mark, gave a head size or answered who-is-who about
them, or their job holds any joint correction, also one a later run set aside: ask that person. Likewise only a
person drops or cancels a build a person started.

**Waiting.** Every command that starts or watches work (`upload`, `film-rate`, `shots`, `track`, `refine`,
`correct`, `answer`, `point`, `point-answer`, `point-confirm`, `cast`, `cast-answer`, `quality`, `camera`, `film`,
`build`, `scene`) waits until the work ends, which can be an hour on a long clip, and shows progress; it gives up
(exit `4`) only when nothing has changed for 30 minutes or the server is silent for 9. If your shell kills long
commands, run it in the background and wait for it, or give `--wait SECONDS`, a limit after which it exits `4`
("still running"): the work is not over, so keep any lock you hold and run it again. `--no-wait` returns at once;
the work goes on, so run the same command again (`build JOB` with no people resumes; after `cast-answer`
it is `scene SCENE`). Ctrl+C stops only the watching. A server that restarts or errs is asked again until the
same deadline, then exit `4`: that says nothing about the work, run the command again. A change is never sent
twice: after "may or may not have been done", read the state before sending it again. When the server had already taken
the write and then stayed away, the reply names the job and the command or tool that reads it (`status`,
`scene`, `rig_wait`, `rig_scene`): do not repeat the command that sent it (`track_sent: false`: the video is
uploaded, nothing tracks it yet).
An answer whose run was stopped (card busy, server killed) is kept in its request: `status` and `scene` list it with
`run-again JOB REQUEST` (MCP `rig_run_again`), a person's as theirs; `--drop` throws away one the server will no
longer run.

A who-is-who pick whose run failed is listed by `cast` and `scene` as not run (`failedPicks`): nothing of it is
stored, so later runs go without it until it is repeated or withdrawn (`undo_last`). Your own pick comes with the
command that repeats it; a person's pick is theirs to repeat or drop: ask them, do not answer it in their name. `cast` still
lists the other open questions.
A pick of yours whose run failed because of the machine (card busy or out of memory, server restarted, run
cancelled) says why and stays yours to repeat.
The same crash a second time on the same input ends it: the pick is listed with no command, `cast` and `scene` exit
`1`. Stop there: do not pick again, tell the user the error. A different error, or changed marks, video or software,
counts anew; a card held by another program does not count. Only runs that finished and stored nothing are counted: after two, that
pick is a person's.
A member with no rig at all (`no skeleton yet`) is named by `cast` and `scene` with the command that gives one
(`track JOB`, or first `candidates JOB` when they have no mark); the quality check waits for it. With MCP:
`rig_point`, then `rig_point_answer` with `answers: {}` and `run: true` tracks a marked member who has no rig.
A failed person: `build JOB --retry NAME`, or `--drop NAME` and add them again with a better point and
`--scene SCENE`. "Cannot separate" means two bodies under one click: pick a frame where they are apart.

**Exit codes** (also in `--help`), the same for `scene`, `cast`, `cast-answer`, `point`, `point-answer`,
`point-check`, `point-checked`, `point-confirm` and `quality`: `0` done, nothing waits for anybody (read the quality verdict: done is not passed);
`1` the command failed or was refused, also a run that would change nothing; `2` wrong command line; `3` needs an answer or a next step from you (`STILL OPEN:` / `NEXT:`; a
`FAIL` verdict or a `BLOCKED` line is `3`, and `0` or `5` once the one thing to try was tried and changed nothing, failed,
or is not yours to run: `OUTPUT NOT PASSED` says what is wrong, tell the user); `4` still running, run again; `5` your part is done and what is left waits
for a person (an open `point` question, a pick of theirs that failed, a quality finding only they judge): tell them
and stop, `3` wins while you still have something; `130` interrupted.

`upload` ends with the job id on stdout; `cast-answer` prints one short JSON object there. Hints and `NEXT:` go to stderr.

**Quality verdict.** `PASS`: export. `LOOK`: open items; open each picture, then write
`[{"id": "...", "decision": "confirmed", "reason": "what you saw, 12+ characters"}]` (`dismissed` = false
alarm; grouped items are answered by the ids of their places). `quality` and `quality-review` show the 3 worst open items and
count the rest; `--pictures N` or `all` shows more. Ids may be given as printed or in full.
When the pictures cannot decide an item, send `"decision": "unsure"` with the reason: once per item, also on a
high one, never instead of looking. Only for what a picture decides: faults measured from data (camera jumps or unmeasured camera, file mismatch, reprojection, missing people) are refused with what to do instead. `FAIL` / `BLOCKED` lines: fix the data (cast, queue, camera; joints only as in [Posing a stretch](posing.md)), then `quality ... --recheck`. A
confirmed fault stays until the data changes. `UNCHECKED`: run `quality`, or the camera is not solved.
An export that did not pass still works; its quality file says so: tell the user.

## Worked example (two dancers)

```
rigctl upload dance.mp4 --name dance            # job J
rigctl candidates J                             # picture of frame 40: box 0 is the man in red, box 1 the woman
rigctl build J Red=40:0 Woman=40:1              # one shot; waits for everything; scene S, STILL OPEN: 1. 1 who-is-who question (cast S) ...
rigctl cast S                                   # question q1 for Woman, pictures 0 1 2
rigctl cast-answer S q1 0                       # picture 0 is her; waits, then lists what is open now
rigctl queue J                                  # only if J is listed as open
rigctl quality S --scene                        # LOOK, 1 item, a picture; motionSha256 H
rigctl quality-review S decisions.json --motion H --scene
rigctl film S --scene                           # watch it; heads right? else head-size JOB --sheet
rigctl motion-export S --scene --format all --out out/dance
```

With MCP the same route is `rig_start {video, track: false}` → `rig_people {job}` →
`rig_build {job, people: [{name, frame, box}], fps}` (returns `state`, `open`, `next`) → `rig_scene {scene}`
(same; also `member` with `rename` or `remove`) →
`rig_point` / `rig_point_answer` (a film with several shots) →
`rig_queue` / `rig_answer` (`{scene}` for who is who, `{job}` for holes) → `rig_quality {scene}` →
`rig_quality_review` → `rig_motion_export {scene, format: "film" | "all" | key, out}`.
`rig_answer {scene, answers: {"last": "undo_last"}}` takes back the newest pick. A tool given no `seconds` waits
until the work ends and returns `state: running` only after 30 minutes with nothing changed; `seconds` is a limit.
A client with its own tool time-out may cut a long call: then pass `seconds` below it and call again. Head size has no MCP tool: use
`rigctl head-size`.
`rig_track {job}` is `track JOB --keep-auto` (the same run again, automatic marks kept): only when
`rig_quality` names it as the one thing to try. It helps when the code or the marks changed since; where it would repeat the last
run it is not named.
