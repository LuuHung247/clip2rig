# Point at the people, shot by shot

For a film with several shots, before the who-is-who questions. `rigctl` is `python3 tools/rigctl.py`, run in the clip2rig
repository. With MCP the same steps are `rig_declare`, `rig_point`, `rig_point_answer`, `rig_point_check`, `rig_point_checked`.

1. `rigctl declare JOB Ann=0:1 Ben=0:0 [Ann=40:0] --name NAME` → SCENE. `NAME=FRAME:NUMBER` as in `candidates`; a name given again is
   one more mark, 1-4 each. A scene that was already tracked can be pointed at too: start at step 2.
2. `rigctl point SCENE --out DIR`. Read `DIR/task.txt`: it says how to answer. Look at every picture, write `DIR/answers.json`. A call
   hands out 20 pictures (`--limit`, 60 at most).
3. `rigctl point-answer SCENE DIR/answers.json`.
4. `rigctl point-check SCENE --out DIR`: your boxes drawn on their frames, about 430 tokens a shot. Nothing is tracked before this.
   Read `DIR/check.txt`. **Give the pages to a fresh reader (a new sub-agent)**: who wrote the answers reads what they
   meant, not what is drawn. You cannot start one? Do it yourself: say for each box what you see inside it before you look at its name.
5. Fill in `DIR/checked.json`, `rigctl point-checked SCENE DIR/checked.json`. Repeat 2-5 until no shot is left; then everybody is tracked.

**An answer was wrong, also after it was tracked.** Write `DIR/fix.json` with only the shots to change, every member of them, and run
steps 3 to 5 with it: `rigctl point-answer SCENE DIR/fix.json`, `point-check`, `point-checked`. Only the members whose places changed are
tracked again. A person's answer stays; ask them.

## The frames of a shot are two scenes

Answer that shot `{"changes": [2, 3]}` (picture numbers). You get a closer picture; answer `{"changes_at": F, "saw": "..."}`: the first
frame of the new scene, and what differs. More than one change: `"changes": [[2, 3], [5, 6]]`, then `"changes_at": [F, G]`. The shot is
cut there and only what neither half has is asked. A wrong cut: `rigctl point-uncut SCENE F`, while nothing is answered beside it.
Whoever was tracked before the cut has to be tracked again and a camera solved before it solved again: `scene` names both.

## What the answers print

| Printed | It means |
|---|---|
| `toCheck` | shots whose answers wait for step 4 |
| `changedByCheck` | what the check changed: tell the user |
| `questions` | not applied: you were unsure, or two members are on one body. A person's to answer: show them the pictures (`rigctl point SCENE` lists them), go on with the next step. Never use `point-confirm --person` yourself |
| `ignored` | a person answered that shot, or it waits for them. Exit code 1: do not send it again |
| `kept: no sure answer` | no answer gave a sure place, so the member keeps the rig they had |
| `unrun` | answers not tracked yet: `rigctl point-answer SCENE --run` |
| 409 "hand-corrected joints", "head sizes" | the run would throw away a person's work: ask them to run it |

## A member who is "not here"

Closed in that shot: they are not asked about again. A mark opens it: `rigctl track JOB --add FRAME:X,Y`, or
`rigctl cast-answer SCENE JOB at --at FRAME:X,Y`. After an agent's word you may do it. After a person's word, or where a person took a
mark away, only a person may. `cast-answer SCENE ID undo` takes a `not_here` back.
