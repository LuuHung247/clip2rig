# One world for all shots, and what happens at a change of shot

Goal: play the exported camera and it feels like one camera operator filmed the whole piece inside one world. A cut
from wide to close-up jumps closer to the same person; a return to an earlier setup returns to the same place; a
dissolve keeps both cameras moving. Today every shot starts at the default framing, so all of this is lost at each cut.

Same rules as SPEC.md: any footage, never tuned to one clip, honest confidence, runs on a 4 GB GPU, falls back on CPU.

## Changes of shot (`cuts.py`, `shots.py`, `extract.py`)

`cuts.find_transitions(video, info, progress) -> [(a, b)]`: frames `a..b-1` mix both pictures, `a == b` is a hard cut.
`split_shots` puts the boundary in the middle of the mixed frames; every span is
`{"start", "end", "blank", "in": n, "out": m}`: its first `n` and last `m` frames are mixed.

- A mix of the picture before and the picture after, whatever its length, is one change of shot. TransNetV2 misses
  some short ones (no output, weak output, or a cut placed among the mixed frames and then judged to lead back to the
  same view), so every window of 2 to 16 mixed pictures is also tried as such a mix (`travel.blends`, the model of the
  long dissolves), without the network. It adds only where nothing else was found, and only between two different views.
  `a` is the first mixed frame and `b` the first clean one; where the ends of an eased mix cannot be seen, the span is a
  frame or so short on either side.
- A change of shot is a change of the camera's view. Flash, light change, an object passing the lens, a jump cut of an
  actor in front of an unmoved camera: not a change of shot.
- Masks, tracks and solvers only see the clean frames `[start + in, end - out)`. The camera of mixed frames continues the
  smoothed motion of the nearest clean frames, slowing nowhere and never leaving a plausible range; these frames have
  `valid: false`. A shot with fewer than 2 clean frames is `failed`.
- `shot["transition"] = {"in": n, "out": m}` in camera.json (absent = 0, 0).

## Frames without a measured camera

A frame with `valid: false` is not measured and is never called measured. Every export, the film and the quality
check draw the camera the solve has for it (`export/common.py`, `camera_keys`). Where the solve saw no background at
all (`"observed": false`, written only there) it had nothing to go by, so `mixed.blended` blends that camera between
the clean frames around it before camera.json is written; the mixed frames of a transition are carried on from the
result. A stretch with such a frame on one side only holds that camera, and a shot with no seen frame stays as solved.
A camera.json without the flag is drawn as solved until it is solved again. A shot without a camera holds the one
before it (at the start of the video, the first).

Until now such frames repeated the last measured camera. Measured against independent tracks on stored shots, one-frame
move at 1080p, median / 90th percentile in pixels:

| frames | held | blended between measured ones | as solved |
|---|---|---|---|
| all marked frames of the stored shots (278 measurable) | 47 / 321 | 30 / 114 | 12 / 62 |
| one 3D shot with 82 marked frames | 230 / 1018 | 36 / 82 | 15 / 59 |
| made: blur / moving people / whip with no background | 30 / 75 / 617 | 13 / 19 / 12 | 2 / 0.2 / 66 |

Holding freezes the camera while the picture moves and then jumps: of 177 edges of a marked stretch, 48 were more than
50 px over the largest neighbouring step, against 5 as solved. In 9 of 75 measurable stretches holding was closer by
more than 2 px; no test found so far tells these apart. The only case where the solve loses to a blend is a stretch
with no background at all, hence the flag.

A marked stretch that touches a cut has a measured frame on one side only. Nothing bounds how the solve leaves it: the
largest step seen there was 625 px beside steps of 29, at the start of a shot.

Each output says which frames these are: the page (ranges under the shot), the download's warning, timeline markers in
Moho, After Effects and Blender ("camera unmeasured" ... "end of unmeasured stretch"), column `camera_state` of the CSV,
`state` and `unmeasuredFrames` in the JSON, `unmeasuredFrames` in the extras of the glTF scene, and the film's caption.
A Nuke .chan holds numbers only: the warning of the download is all that says it.

## Shared world (`world.py`)

```python
def link_shots(video, info, doc, rigs=(), masks=None, progress=None) -> dict   # new document, shots with "world"
def world_camera(shot, frame) -> (position, rotation, fov_y)                  # frame entry in world space
```

`shot["world"] = {"group": g, "scale": s, "rotation": [w, x, y, z], "position": [x, y, z], "method": m, "confidence": c}`:
`X_world = s * R * X_shot + position`; the camera rotation becomes `R * q`; fovY is unchanged. The first solved shot of a
group is the identity. Shots of one group stand in the same place. Methods, best first:

1. `scene`: both shots see the same background. Find candidate pairs cheaply (image descriptors of a few key frames of
   each shot, people masked), including shots that are far apart in time (A-B-A-B editing). Verify with local features and
   a geometric model (homography or essential matrix with enough inliers, spread over the picture). For 2D shots the verified
   similarity gives the placement exactly. For 3D shots run Depth Anything 3 jointly on key frames of both shots (sequentially with
   everything else, 4 GB) to get relative pose, and scale from both solved shots; check it against the verified matches.
   DA3 always answers, so its answer alone is never proof. Many shots: link by a maximum spanning tree on inliers.
2. `subject`: no shared background, but the same kind of subject. Keep people at one constant height in the world: scale
   and offset the shot so the main person has world height and ground position consistent with the previous shot, orientation
   from gravity when both have it. Uses rig joints when present, else detector boxes (`masks.detect_people`); a box cut by the
   picture edge is not a height. This is what makes wide -> close-up come out as a jump closer.
3. `none`: identity in its own group.

`confidence` is high/medium/low; a wrong link is worse than no link. Animals, objects and empty landscapes just get `none`.

**Inserts** (`world_insert.py`). A super move of a fighting game covers the stage for a moment; the viewer still looks at one
screen. A run of shots between A and B keeps the camera of A when A and B show one place, the screen's own graphics stay put
at the top and at the bottom from A through the run into B, and the run is at most 15 s (a guess from two examples). Black
cinema bars and side bars are not graphics. Without graphics, A-X-A is shot and reverse shot and X keeps its own camera.
`shot["insert"] = {"from", "to", "solved"}` holds what was measured; `world_insert.restored(shot)` brings it back.

Exporters take the world by default for a whole-video export (`shot=None`) and shot space for one shot
(`export/common.py::timeline(doc, shot, world=None)`). A cut stays a hard step. Reference points are transformed too.

## Truth to test against

- Cuts: `tools/camera_cuts.py` (edits made of single takes with known transitions, with traps).
- World: split a ground-truth clip into two shots with a gap in between and link them; `tum_walking_xyz` and
  `tum_walking_rpy` were filmed in one room and share one motion-capture frame; crops of one picture for 2D (known punch-in, pan
  jump); shots of different clips must give `none` or `subject`, never `scene`.

## Measured, and what is still weak

`python -m tools.camera_world` scores links against known worlds. Correct means
rotation within 5°, position within .15 of the scene distance, scale within 1.15x.
The 3D inputs of these runs come from ground truth, not from our own solver.

| set | correct / linked by scene | median rotation, position, scale |
|---|---|---|
| TUM, 8 pairs | 7 / 7 | .44°, .025, 1.02x |
| Sintel with gaps, 24 | 17 / 20 | .47°, .052, 1.04x |
| 2D crops, 40 | 31 / 31 | .02°, 0, 1.00x |
| different places, 120 pairs | no false link | |

- On shots solved by our own solver (all 32 test cases, half of them not used for tuning): the camera direction is within
  5° in 27. The scale can be judged in 15; 9 of those are within 1.25x and the median error is 1.14x, but the worst is
  5.4x. No link with a wrong known scale was marked "high"; one marked "medium" was off by 2x. So treat "medium" as
  "probably", not as "yes".
- The unit of length used to slide along a travelling shot, because each point was held to one distance only. Now every
  frame is held to the depth the network saw from it (`ba.SIGMA_VIEW`). Over 18 clips the drift got smaller on 8, stayed
  on 6 and grew on 4. It cannot repair a shot whose network depth is itself inconsistent (Sintel cave_2).
- Sizes are compared at the cut itself. Where a shot's unit does not hold, the person decides and the link is "low".
- `subject` links keep the person's size and place only. The turn of the camera around the person is not known, so they are
  always "low". They work on close-ups too: shoulders, torso and head are read by RTMPose when feet are out of the picture.
  Two different people may serve as each other's size.
- In CSV and JSON tables the `planar_*` columns stay in the shot's own space.

The wide baseline matcher (`world_deep.py`) is DISK with LightGlue, code and
weights Apache-2.0. It is optional; without it fewer shots link by scene.

Shot changes, `python -m tools.camera_cuts`: on held-out edits (seeds 301-308, with fast swings and concert lights as
traps) recall .91 and precision .93. Hard cuts 30 of 31. Weakest: slides, and dissolves between similar pictures. Three
gameplay videos of 2.5 minutes with a fast swinging camera are each split once where they should not be. A montage of
fighting games is still cut at super-move flashes and backdrop swaps, about 29 times in 45 cuts; the shots before and
after such a flash show the same stage, so linking is what has to put them back in one place.
