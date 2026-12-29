# motion.json: one document for every animation tool

clip2rig turns a video into characters and a camera. `motion.json` holds both without knowing any animation program.
Each program gets a small adapter in `clip2rig/interchange/export/`. Moho is one adapter among others.

```
video -> rig.json (per person) --+
                                 +--> motion.json --> blender | gltf | bvh | aftereffects | spine | moho | csv | yours
video -> camera.json ------------+
```

Code: `schema.py` (fields, `validate`, `load`, `save`), `build.py` (fills it), `place.py` (characters in the camera's world).

## Conventions

- Screen units: the image centre is (0, 0), x right, y **up**, half the image height is 1.
- Frames count from 0, one entry per video frame. Time in seconds = frame / `fps`.
- No gaps and no NaN. Where nothing was seen, the position only keeps the pose continuous: check `states` and `present`.

## Fields

| Field | Meaning |
|---|---|
| `format`, `version` | `"clip2rig.motion"`, `1` |
| `source`, `width`, `height`, `fps`, `frameCount` | The video |
| `video` | Optional: SHA-256 of the video the motion was read from. It tells a tool which stored job a file came from |
| `cuts` | First frame of every shot after the first. Do not interpolate across a cut |
| `transitions` | Optional: `{frame, start, end}` where the pictures of two camera shots mix (`end` excluded). `frame` is in `cuts` too unless one side has no camera: then only the solver changed state there and it is not a cut |
| `unsolved` | Optional: `{start, end}` ranges with people or scenery whose camera was not solved (`end` excluded) |
| `camera` | A whole `camera.json` (see `clip2rig/camera/schema.py`), or `null` |
| `characters[]` | One entry per person or creature |

Each character:

| Field | Meaning |
|---|---|
| `id`, `label` | `P1`, and the name people read |
| `joints[]` | `name`, `parent` (joint name, `null` for the root, parents come first), `bone`, `rest` |
| `joints[].bone` | What the bone **ending** at this joint is: `hip spine neck head`, or `shoulder upper_arm forearm hand hip thigh shin foot` + `_L`/`_R`. `null` if it is none of these. Side is the character's own left or right |
| `joints[].rest` | Symmetric neutral pose, root at (0, 0). Bind artwork to it |
| `boneLengths` | `fixed`: on-screen bone length = rest length x `scale`. `foreshortened`: the same, times `lengthFactors`. `measured`: bones stretch as seen, `scale` is 1. It speaks of `joints[]` only: the bone an exporter adds from the neck to `headCenter` keeps its measured length in every mode, `fixed` included |
| `lengthFactors[joint][frame]` | Only with `foreshortened`, for every joint but the root: how much of its true length the bone ending there shows (about 0.08 to 1.15). Below 1 the limb turns towards or away from the camera |
| `headCenter[frame]` | Optional: middle of the head on screen, from the ears (else eyes, else nose, corrected to the ears), lifted a quarter radius along the neck-to-head line. The `head` joint is the tip of the face; draw the head around this point. Absent in documents made before it |
| `headState[frame]` | Optional, with `headCenter`: `measured` (the head was read), `inferred` (no reading: the person's usual head length at the figure's size, the direction carried from the neighbouring readings and the torso) or `missing` (outside the picture, settled like `drawAsGuess` so it does not flicker). Display only |
| `headRadius[frame]` | Optional, with `headCenter`: radius of the head circle in screen units, the one the app draws. Where a person or an agent said the size (a head size mark) the automatic radius of its shot (of every unmarked shot too, when the mark says so) is scaled by the mark's ratio to the automatic radius on its frame. It changes with the shot, so key it per frame and do not interpolate across a cut |
| `positions[joint][frame]` | `[x, y]` on screen |
| `states[joint][frame]` | `measured`, `inferred` or `missing` |
| `reviewed[joint]` | Optional: frames where a reviewer (agent or person) answered this joint. `measured` there means read by review, not by a model; a joint the reviewer saw hidden, or gave as a guessed position, is `missing` or `inferred`, never `measured`, and always in `drawAsGuess`; a guessed position (also the middle point of a hidden elbow or knee, bent as on the drawings before and after it) teaches nothing and moves no other frame; its state is `missing`. With `boneLengths` "fixed" the bones stay fixed: the bone ending at a guessed joint turns towards the guess with its own length, the bones below start from where it ends and are aimed at their own joints as read, and nothing stretches: so on that frame every joint below a guess moves with it, and a guess of the hips (which makes the pelvis, the root) moves the whole body. In the other two modes the joint is drawn where it was said and no other joint moves. The reviewed `review_between` points of jobs corrected by an earlier version stay where they are and are drawn as guesses. With `boneLengths` "foreshortened", where a reviewer answered an elbow or knee as hidden or guessed and the wrist or ankle below it was read, the two ends are fixed first, then the middle (at the guess, else bent as on the drawings before and after), then both length factors: the middle never moves a read end, and a hidden one gives way where the bones cannot reach. A read end farther than both bones reach at 1.20 gives way by what is beyond (a point a reviewer placed does not). An end unread for no longer than the gap the clean-up bridges (0.13 s), between two answered frames that read it, is carried between them. Frames nobody answered are left as they were, see the note below the table. BVH, which has one length per bone, takes it in a reviewed document from the frames where neither end is `missing`. A frame not listed was not reviewed: it is the model's reading, or, across one skipped drawing between two reviewed ones, `inferred` |
| `missingReason[joint][frame]` | Optional, only for joints that are missing on some frame: `null` (not missing), `"unread"` (inside the picture, no reader saw it) or `"outside"` (its held position is past the border, or its reading lies outside the picture: past the frame or in a black bar). Exact per frame; use this for statistics and checks |
| `drawAsGuess[joint][frame]` | Optional, only for joints ever marked: `true` when the bone **ending** at this joint (for the root, the joint) is to be drawn as a guess: dashed or paler, never hidden. Display only: it is settled so that it does not flicker (a mark lasts at least 0.25 s, a read gap under 0.5 s between two marks is marked too; a cut ends a spell). Absent means read, so documents made before it stay valid |
| `present[frame]` | Whether the character was found in this frame. Hide them while it is `false` for half a second or more (`place.visible`); a shorter gap is a tracking gap: the pose is kept as a help and the frame is **held** (see below), never a normal figure |
| `heldByOther` | Optional: frames where the body is another member's of the same scene (`present` is `false`). Never draw the character there, however short the absence: every view, film and export of this project applies this and the 0.5 s rule in one place (`interchange/place.visible`) |
| `keptAbsent` | Optional: frames of an absence where no pose may be held (`present` is `false`): it has no figure before it or after it in its shot, the person has left the picture, or it is short only because a figure was rebuilt beside it. Hidden like `heldByOther`, however short |
| `torsoOutside` | Optional: frames where the person is in the picture but the neck or pelvis is outside it, so there is no rig on purpose (`present` is `false`). A reason for the reader and the check, not a pose |
| `rebuilt` | Optional: frames whose figure was built for a person cut off by the picture edge. The pose there is a declared guess. Where the neck is read above the top edge of the picture (between its sides), the shoulder, head and arm joints read in the picture are `inferred`, not `measured`, at the position read; a side or bottom cut changes nothing |
| `scale[frame]` | Size on screen relative to `rest` |
| `facing[frame]` | Body yaw in degrees or `null` (`clip2rig/tracking/facing.py`) |

**Why an unread elbow or knee nobody answered keeps a bridged forearm or shin.** Aiming the lower bone at the read
wrist or ankle on all such frames was measured on 101 uncorrected jobs (1044 joint-frames in 44 of them,
foreshortened): median distance from the end to its own reading .269 -> .086 torso lengths, one-frame jumps beyond the
reading's own 101 -> 6. The pictures were **not** better: on the frames where the pipeline misses the middle joint the
end reading is itself often wrong (on a head, on a score panel, on the other leg), and the limb follows it faithfully.
Closer to the reading is not closer to the picture, so it is not switched on there. Turning it on needs new evidence
from pictures. On fixed bones it also raised jumps from 35 to 195 of 1741, so they stay bridged in every case except
below a guess.

`foreshortened` was added without a version change: `positions` mean what they always meant, so a reader that uses
them is right, and a reader that checks `boneLengths` against the two old values refuses the document loudly instead of
misreading it. A reader that rebuilds poses from `rest` x `scale` must multiply each bone by its factor.

## Rebuilding bones from `rest`

`rest` is the absolute position of each joint in the neutral pose (the root is at (0, 0)), in screen units at
`scale` 1. For a joint `j` with parent `p` on frame `t`:

```text
r = rest[j] - rest[p]                          the bone at rest
d = positions[j][t] - positions[p][t]          the bone on screen
L = norm(r) * scale[t] * lengthFactors[j][t]   factor 1 when boneLengths is "fixed"
turn = atan2(d.y, d.x) - atan2(r.y, r.x)       from rest, in the plane of the screen
```

- `norm(d)` equals `L` for `"fixed"` and `"foreshortened"`, within 0.0002 screen units (0.1 pixel at 1080p; the
  difference is the rounding to 5 decimals). Do not apply this to `"measured"`: there `d` is the length.
- `positions` already contain size and foreshortening. Use them as they are, or rebuild from `rest` and check the
  length; never multiply `positions` by `scale` or a factor again. If the two disagree, refuse the document.
- A factor belongs to its own bone. A child must not inherit it, nor its parent's bone scale. In a hierarchy where
  only rotation passes down, the local angle of a bone is `turn` minus the parent bone's `turn` (the root has no
  incoming bone and keeps its position).
- A bone with `d` near zero points nowhere: keep the last direction of the same shot. Never join angles across a cut.
- A factor says how short the limb looks, not whether it points towards or away from the camera.

Two bones to test with. Rest A (0, 0), B (0, 4), C (3, 4); `scale` 1.5; factor of AB 0.5, of BC 1; on screen
A (0, 0), B (3, 0), C (3, 4.5). AB is 3 long and BC 4.5: an importer that gets BC 2.25 has passed the parent's
factor down. `turn` is -90 degrees for AB and +90 for BC, so BC's local angle is 180 degrees from rest.

## Held frames

A character with `present` false for under half a second is still drawn (`place.held`), and every export says which
frames these are, under the one name *held*. Moho: all its drawing paler, timeline markers "held: P2" ...
"end held", the layer comment. After Effects: opacity 55. CSV: column `held`. glTF: `heldFrames` in the character
node's extras. Spine: `held` events. Blender: keyed object property `held`. BVH: "P2 held 5-9" in `guesses.txt`
(longer absences as "P2 absent ..."). glTF, Spine, Blender and BVH skeletons cannot be drawn paler: a tool that must
show only what was found hides these frames.

## Where each file says a bone is a guess

`states` and `drawAsGuess` answer different questions: `states[joint]` is how the point at this joint was obtained,
`drawAsGuess[joint]` is whether the bone ending there is to be shown as a guess (an end of it is missing or doubted, then
settled so that it does not flicker), so a `measured` joint can be marked and an `inferred` one unmarked; the one mark
every export carries for an animator is `drawAsGuess` (CSV: the `guessed` column).

`drawAsGuess` changes no motion. Moho: paler drawing, a timeline marker where the set of guessed bones changes
("guessed: shin_L" ... "end guessed"), and the bone layer's comment. Spine: `guessed` events. glTF: `guessedFrames` in the
character node's extras. Blender: a keyed `guessed` property on the bone. After Effects: layer markers. CSV: the
`guessed` and `missing_reason` columns. BVH has no place for it: `guesses.txt` beside the `.bvh` in a `.zip`. Another
kind of mark on a Moho timeline goes through `moho_vector.add_markers`, which joins texts on one frame.

## Where each file says the camera was not measured

A camera frame with `valid: false` is drawn with what the solve has for it (docs/camera/WORLD.md), never called
measured. motion.json: `state` on the frame ("estimated"; where no background was seen "blended" between two ends
or "held" from the only one) and
`unmeasuredFrames` [start, end) on the camera. Moho, After Effects, Blender: timeline markers where the stretch begins
and ends. glTF: `unmeasuredFrames` in the scene's extras. CSV: the last column `camera_state`. BVH and Spine carry no
camera. Every download with a camera also says it in its warning.

This mark is about the camera, the two above are about a figure, and one frame can carry all three: each has its own
key, column or marker, and on a shared Moho frame the marker texts are joined with " · ". CSV: the last columns are
`guessed`, `missing_reason`, `held`, `camera_state`. The value `held` of `camera_state` (a shot without a camera) is
not the column `held` (a figure kept over a short absence).

## Characters and camera together

Positions are what the viewer sees, so they already contain the camera move. A tool that also gets the camera must place
the joints with `place.world_points`, or the move is applied twice. The result projects back onto the video exactly.

- 2D shots (`planar`, `static`): characters stand on the plane z = 0.
- 3D shots: a flat figure facing the camera, at a distance that keeps its real size. One lens cannot tell how large a
  person is, so the typical distance is that of the reference plane. Relative depth between people is not known.

A tool without a camera uses the screen positions as they are.

## Writing an adapter

A module with `FORMAT` (`key`, `label`, `extension`, `description`, `carries`, and `loses`: what a person should
know before downloading) and `export(doc, output, **options)`, listed in `ADAPTERS` in `export/__init__.py`. It reads
only the document, never `rig.json`, a job folder or another adapter.

It also needs a reader in `clip2rig/interchange/readback/`, listed in `READERS`. Every export is read back with it
and compared with the document before anyone receives it; a file that is more than 1 pixel (at 1080p) off, or a
format with no reader, is refused. A reader shares no formula with its writer: only `readback/maths.py`.
