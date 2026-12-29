# Posing a stretch

`rigctl` is `python3 tools/rigctl.py`, run in the clip2rig repository.

**Not a normal step.** In a blind test it helped one film and not the other. Do not pose because a quality verdict is low. Pose when the user asks, or where a
limb clearly VISIBLE in the picture is missing or drawn short (a raised or kicking leg: that is where it helped).
A limb hidden behind the body: leave it, and say so.

Then pose the whole stretch of that limb. The models' reading is only a hint; the picture decides. Frames count
from 0 and `--end` is not included.

1. **Look first.** `rigctl worklist JOB --start F --end F --sheet --out DIR` (MCP `rig_worklist` with `sheet`).
   One sheet holds at most 24 drawings: a longer stretch makes several (`rigctl` draws them all, MCP lists their
   ranges), each with its own answers file and `correct` call.
   Open the overview pages: the drawings in time order with the rig as it is drawn now, and two drawings before and
   after that nobody has corrected (`UNTOUCHED`). Then open the large picture of each drawing. A dashed bone, or a hollow double line where it is too short for dashes, is one the film marks as a guess. Magenta and `L` are
   the character's own left, cyan and `R` their right; a thinner side is the far one; `far side: ?` means unknown,
   so work out from the pictures which limb is which. Coordinates are those written on the grid (video pixels),
   not positions in the image file. Every picture is at most 1568 px and its true size is printed: if your viewer
   shows it smaller, still read the grid labels.
2. **Pose the movement, not single drawings.** Under each large picture are the drawing before and the one after,
   in one common view. Start with the clear drawings at both ends and at the turning points of the movement; then
   place the fast or blurred ones on the path between them, limb by limb: which way it was going, where it arrives.
   A blurred or doubled drawing read on its own gives a jump that was never there.
3. **Trunk points are joint centres, as the pipeline means them**, not the outline of the body or of clothing: the
   shoulder where the upper arm turns, the hip at the ball of the thigh bone inside the pelvis. Facing the camera or
   away, on an upright body, the shoulder points are about 0.6-0.75 of the torso (shoulder middle to hip middle)
   apart and the hip points about 0.3-0.4, so the hips are about half as wide as the shoulders. Both narrow as the
   body turns side-on. Cartoon bodies vary: then use a sound neighbour. Neck and pelvis follow by themselves.
4. **A neighbour is a help, not the truth.** Their trunk sizes and proportions are printed, with `!!` where one
   cannot be (the reading there is broken). Compare the side before and the side after each on its own. A sound
   neighbour has the same trunk as your drawing unless the body turns, bends towards or away from the camera, or
   comes nearer. Where a neighbour and the picture disagree, the picture goes first, always. `--check` prints your
   stretch's trunk against each side.
5. Answer every drawing of the stretch: `"ok"` where the joint is right **as drawn in the picture**. `"ok"` is a
   statement, not a point: it records that you looked and changes nothing, except that it pins the joint where it was
   drawn (the answer lists it) when the same call moves, hides or removes what carries it: a joint it hangs from on
   that drawing, or, for a dashed joint, that joint or one above it on frames that reach it through dashed ones.
   Else one of these. Give a plain `[x, y]`
   only for what you can see; where you can only infer it use `{"guess": [x, y]}` (drawn dashed, never used as a
   reading), and `"unsure"` when you cannot tell (nothing is bridged across it). `"hidden"`: covered, and you give
   no place. Example: `"left_knee": {"guess": [812, 604]}`.
   In a long hidden run, answer the elbow or knee with a guess on a few drawings: from far away the clean-up can
   bend it to the wrong side.
   Put `"range": [F, F]` (the sheet's start and end) in the answers file: `--check` then names answers outside it,
   drawings left out, two answers for one held drawing, and frames where no skeleton is drawn (give both shoulders
   and both hips there, and it gets one).
   The answers file (`version` as the sheet printed it, `range` end not included):
   `{"version": "...", "range": [8, 12], "drawings": [{"frame": 8, "joints": {"left_wrist": [812, 604], "head": "ok"}}]}`
   Positions are the numbers written on the grid, never pixels counted on the picture. A drawing whose
   joints go far the same way, shoulders or hips with them (no trunk given: three limbs), is refused (usually that conversion fault); `"moved": "meant"` in the
   drawing only when the drawn skeleton really lies elsewhere. Not refused does not mean checked: read
   the distances `--check` says each joint moves.
6. **One call per stretch**, all its drawings together: each call applies every correction again and may wait,
   and a call per drawing judges borders that are not borders yet. First
   `rigctl correct JOB answers.json --check` (nothing saved), fix what it shows, then
   `rigctl correct JOB answers.json`.
7. **Look again.** Run the sheet again (`--overview` is enough and cheaper) and compare with what you saw first. Then open every pair of frames the
   advice names: both ends of the stretch (always listed), hidden or guessed limbs that travel, possible
   left/right mix-ups, and the pairs that move most inside. A fast move can be real: judge it from the picture,
   and change only what the picture contradicts. A clean report is not a pass; it cannot see a point that sits
   in the wrong place and moves smoothly. `rigctl jumps JOB --start F --end F` prints it again.

A person's correction wins: never replace one unless they asked. `correct --undo --version V` takes back a call.
