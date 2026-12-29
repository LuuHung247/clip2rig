# `<name>-camera.json` and the BVH files

World: centimetres, Y up, the floor near y = 0, shared by the camera and every person. Frame numbers count from
0 of the written clip; a range `[a, b]` includes both ends. `notes` in the file repeats the meaning in words.

## Top level

| field | meaning |
|---|---|
| `version` | `film` (true to the picture) or `stage` (true to the floor) |
| `fps`, `width`, `height`, `unit` | of the job's video; unit is `cm` |
| `frames[]` | film camera per frame: `position`, `target`, `up`, `fovY` (degrees) |
| `persons[]` | one entry per written person, below |
| `missingPersons[]` | asked for but not written: `person`, `job`, `why` |
| `sharedBody[]` | two persons read on one body: `range`, `owner`, `other`, `told` (how it was told apart; null = a steady guess) |
| `options` | `clean`, `camera` as written |
| `cameraSolve` | what the jobs' camera solve (`camera.json`) had for these frames: `solved`; `noFile` (no job has one: the solve failed or the job was deleted); `noSolvedFrame` (there is one, without a 3D camera for any frame here: planar or failed shots). Other than `solved`: the camera is held, not judged against a solve, and `notes` says so. With `noFile` cuts are not known either |
| `camera[]` | `range`, `source`: measured, filled between measured frames, or held |
| `cameraChoice[]` | per shot, below |
| `floor.shots[]` | `range`, `upFrom` (what weighed most in which way is up), `levelFrom` (whether feet the film shows at rest set the floor's height), `lookDownDeg`, `sizes` (whether people were sized against each other), `levelsCm` (other levels people stand on, over the floor; empty: all share it exactly), `sources`, `degreesApart` (how far each source of up is from the one used), `settled` (false: the fit did not come to an end, `unsure` is null and no frame of the shot is usable), `doubts` (in words, printed as warnings too: somebody was read in few frames; a size and a step cannot be told apart), `unsure`, below |
| `floor.persons` | per person `sizeFactor`, `restingFrames` |
| `stage` | only in the stage version, below |

## `floor.shots[].unsure`

One standard deviation each, from the fit of the shot. It covers what the evidence scatters and how much the reader
flattens steps towards the camera, and widens where another answer is nearly as likely. About 2 of 3 values are within
one and 19 of 20 within two ([MEASURED.md](MEASURED.md)). It does not cover a sloping floor, or a person far from an adult's
size whom nothing in the film gives away. Where a vertical GeoCalib is not confident of is all there is, and it is wrong by
10 to 20 degrees, the error can be four times `upDeg`. null where the fit did not come to an end.

| field | meaning |
|---|---|
| `fovY`, `upDeg` | the camera's vertical view angle and the vertical, degrees |
| `floorCm` | height of the camera over the floor, the lowest level somebody stands on |
| `size` | per person read in the shot, share of the size (`sizeFactor`) |
| `depthCm` | per person, how far the distance may wander during the shot. Size and view angle move it as a whole and are left out. A frame without a reading counts with a tenth of the distance |

## `persons[].verdict[]`

Per person and shot, in both versions (the stage file repeats its list as `stage.persons.<P>.verdict`).

| field | meaning |
|---|---|
| `range` | the shot |
| `usable` | false: do not load this person's motion of this version in this shot |
| `why` | what is wrong with the shot as a whole, when `usable` is false |
| `badFrames[]` | `[a, b]` ranges of posed frames that are known to be wrong |
| `bad[]` | the same frames by reason: `range`, `why` |

**A reader must honour `badFrames`.** `usable: true` alone does not mean the frames are right. And no mark does
not mean a frame was looked at: these are tests that miss things (a limb a little off, a flailing trunk, blurred
frames where the job's own joints are wrong too).

The frames to take, per person:

```python
def good_ranges(person):
    """[[a, b]] of the frames of a persons[] entry that have a pose nothing speaks against."""
    holes = [r for r in person["absent"]] + [gap["range"] for gap in person["needsPose"]]
    found = []
    for shot in person["verdict"]:
        if not shot["usable"]:
            continue
        start, end = shot["range"]
        for a, b in sorted(holes + shot["badFrames"]):
            if a > end or b < start:
                continue
            if a > start:
                found.append([start, a - 1])
            start = max(start, b + 1)
        if start <= end:
            found.append([start, end])
    return found
```

On the other frames: pose them by hand, hide the person, or, in the stage file, take the film version if its
frames are good there.

### `why` of `bad[]` (single frames)

- `the hips jump`: further off the line between the frames a thirtieth of a second before and after than 8 cm
  (at 24 frames a second, 12.5 cm between neighbours), with the short guessed run the jump borders;
- `a joint moves faster than in the film version` (stage only): by more than 8 cm per thirtieth of a second;
- `the legs change sides and back` within a quarter second;
- `the job has the legs the other way round`;
- `<limb> off the job's joints`: a knee, ankle, elbow or wrist more than half a torso length from where the job's
  tracker is sure of it;
- `a guessed frame or two beside frames without a pose`: nothing to hold them against.

### `why` of the shot (`usable: false`)

- the person has no pose in the shot;
- more than half of the posed frames are bad: patching them would be making the shot up;
- stage only: a stand on something of unknown height; moved more than 20 cm on less than a second of standing
  frames; in the picture more than half a torso length off the film version (95th percentile of the shot's
  joints); parted more than 20 cm in height from a person whom they touch. **Take the film version there**
  (`<name>-camera.json` and its BVHs), and honour its `badFrames`.

## `persons[].unseen[]`

`part` (`leftLeg`, `rightLeg`, `legs`), `range`: the job sees neither knee nor ankle there, so those legs are a
guess of the reading or the fit. Guessed, not known to be wrong: fine for a shot that does not show them.

## `persons[]`

| field | meaning |
|---|---|
| `file`, `person`, `job` | BVH file, `P1`.., the job it came from |
| `read` | a 3D reading of this person (one whose hips are more than a quarter torso from the job's is not taken: the frame is fitted) |
| `fitted` | pose fitted to the joints still seen; `support` = how many, per frame; `blendedLimbs` = per part, frames where a joint that places it was not seen, so it is partly or wholly a blend (`head` on every fitted frame: it has no joint of its own) |
| `interpolated` | very short dropout, blended |
| `needsPose[]` | unknown, the BVH holds a placeholder: `range`, `keyFrames` to pose by hand, `why` |
| `absent` | out of the picture: hide them |
| `legsSwappedBack` | the reading had left and right exchanged |
| `resting` | per foot and ball, frames the film shows it still on the ground; held on one spot |
| `restingByReading` | held, but only the body's own reading says it rests (the picture under it could not be followed) |
| `restingGuessed` | held although the film shows nothing there (short, between two shown rests) |
| `status` | `notRead`, `guessed`, `doubtful` frames of the job and the reading |

## `cameraChoice[]`

`shot`, `range`, `solveKind`, `solveConfidence`, `chosen` (`held`, `solved` = turns and zooms, `travelling`),
`verdict` (why), `backgroundOffPx` (how far off each candidate leaves the background after half a second, pixels
of a 1080-line picture), `turned` (only when `travelling`: whether its turns also hold without the path).

`travel` (where the camera could travel):

| field | meaning |
|---|---|
| `cmPerUnit` | the scale used: centimetres per unit of the camera solve's path |
| `standardError` | of the scale, in the same unit. When the scale could as well be twice as large or half, the camera is held; null when the fit did not come to an end |
| `how` | where the scale comes from, or why the camera was held instead |
| `byFloor` | scale that puts the floor under the solve's scene points where the feet are; null without such a floor |
| `cm` | longest distance the camera gets from where the shot began |

## `stage.persons.<P>`

| field | meaning |
|---|---|
| `movedFromFilmTorso` | distance in the picture from the film version's joints, torso lengths: `median`, `p95`, `max` |
| `liftCm` | per shot: median, lowest, highest change of the body's height |
| `standFrames` | frames of the stands that were used; few means little to go by |
| `levels[]` | stands higher than the floor: `range`, `heightCm`, `known` |
| `stands[]` | every stand: `range`, `heightCm` (where the film version has it, from its floor), `done`: `lowered to the floor`, `raised to the floor`, `kept on something higher`, or `height unknown: moved with the stands around it` (too short to say how high: its correction is interpolated from the stands before and after) |
| `verdict[]` | per shot: `range`, `usable`, `why`. See below |
| `stands[].endsCm` | where the stand is after the change; a short one can stop short of the floor and then says `moved towards the floor, not onto it` |

### `verdict`: which version to load

`usable: true`: the stage version of this person in this shot may be used. `usable: false`: **take the film
version there** (`<name>-camera.json` and its BVHs); `why` is one or more of:

- a stand on something of unknown height;
- the person has no pose in the shot;
- the hips jump: more than 8 cm off the line between the frame before and after (frames named);
- a joint moves over 8 cm in one frame more than in the film version (frames named);
- moved more than 20 cm on less than a second of standing frames;
- in the picture more than half a torso length off the film version (95th percentile of the shot's joints);
- parted more than 20 cm in height from a person whom they touch (the one the correction moved more is named).

`usable: true` means none of these was found, not that the shot was looked at.

## BVH

Channels are `Xposition Yposition Zposition Zrotation Xrotation Yrotation` on the root and
`Zrotation Xrotation Yrotation` on every other joint, always in that order.

A frame whose reading is not numbers (NaN, infinite) counts as not read, and `write` says which.

One per person, frame time 1/fps, root position and joint rotations, one skeleton with constant bone lengths per
person. In the stage version the root's height differs, and knees or elbows are bent where a foot or hand would
have been under the floor.
