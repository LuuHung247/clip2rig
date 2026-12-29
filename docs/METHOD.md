# How clip2rig works, and what we learned

Each step below says what it does, why it is there and what we measured. Then comes what we tried and dropped, which may
save you weeks. Then how we judge quality, and what still fails.

About the numbers. They come from one machine (laptop, RTX 3050 Ti, 4 GB) in December 2026. "Judged by eye" means: an AI
agent looked at every frame or at a fixed random sample, and in blind tests did not know which version it saw. No panel of
people has checked them. Clips are named by what happens in them. Most were used while building the tool; where a clip
was new to the tool we say so. `<!-- check -->` in the source marks a number that current work may still change.

## The idea

1. **Good models do the repeated work, an agent makes the few decisions.** Following a person and reading joints is work for a
   model. "Is this the same person after the cut?" is a question that a program with thresholds gets wrong and that anybody who
   looks can answer.
2. **Ask, do not guess.** When the tool is not sure who somebody is, it asks with a picture. It ranks candidates and never
   hides one.
3. **Never hide a guess.** Every joint is `measured`, `inferred` or `missing`, and exports carry that as far as the format can.
4. **Fix the step, not the clip.** No rule names a clip, and no result is patched by hand.

## The steps

### 1. Prepare the video

FFmpeg makes a working copy with a steady frame rate. A 24-frame film stored in a 60-frame file is only *suggested* for
conversion. An earlier version converted by itself. In a file that mixes both rates that can drop real movement, so now a
person chooses.

### 2. Find the cuts

One list of cuts serves tracking, camera, checks and exports. It comes from
[TransNetV2](https://github.com/soCzech/TransNetV2) and rules of our own, which also find blends of 2 to 16 frames.

*Measured* on edits not used for tuning, with traps such as fast swings and concert lights: recall .91, precision .93, hard cuts
30 of 31. Weak: slides, dissolves between similar pictures, flashes in games.

### 3. Follow the person

[YOLOX](https://github.com/open-mmlab/mmpose) finds people, and [SAM 2.1](https://github.com/facebookresearch/sam2) tiny carries one
person's outline through the shot. An outline, not a box: two people who overlap share a box but not an outline. Without a
CUDA card a simpler box tracker takes over.

*Why a click is not simply the box under it:* when two people share a box, starting SAM from the box took the wrong
person in 16 of 49 disputed cases. Taking SAM's largest proposal that contains the click and is not on somebody already
known: 0 of 49 (one frame per case).

### 4. Say who is who

You or your agent pick each person once. In a film with several shots the agent then points at them shot by shot on
contact sheets, and a **fresh reader** checks the boxes before anything is tracked. Doubts are asked, not applied.

*Measured* on clips new to the tool, person and shot pairs right: 115 of 117. Filmed people 34 of 34, drawn 19 of 19, 3D cartoons 46 of 46,
people who look alike 16 of 18 with 2 wrong, and in a later set only 1 of 4 such films passed. In a trial with 30
planted errors the checking step caught 28 and spoiled nothing.

### 5. Read the joints

Two readers. [RTMPose](https://github.com/open-mmlab/mmpose) (m, with x as a second look) reads every frame. If you installed
[FAB](https://github.com/noahcao/FAB), it reads every frame as well, and its joints are the ones used.

*Why on every frame and not only where RTMPose fails:* blind, on 100 random frames, 94 % right against 77 %. On the 50 frames
where the two differed most, 92 % against 48 %. (The two versions also differed in the first reader, so this is not a clean
comparison of one switch.)

*The ceiling:* on 75 random frames of each of two hard action clips, RTMPose with FAB only on failed frames had 67 % and 65 %
right; FAB everywhere had 79 % and 76 %. Choosing the better of the two on each frame would have reached only about 80 %. The rest is
curled up, smeared, black against light, or a very close shot.

### 6. Left and right, jitter, gaps

- **Left and right** are settled over a stretch, not per frame.
- **Jitter**: impossible jumps go, then a One Euro filter runs forward and backward, so it adds no delay.
- **Short gaps** are bridged. Longer ones are kept as guesses, drawn dashed or pale.

*Why guesses stay visible:* we compared films with hidden and with visible guesses, blind. Visible won 12, hidden 0, the
rest were even or undecided. Limbs that vanish and come back look worse than a marked guess, *as long as the animator knows*.

### 7. Limbs that point at the camera

On the picture an arm that points at the camera is short. If a 2D rig keeps one length per bone, the hand lands in the wrong
place. So each bone carries a length factor per frame. We first blamed the joint reader for such limbs; comparing its raw
output with the rig showed that the constant length was at fault.

### 8. The camera

Per shot, one of three answers, with a confidence: a flat move (pan, zoom, roll), a turning camera, or a full path in 3D.
People and captions are masked out. The parts: point tracks and [RAFT](https://github.com/pytorch/vision) for background motion,
[GeoCalib](https://github.com/cvg/GeoCalib) for lens and horizon, [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)
for depth, [DISK](https://github.com/cvlab-epfl/disk) with [LightGlue](https://github.com/cvg/LightGlue) to recognise a place
from another angle, and our own bundle adjustment.

*Measured* on 32 test cases with known cameras, half of them not used for tuning: direction within 5 degrees in 27. Joining
two shots of one place, from known single cameras: 7 of 7 on one dataset (TUM), 17 of 20 on another (Sintel), and no false join in 120
pairs of different places. Weak: the scale of a travelling shot. In the 15 cases where it can be judged the median error is
1.14 times, the worst 5.4 times.

Where the background shows nothing to hold on to, the camera is held and the frame is marked. It is never made up.

### 9. 3D

`rigctl blender3d` runs it. `tools/motion3d.py` takes FAB's 3D pose of each frame, puts all people and the camera into one space in centimetres, finds the
floor and holds feet that the film shows at rest. It writes one BVH per person and a camera file, twice: `film` (true to the
picture) and `stage` (true to the floor). It lists frames that must not be used (`badFrames`).

*Measured* on fourteen rendered films with known 3D (4 to 5 seconds, 18 people; nine of the films were closed to the people and
agents who wrote the fit):

| | Error |
|---|---|
| Joints, hips aligned | 6 to 12 cm |
| Drift along the camera's line of sight | 8 to 32 cm, middle 19 |
| Drift up or down | 2 to 13 cm; in the jump 28 cm |
| Distance to the camera, constant part | middle 28 cm; worst 62, 84 and 176 cm, each one person before a camera that stands still |
| Distance between two people, drift | 10 to 26 cm (4 pairs) |
| Hands or bodies that touch in the film | 10 to 29 cm apart |
| A foot that stands still slides | middle under 1 cm; 9 cm in the jump, 21 cm kneeling |
| Path of a travelling camera, true and found | 400 and 329, 257 and 246, 506 and 515, 507 and 537 cm |

One fit per shot weighs all evidence together: sizes, resting feet, the lens, the vertical, how hard a body can push itself. The file
states how sure it is of each value; about 7 of 10 true values were within one stated error ([numbers](motion3d/MEASURED.md)).

*Known faults:* somebody whose legs are outside the picture can be tipped far back (a fight, first 30 frames). A jump can be
given a second floor level that is not there. One person before a still camera can be placed more than a metre too far: size and distance
look the same. On real films the truth is unknown; there we compared by eye only.

### 10. Check, then export

Sixteen automatic checks look for a rig on the wrong person, two rigs on one body, jumps, flicker, joints that move
unlike the picture under them, people without a rig, and camera faults. The result is `PASS`, `LOOK`, `FAIL` or `UNCHECKED`. Doubts
come with a picture, for the agent or for a person.

Every export is then opened again by a reader written for that format and compared with the source. More than 1 pixel off at 1080 lines:
refused. This proves that the file says what we meant. It does not prove that Blender or Moho show it the same way.

## Tried and dropped

About thirty ideas with their numbers are in [WHAT-FAILED.md](WHAT-FAILED.md): other joint readers, smoothing filters, automatic marks for doubtful
frames, bigger trackers, agents that pose by hand, head size from the outline.

One lesson cuts across all of them. **Set the rule for success before you see the result, and do not relax it.** Several of these
ideas looked good on the clip that inspired them.

## How we judge

- **Films with known 3D.** We render short films with free characters and recorded motion, so the truth is exact. Half of them are closed: they
  judge a change and are never used to design it. Rendered people are cleaner than filmed ones, so real results can be worse.
- **Blind pairs.** Old and new version side by side, unnamed, order mixed, judged by someone who did not make them.
- **Frame by frame.** "Would an animator have to fix this frame?" for every person and frame of a finished film.
- **New clips.** A clip that helped to design a rule no longer counts as proof for it.
- **Planted faults.** Does the check find an error that we put in?

The results per clip are in the [README](../README.md#results).

## What still fails

We took one boxing clip apart: 82 shots, two fighters, hard poses, very fast cutting. <!-- check -->

- Fully automatic: 1 shot right, 24 partly, 2 wrong, 40 missing, nobody to rig in 15. After an agent pointed at the fighters: 39
  right, 25 partly, 3 wrong, none missing, 15 with nobody (scored by the agent that ran it, not blind). That took 83 pictures, 28 check pages and 45 minutes on the card.
- A later, stricter count of arms and legs by an independent judge:

| The body is | Limb joints right |
|---|---|
| standing | 85 of 112 |
| lying | 25 of 35 |
| crouching | 8 of 16 |
| in a clinch | 1 of 17 |
| only partly in the picture | 2 of 29 |
| upside down | 0 of 19 |

So: once the right person is followed, what limits the result is reading joints in rare poses. No reader we tried gets past
that, and smoothing does not help, because the reading is wrong for many frames in a row. Plan to pose such shots by hand.

## Speed

RTX 3050 Ti laptop, 4 GB. <!-- check -->

| | Time |
|---|---|
| Rig, per second of film and person, 24 to 30 frames a second | 9 to 12 s |
| Everything for two people: tracking, joints, camera, checks | 5.3 s of film: 196 s. 6 s of film: 228 and 279 s. The machine was busy with other work each time |
| FAB, one frame | about 120 ms with the recorded graph, 230 ms without |
| Loading FAB | about 11 s the first time, about 4 s after that |
| Camera alone, short clips | 64 to 207 s |

FAB needs 3.0 to 3.5 GB of card memory, so close other programs that use the card on a 4 GB machine. <!-- check -->
