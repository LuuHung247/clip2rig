# What we tried and dropped

For people who build similar tools. Each entry: the idea, what we measured, why it is not in clip2rig.

How to read it. These are our clips (dance, fights, parkour, games, cartoons), one laptop (RTX 3050 Ti, 4 GB) and December 2026.
Many samples are small. Judges were AI agents who did not know which version they saw, unless we say otherwise. So an entry says "it
did not help here", not "it cannot work". For most of them we wrote down what counts as better before we measured.

On films with marked joints, "right" means within a quarter of the torso length of the mark. Elsewhere somebody looked. How the tool
works today: [METHOD.md](METHOD.md).

## Reading joints

**Read with FAB only where RTMPose fails.** Cheaper, but 57 % of 75 frames right against 69 % when FAB reads every frame. It also
loses which way the body faces: 313 frames with a direction became 21 on one clip.

**Use the big model that FAB was distilled from.** On 75 frames of each of two films: 80 % against 77 %, and 77 % against 76 %. That is
within the error, and the frames that stay wrong are the same.

**A model that knows how people move over time (FlowHMR).** On game footage it repaired 6 of 17 wrong frames and spoiled 0 of 10 right ones. On a
stylised cartoon it repaired 1 of 18 and spoiled 3 of 10: drawn timing is not human timing. About five times the time of FAB.

**PMPose as the reader.** 105 hard pictures, blind: 66 good, against 78 for FAB and 51 for RTMPose-l.

**Read 30 frames a second of a 60-frame film and fill in the rest.** 71 % right against 76 %. Poses change in the frames between.

**Replace a wrong frame by what lies between its neighbours.** 0 of 35 wrong frames saved. Wrong frames come in long runs, so the
neighbours are wrong as well. Swapping left and right at knee and ankle saved none either: by then the hips are wrong.

**More contrast, or a rotated picture.** Contrast: 2 of 150 hard frames gained, and 5 of 50 good ones lost. Four rotations: 8 of 47 hard frames
passed the score, but enlarged, several of them had the limbs in the wrong place.

**A steadier second reader (RTMPose-l Human-Art) leads, FAB votes.** A drawn sword fight went from 43 % to 55 % right. On parkour
the same change raised jerk from .095 to .111 torso lengths. Our rule allowed no more jerk, and we did not want a switch for "drawn or real".

**Pick the best reader per limb with a path over time.** Picking by hand would gain 17 to 34 points over FAB on drawn films. The automatic
path gained 6.3 on one of them and 2.6 on the other (95 % interval -3.0 to +6.8), where it lost to the best single reader by 12. Image motion, bone length and agreement between readers could
not tell right from wrong: on two of four films they were close to chance.

**The same with a state "not readable here".** On single marked pictures it looked better. In 18 pairs of films, blind: 4 better, 8 worse, 6 equal.
It invented limbs where the body was cut off, and jumped between inventions.

**Read a covered person again with everybody else painted black.** Of 27 people who could be seen it read 20 instead of 9. Of 48 who could *not* be
seen it "read" 22 instead of 6. The model puts a whole body into whatever is left, and nothing tells the two groups apart.
FAB's code has an input for a mask, but its checkpoint was trained without it: using it moved the joints by .009 torso lengths.

**FAB as a TensorRT engine.** 70 ms a frame instead of 159. On one drawn clip the tiny differences flipped left and right on 23 frames.
Two other clips agreed. It is there, switched off.

**FAB compiled with `torch.compile`.** As accurate, and the fastest per frame (92 ms, against 118 with a recorded CUDA graph). But it compiles for 45 s
each time the reader is made: over 600 frames 110 s against 75. At 3000 frames it is only 8 % faster.

## Guesses and doubt

**Hide limbs that nobody could read.** Films with and without, blind: showing the guess won 12, hiding won 0, 2 even, 4 undecided. Limbs that vanish and
come back look broken. Now a guess is always drawn, and marked.

**Hide a guessed figure that covers another person.** In 17 scenes it acted in one film only, on 20 frames, and took away a usable figure in 6 of them.

**Mark unusable frames automatically.** 3130 person-frames judged by eye, 3081 rules of one or two signals. Wanted: catch 60 % and mark at most 8 % of the
good ones. Chosen on six clips and tested on the seventh: 42 % caught, 19 % of the good ones marked.

**Mark them by jitter.** Frames called good had 73 % of the joints right, frames called bad still 50 %. Only 25 % of the right joints were kept:
fast real movement looks the same as an error.

**Let an agent mark them, from the picture alone.** Hard poses called "do not trust": 33 % of joints right there against 56 % elsewhere, where we had asked for 25 and 70.
On ordinary people it was the wrong way round.

**Sort doubtful frames by a cleverer score.** Average precision .293, against .297 for counting the reasons we already list.

**Point the forearm or shin at the read hand or foot when elbow or knee is missing.** The end came closer to its reading (.27 to .09 torso lengths) and jumps fell
from 101 to 6. The pictures were not better: where the middle joint is missing, the reading of the end is often wrong too. Closer to the reading is not closer to
the picture.

## Agents that pose by hand

**An agent corrects whole stretches.** A capoeira film: 9 stretches better, 0 worse, good frames 110 to 135 of 174. A breakdance film: 1 better, 2 worse,
15 equal, 91 to 88 of 192. It had to help both. Now an agent poses only on request, or for a limb that is plainly visible and missing.

**One hand-made pose per shot, carried on by point tracking.** Of 36 variants we chose one on separate clips. In hard fights it had 53 % of joints right against
40 % today, but we had asked for 75.
Ordinary people got worse, 56 against 66 %. Points slide off when a limb turns.

## Smoothing and bones

**An L1 trend filter instead of One Euro.** It kept 0.3 to 3.5 points more joints right on four films. In 17 stretches, blind, the old filter shook less in
11, the new in 0; feet slid less in 6 against 1. Variants with weights, or a mix of both filters, either shook more on four or five of five films or lost the gain.
Our first measure of jitter hid this. It looked at joints that stand still; the eye sees *slow* joints and feet.

**Solve the whole skeleton at once against all readings.** The numbers came closer to the readings. The films did not: 8 better, 16 worse, 17 equal,
and after a second round 10 better, 11 worse, 10 equal. It took 53 s instead of 3 for 6000 frames.

## Following people

**A tracker with a memory of distractors (DAM4SAM).** 176 pairs of frames from fighting games: 18 better, 16 worse, 129 equal, 13 both wrong. 1.7 times slower.

**Tell the tracker where the opponent is.** By hand, on both fighters: 6 better, 9 worse, 74 equal, 11 both wrong, 1.65 times slower. Automatically, from
the marks of the other person: 0 looks better, 71 worse. One first outline that differed by 4 % lost the man.

**SAM 2.1 small instead of tiny.** 571 of 591 boxes right instead of 563, at 4 % more time. But where the two differed strongly on films without
marks, 36 pictures of two or three moments, tiny was better in 30 and small in none.

**Find figures by a word (SAM 3.1).** Ordinary people 64 of 66, better than YOLOX with 58. Unusual figures 58 of 88, with nearly one false find per picture,
and no threshold gave both. And a word cannot say *which* of two similar people.

**Group people by looks, then ask once per group.** Six kinds of features, five films: 138 to 175 questions plus 90 to 140 corrections. Asking directly needs
at least 135 answers.

**Clean tracks automatically.** Rules that throw out junk were right in 24 to 59 % of cases, and found 1 of 13 places where a track changed person. An
agent who points at each person, shot by shot, replaced this.

**When two automatic marks claim one body, hide it from one.** One member of a three-person fight lost 368 frames, correct ones among them. Now it is a question.

**A guard that prefers a second reading at the edge of the picture.** 24 better, 13 worse in 51 pairs, but on one fighter 4 against 10. Narrowed to leave out such cases: 5 against 4 in 15 pairs.

**Head size from the outline.** Five designs. On 104 marks nobody had tuned on, 38 were more than 1.3 times off, against 28 for the simple rule. Dark hair and hats are
missing from the mask, and no rule can measure what is not there. Now an agent or a person says the size once.

## Camera

**A stricter statistical choice between flat, turning and travelling camera.** On made-up cases as good as the old choice, 23 of 26 both. On real clips, blind,
its change from flat to travelling was better twice, from travelling to turning worse twice. In the next round it won 1 pair and lost 2. Its long-range
test points came nearly all from the first frames of a shot.

**Accept a travelling camera only when it explains the picture everywhere.** Did not repair the case it was made for, and broke two that were right.

## What we learned about measuring

- **Compare in pairs, not by score.** Two versions scored one after the other: 20 of 22 frames that changed from right to wrong or back had skeletons less than 2
  pixels apart. The judge had changed, not the rig.
- **Marks and films disagree.** Several ideas put more joints in the right place on single frames and made worse films.
- **The same code gives different rigs.** Two runs of one version agreed within 1 pixel on only 65 to 70 % of the frames. Measure that first.
- **A clip that inspired a rule proves nothing about it.** Most entries here looked good on theirs.
- **Automatic guesses about who somebody is cost more than a question.** No rule we wrote was as good as one picture and one answer.
