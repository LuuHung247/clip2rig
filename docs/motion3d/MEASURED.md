# Where the numbers of the one-shot fit come from

The fit (`onefit.py`, `evidence.py`, `sway.py`) weighs every piece of evidence by how far such evidence usually is
from the truth. Most of those numbers were measured on five short films whose 3D is known (seven people: walking, a
jump, boxing under a moving camera, two pairs who touch). They are rounded, one set serves every film, and none was
chosen for how a film came out. Seven people are few: read "measured" as "right to a factor of about 1.5".

Scripts and what they printed on 28 December 2026 are kept, outside the repository, in
`.runtime/camera-runs/agents/one-fit/`: `measured.py` (`measured.log`), `geoc.py` (`geoc.log`), `geoc_table.py`
(`geoc-table.log`) and `cover.py` (`cover.log`).

## Measured

| evidence | how far off | constant |
|---|---|---|
| size the reader gives an adult | -7 to +3 % | `SIZE` .05 |
| distance during a shot, size and lens left out | .7 to 2.1 %; its two readings of it (its own, and the one that fits the picture points) part by as much | `DEPTH` .005 is only the least; `pin.LOOSE` .02 |
| how long one such error lasts | .07 to .13 s to either side | `sway.WRONG_FOR` .2 s |
| true over read length of a step towards the camera | 1.21 (1.06 to 1.44 by person) | `FLAT` 1.25, `FLAT_SPREAD` .25 |
| step of a foot across the line of sight | 1.6 to 6.6 cm | `FOOT` 3 cm, heavy tail |
| the same along it, flattening left out | 2.8 to 12.8 cm | `pin.BODY` 5 cm, heavy tail |
| true speed of a slow foot over the one the film shows | .7 to 3.2, middle 1.4 | `SHOWN` 1.5 |
| height of a resting foot | off by -9 to +4 cm for a person, 1.3 to 6 cm within one | `FOOT` 3 cm, heavy tail |
| up from the picture (GeoCalib) | by its confidence, below | `SEEN_UP` 1 degree |
| view angle from the picture (GeoCalib) | 7 % plain, 19 % with zoomed, rolled and dark copies | `SEEN_VIEW` .17 |
| line from the feet to the middle of the body, against up | .7 to 5.7 degrees over a clip | `LEAN` 5 degrees |
| how hard hips are pushed sideways | 60 to 350 cm/s² rms, 630 at the 95th percentile | `sway.PUSH` 330 cm/s²: three of them are 1 g, where friction ends. In the fit it is only the prior, worth half a second: `Shot._push` takes what the person's own steps across the picture show |

**GeoCalib's vertical is worth what its `confidence` says.** 186 pictures with known 3D (plain, zoomed, rolled 15 and 30
degrees, pitched, dark, blurred):

| confidence of such a picture | pictures | up off by: middle | 90 % within | worst |
|---|---|---|---|---|
| .25 and over | 106 | .9 | 2.0 | 3.2 |
| under .25 | 18 | 1.9 | 3.2 | 3.9 |
| 0 | 62 | 1.4 | 7.8 | 15.5: one in ten is over 10, all of them blurred |

So from .25 on it is evidence that is hardly ever far wrong (`HARDLY`). Below, and where the job has no reading, it is
fitted twice, as right and as wrong (`DOUBTED`: one chance in five, twice what was counted, as films differ from these;
then `WRONG_UP`, 10 degrees), and the stated error spans both answers. `up` [0, 1, 0] at confidence 0 is what is written
when nothing was read, and gets no weight.

## From physics or by judgement

| constant | why |
|---|---|
| `VIEW`, `VIEW_SPREAD` | vertical angles of 25 to 62 degrees within two standard deviations: the usual lenses |
| `FLOOR_UNDER`, `FLOOR_SPREAD` | a camera held by a person, on a crane, or below the floor of a stage: nearly nothing is said |
| `HARDLY`, `SELDOM`, `AT_TIMES` | degrees of freedom: five where nothing far off was seen, three where evidence is only noisy; one where it can be about something else (a foot that does not rest, the lean of a body) |
| `STEP`, `LEVEL` | from one level people stand on to the next is a stair or a chair, seldom a stage. Everybody shares one floor exactly; each further level has to gain `LEVEL`, the log of `STEP` over `FOOT`, and the log of the ways to place its steps in time |
| `ANYBODY`, `LASTS` | a body's lowest joint is within a step's lift of the floor; one height is one piece of evidence a second, not one a frame |
| `PLANE` | a plane through noisy scene points is good to some 8 % of its distance; a heavy tail, as it can be a table |
| `SOLVED_VIEW`, `TIED` | a solve that explains the background is surer than one picture; the turns it found hold with its own lens only |
| `LEVEL_UP`, `BALANCE` | most cameras are held level, and a body leans while it moves: both only speak where nothing else does |
| `PATH_UNIT`, `UNIT_SPREAD` | a unit of a solve's path is of the order of its subject's distance: a factor of four either way. The size of the solve's subject said no more: without it six real clips changed by 0 to 7 % |
| `world.UNKNOWN_UNIT` | a path followed at less than twice or more than half its length is nearer the truth than a camera held still |
| `world.LOWEST`, `ENOUGH` | only for a shot nobody was read in; only for a word in the file |
| `sway.PUSH_FOR` | a push lasts about as long as a foot takes to load |
| `fit.ALONG`, `FREE`, `SETTLED`, `UNSURE` | a pose fitted to picture points alone hardly shows its distance: held loosely, more so with one reading beside it, and not moved again once `sway.calm` has set it |

## Are the stated errors right?

`cover.py`: 300 random scenes (one to three people, some on a stage; walking or standing; a held or travelling camera; three
in four with a vertical from the picture), each piece of evidence erring as it is said to. Of 1945 values 73 % are within
one stated error and 94 % within two. `tests/test_motion3d_onefit.py` holds 40 such scenes to that. A value outside two can be
far outside, mostly where only bodies and a level camera say which way is up, or a doubted vertical is wrong by 10 to 20
degrees. A person of 60 % size alone in the picture is an adult further off: nothing in the evidence shows that. Two people
of whom one is a child or stands on something are told apart where the feet can; else `doubts` says so.

An even staircase that crosses the picture and a slope look alike but for the vertical: with a confident one the stairs are
found, step by step.
