# clip2rig: open-source video to rig and motion capture for Blender

**Rig a whole film, cuts included: every person keeps one rig, every guess shows.**

[![CI](https://github.com/LuuHung247/clip2rig/actions/workflows/ci.yml/badge.svg)](https://github.com/LuuHung247/clip2rig/actions/workflows/ci.yml)
[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue.svg)](LICENSE)

![Left: a film of six shots. Right: its rigs. Ann is yellow, Ben green and Robo blue in every shot, guesses are dashed.](docs/media/demo.gif)

*Output of the tool without FAB, nothing corrected by hand. Left: a film we rendered. Right: its rigs, dashed where guessed. It missed Ann on 10 frames while Ben hides her, and Robo on 3.*

[Tiếng Việt](README.vi.md) · [How it works](docs/METHOD.md) · [For agents](AGENTS.md) · [Compared with other tools](docs/COMPARE.md)

## What is new

**1. People survive the cuts.** A film goes in whole and comes out as one scene. Above, Robo is gone in shots 2 and 3 and comes back in shot 4 on
the same rig. On films new to the tool the agent got 115 of 117 pairs of person and shot right; both misses were people who look alike.

![The last frame of shot 2 and the next frame, seen from another side. Ann and Ben keep their rigs.](docs/media/cut.jpg)

**2. It knows what it guessed.** Every joint on every frame is marked measured, inferred or missing: in the file, dashed on the
picture, and as a keyed bone property in Blender. A check compares rig and film before you do. An export that does not read back to within 1 pixel (at 1080 lines) is refused.

![Ben's right forearm and Ann's left one are out of sight. Their rigs show them dashed.](docs/media/guess.jpg)

**3. Your agent decides, the models look.** Claude Code or Codex gets a few contact sheets with numbered people and answers short questions.
It never watches frames. On a boxing film of 82 shots the models alone left 40 [without a rig](docs/METHOD.md#what-still-fails).
After the agent pointed at the fighters, none.

**4. The film's camera comes along.** Pan, tilt and zoom of each shot are solved with the people masked out. One Blender file holds every
person, every shot and the camera; in Blender 5.2 the joints we compared were within 0.01 pixels.

**5. Then walk around it.** With FAB, one command puts everybody, the floor and the film's camera into one 3D scene in metres, so you can set
a new camera angle. The 11 seconds above took 3 to 8 minutes. It lists the frames it had to guess; depth is its weak side ([errors](docs/METHOD.md#9-3d)).

![One frame of shot 4. Left the film, middle the 3D rigs through the film's camera, right the same moment from the side with the film's camera in view.](docs/media/solid.jpg)

*Nothing corrected by hand. Bones, grid and camera are drawn thicker than Blender shows them.*

Following people and reading joints is the work of other people's models, [SAM 2, RTMPose, FAB and more](#credits). What is ours is
everything between them and a file you can use.

## A session

You say: *"Rig Ann, Ben and the robot in cuts.mp4 and give me the files for Blender."* This is the run behind the film above: 11 seconds,
six shots, three people (`rigctl` is `python3 tools/rigctl.py`).

```text
$ rigctl upload cuts.mp4 --name three-people         a job after 3 s, all 5 cuts found
$ rigctl candidates JOB 0                            one picture, people numbered: 0 is Ann, 2 is Ben, 1 is Robo
$ rigctl declare JOB Ann=0:0 Ben=0:2 Robo=0:1 --name three-people
$ rigctl point SCENE --out point                     a picture per shot: where is Ann, where is Ben, where is Robo?
$ rigctl point-answer SCENE point/answers.json       18 answers, 3 of them "not here"
$ rigctl point-check SCENE --out check               2 pages with the answers drawn in: is every box on the right body?
$ rigctl point-checked SCENE check/checked.json      yes. Following, joints and checks: 281 s
$ rigctl camera JOB                                  2.5 min: 5 of 6 shots solved; the last is held and marked
$ rigctl quality SCENE --scene                       verdict LOOK: 5 doubts, a picture for each
$ rigctl motion-export SCENE --scene --format blender --out three-people.py        three-people.py.quality.json says LOOK too
```

Let a fresh agent read the check pages; here the same one did. "Unsure" is an answer too: that question goes to you.

## Start

You need Linux, an NVIDIA card with 4 GB, [Docker with the NVIDIA container toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
and about 25 GB of free disk.

```bash
git clone https://github.com/LuuHung247/clip2rig && cd clip2rig
RIG_UID=$(id -u) RIG_GID=$(id -g) docker compose -f compose.yaml -f compose.gpu.yaml up -d --build --wait
docker exec clip2rig-api-1 sh tools/camera_setup.sh    # camera models, about 1 GB, once
```

**With an agent.** Install the skill and the MCP server, then say what you want, as above:

```bash
claude plugin marketplace add LuuHung247/clip2rig && claude plugin install clip2rig@clip2rig      # Claude Code
codex plugin marketplace add LuuHung247/clip2rig && codex plugin add clip2rig@clip2rig            # Codex
```

**By hand.** `rigctl.py` needs only Python 3, and there is a web page at <http://127.0.0.1:5173>. A film of one shot takes four commands:
`upload dance.mp4`, `candidates JOB` (a picture, people numbered, and its frame F), `build JOB Ann=F:1 Ben=F:0`, `motion-export SCENE --scene --format all --out out/dance`.

## What you get

| File | What is in it |
|---|---|
| Blender script (`.py`) | One armature per person, the camera, a marker per shot. Flat, as seen through the film's camera |
| `.glb` | The same people and camera for other 3D tools |
| `motion.json` | Every joint on every frame with its mark, the camera, the cuts ([format](docs/interchange/FORMAT.md)) |
| `.bvh`, Spine, After Effects, Moho, `.csv` | The same flat motion for 2D and cut-out animation. The camera alone also for Nuke |
| 3D, `rigctl blender3d` | [One Blender script](docs/motion3d/README.md) with everybody, the travelling camera and the floor in metres, to look at from any side. Also a BVH per person. Needs FAB |

## Results

Share of frames that need no fix by hand, judged blind, frame by frame, by a second AI agent.

| | Film | Frames right |
|---|---|---|
| **Good** | One person walking, camera circles around | 288 of 288 |
| | Three dancers, seen in full | 98.6 % |
| | Two boxers sparring, with cuts | 96 % and 99 % |
| | Parkour | about 94 % |
| **Needs repair** | Two dancers who hold each other and turn | 82 % and 84 % |
| | Staged fight of three, many cuts | 70 to 86 % |
| | 3D cartoon, five people close together | 68 %, one of them 28 % |
| **Do not try** | Breakdance on the floor, spins | 53 % |
| | Hand-drawn sword fight | 35 % |

On a laptop card with 4 GB: 9 to 12 seconds of work per second of film and person. [How we measure](docs/METHOD.md#how-we-judge).

### What it costs an agent

| Film | Asked for | New context | Written | Pictures | Minutes | What came out |
|---|---|---|---|---|---|---|
| 9.3 s, two boxers, 4 shots | flat rig | about 116 k tokens | 18 k | 20 | about 10 | Files, verdict FAIL: on about 8 frames one skeleton sits on the other boxer |
| 11 s, three people, 6 shots | flat rig | about 81 k | | | about 20, 7 of them tracking | Files, verdict FAIL: the last shot has no measured camera (it has since), and for a few frames somebody is hidden behind another |
| the same run to its end | flat rig and 3D | 111 k | 27 k | 41 | 37 | The same, with a 3D BVH per person |

Each time a new agent got only this repository and the film; "new context" is everything it read, its own program's start included. Two films and
one model, the second film with messages we had already shortened after the first; the server was busy with other work, so the minutes are upper bounds.

## Limits

- **Look-alikes.** With people who look the same, 2 of 18 picks were wrong, and in a later set only 1 of 4 films passed.
- **3D is weak.** Joints are 6 to 12 cm off, people drift 8 to 32 cm in depth, and somebody cut off by the frame can be tipped over ([errors](docs/METHOD.md#9-3d)).
- **Skeletons, not characters.** No fingers, no faces, and the motion is not put on a character for you.
- **The results used FAB** and mostly films we also built with. Expect less on yours, and less again without FAB; we have not measured how much.
- Wrestling, black shapes against light and close-ups of parts of a body fail ([what still fails](docs/METHOD.md#what-still-fails)).
- Tested on one machine: Linux, one 4 GB card. Without a card it runs, slower, with simpler following and 2D camera moves only.
- The server is for your own machine: it has no login. Videos may be up to 512 MB, and you need the right to use them.

Another tool may suit you better, above all for one person in one shot or a finished character: [an honest comparison](docs/COMPARE.md).

## Licences

Our code is [Apache-2.0](LICENSE). No model weights are in this repository. **FAB is optional and its weights are for research and
non-commercial use only**; you [download them yourself](docs/fab.md). Without FAB you get everything above except the 3D.
Who made what, and what you may sell: [THIRD_PARTY.md](THIRD_PARTY.md).

## Credits

[SAM 2](https://github.com/facebookresearch/sam2), [RTMPose](https://github.com/open-mmlab/mmpose), [FAB](https://github.com/noahcao/FAB),
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), [GeoCalib](https://github.com/cvg/GeoCalib), [TransNetV2](https://github.com/soCzech/TransNetV2),
[DISK](https://github.com/cvlab-epfl/disk), [LightGlue](https://github.com/cvg/LightGlue), [LocoTrack](https://github.com/cvlab-kaist/locotrack),
[MediaPipe](https://github.com/google-ai-edge/mediapipe), [DAM4SAM](https://github.com/jovanavidenovic/DAM4SAM). In the demo: Rain Rig (CC) and
Security Bot Rig (CC-BY) Blender Foundation | [studio.blender.org](https://studio.blender.org), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); Adventurer by [Quaternius](https://quaternius.com), CC0;
motion from the [CMU Graphics Lab Motion Capture Database](http://mocap.cs.cmu.edu). To help: [CONTRIBUTING.md](CONTRIBUTING.md). To cite: [CITATION.cff](CITATION.cff).
