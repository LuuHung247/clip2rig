# Reusing a camera move on other animation

`camera.json` is the standard: one entry per shot, independent of any tool. A move is adjusted there
(`clip2rig/camera/reuse.py`) and only then written for a tool, so every format gets the same result.

| Want | Command |
|---|---|
| Put shot 3 into an animation you have, from Moho frame 100 | `python -m tools.camera apply camera.json mine.moho --shot 3 --at 100` |
| The same move for another tool | `python -m tools.camera export camera.json --shot 3 --format blender --fps 24` |
| Web | section "Camera", form "Use shot N on your own animation" |
| API | `POST /api/videos/<job>/camera/apply`, multipart: `file`, `shot`, `at`, `frames`, `strength`, `mirror` |

Shots count from 0 in the CLI and API, from 1 on the page. Options:

- `frames`: new length. Without it the move keeps its seconds at the target frame rate.
- `strength`: 0.5 is half the move, 2 is twice. Steps are scaled in the camera's own axes, so half an orbit
  is a shorter orbit around the same subject.
- `mirror`: left and right swapped.

In a `.moho` file only the camera channels change, and only in the frames of the move. The result is a copy; the
source is never written. The first frame keeps the framing the project has there.
A shot may start with frames whose camera was not measured: nothing says how the camera moved in them, so the move holds
the project's camera until the first measured frame and starts from there (those frames are "held", and the warning
names them). Unmeasured frames later in the shot move as solved. With no measured frame at all the move is as solved,
from the project's camera. Exports of the shot itself are not changed by this.

2D moves keep the project's lens;
turning and travelling moves bring the video's lens, moved back or forward to hold that framing.
After the move the camera holds until the project's next camera key.

Not verified in a real Moho 14: see MOHO.md for what the camera conventions rest on.
