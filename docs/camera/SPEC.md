# Camera extraction: spec

Goal: from **any** video (live action, 3D game, 2D cartoon, sprite game, screen recording) recover the camera of every
shot and export it for animation (Moho first, then Blender, glTF, After Effects, Nuke, CSV). A general tool: never tune
to one clip, never branch on a clip name or timestamp. It must also work with no rig job, from a bare video file.

Read first: `AGENTS.md`, `clip2rig/camera/geometry.py` (axes, units, signs), `clip2rig/camera/schema.py`
(camera.json). Those two are the contract. Do not edit them; if they are wrong or missing something, say so in your report.

## Pipeline (`clip2rig/camera/`)

1. `shots.py` split at the cuts of `clip2rig/transitions.py` (the one list of the video), mark blank shots.
2. `masks.py` hide what is not background: people and characters (detector boxes, plus the joints of every rig the job has),
   static overlays (HUD, logo, subtitles, stream borders, letterbox).
3. `tracks.py` background point tracks per shot.
4. `planar.py` 2D solve: pan, zoom, roll. Must not drift (re-anchor to keyframes), must handle motion blur,
   flat cartoon colours, repeated frames (animation on twos), parallax layers (follow the dominant one).
5. `da3.py` Depth Anything 3 wrapper; `solve3d.py` 3D solve: poses, field of view, sparse points; refined on the tracks.
6. `gravity.py` up vector and absolute angle; `describe.py` shot size, angle, movement labels.
7. `extract.py` chooses the model per shot (blank/static/planar/rotation/full3d), falls back 3D -> rotation -> planar,
   and writes `camera.json`. Reports honest quality and confidence; a bad solve is `failed` or `low`, never silently good.
8. `export/` one module per format, registry `FORMATS` in `export/__init__.py`.

## Shared interfaces

```python
# tracks.py
@dataclass
class Tracks:            # one shot; T frames, N points; source-resolution pixels
    xy: np.ndarray       # (T, N, 2) float32, NaN when not visible
    start: int           # video frame of row 0
    # A point may start and end at any frame; new points are added as old ones leave.
def track_background(video: Path, info: dict, start: int, end: int, masks, progress=None) -> Tracks

# masks.py
class Masks:
    def background(self, frame: int, size: tuple[int, int]) -> np.ndarray   # uint8 (h, w), 255 = usable background
def build_masks(video, info, start, end, rigs=(), progress=None) -> Masks  # rigs: loaded rig.json dicts
# A caption that shows for part of the shot (pinned.py) is masked only while it shows.

# planar.py
@dataclass
class PlanarSolution:
    values: np.ndarray   # (T, 4): x, y, scale, roll in geometry.py's planar model; row 0 = 0, 0, 1, 0
    residual: np.ndarray # (T,) median background error, pixels at 1080p height
    inliers: np.ndarray  # (T,) share of background tracks explained
    warnings: list[str]
def solve_planar(tracks, info) -> PlanarSolution

# solve3d.py
@dataclass
class Solution3D:
    positions: np.ndarray  # (T, 3) shot space of geometry.py
    rotations: np.ndarray  # (T, 4)
    fov_y: np.ndarray      # (T,) degrees
    points: np.ndarray     # (M, 3) sparse static points, shot space
    residual: np.ndarray   # (T,) median reprojection error, pixels at 1080p height
    inliers: np.ndarray    # (T,)
    parallax: float        # how much the data needs translation, 0 = pure rotation
    warnings: list[str]
def solve_3d(video, info, start, end, masks, tracks, rotation_only=False, progress=None) -> Solution3D
class Unavailable(RuntimeError)   # no GPU or weights: extract.py falls back

# gravity.py
def estimate_gravity(video, info, frames: list[int], rotations) -> dict | None   # {"up": [x,y,z], "confidence": 0..1}
# describe.py
def describe_shot(shot: dict, info: dict, rigs=()) -> dict

# export/<format>.py
def export(doc: dict, output: Path, shot: int | None = None, **options) -> Path   # shot None = whole video, cuts as hard steps
```

API (all under `/api/videos/<id>`): `POST /camera` starts a solve for any prepared job (202, runs in the existing executor,
body `{"mode": "auto"|"planar"|"3d"}`), `GET /camera` returns `{"status": "none"|"running"|"complete"|"error", "progress",
"detail", "error", "camera": <doc or null>}`, `GET /camera/export?format=<key>&shot=<index?>` downloads,
`GET /camera/formats` lists `[{"key", "label", "extension", "description"}]`. The solve is stored as `camera.json` in the job folder.
Members of a scene share one video, so a scene uses the camera of its first member that has one, with all members' rigs as masks.

## Rules for workers

- Touch only the files your task names. Others are working in the same tree at the same time.
- Never `git commit`, `git stash`, `git checkout`, or delete files you did not create. The tree has uncommitted work by the owner.
- Python runs in the container: `docker exec clip2rig-api-1 python -m unittest tests.test_x`. The repo is mounted at
  `/workspace/clip2rig`. Do not rebuild the image or restart containers. Extra packages go to `.runtime/camera-site`
  (`pip install --no-deps --target`), and must be listed in your report so the Dockerfile can be updated.
- Editing `.py` reloads the API server; that is fine, no job is running.
- Code style: match the existing files (compact, docstring that says why, constants with a reason). Functions under 50 lines,
  files under 400. No swallowed errors. User-facing messages in Vietnamese, code and comments in English.
- Tests with `unittest`, real assertions on real behaviour, whole file under 30 s on CPU. No model weights in unit tests.
- Scripts that measure should finish in about a minute; split long work and run parts side by side (16 cores). One GPU, 4 GB:
  only the 3D task may use it.
- Report: what works with measured numbers, what does not, what you did not verify. Under 300 words. Numbers you did not measure
  are not allowed.
