# Clean video: no logos, captions or health bars

`python3 tools/clean_video.py VIDEO OUT.mp4 [--boxes BOXES.json | --mask MASK.png] [--report R.json]`

In the web app: "Clean video" under a prepared video. "Find text and logos" shows what would be removed (on sample frames:
bright, outlined and hatched, the rest dimmed; with its time ranges), "Remove outlined parts" writes the cleaned video to watch and download. Both steps wait in the
app's GPU queue (the command line holds `.runtime/gpu.lock`, the server never waits on it); files are in `<job>/clean/` (`GET|POST /api/videos/<id>/clean`). It works
on the app's `preview.mp4`, so at that video's size. Only detected graphics are removed: the app takes no drawn mask.

The command line writes the same video (frames, size, rate, sound) with the on-screen graphics filled in. It runs after the camera is
solved: the camera leaves the graphics out by itself, and neither the camera nor the rig ever reads filled pixels.

- **What is removed**: strokes that stay put while the camera moves (`clip2rig/camera/graphics.py`). `--boxes` and
  `--mask` remove what you draw instead.
- **Filled by** LaMa (Apache-2.0), at half size from 900 rows up: 5.8 % wrong pixels against 6.0 % at full size and
  17 % with OpenCV Telea, on 12 frames of `parkour-ladder` whose truth is known.
- **Model**: `.runtime/clean/models/big-lama.pt` (or `CLIP2RIG_CLEAN_MODEL`), from YaoFANGUK/video-subtitle-remover at
  66241f6, checked by SHA-256.
- **Time**: 313 frames at 1920x1080 in 107 s on an RTX 3050 Ti, 0.22 s a frame of it filling.

Known limits: a caption that slides or wipes in stays visible until it stands still (about a second); graphics over a
camera that never moves are not found; a person under a caption is painted over, and the report lists those frames.
