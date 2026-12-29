# Motion export and the Moho adapter

**No `.moho` from this adapter has been opened in a real Moho yet.**

## Getting an export

| Way | Command |
|---|---|
| API | `GET /api/videos/<job>/motion/formats`, `GET /api/videos/<job>/motion/export?format=moho&camera=1\|0&smooth=2&fixed=1\|0` (or `&bones=fixed\|foreshortened\|measured`) |
| API, all people of a scene | the same two under `/api/scenes/<scene_id>/`; `&member=P2` exports one person |
| CLI | `python -m tools.motion export JOB\|SCENE\|motion.json --format moho [--no-camera] [--out FILE]` |
| Running server | `rigctl.py motion-export`, MCP tool `rig_motion_export` |

`camera` defaults to 1 when a solved camera exists and the format can hold it. `fixed` defaults to 1.
1 means `foreshortened` (`docs/interchange/FORMAT.md`), for Moho as for every format. The job's `.moho` download
(`/api/videos/<job>/moho`) follows the same modes; with no parameter it is foreshortened too.
A shot whose camera is `blank` or `failed` holds the last solved camera (the first one, if none came before);
`/motion/formats` lists them in `stillShots` and the CLI prints them.

Exports are cached in the job folder (`motion-exports/`) until a `rig.json`, `camera.json`, a member label,
the options or `MOTION_VERSION` change.

## What the .moho contains

- One Bone Layer per character, named by label, with the vector stick figure. Bones are named as in
  `joints[].bone` (`hip`, `spine`, `upper_arm_L`, ...).
- Video frame k is Moho frame k + 1. Frame 0 is the setup pose. The last key before a cut is a step key.
- One character, no camera: the person's size is camera zoom, as in the older `.moho` download.
- Several characters, no camera: each layer is scaled by its own size; the camera does not move. Layer scale,
  unlike bone scale, leaves bone lengths untouched and sizes the artwork too.
- With a camera: the camera export of `docs/camera/MOHO.md` plus the bone layers. Each layer is a flat figure
  parallel to the image plane; its translation, rotation and scale put it where the video showed it.

## The template

Every export is filled into `clip2rig/export/moho_template.json`: Moho's own list of settings with one bone layer, one bone and no
motion. If a new Moho version changes the format, save a project with one bone in it and run
`python3 tools/moho/make_template.py THAT.moho clip2rig/export/moho_template.json`.

## Bone scale

A bone's `anim_scale` changes that bone's length only. A child keeps its own length and starts at the parent's new
tip. Constant bones keep `anim_scale` at 1; `foreshortened` and `measured` write one key per bone and frame.

Sources:

- https://lostmarble.net/forum/viewtopic.php?t=38189 (January 2026): users ask for child bones that scale with
  their parent as a missing feature.
- Moho's own `lm_scale_bone.lua` (Moho 5) sets `fScale = |tip - base| / fLength` from two points taken through
  `fMovedMatrix`, which is right only when no parent scale is in that matrix.

The mock of Moho these files are tested in (not part of this repository) follows the same rule. Still unconfirmed, because nobody has opened
our file in Moho 14: how bound artwork narrows or keeps its width when a bone shrinks (the file asks for manual
scaling, `scaling_mode` 0; the mock narrows it with the length), and the file as a whole.

## Assumed, not proven

Layer transform: `translation + Ry(rotation_y) Rx(rotation_x) Rz(rotation_z) @ (scale * point)`, origin (0, 0),
positive angles counter-clockwise. 2D shots (`planar`, `static`) only use `rotation_z`. 3D shots (`rotation`,
`full3d`) use all three, so their order and signs need a check in Moho: a wrong guess shows as figures that lean
or slide against the reference grid when the camera pans or tilts. `LAYER_ORDER` in
`clip2rig/interchange/export/moho.py` is the order. The camera assumptions of `docs/camera/MOHO.md` apply too.

People do not hide each other by depth: layers draw in document order.
