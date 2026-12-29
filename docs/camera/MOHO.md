# Camera export to Moho

`clip2rig/camera/export/moho.py`. **No file from this exporter has been opened in a real Moho yet**, and
`tools/moho/camera_calibration.lua` has not been run in one.

## What the .moho contains

- `camera_track`, `camera_zoom`, `camera_roll`, `camera_pan_tilt` (x = tilt, y = pan, radians) keyed on every frame,
  linear. Video frame k is Moho frame k + 1. Frame 0 is the setup frame with the default camera.
- The last key of each shot is a step key, so a cut is a jump with no in-between.
- Angles are continuous inside a shot (no 360 degree spins) and restart near 0 at each cut.
- One timeline marker per shot.
- A group "Camera reference (delete if unwanted)": per shot a grid on z = 0, an orange rectangle (the shot's first view) and up
  to 40 sparse 3D points at their real depth, visible only during that shot. Delete the group before the final render.

Options: `shot=<index>`, `keys="all"` (default) or `"reduced"` (greedy longest segments within `tolerance` pixels at
1080p, default 1; both ends of every shot stay keyed), `points_cap`.

Quick check after opening: at frame 1 the orange rectangle should fill the view exactly.

## Conventions

One table, `CONVENTION` in `moho.py`:

| item | value | meaning |
|---|---|---|
| order | pan, tilt, roll (outermost first) | camera-to-world = Ry(pan) Rx(tilt) Rz(-roll) |
| pan_sign | +1 | positive pan turns the camera left |
| tilt_sign | +1 | positive tilt looks up |
| roll_sign | -1 | positive roll turns the camera clockwise (the picture turns counter-clockwise) |

## Evidence

**1. Moho's own tools (strongest).** Lost Marble's Lua scripts inside the Moho 5 Linux package,
<https://archive.org/details/moho_linux_5.0__> (`moho_linux_5.0__.zip`, `moho/scripts/`; a third-party upload of the
vendor package, only read, never run).

`menu/Camera/lm_orbitcamera.lua` keeps the camera looking at the centre with `pan = angle`:

```lua
v:Set(0, 0, self.radius)
v:Rotate(LM.Y_AXIS, angle)
moho.document.fCameraTrack:SetValue(moho.frame + frame, v)
panTilt:Set(0, angle)
moho.document.fCameraPanTilt:SetValue(moho.frame + frame, panTilt)
```

`tool/lm_track_camera.lua` turns a screen drag into a world move with the inverse of the camera matrix:

```lua
m:Identity()
m:Rotate(LM.Z_AXIS, moho.document.fCameraRoll.value)
m:Rotate(LM.X_AXIS, -moho.document.fCameraPanTilt.value.x)
m:Rotate(LM.Y_AXIS, -moho.document.fCameraPanTilt.value.y)
m:Invert()
```

So camera-to-world is Ry(+pan) Rx(+tilt) Rz(-roll), provided `LM.Matrix:Rotate` post-multiplies (see below).
`tool/lm_roll_camera.lua` adds the counter-clockwise angle of the mouse drag to `fCameraRoll`; with roll_sign -1 the
picture turns with the mouse, which agrees.

**2. A community script that aims the camera at a point** (`cc_paste_curve_to_camera_target.lua`, 2005,
[forum thread](https://lostmarble.net/forum/viewtopic.php?t=2448),
[archived zip](http://web.archive.org/web/20060516073037id_/http://crashcore.com:80/public/moho/scripts/cc_moho_scripts.zip)):
`pan = -atan(|dx|/|dz|)`, negated when dx < 0; `tilt = asin(|dy|/..)`, negated when dy < 0. Same pan and tilt signs.

**3. Moho to After Effects exporter**
([SimplSam/moho-ae-camera-export](https://github.com/SimplSam/moho-ae-camera-export), after ponysmasher's
[2010 script](https://lostmarble.net/forum/viewtopic.php?t=18091)): copies tilt, pan and roll unchanged to AE's X, Y,
Z rotation. In AE's axes that agrees on tilt and roll but implies the **opposite pan sign**. Sources 1 and 2 agree
with each other against it, so it is treated as wrong about pan.

**Documentation** ([MohoDoc](https://mohoscripting.com/classes/mohodoc)): x of pan/tilt is tilt, y is pan, roll is
about z, `zoom = 60 degrees / vertical fov`. No signs, no order.

## Proven and assumed

Shown by the vendor's code: pan sign, the pairing of roll with tilt and pan signs, camera_track being the camera's
position (orbit script).

Assumed, not proven:

- Moho 14 keeps the Moho 5 conventions.
- `LM.Matrix:Rotate` post-multiplies and rotates right-handedly. This fixes the order; pre-multiplying would put roll
  about the world axis outermost, which makes no sense for a camera. With only one non-zero angle the order is moot.
- Moho opens the generated GroupLayer, visibility keys, marker strings and translated mesh layers as intended. The
  layer JSON follows the repo's existing template and the channel names found in it.

Checked by tests: the written channels, rebuilt with the Track Camera matrix above, reproject within 0.1 px at 1080p
(2 px for reduced keys at tolerance 1). That proves the file matches the convention, not that Moho matches it.

## Calibration (settles the assumptions, about one minute)

1. Copy `tools/moho/camera_calibration.lua` into `<custom content>/scripts/menu/`, reload scripts.
2. In a **new empty** project run Scripts > clip2rig Camera Calibration. It writes
   `clip2rig_camera_calibration.txt` to your home folder.
3. `python -m clip2rig.camera.export.moho_calibration <file>` prints the `CONVENTION` line that matches Moho's
   `GetCameraMatrix`, and whether it differs from the current one. Replacing that line is the whole fix.

The solver accepts a world-to-camera or camera-to-world matrix with any constant scale. If the matrix contains
something else, it says that nothing fits instead of guessing.
