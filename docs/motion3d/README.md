# motion3d: a 3D skeleton per person and the film camera, from tracked jobs

Out: one BVH per person and `<name>-camera.json` (fields: [FIELDS.md](FIELDS.md)). Jobs are only read.

## One command

```bash
python3 tools/rigctl.py blender3d SCENE --out DIR      # or the job of one person
```

The server makes everything in the line of its other runs, so nothing else of it is on the graphics card. DIR then holds a
Blender script with everybody, the camera and the floor, the BVH and camera files, a check video, the film, and a page of text on what is
a guess. A run that was cut off goes on from the frames it has read. The working files are in
`.runtime/scenes/<scene>.motion3d` (of a job: `.runtime/jobs/<job>/motion3d`), about 1 MB for 100 frames of a person.

The script needs Blender 5. It takes per person and shot the stage version where its verdict lets it, else the film version;
somebody absent, without a pose, or with neither version usable is hidden. Frame `k` of the files is Blender's `k + 1`.
Joints and camera read back from Blender 5.2 were within .01 mm and .001 degrees of the files.

## The steps by hand

`DIR` holds the readings of one clip, `OUT` the files. All jobs of one call must be of the same footage.
`C=clip2rig-api-1` is the container; in it the repository is `/workspace/clip2rig`, so give container paths there.
The first two need a graphics card that nothing else uses.

```bash
# 1. Read the frames of each job again with FAB. Without --frames the whole film. The same call goes on after a cut-off.
docker exec -w /workspace/clip2rig $C python -m tools.motion3d read --raw DIR --jobs P1=<job>,P2=<job> --frames 90:255

# 2. What the film itself shows: background tracks, the picture under the feet, and the view angle and vertical
#    GeoCalib sees in up to 16 pictures (7 s each without a card).
docker exec -w /workspace/clip2rig $C python -m tools.motion3d_film --raw DIR

# 3. Everything else: files, check, Blender script. numpy, Pillow and ffmpeg.
python3 -m tools.motion3d_blender --raw DIR --name clip --out OUT --people '{"P1": "Ann"}' --video-root /workspace/clip2rig=$PWD
```

Step 3 is `tools.motion3d write --stage`, `tools.motion3d_check` and the script. Alone, `motion3d_check --name clip-stage`
measures the stage version, and `--no-video` skips its video.

Tests: `python3 -m unittest discover -s tests -p 'test_motion3d*.py'`.

## Which version to take

- `film` (the default): true to the picture. Seen through the written camera the rig lies on the film.
  From another angle feet can be above or under the floor.
- `stage`: true to the floor, for a character filmed from new angles. Nobody is under the floor, a standing
  foot is on it. The rig no longer lies exactly on the film; the file says by how much. It is not always the
  better one: read `stage.persons.<P>.verdict` and take the film version where `usable` is false, and in either version leave out the frames in `badFrames` (FIELDS.md).

## Known limits

- **Depth is the weak part.** On fourteen films with known 3D people wander 8 to 32 cm towards or away from the camera
  over a clip and 2 to 13 cm up or down, 28 cm in a jump. `floor.shots[].unsure` says how sure a shot is.
- **Cut off by the frame.** Somebody whose legs are outside the picture can be tipped far back.
- **View angle.** Where no 3D camera solve measured it, it is right to about a tenth, and every distance goes with it.
  Step 1 reads the poses with the 3D solve's angle, else the one GeoCalib sees (`focalFrom`). A pose read with
  an angle far from the fitted one lies less exactly on the film: read it again. A `film.npz` without `view_fov`
  leaves the angle to the solve and the people.
- **Size.** Nothing in a film says how tall somebody is. The reading does, to about 5 %. A child may be read as an
  adult further off or on something higher; `floor.shots[].doubts` says so where both explain the film.
- **Poses are as good as the reading.** Where one person covers another a limb can be the other person's and
  still be marked `read`.
- **Floor height** is one per shot: the lowest level somebody stands on. With less than a second of resting feet it
  rests on the lowest points of the bodies, which is less sure (`floor.shots[].levelFrom`).
- **Several floor levels** (stairs, platforms): the film version has one floor. The stage version keeps a
  higher level only where someone stands on it for a second; otherwise it says `known: false` and the height
  there is not to be trusted; such a stand moves with a correction interpolated from the stands before and
  after it. Clips like parkour do not come out right. A real step or seat of 40 cm or lower cannot be told from
  a misread floor: it is lowered to the floor (`stands[].done` says so), and a stand below the floor is raised.
- **Stage on few stands** moves a body a long way on little evidence, and two people who touch can then be
  tens of centimetres apart in height. `verdict` marks those cases; look at `standFrames` and `liftCm` too.
- **Stage does not fix sliding.** Feet the film shows at rest are held in both versions. Other contacts can
  still creep along the camera's ray.
- **Towards the camera a body moves no harder than friction lets feet push it** (`sway.py`). Frames without a reading
  and bodies that follow a held foot obey this too; the feet stay where they are held.
- **Joints, not skin.** "On the floor" means the joint centre at height 0; knees or hips lying down are half
  under a character's surface.
- **Travelling camera.** The length of its path is as sure as `cameraChoice[].travel.standardError` says. On
  four films with known 3D it was 2 to 18 % off. Where the background cannot be explained the camera is held
  and the file says `travelling, not followed`.
- **Camera path on repeated pictures** (a low frame rate inside a high one) holds still and steps, as the video does.
- **Long shots.** The fit takes a second for 10 s of two people, 2 s for 30 s, half a minute and 0.8 GB for 60 s,
  or for 30 s of four people.
- Hands have no fingers. A person the job has no reading for gets no body (`missingPersons`).
