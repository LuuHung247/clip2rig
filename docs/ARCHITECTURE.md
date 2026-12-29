# Architecture

For whoever changes the code, a person or an agent. What each step does and how well: [METHOD.md](METHOD.md).
How to use the tool: [skills/clip2rig/SKILL.md](../skills/clip2rig/SKILL.md).

## The pieces that run

- **api** (container): `server.py`, one process, port 7840. It owns the card and all state.
- **ui** (container): the page in `ui/` on `127.0.0.1:5173`. It passes `/api` on to the api.
- **`tools/rigctl.py`** and **`tools/rig_mcp.py`** (on your machine): standard library only. They talk to the api over HTTP.
- **`tools/motion3d*.py`**: the 3D step. It reads finished jobs. The api runs it in a process of its own for `rigctl blender3d`.

`compose.yaml` mounts the repository into the api container and restarts the server when a file in `clip2rig/` changes.
A restart is safe under a run: the run is called off, noted, and taken up again.

## Words

- **Job**: one video and one person followed in it. A fight of two people is two jobs on one video.
- **Scene**: up to eight jobs of the same video, with the ids `P1`, `P2`, ...
- **Anchor**: a click or box, "this is the person", on one frame. **Shot**: the frames between two cuts.
- **Served motion**: `rig.json` after clean-up. Every view and export uses it. `rig.json` itself keeps what was read.

## The way of a film through the code

| Step | Code | Leaves |
|---|---|---|
| Upload | `clip2rig/web/video_api.py`, `clip2rig/prepared.py` | `preview.mp4`, `meta.json` |
| Request accepted | `clip2rig/web/track_api.py`, `clip2rig/web/request_book.py` | a row in `.requests.db` |
| Its turn comes | `clip2rig/web/run_queue.py`, then `run_job` in `clip2rig/web/job_runs.py` | |
| Cuts | `clip2rig/transitions.py`, `clip2rig/camera/cuts.py` | the shot list, in `cache/` |
| Follow the person | `track_subject` in `clip2rig/tracking/subject_tracking.py`, `sam_tracking.py` beside it | boxes and masks, in `cache/` |
| Read joints | `read_poses` and `fab_pass` in the same file, `clip2rig/pose/fab_reader.py` | readings, in `cache/` |
| Left and right, recovery | `clip2rig/pose/joint_identity.py`, `clip2rig/pose/pose_recovery.py` | |
| Write the rig | `export_rig` in `clip2rig/pipeline.py` | `rig.json`, `skeleton.moho` |
| Clean up | `clip2rig/motion/motion_cleanup.py`, `clip2rig/motion/motion_filter.py` | `motion-vNN/` |
| Who is who | `clip2rig/tracking/cast.py`, `pointing.py` and `ownership.py` beside it | `<scene>.cast/`, `<scene>.owned/` |
| Camera | `clip2rig/camera/service.py`, `clip2rig/camera/extract.py` | `camera.json` |
| Check and film | `clip2rig/interchange/quality.py` starts `tools/rig_qa.py` and `tools/scene_film.py` | `quality/`, `<scene>.quality/` |
| Export | `clip2rig/interchange/service.py`, `export/` and `readback/` beside it | `motion-exports/` |

`rigctl build` does all of this for several people: `clip2rig/scene_build.py` keeps the plan and queues one job after another.

## Packages

| Package | Owns |
|---|---|
| `clip2rig/web` | HTTP, queues, locks. One module per subject. `server.py` imports them in order; each uses only those before it. Importing one registers its routes |
| `clip2rig/tracking` | finding and following people, who is who, which skeleton owns a body |
| `clip2rig/pose` | the joint readers, left and right, corrections by hand, head size |
| `clip2rig/motion` | clean-up of 2D motion: smoothing, bone lengths, guesses, limbs cut off by the picture |
| `clip2rig/camera` | cuts, the camera solvers, `camera.json` and its own exports |
| `clip2rig/motion3d` | 3D motion, floor and camera in one space. Used by `tools/motion3d*.py` |
| `clip2rig/interchange` | `motion.json`, all motion exports, their readers, the quality gate |
| `clip2rig/export` | the vector figure in Moho files |
| `clip2rig/outputs` | the list of products on the page |
| `clip2rig/clean` | painting the person out of the video ([clean.md](clean.md)) |

Modules directly in `clip2rig/` serve them all: `card.py` (room on the card), `stop.py` (calling a run off), `atomic.py` (files are
replaced whole), `reading.py` (an unreadable file is not an empty one), `single_flight.py` (one run for equal questions),
`ledger.py` (accepted requests), `stages.py` (progress), `job_cache.py`, `scenes.py`.

`demo/export_moho.py` and `demo/compare_rig.py` are product code in spite of the folder: the skeleton and the Moho writer.

Two things to know before you move code. Nothing in `clip2rig/` outside `web` imports `web`. Below it the split is less clean:
some packages import each other, and `quality.py`, `shown.py`, `worklist.py` and `outputs` import from `tools/`.

## State

Everything is a file in `.runtime/`, which is not in git. The server's memory holds only what it can read again.

| File | Written by |
|---|---|
| `jobs/.requests.db` (SQLite) | `clip2rig/ledger.py`: every accepted request until it ends |
| `jobs/<id>/meta.json` | `save_meta` in `clip2rig/web/job_records.py`: name, anchors, versions that made the rig |
| `jobs/<id>/rig.json`, `skeleton.moho` | `clip2rig/web/job_runs.py`, together with `meta.json`, under one lock |
| `jobs/<id>/corrections.json`, `head-size.json` | `clip2rig/pose/corrections.py`, `clip2rig/pose/head_mark.py`: what somebody said |
| `jobs/<id>/camera.json`, `camera-state.json` | `clip2rig/camera/service.py` |
| `jobs/<id>/cache/` | `clip2rig/job_cache.py` |
| `scenes/<id>.json` | `clip2rig/scenes.py` |
| `scenes/<id>.cast/` | `clip2rig/tracking/cast.py` and `clip2rig/tracking/pointing.py`: people found, questions, answers |
| `scenes/<id>.owned/` | `clip2rig/tracking/ownership.py`: a copy of each rig with frames hidden that belong to another member |
| `scenes/<id>.quality/`, `jobs/<id>/quality/` | `clip2rig/interchange/quality.py` |
| `scenes/builds/` | `clip2rig/scene_build.py` |

Rules that hold all of it together:

- Write through `clip2rig/atomic.py`. A run writes its results only when the rig is written: called off half way, it changes nothing.
- A person's answer is replaced only by a person. An agent's request that would do so is refused (`clip2rig/tracking/pending.py`).
- Queues and locks each have one owner: runs and uploads in `clip2rig/web/job_line.py`, camera and clean-video jobs in
  `clip2rig/web/camera_jobs.py`, checks and films in `clip2rig/web/check_runs.py`, the table of jobs in `clip2rig/web/job_records.py`.
- One run at a time uses the card. Before a heavy stage call `card.wait(stage)`; wrap what can run out of memory in `card.again(stage, work)`.

## Doing a stage again

| To redo | Do |
|---|---|
| Tracking and joints | `rigctl track JOB`. Shots whose anchors did not change come from the cache |
| The same from nothing | raise `CACHE_VERSION` in `clip2rig/job_cache.py`, or upload the video again |
| Clean-up, for all jobs | raise `MOTION_VERSION` in `clip2rig/web/run_files.py`; it is made again when somebody asks for it |
| Camera | `rigctl camera JOB`. The old one stays until the new one is finished |
| Check | `rigctl quality JOB --recheck` |
| Correct a few joints | `rigctl correct JOB ANSWERS.json`: applied to the stored reading, no tracking |

After a stop, `clip2rig/web/restarting.py` takes up open requests in their order. One that was started twice and never ended is
not tried a third time: it waits for `rigctl run-again`.

## How a cache knows it is old

| What | Named by | You must |
|---|---|---|
| Tracking, masks, readings | `CACHE_VERSION`, the switches in `SWITCHES`, the content of the video | raise the version when the result changes. Add a new environment switch to `SWITCHES` |
| Single joints in it | the box they were read in, within 1 pixel | |
| Shot list | the source of the cut finder, the video | nothing, it is a hash |
| `motion-vNN/` | `MOTION_VERSION`, and newer than `rig.json` | raise it when served motion changes |
| Exports | version, exporter source, the times of `rig.json` and `camera.json` | nothing |
| Reports and films | the hash of `motion.json`, the hash of the checking code | list a new file of checks in `RULE_FILES` in `tools/rig_qa_verdict.py` |

Code that shapes `motion.json` must be listed in `DOCUMENT_CODE` (`clip2rig/interchange/service.py`) or `MOTION_CODE`
(`clip2rig/interchange/quality.py`). `tests/test_outputs.py` fails when a file is missing there.

## Adding something

**An export format.** Write a module in `clip2rig/interchange/export/` with `FORMAT` (key, label, extension, description, carries,
loses) and `export(doc, output, **options)`; `bvh.py` is a short example. Add it to `ADAPTERS` in the `__init__.py` there. Then write a reader in
`clip2rig/interchange/readback/`, without using the exporter's code, and add it to `READERS`. Without a reader the export is refused
and `tests/test_export_roundtrip.py` fails. The page, `rigctl` and `--format all` find the format by themselves.

**A check.** Write a function that returns findings (`findings` in `tools/rig_qa_common.py`) and call it in `tools/rig_qa.py`. Put its code
under a gate in `GATE` in the same file and give it a name in `CHECK_NAMES` in `tools/rig_qa_report.py`. Plant the fault in
`tools/rig_qa_faults.py` and a test, and run it on films without the fault: a check that cries wolf is worse than none.

**A joint reader.** There is no plug-in list. A reader returns, for one frame and one box, `{joint: (point, trusted)}` with the names of
`COCO_JOINTS` plus `neck` and `pelvis`, as `pose_joints` in `clip2rig/tracking/subject_tracking.py` does. `models` there loads the first
reader, `second_reader` the second. A model that also turns to say where the body faces goes the way of `fab_reader.py`
and `fab_pass`. Tell `card.py` how much memory it needs (`NEED`), add its switch to `SWITCHES` and raise `CACHE_VERSION`.

**A route.** Put it in the module of its subject in `clip2rig/web/`. A new module goes into the list in `server.py`, after those it uses.

**A `rigctl` command.** `tools/rigctl.py`; the exit codes and the `NEXT:` line are in `tools/rig_route.py`.

## Tests

```bash
docker exec -w /workspace/clip2rig clip2rig-api-1 python -W ignore -m unittest tests.test_export_roundtrip      # one file
cd ui && npm ci && npm run check                                                                                 # the page
```

Run each file in its own process: some patch the server module. The loop for all of them is in [CONTRIBUTING.md](../CONTRIBUTING.md).
Tests need no card. Those that need model weights skip themselves without them, which is what happens in CI. So
a green CI says nothing about how good a rig is. For that, upload a video again and look at the pictures.
