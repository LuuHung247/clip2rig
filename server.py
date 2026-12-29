"""clip2rig's local backend: `python server.py` serves it. The code is in clip2rig/web."""

import os
from threading import Event

from clip2rig.serving import serving_process
from clip2rig.pipeline import ROOT
# Importing a module registers its routes; each imports only the modules listed before it.
from clip2rig.web import (
    webapp, job_records, job_line, request_book, job_views, anchor_rules, run_files, video_api, camera_jobs,
    motion_docs, check_runs, quality_api, cast_scanning, camera_api, job_runs, run_planning, run_queue,
    track_api, corrections_api, head_api, frames_api, question_api, answer_api, point_check_api, point_api,
    agent_api, products_api, scenes_api, builds_api, motion3d_api, restarting, web_errors,
)


def main():
    job_runs.cast_after_tracking = os.environ.get("CLIP2RIG_AUTO_CAST", "1") != "0"
    job_runs.queue_after_tracking = True
    camera_api.camera_after_names = True
    # Off in the reloader's parent, which serves nothing: automatic checks, films and the check at start.
    check_runs.auto_checks.enabled = serving_process() and os.environ.get("CLIP2RIG_AUTO_CHECK", "1") != "0"
    queued = Event()
    job_line.executor.submit(queued.wait)     # no run starts before everything left over is in the line
    try:
        if serving_process():
            video_api.drop_old_sources()
            video_api.clear_partial_changes()
        restarting.take_up_what_was_left()
    finally:
        queued.set()
    builds_api.warm_lists()
    products_api.check_outdated()
    code = 0
    try:
        webapp.app.run(
            host=os.environ.get("CLIP2RIG_HOST", "127.0.0.1"),
            port=int(os.environ.get("CLIP2RIG_PORT", "7840")),
            threaded=True,
            use_reloader=os.environ.get("CLIP2RIG_RELOAD") == "1",
            extra_files=[str(path) for path in (ROOT / "clip2rig").rglob("*.py")],
            # exports for Blender are .py files: writing one must not restart the server under a job
            exclude_patterns=[str(ROOT / ".runtime" / "*")],
        )
    except SystemExit as error:     # the reloader, to start anew
        code = error.code
        raise
    finally:
        if serving_process():
            restarting.leave(code)


if __name__ == "__main__":
    main()
