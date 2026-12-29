"""A reload or a stop does not wait for the run under way, and takes it up again afterwards."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.request import urlopen
import socket

from clip2rig import ledger

ROOT = Path(__file__).resolve().parents[1]
# The real server with its real reloader, on a folder of its own. The run is a stand-in: it waits on a real
# child process ("child"), or for a long while without ever looking for a stop ("deaf"). Run a second time,
# it finishes.
STARTER = """
import json, os, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, {root!r})
import server
from clip2rig.web import (
    webapp, job_records, job_line, job_views, run_files, check_runs, cast_scanning, job_runs, track_api,
    corrections_api, builds_api,
)
from clip2rig import job_cache, stop
from clip2rig.outputs.catalog import Catalog

folder, kind = Path({folder!r}), {kind!r}
webapp.JOBS, webapp.SCENES, webapp.RUNTIME = run_files.RUNTIME = folder / "jobs", folder / "scenes", folder
Catalog.products = lambda *args, **kwargs: []
Catalog.entries = lambda *args, **kwargs: []
job_cache.content_digest = lambda *args, **kwargs: ""
builds_api.BuildHost.made = builds_api.BuildHost.check = lambda *args: None
builds_api.BuildHost.camera_wanted = lambda *args: False
run_files.tracker_name = job_runs.tracker_name = lambda: "stand-in"      # the real one loads torch to look for a card

def note(what):
    with open(folder / "log", "a") as log:
        log.write(what + "\\n")

def run_job(job, mode, marks, stages, *args, **kwargs):
    first = "run " not in (folder / "log").read_text()
    note(f"run {{job['id']}} {{os.getpid()}}")
    stages.report("pose", .5)
    if first and kind != "deaf":
        with subprocess.Popen(["sleep", "120"]) as child, stop.child(child):
            note(f"child {{child.pid}}")
            child.wait()
        stop.check()
    elif first:
        with subprocess.Popen(["sleep", "120"]) as child:
            note(f"child {{child.pid}}")
            time.sleep(120)
    for name in ("rig.json", "skeleton.moho"):
        (job_records.location(job) / name).write_text("{{}}")
    job_records.state(job, status="complete", progress=1, subjectAnchors=[{{"frame": 1, "points": [[5, 5]]}}])
    job_records.save_meta(job)
    note("done")

job_runs.run_job = run_job
if cast_scanning.serving_process():
    note(f"serve {{os.getpid()}}")

def ask():          # where a server warms its lists: after it has taken up what was left
    if cast_scanning.serving_process() and not (folder / "asked").exists():
        (folder / "asked").write_text("")
        video = {{"id": "a" * 32, "name": "a.mp4", "status": "ready", "createdAt": 1., "progress": 1,
                 "media": {{"width": 1920, "height": 1080, "frameCount": 4, "fps": 30}}}}
        (webapp.JOBS / video["id"]).mkdir(parents=True)
        (webapp.JOBS / video["id"] / "preview.mp4").write_bytes(b"video")
        job_records.jobs[video["id"]] = video
        job_records.save_meta(video)
        if kind == "single":
            with webapp.app.app_context():
                track_api.start_track(video["id"], {{"mode": "subject", "by": "user",
                                                 "anchors": [{{"frame": 1, "points": [[5, 5]]}}]}})
        else:
            job_line.scene_builds.start(video, [{{"name": "An", "frame": 1, "point": [5, 5]}}], None, "user")
builds_api.warm_lists = ask
server.main()
"""


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


# The server without a reloader, to be killed. Its first run of new marks on three finished videos: a new mark on
# A, one on B behind it, corrected joints on C behind that. The run is the real one; only the models and the
# exporter are stand-ins. It stands still once at STEP, for the kill.
KILLED = """
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, {root!r})
import server
from clip2rig.web import (
    webapp, job_records, job_line, job_views, run_files, check_runs, cast_scanning, job_runs, track_api,
    corrections_api, builds_api,
)
from clip2rig import job_cache
from clip2rig.outputs.catalog import Catalog

folder, step = Path({folder!r}), {step!r}
webapp.JOBS, webapp.SCENES, webapp.RUNTIME = run_files.RUNTIME = folder / "jobs", folder / "scenes", folder
Catalog.products = lambda *args, **kwargs: []
Catalog.entries = lambda *args, **kwargs: []
job_cache.content_digest = lambda *args, **kwargs: ""
MEDIA = {{"width": 1920, "height": 1080, "frameCount": 4, "fps": 30}}

def stand(at):
    if at == step and not (folder / "stood").exists():
        (folder / "stood").write_text(str(os.getpid()))
        time.sleep(120)

def pose(video, media, marks, report, *args, **kwargs):
    stand("pose")
    return [{{}}] * 4, [0] * 4, [], [], ["tracked"] * 4, [None] * 4

def export(where, media, poses, model, *args, ready=None, **kwargs):
    if ready:
        ready()
    rig = {{"frames": [{{"joints": {{}}}}] * 4, "method": "RTMPose-m", "cuts": []}}
    (where / "rig.json").write_text(json.dumps(rig))
    stand("write")
    (where / "skeleton.moho").write_text("moho")

job_runs.subject_pose, job_runs.export_rig = pose, export
run_files.warm_motion = lambda *args: stand("warm")
check_runs.check_outputs = lambda *args, **kwargs: None
job_runs.apply_hints = corrections_api.apply_hints = lambda *args: 0
job_runs.worklist.drawings = lambda *args: {{"drawings": []}}
job_views.corrections.merge = lambda *args: [{{"frame": 1, "joint": "nose", "point": [1, 1]}}]

def ask():
    if (folder / "asked").exists():
        return
    for name in "abc":
        job = {{"id": name * 32, "name": name, "status": "complete", "createdAt": 1., "progress": 1, "media": MEDIA,
               "method": "RTMPose-m", "subjectAnchors": [{{"frame": 0, "points": [[1, 1]]}}]}}
        where = webapp.JOBS / job["id"]
        where.mkdir(parents=True)
        (where / "preview.mp4").write_bytes(b"video")
        export(where, MEDIA, None, "RTMPose-m") if step != "write" else (
            (where / "rig.json").write_text(json.dumps({{"frames": [{{"joints": {{}}}}] * 4, "method": "RTMPose-m"}})),
            (where / "skeleton.moho").write_text("moho"))
        job_records.save_meta(job)
    client = webapp.app.test_client()
    for name in "ab":
        version = client.get(f"/api/videos/{{name * 32}}").get_json()["anchorsVersion"]
        answer = client.post(f"/api/videos/{{name * 32}}/track", json={{"mode": "subject", "by": "user",
            "anchorsVersion": version, "anchors": [{{"frame": 2, "points": [[9, 9]]}}]}})
        assert answer.status_code == 202, answer.get_json()
    seen = client.get(f"/api/videos/{{'c' * 32}}/corrections").get_json()
    answer = client.post(f"/api/videos/{{'c' * 32}}/corrections", json={{"version": seen["version"], "drawings": []}})
    assert answer.status_code == 202, answer.get_json()
    (folder / "asked").write_text("")

builds_api.warm_lists = ask
server.main()
"""


class Killed(unittest.TestCase):
    """kill -9 loses time only: whatever was asked for is done at the next start."""

    def start(self, step):
        env = {key: value for key, value in os.environ.items() if not key.startswith("WERKZEUG")}
        env.update(CLIP2RIG_RELOAD="0", CLIP2RIG_PORT=str(free_port()), CLIP2RIG_HOST="127.0.0.1",
                   CLIP2RIG_AUTO_CHECK="0")
        starter = self.folder / "starter.py"
        starter.write_text(KILLED.format(root=str(ROOT), folder=str(self.folder), step=step))
        process = subprocess.Popen([sys.executable, "-W", "ignore", str(starter)], cwd=ROOT, env=env,
                                   stdout=(self.folder / "err").open("a"), stderr=subprocess.STDOUT,
                                   start_new_session=True)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        return process

    def until(self, ready, seconds=60):
        end = time.monotonic() + seconds
        while not ready():
            self.assertLess(time.monotonic(), end, (self.folder / "err").read_text()[-3000:])
            time.sleep(.1)

    def kill_at(self, step):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        first = self.start(step)
        self.until(lambda: (self.folder / "asked").exists() and (self.folder / "stood").exists())
        first.kill()
        first.wait()
        jobs = self.folder / "jobs"
        book = ledger.Ledger(jobs)
        self.assertEqual(len(book.open()), 3)
        self.start(step)
        self.until(lambda: not book.open())
        for name in "ab":
            meta = json.loads((jobs / (name * 32) / "meta.json").read_text())
            self.assertEqual([a["frame"] for a in meta["subjectAnchors"]], [2], name)
        stored = json.loads((jobs / ("c" * 32) / "corrections.json").read_text())
        self.assertEqual(stored["points"], [{"frame": 1, "joint": "nose", "point": [1, 1]}])

    def test_killed_while_reading(self):
        self.kill_at("pose")

    def test_killed_between_the_rig_and_its_marks(self):
        self.kill_at("write")

    def test_killed_after_the_result_is_saved(self):
        self.kill_at("warm")


class Leaving(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        (self.folder / "log").write_text("")
        self.port = free_port()

    def lines(self, word):
        return [line.split()[1:] for line in (self.folder / "log").read_text().splitlines() if line.split()[0] == word]

    def until(self, ready, seconds):
        end = time.monotonic() + seconds
        while not ready():
            self.assertLess(time.monotonic(), end, (self.folder / "log").read_text())
            time.sleep(.1)

    def healthy(self):
        try:
            with urlopen(f"http://127.0.0.1:{self.port}/api/health", timeout=1) as answer:
                return answer.status == 200
        except OSError:
            return False

    def reload_during_a_run(self, kind):
        starter = self.folder / "starter.py"
        starter.write_text(STARTER.format(root=str(ROOT), folder=str(self.folder), kind=kind))
        env = {key: value for key, value in os.environ.items() if not key.startswith("WERKZEUG")}
        env.update(CLIP2RIG_RELOAD="1", CLIP2RIG_PORT=str(self.port), CLIP2RIG_HOST="127.0.0.1",
                   CLIP2RIG_AUTO_CHECK="0")
        parent = subprocess.Popen([sys.executable, "-W", "ignore", str(starter)], cwd=ROOT, env=env,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        self.addCleanup(parent.wait)
        self.addCleanup(os.killpg, parent.pid, signal.SIGKILL)
        self.until(lambda: self.lines("child") and self.healthy(), 60)
        first, child = int(self.lines("serve")[0][0]), int(self.lines("child")[0][0])
        time.sleep(1.5)         # the reloader has noted what the files are
        with starter.open("a") as file:
            file.write("\n# changed\n")
        # A server that waited for the run would be back only after the 120 s its child sleeps: no tighter
        # bound, so that a loaded machine does not fail this.
        self.until(lambda: len(self.lines("serve")) == 2 and self.healthy(), 90)
        self.assertFalse(alive(first))
        self.assertFalse(alive(child))
        self.until(lambda: self.lines("done"), 60)
        time.sleep(1)
        self.assertEqual(len(self.lines("run")), 2)
        if kind == "single":
            self.assertEqual(ledger.Ledger(self.folder / "jobs").open(), [])
            return
        build = json.loads(next((self.folder / "scenes" / "builds").glob("*.json")).read_text())
        person = build["people"][0]
        self.assertEqual((person.get("error"), person.get("joined")), (None, True))

    def test_the_run_stops_with_the_process_and_is_taken_up_once(self):
        self.reload_during_a_run("child")

    def test_a_run_on_one_video_is_taken_up_too(self):
        self.reload_during_a_run("single")

    def test_a_step_that_does_not_look_for_the_stop_is_not_waited_for(self):
        self.reload_during_a_run("deaf")


if __name__ == "__main__":
    unittest.main()
