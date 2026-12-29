"""What a server starts by itself runs in the process that serves, and only there."""

import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from clip2rig.serving import serving_process

ROOT = Path(__file__).resolve().parents[1]
# server.py run as a program, with everything it starts by itself replaced by a line in a file. It runs
# on this checkout's .runtime, which may be the live one: nothing there may be read or written.
STARTER = """
import os, sys
sys.path.insert(0, {root!r})
from clip2rig import job_cache, ledger, scene_build
from clip2rig.interchange import auto_check
from clip2rig.outputs.catalog import Catalog

def note(what):
    with open({log!r}, "a") as log:
        log.write(f"{{what}} {{os.getpid()}} {{os.environ.get('WERKZEUG_RUN_MAIN')}}\\n")

ledger.Ledger.open = ledger.Ledger.stopped = lambda *args, **kwargs: []
Catalog.products = lambda self, *args, **kwargs: note("outdated") or []
scene_build.SceneBuilds.resume = lambda self: note("resume")
Catalog.entries = lambda self: note("warm") or []
job_cache.content_digest = lambda *args, **kwargs: ""
auto_check.CheckThread.submit_idle = lambda self, run, *args: run(*args)
__file__ = {server!r}
exec(compile(open(__file__, encoding="utf-8").read(), __file__, "exec"), globals())
"""


class ServingTests(unittest.TestCase):
    def test_without_a_reloader_there_is_one_process_and_it_serves(self):
        self.assertTrue(serving_process({}))
        self.assertTrue(serving_process({"CLIP2RIG_RELOAD": "0"}))

    def test_with_a_reloader_only_its_child_serves(self):
        self.assertFalse(serving_process({"CLIP2RIG_RELOAD": "1"}))
        self.assertTrue(serving_process({"CLIP2RIG_RELOAD": "1", "WERKZEUG_RUN_MAIN": "true"}))

    def test_a_server_started_with_reload_checks_in_one_process(self):
        with tempfile.TemporaryDirectory() as folder:
            log, starter = Path(folder) / "log", Path(folder) / "starter.py"
            starter.write_text(STARTER.format(root=str(ROOT), log=str(log), server=str(ROOT / "server.py")))
            env = {key: value for key, value in os.environ.items() if not key.startswith("WERKZEUG")}
            env.update(CLIP2RIG_RELOAD="1", CLIP2RIG_PORT="0", CLIP2RIG_HOST="127.0.0.1", CLIP2RIG_AUTO_CHECK="1")
            server = subprocess.Popen([sys.executable, "-W", "ignore", str(starter)], cwd=ROOT, env=env,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                deadline = time.monotonic() + 90
                while not log.is_file() and server.poll() is None and time.monotonic() < deadline:
                    time.sleep(.2)
                time.sleep(3)       # the other process, were it to start work, would have by now
                runs = log.read_text().split("\n")[:-1] if log.is_file() else []
            finally:
                os.killpg(server.pid, signal.SIGKILL)
                output = server.communicate()[0].decode(errors="replace")
        # every kind of start-up work, each once, both in the child
        self.assertEqual(sorted(run.split()[0] for run in runs), ["outdated", "resume", "warm"], f"{runs}\n{output[-2000:]}")
        for run in runs:
            _what, pid, reloaded = run.split()
            self.assertEqual(reloaded, "true")
            self.assertNotEqual(int(pid), server.pid)


if __name__ == "__main__":
    unittest.main()
