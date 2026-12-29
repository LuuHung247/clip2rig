"""Where checks and films run, and the check nobody asked for
(clip2rig/interchange/quality.py).

The server requests a check when the data an export would hold becomes final.
Checks and films have one thread of their own: in the queue of tracking and
camera solves they would hold up whatever comes after them. What a person asked
for goes first and at once: an automatic check under way is stopped and run
again later. An automatic check starts only while no video is being worked on,
and its child process is niced with one worker, so that a job that starts
meanwhile still gets the processor.

Automatic checks are off until the server switches them on, so that importing
the app (tests, tools) never starts one.
"""

from __future__ import annotations

import logging
import threading
from collections import deque

from clip2rig.interchange import quality, quality_run

log = logging.getLogger(__name__)

POLL_SECONDS = 1.
BUSY_SECONDS = .2     # how soon a check under way sees that a job has started


class Stop(threading.Event):
    """What tells an automatic item to give the thread up; kept: somebody has asked for it, so it stays."""

    kept = False

    def set(self):
        if not self.kept:
            super().set()


class CheckThread:
    """An executor with four lanes: submit() first, then submit_first(), submit_idle() and
    submit_later() only while busy() is false; an item of those three is told to stop when it
    turns true. hold(): while true none of those three starts, and one under way goes on."""

    def __init__(self, busy, start=True, hold=lambda: False):
        self.busy, self.hold = busy, hold
        self.asked, self.first, self.idle, self.later = deque(), deque(), deque(), deque()
        self.wake = threading.Event()
        self.lock = threading.Lock()
        self.starts, self.thread = start, None
        self.stop = None            # Event of the automatic item under way
        self.under_way = False

    def preempt(self):
        """Something was asked for: an automatic item under way gives the thread up."""
        with self.lock:
            if self.stop is not None:
                self.stop.set()

    def keep(self):
        """The item under way has been asked for: it runs to its end like any other asked one."""
        with self.lock:
            if self.stop is not None:
                self.stop.kept = True

    def submit(self, run, *args):
        self._add(self.asked, run, args)

    def submit_first(self, run, *args):
        self._add(self.first, run, args)

    def submit_idle(self, run, *args):
        self._add(self.idle, run, args)

    def submit_later(self, run, *args):
        self._add(self.later, run, args)

    def _add(self, lane, run, args):
        with self.lock:
            lane.append((run, args))
            if self.starts and self.thread is None:
                # A daemon: a server that stops does not wait for a check.
                self.thread = threading.Thread(target=self._loop, name="checks", daemon=True)
                self.thread.start()
        self.wake.set()

    def ahead(self, entry):
        """How many items run before `entry` (run, args), the one under way included."""
        with self.lock:
            before = int(self.under_way)
            for run, args in (*self.asked, *self.first, *self.idle, *self.later):
                if (run, args) == entry:
                    return before
                jobs = getattr(run, "__self__", None)
                before += jobs.alive(run, args) if isinstance(jobs, quality_run.Jobs) else 1
            return 0

    def step(self):
        """Run the next item that may run. False: there is none."""
        lane = self.asked or self.first or self.idle or self.later
        if not lane or (lane is not self.asked and (self.busy() or self.hold())):
            return False
        with self.lock:
            run, args = lane.popleft()
            stop = self.stop = Stop() if lane is not self.asked else None
            self.under_way = True
        done = threading.Event()
        if stop is not None:
            threading.Thread(target=self._give_way, args=(stop, done), daemon=True).start()
        try:
            run(*args)
        finally:
            done.set()
            self.stop, self.under_way = None, False
        return True

    def _give_way(self, stop, done):
        while not done.wait(BUSY_SECONDS):
            if self.busy():
                return stop.set()

    def _loop(self):
        while True:
            self.wake.clear()
            try:
                if self.step():
                    continue
            except Exception:
                log.exception("A check or film could not run")
            self.wake.wait(POLL_SECONDS)


class Lane:
    """A CheckThread whose automatic items go to one of its lanes."""

    behind = False

    def __init__(self, thread, submit_idle):
        self.submit, self.submit_idle, self.preempt = thread.submit, submit_idle, thread.preempt
        self.keep = thread.keep
        self.thread = thread

    @property
    def stop(self):
        return self.thread.stop


class Later(Lane):
    """Automatic items wait behind every other."""

    behind = True      # not "later": that is the lane of the thread itself

    def __init__(self, thread):
        super().__init__(thread, thread.submit_later)


class First(Lane):
    """Automatic items go before every other automatic one: a whole scene, which is what
    somebody waits for after a build, before its members' own."""

    def __init__(self, thread):
        super().__init__(thread, thread.submit_first)


class AutoCheck:
    def __init__(self, executor, version):
        self.executor, self.version = executor, version
        self.enabled = False

    def request(self, jobs, store, target, later=False, first=False):
        """Check what target() then holds, unless that has a report. target() may
        return None: nothing to check. first: a whole scene. Never raises."""
        if not self.enabled:
            return
        try:
            lane = Later if later else First if first else None
            jobs.queue(str(store), lambda progress, stop=None: self._run(target, progress, stop),
                       lane(self.executor) if lane else self.executor)
        except Exception:
            log.exception("Could not queue the check of %s", store)

    def _run(self, target, progress, stop):
        found = target()
        if found is None or quality.state(found, version=self.version)["verdict"] != quality.UNCHECKED:
            return
        quality_run.run_check(found, version=self.version, progress=progress, low=True, stop=stop)
