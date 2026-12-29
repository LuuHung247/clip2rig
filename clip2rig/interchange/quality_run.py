"""Running one check: the folder being worked on, the child process, publishing its report, and the jobs that wait."""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Lock, Thread, Timer
from uuid import uuid4

import cv2

from clip2rig.interchange import quality_store, service
from clip2rig.motion.motion_filter import DEFAULT_SMOOTH
from clip2rig.interchange import quality


SECONDS_PER_FRAME = 1.


def _prepare(target, smooth, fixed, version):
    """The folder of the current document, with its motion.json."""
    sha, text = quality.current(target, smooth, fixed, version)
    folder = Path(target["store"]) / sha
    motion = folder / "motion.json"
    if not motion.is_file():
        if text is None:
            sha, text = quality.current(target, smooth, fixed, version, fresh=True)
            folder = Path(target["store"]) / sha
            motion = folder / "motion.json"
        folder.mkdir(parents=True, exist_ok=True)
        quality.write(motion, text)
    return folder


def _group(target, smooth, fixed):
    """What a folder was prepared for: scope, members and export options, and no
    version of the code, so that an update leaves every group what it was."""
    members = sorted(person for person, _label, _rig in target["members"])
    return {"scope": "all" if members else "camera", "members": members,
            "smooth": smooth, "bones": service.bone_mode(fixed)}


def _listed(store):
    """The member ids a scene has now, for the store that holds the whole of it; else None."""
    if store.name != "all" or not store.parent.name.endswith(".quality"):
        return None     # a job's own store holds the camera alone and the whole video side by side
    scene = store.parent.with_name(f"{store.parent.name.removesuffix('.quality')}.json")
    try:
        return sorted(member["id"] for member in json.loads(scene.read_text(encoding="utf-8"))["members"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _sweep(folder, target, smooth, fixed, version, kind):
    try:
        data = quality.current(target, smooth, fixed, version)[0]     # never swept, also by a late run of older data
        with quality.publishing:       # no report is read or decided on meanwhile
            quality_store.sweep(folder, _group(target, smooth, fixed), kind, _listed(folder.parent), data)
    except Exception:       # what was just made stands, whatever is wrong here
        quality.log.exception("Could not sweep the quality store %s", folder.parent)


@contextmanager
def _working(target, smooth, fixed, version):
    """The folder of the current document, held and marked while something is made in it."""
    for attempt in range(3):
        try:
            folder = _prepare(target, smooth, fixed, version)
            lock = quality_store.hold(folder)
            lock.__enter__()
        except FileNotFoundError:       # swept while it was being prepared
            if attempt == 2:
                raise
            continue
        try:
            if (folder / "motion.json").is_file():
                with quality.publishing:
                    quality_store.mark(folder, _group(target, smooth, fixed))
                yield folder
                return
        finally:
            lock.__exit__(None, None, None)
    raise quality.QualityError("The job changed while it was being prepared. Run it again.")


def _kill(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _watch(process, stop, finished):
    while not finished.wait(.1):
        if stop.is_set():
            return _kill(process)


def run_child(module, args, progress, seconds, low=False, stop=None, card=False, tail=None):
    """python -m module on the CPU with one maths thread. Returns its exit code.
    low: it gives way to every other process. stop: an Event that ends it, then
    Stopped is raised. card: it may use the graphics card. tail: gets its last lines."""
    if stop is not None and stop.is_set():
        raise quality.Stopped()
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", **({} if card else {"CUDA_VISIBLE_DEVICES": ""})}
    command = [*(["nice", "-n", "19"] if low else []),
               sys.executable, "-W", "ignore", "-m", module, *map(str, args), "--progress"]
    # Its own process group, so that the workers it starts die with it.
    process = subprocess.Popen(command, cwd=quality.CODE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, start_new_session=True, pass_fds=quality_store.held())
    timer = Timer(seconds, _kill, (process,))
    timer.start()
    finished = Event()
    if stop is not None:
        Thread(target=_watch, args=(process, stop, finished), daemon=True).start()
    tail = deque(maxlen=20) if tail is None else tail
    try:
        for line in process.stdout:
            if line.startswith("PROGRESS "):
                _tag, ratio, detail = line.rstrip("\n").split(" ", 2)
                progress(float(ratio), detail)
            else:
                tail.append(line)
        code = process.wait()
    finally:
        finished.set()
        timer.cancel()
        if process.poll() is None:
            _kill(process)
    if code and stop is not None and stop.is_set():
        raise quality.Stopped()
    if code:
        quality.log.warning("%s ended with %s:\n%s", module, code, "".join(tail))
    return code


def time_limit(video, least):
    capture = cv2.VideoCapture(str(video))
    frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    capture.release()
    return max(least, frames * SECONDS_PER_FRAME)


def run_check(target, smooth=DEFAULT_SMOOTH, fixed=True, version="", progress=lambda ratio, detail: None,
              low=False, stop=None):
    with _working(target, smooth, fixed, version) as folder:
        # A folder of its own: the child of a server that was restarted lives on and
        # may still be writing its own. What such runs left behind is dropped.
        for left in folder.glob("qa.build*"):
            shutil.rmtree(left, ignore_errors=True)
        build = folder / f"qa.build.{uuid4().hex[:12]}"
        cast = Path(target["store"]) / "cast.json"
        derived = _member_cast(cast, target["members"])
        args = [folder / "motion.json", target["video"], "--out", build, "--workers", "1" if low else "2",
                "--raw", *(Path(rig) / "rig.json" for _n, _l, rig in target["members"]),
                # Only a camera: there is nobody to look for.
                *([] if target["members"] else ["--no-detector"]),
                # Nobody is rigged in a check of the camera alone: the members' list is not for it.
                *(["--cast", cast] if cast.is_file() and (target["members"] or not derived) else [])]
        polite = {"low": True, **({"stop": stop} if stop is not None else {})} if low else {}
        try:
            run_child("tools.rig_qa", args, progress,
                      time_limit(target["video"], quality.CHECK_SECONDS), **polite)
        except quality.Stopped:
            shutil.rmtree(build, ignore_errors=True)
            raise
        # Exit code 1 is also the verdict FAIL: what counts is a written report.
        if not (build / "report.json").is_file():
            shutil.rmtree(build, ignore_errors=True)
            raise quality.QualityError(quality.CHECK_FAILED)
        quality.publish(build, folder)
    _sweep(folder, target, smooth, fixed, version, "qa")


def _member_cast(path, members):
    """Without a cast somebody sent, the members are who must be rigged. True when the cast
    the store then holds is that list of members, not one that was sent."""
    try:
        if path.is_file() and not json.loads(path.read_text(encoding="utf-8")).get("derived"):
            return False
    except (ValueError, AttributeError):
        return False    # not ours to replace: rig_qa says what is wrong with it
    if not members:
        return True     # a list made earlier stays for the next check of the people
    path.parent.mkdir(parents=True, exist_ok=True)
    quality.write(path, json.dumps({"version": 1, "derived": True, "rig": [{"id": name} for name, _l, _f in members]}))
    return True


class Jobs:
    """Running checks and films of this process, one entry per key.

    Automatic runs (queue) go to executor.submit_idle. One a person asks for
    (start) takes over a run of the same key that has not begun, and stops an
    automatic one that has (executor.preempt), which then runs again later."""

    def __init__(self):
        self.lock = Lock()
        self.running = {}
        self.unstarted = {}         # key: (ticket, run, automatic, executor)
        self.again = {}             # key: (run, executor) of an automatic run to follow
        self.after = {}             # key: (run, executor) of a run a person asked for, to follow
        self.errors = {}
        self.begun = {}             # key: True while the run under way is an automatic one
        self.also = {}              # key: whom to tell when a run that answers them too has ended
        self.wanted = {}            # key: (run, executor) asked for while its automatic run is under way

    def _enter(self, key, run, automatic, executor):
        self.errors.pop(key, None)
        self.running[key] = {"progress": 0., "detail": quality.WAITING_IDLE if automatic else "Waiting for its turn",
                             "startedAt": time.time()}
        ticket = object()
        self.unstarted[key] = ticket, run, automatic, executor
        return ticket

    def start(self, key, run, executor, covers=True, changed=False, covered=None):
        """run(progress=...) is called on the executor. covers: it checks what an
        automatic run would, which is then dropped. changed: there is a new cast,
        which a run already begun did not read. covered(error) is told of the end
        of the run that answers this one when none of its own is to be made."""
        preempt = getattr(executor, "preempt", lambda: None)
        with self.lock:
            if key in self.running:
                waiting = self.unstarted.get(key)
                if not waiting and self.begun.get(key):
                    if covers and not changed:
                        getattr(executor, "keep", lambda: None)()     # asked for now: nothing stops it
                        if covered:             # the check asked for is the one under way
                            self.also.setdefault(key, []).append(covered)
                        self.wanted[key] = run, executor    # should it be stopped, it is still asked for
                        self.begun[key] = "joined"
                        return
                    self.after[key] = run, executor
                    preempt()
                    return
                if not (waiting and waiting[2]):
                    if not changed:
                        raise quality.Busy("Already running.")
                    if not waiting:             # one not begun will read it
                        self.after[key] = run, executor
                    elif covered:
                        self.also.setdefault(key, []).append(covered)
                    return
                if not covers:
                    self.again[key] = waiting[1], waiting[3]
            ticket = self._enter(key, run, False, executor)
        preempt()
        self._submit(key, ticket, executor.submit)

    def queue(self, key, run, executor):
        """An automatic run; with one of this key under way, once more after it."""
        with self.lock:
            if key in self.running:
                waiting = self.unstarted.get(key)
                if not (waiting and waiting[2]):      # one not begun reads the new data anyway
                    self.again[key] = run, executor
                    return
                # Unless it waits behind everything: data just made goes before old results.
                if not getattr(waiting[3], "behind", False) or getattr(executor, "behind", False):
                    return
            ticket = self._enter(key, run, True, executor)
        self._submit(key, ticket, executor.submit_idle)

    def _submit(self, key, ticket, submit):
        try:
            submit(self._run, key, ticket)
        except Exception:
            with self.lock:
                self.running.pop(key, None)
                self.unstarted.pop(key, None)
            raise

    def _report(self, key, ratio, detail):
        with self.lock:
            if key in self.running:
                self.running[key].update(progress=round(min(.99, float(ratio)), 3), detail=detail)

    def _run(self, key, ticket):
        with self.lock:
            entry = self.unstarted.get(key)
            if not entry or entry[0] is not ticket:
                return                  # taken over by another run
            del self.unstarted[key]
            _ticket, run, automatic, executor = entry
            self.begun[key] = automatic
            self.running[key]["detail"] = "Starting"
        stop = getattr(executor, "stop", None) if automatic else None
        began = time.monotonic()
        try:
            run(progress=lambda ratio, detail: self._report(key, ratio, detail),
                **({"stop": stop} if isinstance(stop, Event) else {}))
        except quality.Stopped:
            quality.log.warning("%s was stopped after %.0f s and starts again from nothing", key, time.monotonic() - began)
            with self.lock:
                if asked := self.wanted.pop(key, None):     # not back to the end of the automatic lane
                    self.after.setdefault(key, asked)
                else:
                    self.again.setdefault(key, (run, executor))
        except Exception as error:
            quality.log.exception("Job %s failed", key)
            with self.lock:
                self.errors[key] = str(error) if isinstance(error, quality.QualityError) else quality.CHECK_FAILED
        finally:
            with self.lock:
                self.running.pop(key, None)
                self.begun.pop(key, None)
                self.wanted.pop(key, None)
                follow, automatic = self.after.pop(key, None), False
                if not follow:
                    follow, automatic = self.again.pop(key, None), True
                if follow:          # under one lock: never idle in between
                    ticket = self._enter(key, follow[0], automatic, follow[1])
                told, error = ([], None) if follow else (self.also.pop(key, []), self.errors.get(key))
            for tell in told:
                tell(error)
            if follow:
                self._submit(key, ticket, follow[1].submit_idle if automatic else follow[1].submit)

    def entry(self, key):
        """What was given to the executor for the run of key that has not begun."""
        with self.lock:
            waiting = self.unstarted.get(key)
            return (self._run, (key, waiting[0])) if waiting else None

    def alive(self, run, args):
        """Whether an item of the executor is still a run to be made."""
        jobs = getattr(run, "__self__", None)
        return not isinstance(jobs, Jobs) or jobs.unstarted.get(args[0], (None,))[0] is args[1]

    def status(self, key):
        with self.lock:
            if key in self.running:
                waiting = self.unstarted.get(key)
                return {"state": "running", **self.running[key], "waiting": bool(waiting and waiting[2]),
                        "queued": bool(waiting),
                        "automatic": self.begun.get(key) is True,
                        "error": None}
            error = self.errors.get(key)
        return {"state": "error" if error else "idle", "progress": 0., "detail": None, "error": error}
