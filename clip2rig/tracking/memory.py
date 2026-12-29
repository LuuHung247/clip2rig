"""Let go of what a job held: its models and its freed host memory.

The server is one long process. After a job it held 9 to 10 GB with nothing
running: glibc keeps freed blocks in per-thread arenas instead of returning
them, and a tracking job allocates from dozens of threads.
"""

import ctypes
import functools
import gc
import logging
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Lock, Timer


def give_back():
    """Collect garbage, then return free heap pages. False where the C library
    has no malloc_trim."""
    gc.collect()
    try:
        ctypes.CDLL(None).malloc_trim(0)
        return True
    except (OSError, AttributeError):
        return False


# Models on the card. A job that succeeds drops most of them on the way; one
# that fails, or has nothing for FAB to read, does not, and DA3 then has no room
# beside them and quietly does worse. Every job therefore starts and ends
# without them.
CARD_MODELS = (("clip2rig.tracking.sam_video", "predictor"),
               ("clip2rig.tracking.detectors", "models"),
               ("clip2rig.tracking.detectors", "second_reader"),
               ("clip2rig.pose.fab_reader", "reader"))
# Models in host memory: what a camera solve keeps for its next shot (about
# 0.85 GB) and the detector of requests made while a job had the card. They stay
# while jobs are waiting; a FAB load drops them, being where a job's memory peaks.
HOST_MODELS = (("clip2rig.camera.da3", "_on_cpu"), ("clip2rig.camera.masks", "_yolox"),
               ("clip2rig.camera.gravity", "_model"), ("clip2rig.camera.cuts", "network"),
               ("clip2rig.tracking.detectors", "cpu_detector"))
# A request that reads a few frames keeps the models this long for the next one.
REQUEST_IDLE_SECONDS = 30.


def release_card():
    """Drop the models on the card and give freed memory back. Never raises: it
    runs around a job, whose own result or error must stand."""
    _release(CARD_MODELS)


def release_models():
    """release_card, and the models in host memory too."""
    _release(CARD_MODELS + HOST_MODELS)


def _release(caches):
    def empty_card():
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    for module, name in caches:
        _try(lambda: module in sys.modules and getattr(sys.modules[module], name).cache_clear())
    _try(gc.collect)          # before the card's cache is emptied
    _try(empty_card)
    _try(give_back)


def _try(step):
    try:
        step()
    except Exception:
        logging.warning("Could not release memory after a job", exc_info=True)


# Who is using the models: queued and running jobs, and requests. The last one
# to leave releases them, so that jobs and requests in a row load them once.
_users = 0
_jobs = 0          # the queued and running jobs among them
_later = None
_users_lock = Lock()
# Held by a request while it uses the card; a starting job waits for it.
_card_lock = Lock()


def _enter(job=False):
    global _users, _jobs, _later
    with _users_lock:
        _users += 1
        _jobs += job
        if _later:
            _later.cancel()
            _later = None


def _leave(idle_seconds=0., job=False):
    """Release once nobody is left, at once or after idle_seconds of that.
    Releases run under the lock, so that none drops what a newcomer loaded."""
    global _users, _jobs, _later
    with _users_lock:
        _users -= 1
        _jobs -= job
        if _users:
            return
        if idle_seconds:
            _later = Timer(idle_seconds, _release_if_idle)
            _later.daemon = True
            _later.start()
        else:
            release_models()


def _release_if_idle():
    with _users_lock:
        if not _users:
            release_models()


def _let_go(error):
    """Free what a failed job's frames hold, tensors on the card included."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        traceback.clear_frames(error.__traceback__)
        error = error.__cause__ or error.__context__


@contextmanager
def request_detector(directory):
    """The person detector for work on a request's thread. While no job is queued
    or running it is the card's; otherwise one on the CPU, so that the request
    neither waits nor takes memory the job needs. Do the reading inside the with
    block and keep no reference to the detector after it."""
    from clip2rig.tracking.detectors import cpu_detector, models

    if not _jobs:
        with _card_lock:
            if not _jobs:
                detector = models(directory)[0]
                if not _jobs:
                    yield detector
                    return
                detector = None          # a job arrived while it was loading
                models.cache_clear()
    yield cpu_detector(directory)


def borrows_models(function):
    """For work on a request's thread, outside the job queue."""
    @functools.wraps(function)
    def borrowing(*args, **kwargs):
        _enter()
        try:
            return function(*args, **kwargs)
        finally:
            _leave(REQUEST_IDLE_SECONDS)

    return borrowing


class JobExecutor(ThreadPoolExecutor):
    """An executor whose jobs start and end with nothing of ours on the card,
    and which releases the host's models too when its last job ends."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.line = {}          # what has not begun, in its order

    def ahead(self, wanted):
        """(how many jobs run before it, its fn) of the first one not begun that
        wanted(fn, args) picks, or None."""
        return next(((before, fn) for before, (fn, args) in enumerate(list(self.line.values()))
                     if wanted(fn, args)), None)

    def submit(self, fn, /, *args, **kwargs):
        entry = object()

        def job():
            self.line.pop(entry, None)
            try:
                with _card_lock, _users_lock:
                    release_card()          # what a request left there
                return fn(*args, **kwargs)
            except BaseException as error:
                _let_go(error)
                raise
            finally:
                with _users_lock:
                    release_card()
                _leave(job=True)

        _enter(job=True)
        self.line[entry] = fn, args
        try:
            future = super().submit(job)
        except BaseException:
            self.line.pop(entry, None)
            _leave(job=True)
            raise

        def dropped(done):
            if done.cancelled():
                self.line.pop(entry, None)
                _leave(job=True)

        future.add_done_callback(dropped)
        return future
