"""The graphics card, which other programs use too.

Before a heavy stage the run lets go of what it holds and does not need, and
waits, with a line saying so, while the card has too little room (wait). A
stage never goes on with a smaller reader or on the CPU instead.

A card that runs out in the middle of a stage: the smallest piece that can be
made anew from its start (a chunk, a frame, a load, else the run) lets go, waits
and is made again (again, retry). A run has one budget (one_budget): a few
repeats and one waiting time, shared by its pieces and the waits before stages.

Who holds the card is counted per process (programs), and a message says only
what was counted.

No wait here takes .runtime/gpu.lock: whoever holds that file may be the one
calling this server.

What each stage needs was measured on a 4 GB card (NEED). A card with that much free starts at once.
"""

from contextlib import contextmanager
import ctypes
from functools import lru_cache
import gc
import logging
import re
import sys
from threading import Event, local
import time

from clip2rig import stop
from clip2rig.tracking.memory import _let_go as drop_frames, give_back

GB = 1024 ** 3
# Free memory a stage starts with, the process's own context not counted: it is there already.
NEED = {stage: int(mib * 1024 ** 2) for stage, mib in {
    "follow": 1100,     # detector, RTMPose and SAM 2; also the shot finder and a scan for people
    "fab": 3000,        # FAB, loading or reading: 2992 reserved (expandable segments, compose.gpu.yaml)
    "depth": 1000,      # Depth Anything 3 (camera)
    "cuts": 450, "gravity": 500,
    "frame": 450,       # one more frame of models already loaded; not measured apart
    "clean": 1300,      # filling: 510 measured at 480 rows; estimated for 899, the largest filled at full size
}.items()}
POLL = 3.
# Long enough for a render or another tool's batch to end; no longer, because the queue has
# one worker and everything behind it waits too. A person can cancel before.
LIMIT = 600.
# Before each repeat of a piece the card ran out under: at once, then longer, for a program that
# lets go and takes again. A run has as many repeats as there are pauses.
PAUSES = (0., 15., 45.)
RAN_OUT = "The graphics card ran out of memory midway, waiting to do it again"
# Other programs holding no more than this are the desktop. Measured on the 4 GB card: Xorg and a
# remote desktop, 168 MiB.
DESKTOP = 400 * 1024 ** 2
# Taken on the card to see which of its processes this one is.
PROBE = 64 * 1024 ** 2
PROBE_AGAIN = 60.      # seconds: a look that told nothing is not repeated at every frame
TOO_BIG = "This graphics card does not have enough memory for this step"
CLOSE = "Close Moho, Blender, games or other programs using the graphics card, then press Run again."
FULL = f"Another program still holds the graphics card. {CLOSE}"
UNSURE = ("The graphics card ran out of memory. It is not clear whether the video is too large or another program is "
          "using the card. Press Run again.")

waiting = Event()          # a run only waits: what needs no card may go on
_hearing = local()
log = logging.getLogger(__name__)


class CardBusy(BaseException):
    """The card never had room. The message says what to close. No Exception, as stop.Stopped: a
    handler that goes on with something worse must not take it for a failure of its own."""


def out_of_memory(error):
    """By type name or message: torch, the CUDA driver, ONNX Runtime and cuBLAS each say it in their own way."""
    text = str(error).lower().replace("_", " ")
    if type(error).__name__ in ("OutOfMemory", "OutOfMemoryError"):
        return True
    if any(words in text for words in ("out of memory", "resource allocation failed", "alloc failed",
                                       "cudaerrormemoryallocation")):
        return True
    if re.search(r"\bcuda (error|failure)( code)? 2\b", text):     # CUDA's number for it
        return True
    # What cuDNN said of its handle on a full card; its other statuses are other faults.
    if "cudnn failure 4000" in text and "cudnncreate" in text:
        return True
    # ONNX Runtime says this of the host's memory too: only what names the card counts.
    return "failed to allocate memory" in text and any(name in text for name in ("cuda", "cudnn", "cublas", "gpu"))


class _Process(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong),
                ("gpu_instance", ctypes.c_uint), ("compute_instance", ctypes.c_uint)]


@lru_cache(maxsize=1)
def _nvml():
    """The driver's library, opened once: held() is asked before every frame."""
    nvml = ctypes.CDLL("libnvidia-ml.so.1")
    if nvml.nvmlInit_v2():
        raise OSError("NVML does not start")
    return nvml


def _listed():
    """{pid: bytes} of every process the driver lists on the first card; None when it cannot be read.
    The ids are the host's, not those a container gives its processes."""
    try:
        nvml = _nvml()
        device, found = ctypes.c_void_p(), {}
        if nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(device)):
            return None
        for kind in ("Compute", "Graphics"):
            read = getattr(nvml, f"nvmlDeviceGet{kind}RunningProcesses_v3")
            count, entries = ctypes.c_uint(256), (_Process * 256)()
            if read(device, ctypes.byref(count), entries):
                return None
            for entry in entries[:count.value]:
                if entry.used == 2 ** 64 - 1:       # the driver does not say
                    return None
                found[entry.pid] = max(found.get(entry.pid, 0), entry.used)
        return found
    except (OSError, AttributeError):
        return None


_own, _looked = None, -PROBE_AGAIN


def _own_pid(torch):
    """The id the driver lists this process under: the one that grows when it takes memory. None
    when that cannot be seen; once seen it is kept, else looked for again after PROBE_AGAIN."""
    global _own, _looked
    if _own is None and time.monotonic() - _looked >= PROBE_AGAIN:
        _looked = time.monotonic()
        try:
            torch.cuda.empty_cache()
            # more than torch keeps free for itself, so the driver must give
            size = torch.cuda.memory_reserved() - torch.cuda.memory_allocated() + PROBE
            before = _listed()
            if before is None:
                return None
            block = torch.empty(size, dtype=torch.uint8, device="cuda")
            after = _listed()
            del block
            torch.cuda.empty_cache()
        except Exception:           # no room to see it with, or no card after all
            return None
        if after is not None:
            grown = [pid for pid, used in after.items() if used - before.get(pid, 0) >= PROBE]
            if len(grown) == 1:
                _own = grown[0]
    return _own


def _cuda():
    """torch, when this process has a card."""
    try:
        import torch

        return torch if torch.cuda.is_available() else None
    except (ImportError, RuntimeError):
        return None


def identify():
    """See which process of the card this one is while there is room to."""
    torch = _cuda()
    if torch is not None:
        _own_pid(torch)


def programs():
    """[(pid, bytes)] the other processes hold on the card, largest first. None when this process
    cannot be told apart from them."""
    torch = _cuda()
    mine = None if torch is None else _own_pid(torch)
    listed = None if mine is None else _listed()
    if listed is None:
        return None
    return sorted(((pid, used) for pid, used in listed.items() if pid != mine), key=lambda one: -one[1])


def others():
    """Bytes of the card other processes hold; None when it cannot be told."""
    listed = programs()
    return None if listed is None else sum(used for _, used in listed)


def held():
    """Whether somebody else holds more than a desktop does; unknown counts as yes."""
    share = others()
    return share is None or share > DESKTOP


def holders(listed):
    """What was counted of the other programs, in words; nothing when nothing was."""
    if listed is None:
        return ""
    if not listed:
        return "No other program was measured holding the card."
    each = ", ".join(f"PID {pid}: {used >> 20} MiB" for pid, used in listed)
    return f"Other programs were measured holding {sum(used for _, used in listed) >> 20} MiB ({each})."


def blame():
    """Why the card had no room, saying only what was counted."""
    listed = programs()
    if listed is None:
        return f"{UNSURE} {CLOSE}"
    return f"{FULL if sum(used for _, used in listed) > DESKTOP else UNSURE} {holders(listed)}"


class TooBig(RuntimeError):
    """The stage failed on a card nobody else held: it does not fit, and a retry fails the same
    way. A stage that can be done without is, as on any other failure of it."""


def taken(error):
    """The card ran out because somebody else holds it: nothing to do without, only to wait."""
    return out_of_memory(error) and held()


def unfit(error):
    """The stage does not fit this card."""
    return isinstance(error, TooBig) or (out_of_memory(error) and not held())


NO_CARD = "No graphics card found"


class GiveWay(BaseException):
    """Work nobody waits for leaves the line to who does; it is queued again."""


_told = Event()


def tell_missing():
    """Say once per start of the server that the card does not work."""
    if not _told.is_set() and missing():
        _told.set()
        log.warning("%s: the part that needs the card is skipped or runs on the CPU.", NO_CARD)


def missing():
    """A GPU build on a machine whose card does not work: nothing to wait for."""
    try:
        import onnxruntime
        import torch
    except ImportError:
        return False
    return "CUDAExecutionProvider" in onnxruntime.get_available_providers() and not torch.cuda.is_available()


@contextmanager
def giving_way(wanted, leaving):
    """For work nobody waits for: a wait on this thread ends with leaving() once wanted() says so."""
    before, _hearing.aside = getattr(_hearing, "aside", None), (wanted, leaving)
    try:
        yield
    finally:
        _hearing.aside = before


def free():
    """Bytes free on the card, 0 when it is too full to say; None without a card."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return torch.cuda.mem_get_info()[0]
    except ImportError:
        return None
    except RuntimeError as error:       # the first look makes a context, which a full card refuses
        return 0 if out_of_memory(error) else None


def release():
    """Give back what is only kept for later: freed blocks of the card and of the host."""
    give_back()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


@contextmanager
def telling(listener):
    """listener(text) hears, on this thread, why nothing moves; listener(None) when the wait ends."""
    before, _hearing.listener = getattr(_hearing, "listener", None), listener
    try:
        yield
    finally:
        _hearing.listener = before


def _say(text):
    listener = getattr(_hearing, "listener", None)
    if listener is not None:
        listener(text)
    elif text:
        log.warning(text)


def say(text):
    """Tell whoever watches this thread's run why it is slow."""
    _say(text)


class Budget:
    """What a run may still spend on a card that has no room: repeats and seconds of waiting."""

    def __init__(self):
        self.repeats, self.spent = 0, 0.


@contextmanager
def one_budget():
    """One Budget for everything done on this thread inside; an inner one is the outer."""
    before = getattr(_hearing, "budget", None)
    _hearing.budget = Budget() if before is None else before
    try:
        yield _hearing.budget
    finally:
        _hearing.budget = before


def _give_way():
    aside = getattr(_hearing, "aside", None)
    if aside is not None and aside[0]():
        raise aside[1]()


def wait(stage, limit=None, ours=0):
    """Return once the card has room for `stage` (a key of NEED); CardBusy after limit seconds,
    else LIMIT, and never beyond what the run's budget has left. ours: bytes of that need this
    process holds already. Called off with the run (stop.Stopped)."""
    need = max(0, NEED[stage] - ours)
    release()
    have = free()
    if have is None or have >= need:
        return
    with one_budget() as budget:
        limit = min(LIMIT if limit is None else limit, LIMIT - budget.spent)
        started = time.monotonic()
        waiting.set()
        try:
            while have is not None and have < need:
                _give_way()
                if time.monotonic() - started >= limit:
                    raise CardBusy(blame())
                _say(f"The graphics card is busy: about {need / GB:.1f} GB needed, {have / GB:.1f} GB free, waiting")
                stop.pause(POLL)
                release()
                have = free()
        finally:
            budget.spent += time.monotonic() - started
            waiting.clear()
            _say(None)


def kept():
    """Bytes of the card this process's tensors hold."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return 0
    return torch.cuda.memory_allocated()


def _pause(seconds):
    """Wait, leaving the line to a person's work as soon as there is some."""
    until = time.monotonic() + seconds
    waiting.set()
    try:
        _say(RAN_OUT)
        while True:
            _give_way()
            left = until - time.monotonic()
            if left <= 0:
                return
            stop.pause(min(POLL, left))
    finally:
        waiting.clear()
        _say(None)


def retry(stage, let_go=None):
    """True once a piece the card ran out under may be made again, with room for `stage`; False when
    the run has had its repeats or its time. CardBusy when the waiting time ends first. let_go():
    frees what the piece holds."""
    with one_budget() as budget:
        stop.check()
        if budget.repeats >= len(PAUSES) or budget.spent >= LIMIT:
            return False
        pause = PAUSES[budget.repeats]
        budget.repeats += 1
        if let_go is not None:
            let_go()
        release()
        ours, have = kept(), free()
        if pause and (have is None or have >= NEED[stage] - ours):
            # room already: the other may be between two pieces of its own
            started = time.monotonic()
            try:
                _pause(min(pause, LIMIT - budget.spent))
            finally:
                budget.spent += time.monotonic() - started
        wait(stage, None, ours)
        stop.check()
        return True


def again(stage, action, let_go=None):
    """action(), made again from its start with room for `stage` when the card ran out under it,
    so action must give the same result however often it is begun. CardBusy when the run's repeats
    or time are used up. A card nobody else holds gets one repeat, then the error itself."""
    alone = 0
    with one_budget():
        while True:
            before = held()     # before as well as after: a program may let go just as we fail
            try:
                return action()
            except Exception as error:
                if not out_of_memory(error):
                    raise
                log.warning("The card ran out during %s: %s", stage, error)
                drop_frames(error)      # they hold tensors on the card
                release()
                alone = 0 if before or held() else alone + 1
                if alone == 2:
                    raise
                said = str(error)
            # outside the handler: nothing of the failed try is held any longer
            if not retry(stage, let_go):
                raise CardBusy(blame()) from RuntimeError(said)
