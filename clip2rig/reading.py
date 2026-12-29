"""A file that is there and cannot be read is not an empty one.

Whoever decides by a person's word gets Unreadable and refuses. Whoever only shows may answer
with less, but says so with failed(), so that nothing of that answer is kept. The count of such
reads is each thread's own: see product_list.Kept.
"""

import errno
import json
import os
from pathlib import Path
import threading
import time

# What says there is no such file. Every other error leaves unknown what is in it.
ABSENT = (FileNotFoundError, NotADirectoryError)
_state = threading.local()
# What may well be gone a moment later, and how long to wait before asking again.
TRANSIENT = {errno.EIO, errno.EMFILE, errno.ENFILE, errno.EINTR, errno.EAGAIN}
PAUSES = (.02, .1, .3)
# One that still failed after them is not passing: for this long it is tried once, or a list that
# reads it again and again waits each time.
REMEMBERED = 5
_failed = {}        # path: when it last failed so


def retried(work, path):
    """work(), a read or write of path, again after a short wait while it fails for a reason that passes."""
    key = str(path)
    recent = time.monotonic() - _failed.get(key, float("-inf")) < REMEMBERED
    for pause in (*(() if recent else PAUSES), None):      # None: the last try
        try:
            found = work()
        except OSError as error:
            if error.errno not in TRANSIENT:
                raise
            if pause is None:
                if not recent:      # not renewed: after a while it is retried again
                    _failed[key] = time.monotonic()
                raise
            time.sleep(pause)
        else:
            _failed.pop(key, None)
            return found


def failures():
    """How many reads of this thread have failed so far."""
    return getattr(_state, "failures", 0)


def failed(error):
    if not isinstance(error, ABSENT):
        _state.failures = failures() + 1


class Unreadable(OSError):
    """Counted as a failed read by being raised: catching it cannot forget to."""

    def __init__(self, path, error):
        failed(error)
        super().__init__(f"Cannot read {_named(path)} right now ({getattr(error, 'strerror', None) or error}), "
                         "so what it says is unknown: nothing was done. Try again; if it still fails, tell whoever runs "
                         "clip2rig.")


class Damaged(Unreadable):
    """Read, and not what was written there. Not counted: it stays so until the file changes."""

    def __init__(self, path):
        OSError.__init__(self, f"File {_named(path)} is damaged, so the answers in it are unknown: nothing was done "
                               "or overwritten. Repair that file, or delete it if no answer in it needs keeping.")


def _named(path):
    return "/".join(Path(path).parts[-2:])


def names(folder):
    """What a folder holds, sorted; nothing when there is no such folder. Path.glob answers a
    folder it cannot list with nothing, so it is not used where that would be believed."""
    try:
        return sorted(retried(lambda: os.listdir(folder), folder))
    except ABSENT:
        return []
    except OSError as error:
        raise Unreadable(folder, error) from error


def answers(path, default):
    """A file of what somebody answered. default only when there is no file: Unreadable when it cannot be
    read, Damaged when it does not hold what was written there. So it is never taken for empty, and whoever
    writes it after reading never writes over it."""
    try:
        found = json.loads(retried(lambda: Path(path).read_text(encoding="utf-8"), path))
    except ABSENT:
        return default
    except OSError as error:
        raise Unreadable(path, error) from error
    except ValueError as error:
        raise Damaged(path) from error
    if default is not None and not isinstance(found, type(default)):
        raise Damaged(path)
    return found
