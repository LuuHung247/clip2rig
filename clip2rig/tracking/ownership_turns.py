"""One video is read at a time: who somebody waits for reads before what is decided behind."""

import threading
from collections import Counter
from contextlib import contextmanager


# The video is read for one scene at a time: four read at once take four times the memory. Who somebody
# waits for reads before what is decided behind (behind()).
_turn = threading.Condition()
_reading, _line = False, []        # is a video being read; [(behind, owned folder)] of those waiting to
_wanted = Counter()                # {owned folder: requests that are at it}
_here = threading.local()          # behind: nobody waits for this thread; owned: the scene it decides


@contextmanager
def behind():
    """What this thread decides inside nobody waits for, until somebody asks for the same scene."""
    before, _here.behind = getattr(_here, "behind", False), True
    try:
        yield
    finally:
        _here.behind = before


@contextmanager
def _asking(owned):
    if getattr(_here, "behind", False):
        yield
        return
    with _turn:
        _wanted[str(owned)] += 1
        _turn.notify_all()      # a reading behind for this scene is now waited for
    try:
        yield
    finally:
        with _turn:
            _wanted[str(owned)] -= 1


def _waited_for(reader):
    unasked, owned = reader
    return not unasked or _wanted[owned] > 0


def _take():
    """With _turn held: wait in line until nobody reads and nobody waited for is ahead."""
    global _reading
    me = (getattr(_here, "behind", False), getattr(_here, "owned", None))
    _line.append(me)        # looked at by the others: who is waited for is told as it is now
    while _reading or not _waited_for(me) and any(map(_waited_for, _line)):
        _turn.wait()
    _line.remove(me)
    _reading = True


def _leave():
    global _reading
    _reading = False
    _turn.notify_all()


def give_way():
    """Between reads: a reading nobody waits for lets whoever is waited for go first."""
    with _turn:
        me = (getattr(_here, "behind", False), getattr(_here, "owned", None))
        if getattr(_here, "reading", False) and not _waited_for(me) and any(map(_waited_for, _line)):
            _leave()
            _take()


@contextmanager
def _video_turn():
    with _turn:
        _take()
    _here.reading = True
    try:
        yield
    finally:
        _here.reading = False
        with _turn:
            _leave()
