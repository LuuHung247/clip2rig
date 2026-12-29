"""Calling off a run that is queued or under way.

A run looks for the stop at its natural steps: between stages, at each progress
report and at each decoded frame. A child process it is reading from is killed
at once, so a blocked read ends too. Stopped is no Exception, so that no handler
of a failed run takes it for one.
"""

from contextlib import contextmanager
import threading

_current = threading.local()


class Stopped(BaseException):
    pass


class Ticket(threading.Event):
    """Set it and the run it stands for is not made, or stops."""

    def __init__(self):
        super().__init__()
        self._guard, self._children = threading.Lock(), set()
        self.future = self.on_stop = None
        self.started = self.done = False
        self.ending = False         # stopped because the server ends, not because anybody gave it up

    def set(self):
        self._stop()
        if self.on_stop:
            self.on_stop()

    def end(self):
        """The process ends: stop, but the run stays wanted."""
        self.ending = not self.is_set()
        self._stop()

    def _stop(self):
        with self._guard:
            super().set()
            children = list(self._children)
        for process in children:
            process.kill()


def current():
    return getattr(_current, "ticket", None)


@contextmanager
def watching(ticket):
    """This thread works for `ticket` inside the block."""
    before, _current.ticket = current(), ticket
    try:
        yield
    finally:
        _current.ticket = before


def finishing():
    """What is left is short and writes the results: from here the run is completed."""
    _current.ticket = None


def check():
    ticket = current()
    if ticket is not None and ticket.is_set():
        raise Stopped


def pause(seconds):
    """Wait, unless the run is called off meanwhile."""
    ticket = current()
    (ticket if ticket is not None else threading.Event()).wait(seconds)
    check()


@contextmanager
def child(process):
    """A child process of the run: killed when the run is called off."""
    ticket = current()
    if ticket is None:
        yield process
        return
    with ticket._guard:
        ticket._children.add(process)
        called_off = ticket.is_set()
    try:
        if called_off:
            process.kill()
        yield process
    finally:
        with ticket._guard:
            ticket._children.discard(process)
