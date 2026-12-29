"""A GPU that another program holds: how long one camera solve waits for it, and
what the solve has to remember about it.

Camera solves and tracking share one job queue (server.py), so whatever a solve
sleeps, every job behind it sleeps too. The allowance is therefore one per solve,
not one per shot, attempt or network: when it is spent the rest of the solve tries
each thing once and goes on without it.
"""

import itertools
import time
from contextlib import contextmanager
from contextvars import ContextVar

from clip2rig import card

# Seconds. Long enough for a short job of another program (a window, a batch of
# poses) to end, short enough that tracking queued behind is not held for long.
WAIT_BUDGET = 90.
STEP = 15.               # between two tries

_serials = itertools.count(1)
_current = ContextVar("camera_solve", default=None)


class Solve:
    def __init__(self, serial=0):
        self.serial, self.left = serial, WAIT_BUDGET
        self.windows = []        # (frames, halved) of the depth network, for the shot under way
        self.refused = False     # a stage that shot's 3D solve needs does not fit this card

    def shot_window(self):
        """What the depth network read at once since the last call, as camera.json
        keeps it; frames None when it did not run, noRoom when a 3D solve does not
        fit this card."""
        found, self.windows = self.windows, []
        refused, self.refused = self.refused, False
        return {"frames": min((frames for frames, _ in found), default=None),
                "halved": any(halved for _, halved in found), "noRoom": refused}


@contextmanager
def solve():
    """One allowance and one record for everything inside."""
    token = _current.set(Solve(next(_serials)))
    try:
        yield _current.get()
    finally:
        _current.reset(token)


def current():
    """The solve under way; outside one (tools, tests) each call stands alone."""
    return _current.get() or Solve()


def solving():
    return _current.get() is not None


def out_of_memory(error):
    return card.out_of_memory(error)


def when_room(action, undo=None):
    """The one place a camera solve calls a model on the card: action(), tried again while
    somebody else holds the card and the solve may still wait, then card.CardBusy. That is no
    Exception, so no handler on the way out can go on with a poorer camera. A try that fails on
    a card nobody else holds is made once more, then card.TooBig: waiting cannot help. undo()
    takes off the card what a failed try left there."""
    budget, alone = current(), 0
    while True:
        held = card.held()      # before as well as after: a program may let go just as we fail
        try:
            return action()
        except Exception as error:
            if not out_of_memory(error):
                raise
            said = str(error)
        # Outside the handler: there the traceback would keep the failed try's tensors.
        import torch

        if undo:
            undo()
        torch.cuda.empty_cache()
        card.release()
        alone = 0 if held or card.held() else alone + 1
        if alone == 2 or (alone and budget.left <= 0):
            raise card.TooBig(card.TOO_BIG) from RuntimeError(said)
        if alone:
            continue
        if budget.left <= 0:
            raise card.CardBusy(card.blame()) from RuntimeError(said)
        pause = min(STEP, budget.left)
        budget.left -= pause
        time.sleep(pause)
