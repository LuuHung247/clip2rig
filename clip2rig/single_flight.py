"""One run for callers that ask the same thing at the same time.

A request whose caller has gone keeps running: the server cannot tell until it
writes the answer. So work is not stopped, it is shared: who asks again (a
reload, a retry, a poll) waits for the run under way instead of starting it
once more. Nothing is kept when it ends; what is worth keeping, the caller of
join() stores as before.
"""

from concurrent.futures import Future
from threading import Lock

_running = {}
_guard = Lock()


def join(key, make):
    """make(), or what the run of the same key that is under way returns or
    raises. key must name everything the answer depends on: who joins gets the
    answer about the data as it was when that run began."""
    with _guard:
        run = _running.get(key)
        if run is None:
            mine = _running[key] = Future()
    if run is not None:
        return run.result()
    try:
        value = make()
    except BaseException as error:
        mine.set_exception(error)
        raise
    else:
        mine.set_result(value)
        return value
    finally:
        with _guard:
            del _running[key]
