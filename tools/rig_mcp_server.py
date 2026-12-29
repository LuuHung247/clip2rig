"""The MCP tools' side of the server: one call, how long it is asked again, waiting for a job."""

import json
import os
import time
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import unquote
from urllib.request import Request, urlopen

try:
    from tools import rig_route_state
except ImportError:     # run as a script
    import rig_route_state


BASE = os.environ.get("RIG_API", "http://127.0.0.1:5173").rstrip("/")
POLL_SECONDS = 3
MAX_WAIT = 540


class ToolError(Exception):
    def __init__(self, message, status=0, again=None, said=False):
        super().__init__(message)
        self.said = said            # the server answered with its own message
        self.again = again          # seconds after which a busy server says to ask again
        self.status = status        # HTTP status; None when no answer came


# While a tool waits, a read that gets no answer is asked again until PATIENCE (a clock). WAITS: the tool has
# something to wait for, because the server answered it or because all it does is look at work already started.
PATIENCE, WAITS = None, False
# {"seen", "at"} while a call with no stated seconds waits for the end of the work, see rig_route_state.moved.
FOLLOWS = None
WROTE = []          # (path, answer) of the writes the server accepted in this call


def wait_limit(seconds):
    """A stated wait is a limit; with none the work is waited for."""
    return float("inf") if seconds is None else max(0, int(seconds))


def call(path, method="GET", body=None, headers=None, raw=False, timeout=600, warnings=None):
    """A read is asked again while PATIENCE lasts; a write is sent once.
    warnings: a list that gets what the server says the file cannot do (X-Export-Warning)."""
    global PATIENCE, WAITS
    once = lambda: asked(path, method, body, headers, raw, timeout, warnings)     # noqa: E731
    until = PATIENCE if WAITS else None
    found = rig_route_state.steady(once, until, ToolError, PATIENCE) if method == "GET" else once()
    WAITS = True
    if method != "GET":
        WROTE.append((path, found))
    if FOLLOWS is not None:
        PATIENCE = time.monotonic() + MAX_WAIT      # it answered: a silent server is still given up on
        rig_route_state.moved(FOLLOWS, path, method, found)
    return found


def asked(path, method, body, headers, raw, timeout, warnings):
    request = Request(BASE + path, data=body, method=method, headers=headers or {})
    try:
        with urlopen(request, timeout=timeout) as response:
            data = response.read()
            if warnings is not None and response.headers.get("X-Export-Warning"):
                warnings.append(unquote(response.headers["X-Export-Warning"]))
    except HTTPError as error:
        detail = error.read().decode("utf-8", "replace")
        try:
            detail, said = json.loads(detail)["error"], True
        except (ValueError, KeyError, TypeError):
            said = False
        again = error.headers.get("Retry-After") if error.code == 503 else None
        raise refusal(f"API {error.code}: {detail}", method, error.code, None if again is None else int(again),
                      said) from None
    except (OSError, HTTPException) as error:
        raise refusal(f"Cannot reach clip2rig at {BASE} ({getattr(error, 'reason', error)}). Run: docker compose "
                      "-f compose.yaml -f compose.gpu.yaml up -d --wait", method, None) from None
    return data if raw else json.loads(data)


def refusal(message, method, status, again=None, said=False):
    if method != "GET" and (status is None or status >= 500):
        message = rig_route_state.lost_write(message)
    return ToolError(message, status, again, said)


def post_json(path, payload):
    return call(path, "POST", json.dumps(payload).encode(), {"Content-Type": "application/json"})


def running_line(state):
    stage = next((s for s in state.get("stages", []) if s["status"] == "running"), None)
    line = rig_route_state.how_far(state)
    if stage:
        line += f" · {stage['label']} {round(stage['progress'] * 100)}%"
    return line


def poll(job, until, seconds):
    deadline = time.monotonic() + seconds
    while True:
        state = call(f"/api/videos/{job}")
        if state.get("error") and state["status"] != "running":
            raise ToolError(f"Error: {state['error']}\n{rig_route_state.NOT_APPLIED}")
        if state["status"] in until:
            return state, True
        if time.monotonic() >= deadline:
            return state, False
        time.sleep(POLL_SECONDS)


def summary(job):
    report = call(f"/api/videos/{job}/report")
    reasons = {key: value["frames"] for key, value in report["reasons"].items() if value["frames"]}
    return {"job": job, "status": "complete", "frames": report["frames"],
            "visible_ratio": report["visible_ratio"], "reasons": reasons,
            "anchors": len(report["anchors"]), "next": "rig_queue"}


# ---- tools ---------------------------------------------------------------

def counted(job):
    """What a request that names frames sends: which count of frames it means."""
    state = call(f"/api/videos/{job}")
    return {"anchorsVersion": state["anchorsVersion"]} if "anchorsVersion" in state else {}


def text(payload):
    return [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]
