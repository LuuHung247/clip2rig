"""rigctl's side of the server: one call, how long it is asked again, waiting for a job, saving what is read."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import unquote
from urllib.request import Request, urlopen

try:
    from tools import rig_route
except ImportError:     # run as a script
    import rig_route


BASE = os.environ.get("RIG_API", "http://127.0.0.1:5173").rstrip("/")
OUT = Path(__file__).resolve().parents[1] / ".runtime" / "agent"
POLL_SECONDS = 3
# While a command waits, a read that gets no answer is asked again until PATIENCE (a clock). WAITS: the command has
# something to wait for, because the server answered it or because all it does is look at work already started.
PATIENCE, WAITS = None, False
SHEETS = (1, None)  # of the last picture read: how many sheets there are, its size
DEADLINE = None     # the clock at which a command that watches work stops watching (--wait, --no-wait)
# Without a stated --wait a command waits for the work itself: {"seen": {path: last answer}, "at": clock at which
# nothing having changed means it stands still}; None when --wait says how long, or nothing is waited for.
FOLLOWS = None
WROTE = []          # (path, answer) of the writes the server accepted, for what to say when it then goes away


def call(path, method="GET", body=None, headers=None, raw=False):
    """A read is asked again while PATIENCE lasts; a write is sent once."""
    global WAITS
    once = lambda: asked(path, method, body, headers, raw)     # noqa: E731
    found = rig_route.steady(once, PATIENCE if WAITS else None, rig_route.Refusal, PATIENCE) if method == "GET" else once()
    WAITS = True
    if FOLLOWS is not None:
        follow(path, method, found)
    if method != "GET":
        WROTE.append((path, found))
    return found


def follow(path, method, found):
    """The server answered: its patience starts again, and what it said tells whether the work moves."""
    global PATIENCE
    if PATIENCE is not None:
        PATIENCE = time.monotonic() + rig_route.WAIT_SECONDS
    rig_route.moved(FOLLOWS, path, method, found)


def asked(path, method, body, headers, raw):
    request = Request(BASE + path, data=body, method=method, headers=headers or {})
    try:
        with urlopen(request, timeout=600) as response:
            data = response.read()
            global SHEETS
            SHEETS = (int(response.headers.get("X-Sheets") or 1), response.headers.get("X-Sheet-Size"))
            warning = response.headers.get("X-Export-Warning")
            if warning:
                print(f"WARNING: {unquote(warning).partition(chr(10) + 'Each range:')[0]}", file=sys.stderr)
    except HTTPError as error:
        detail = error.read().decode("utf-8", "replace")
        try:
            detail, said = json.loads(detail)["error"], True
        except (ValueError, KeyError, TypeError):
            said = False
        refuse(f"Error {error.code}: {detail}", method, error.code, busy_for(error), said)
    except (OSError, HTTPException) as error:
        refuse(f"Cannot reach clip2rig at {BASE} ({getattr(error, 'reason', error)}). Check that the server is running "
       "(docker compose -f compose.yaml -f compose.gpu.yaml up -d --wait) or set RIG_API", method, None)
    return data if raw else json.loads(data)


def busy_for(error):
    """Seconds after which the server says to ask again (503 with Retry-After), else None."""
    pause = error.headers.get("Retry-After") if error.code == 503 else None
    return None if pause is None else int(pause)


def refuse(message, method, status, again=None, said=False):
    if method != "GET" and (status is None or status >= 500):
        message = rig_route.lost_write(message)
    raise rig_route.Refusal(message, status, again, said)


def sheet_path(path, number):
    path = Path(path)
    return path if number == 1 else path.with_name(f"{path.stem}-{number}{path.suffix}")


def save_sheets(url, name, out=None, sizes=None):
    """Save every sheet of a picture the server splits, and return [(path, "WxH" or None)]. Every command that
    shows such a picture goes through here: one sheet of several is not what was asked to be looked at.
    sizes: [[w, h]] when known already; else the answers say how many there are."""
    number, count, saved = 1, len(sizes) if sizes else 1, []
    while number <= count:
        data = call(url + (("&" if "?" in url else "?") + f"sheet={number}" if number > 1 else ""), raw=True)
        if sizes:
            size = "x".join(map(str, sizes[number - 1]))
        else:
            count, size = SHEETS
        saved.append((save(data, sheet_path(name, number).name, out and sheet_path(out, number)), size))
        number += 1
    return saved


def picture_lines(saved):
    return [f"picture: {path}" + (f" ({size})" if size else "") for path, size in saved]


def pause(seconds=None):
    """Between two looks at work under way."""
    if DEADLINE is not None and time.monotonic() >= DEADLINE:
        raise rig_route.Unfinished
    time.sleep(POLL_SECONDS if seconds is None else seconds)


def job(job_id):
    return call(f"/api/videos/{job_id}")


def looked(job_id):
    """Remember the frame rate of the pictures shown, to say it with frame numbers."""
    fps = (job(job_id).get("media") or {}).get("fps")
    if fps:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{job_id}.fps").write_text(str(fps), encoding="utf-8")


def counted(job_id, state=None):
    """What a request that names frames sends: the rate they were looked at, else
    the version of the job as it is now."""
    note = OUT / f"{job_id}.fps"
    if note.is_file():
        return {"fps": float(note.read_text(encoding="utf-8"))}
    state = state or job(job_id)
    return {"anchorsVersion": state["anchorsVersion"]} if "anchorsVersion" in state else {}


def save(data, name, out=None):
    path = Path(out) if out else OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def wait(job_id, until):
    shown = None
    while True:
        state = job(job_id)
        running = next((s for s in state.get("stages", []) if s["status"] == "running"), None)
        line = rig_route.how_far(state)
        if running:
            line += f" · {running['label']} {round(running['progress'] * 100)}% {running.get('detail') or ''}"
        if line != shown:
            print(line, flush=True)
            shown = line
        # a failed run of somebody who has a rig leaves the job "complete", with why in "error"
        if state["status"] in until or state.get("error") and state["status"] == "ready":
            if state.get("error"):
                print_stopped(state)
                sys.exit(f"Error: {state['error']}\n{rig_route.NOT_APPLIED}")
            return state
        pause()


def print_stopped(state):
    """What was sent and waits in a stopped request, with how it is run again."""
    for left in state.get("stopped", []):
        if "repeat" in left or "ask" in left:
            print(f"  answer kept, not run yet ({left['reason']}): {left.get('repeat') or left['ask']}")


def print_report(report):
    print(f"{report['name']} · {report['method']} · skeleton on {report['visible_ratio'] * 100:.0f}% of {report['frames']} frames")
    if "full_joint_frames" in report:
        print(f"  All joints present: {report['full_joint_frames']}/{report['frames']} frames")
    labels = {"visible": "Has skeleton", "pose_rejected": "Person found, joints missing",
          "lost_track": "Looks like the track was lost", "out_of_view": "Looks like out of the picture",
          "unconfirmed": "Not settled"}
    for key, value in report["reasons"].items():
        print(f"  {labels.get(key, key):26s} {value['frames']:6d}  {value['ratio'] * 100:5.1f}%")
    if "tracking_recovered_frames" in report:
        print(f"  Frames where the person was found again: {report['tracking_recovered_frames']}")
    print("marks:", ", ".join(f"{a['frame']}{' (auto)' if a.get('auto') else ''}" for a in report["anchors"]) or "-")
    if report.get("gaps"):
        print("longest gaps (consecutive frames with no skeleton):")
        for gap in report["gaps"][:10]:
            print(f"  frame {gap['start']}-{gap['end']}  {gap['seconds']:5.1f}s  {labels.get(gap['reason'], gap['reason'])}")
    if report["weak_shots"]:
        print("weak shots (skeleton on under 70%):")
        for shot in report["weak_shots"]:
            print(f"  shot {shot['shot']:3d}  frame {shot['start']}-{shot['end']}  {shot['ratio'] * 100:5.1f}%  {'has a mark' if shot['anchored'] else 'no mark yet'}")


def who(args):
    return "user" if args.person else "agent"


def add_who(command):
    command.add_argument("--person", action="store_true",
                         help="a person's mark, only when a person runs this command; without it the mark is recorded as an agent's")
    command.add_argument("--agent", action="store_true", help=argparse.SUPPRESS)     # the default
