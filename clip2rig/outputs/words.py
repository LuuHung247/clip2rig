"""What a product's state and quality are called, in plain words. Frames are
counted from 1, as everywhere a person reads them."""

import re

FRAMES = re.compile(r"(?:\s*Seen at)?[,:]?\s*(?:(?:film )?frames?\s*)?\d+-\d+(?:,\s*\d+-\d+)*")
BUSY_WORDS = {"uploading": "Uploading", "preparing": "Preparing", "running": "Processing"}
VERDICTS = {"PASS": "Passed", "LOOK": "Needs a look", "FAIL": "Not passed"}
WAITING, CHECKING, NOT_YET, READING = "Waiting to be checked", "Checking", "Not checked", "Reading again"
UNREADABLE = "Could not read the result"
# Of earlier data, or drawn before the code of the exports or of the film changed.
EARLIER_FILM = "Preview film of the earlier run, may differ from the downloaded file"
FILMS = {"current": "Preview film", "redraw": EARLIER_FILM,
         "old": EARLIER_FILM}


def clock(seconds):
    """1:18, and with a tenth where a frame is meant: 1:18.4"""
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def moment(frame, fps):
    seconds = frame / fps
    return f"{clock(seconds)}.{int(seconds * 10) % 10}"


def percent(value):
    return f"{round(100 * min(1, max(0, value or 0)))} %"


def _building(build):
    """A scene being made: how far all its people are, or, for one not made yet, why nobody is in it."""
    if not build:
        return None
    people = build["people"]
    if any(person["state"] in ("waiting", "running") for person in people):
        progress = sum(person["progress"] for person in people) / len(people)
        doing = "Building the scene" if any(person["state"] == "running" for person in people) else "Waiting to build the scene"
        return {"code": "running", "text": f"{doing} {percent(progress)}", "progress": progress}
    failed = next((person for person in people if person["state"] == "failed"), None)
    if failed and not build["scene"]:
        return {"code": "failed", "text": f"Failed: {failed['name']}: {failed['error']}", "progress": 0}
    return None


def state(entry, camera=None):
    """{"code", "text", "progress"} of the work on a product. camera: the state of a solve under way."""
    if building := _building(entry.get("build")):
        return building
    jobs = [(member["id"], member["job"]) for member in entry["members"]]
    busy = [job for _id, job in jobs if job["status"] in BUSY_WORDS]
    if busy:
        if all(job.get("place") for job in busy):     # nothing of it is being worked on
            return {"code": "running", "text": f"Waiting · place {min(job['place'] for job in busy)}",
                    "progress": 0}
        progress = sum(job["progress"] or 0 for job in busy) / len(busy)
        first = min(busy, key=lambda job: list(BUSY_WORDS).index(job["status"]))
        return {"code": "running", "text": f"{BUSY_WORDS[first['status']]} {percent(progress)}", "progress": progress}
    if camera:
        return {"code": "running", "text": f"Solving the camera {percent(camera['progress'])}",
                "progress": camera["progress"]}
    failed = next(((person, job["error"]) for person, job in jobs if job["error"]), None)
    if failed or any(job["status"] == "error" for _id, job in jobs):
        person, why = failed or ("", "unknown reason")
        who = f"{person}: " if entry["kind"] == "scene" and person else ""
        return {"code": "failed", "text": f"Failed: {who}{why}", "progress": 0}
    if any(job["status"] != "complete" for _id, job in jobs):
        return {"code": "ready", "text": "No skeleton yet", "progress": 0}
    return {"code": "done", "text": "Done", "progress": 1}


def _note(part, item):
    """Without the frame numbers in it: the entry has its own, and those of a note count from 0."""
    note = part.get("note") or item.get("about") or item.get("note") or ""
    return FRAMES.sub("", note).strip()


def _stands(part):
    """A person confirmed it about what was measured before, and nobody has answered since: it still counts."""
    earlier = part.get("earlier", {})
    return part["decision"] is None and earlier.get("decision") == "confirmed" and earlier.get("by") == "person"


def places(found, fps):
    """The places a report names, one entry each; dismissed ones are left out."""
    out = []
    for item in found.get("findings", ()):
        for part in item.get("ranges") or [item]:
            if "dismissed" in (item["decision"], part["decision"]):
                continue
            confirmed = "confirmed" in (item["decision"], part["decision"]) or _stands(part)
            note = _note(part, item)
            out.append({
                "person": part["person"] if part["person"] != "?" else None,
                "from": part["start"] + 1, "to": part["end"] + 1,
                "fromTime": moment(part["start"], fps), "toTime": moment(part["end"], fps),
                "what": item.get("fault") or item["meaning"], **({"note": note} if note else {}),
                "serious": confirmed or item["severity"] == "high", "confirmed": confirmed,
                **({"picture": item["picture"]} if item.get("picture") else {})})
    return sorted(out, key=lambda place: (not place["serious"], place["from"]))


def status(verdict, count=0, previous=None, job=None):
    """{"state", "mark", "text"} of a product's check: the one wording of the list, /outputs and the panel.
    verdict: of the data as it is. previous: what an older result said, in words. job: quality_run.Jobs.status()
    state: checked, waiting, checking, outdated, failed or unchecked. mark: short; text: with the old result."""
    job = job or {}
    running, waiting = job.get("state") == "running", job.get("waiting") or job.get("queued")
    if verdict in VERDICTS and (not running or waiting):
        said = f"{VERDICTS[verdict]}, {count} place{'s' * (count > 1)}" if count else VERDICTS[verdict]
        return {"state": "checked", "mark": said, "text": said}
    error = None
    if running:
        state = "waiting" if waiting else "checking"
        mark = (WAITING if waiting else CHECKING) + (" again" if previous else "")
        mark += "" if waiting else f" {percent(job['progress'])}"
    elif job.get("error"):
        state, mark, error = "failed", "Could not check", job["error"]
    else:
        state, mark = ("outdated", f"{NOT_YET} again") if previous else ("unchecked", NOT_YET)
    text = f"{mark}: {error}" if error else mark
    return {"state": state, "mark": mark, "text": f"{text} · earlier result: {previous} (out of date)" if previous else text}


def quality(found, fps):
    """What is kept of quality.state()."""
    verdict = found["verdict"]
    listed = places(found, fps) if fps else []
    serious = sum(place["serious"] for place in listed)
    count = serious if verdict == "FAIL" else len(listed) if verdict == "LOOK" else 0
    unchecked = found.get("unchecked")
    out = {"verdict": verdict, "count": count, "places": listed,
           # A check can fail without a frame range: coverage, or a camera that does not fit.
           "blockers": [f"{item.get('fault') or item['rule']} {item['detail']}".strip()
                        for item in found.get("blockers", ()) if item["status"] == "FAIL"] if verdict == "FAIL" else [],
           "unchecked": unchecked.partition("not checked: ")[2] or None if unchecked else None}
    chosen = found.get("chosen") if verdict in VERDICTS else None
    previous = found.get("previous") if verdict not in VERDICTS else None
    stale = next((code for code, word in VERDICTS.items() if word == previous), None)
    out = {**out, **({"stale": stale} if stale else {}), **status(verdict, count, previous)}
    if chosen:      # nobody was asked who else is there: the verdict says over whom it was reached
        said = chosen_text(chosen)
        out["text"] = f"{out['text']} · {said[0].lower()}{said[1:]}"      # the row's mark stays terse
    return out


def chosen_text(count):
    return f"Checked {count} people you chose"


def reading():
    """While the result is being read, for the first time or again: what was known may be of other data."""
    return {"verdict": "UNCHECKED", "count": 0, "places": [], "blockers": [], "unchecked": None,
            "state": "reading", "mark": READING, "text": READING}


def earlier(film):
    """The same film, not taken for the one of the data as it is."""
    return {**film, "state": "redraw", "text": EARLIER_FILM} if film["state"] == "current" else film


def checking(quality_, job):
    """The same, while its check runs or after it failed. job: quality_run.Jobs.status()"""
    if job.get("state") not in ("running", "error"):
        return quality_
    return {**quality_, **status(quality_["verdict"], quality_["count"], VERDICTS.get(quality_.get("stale")), job)}
