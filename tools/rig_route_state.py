"""What the route knows about one scene: how to wait for it, what still waits for the agent, and the exit code.

Used by rig_route (rigctl) and rig_route_mcp, so both say the same thing. A refusal is read as "not
there" only for ABSENT; anything else is unknown, never absent, done or failed."""
import sys
import time

POLL_SECONDS = 3
NOT_APPLIED = ("The run failed, so what was just sent is not applied: unless there is a run-again command for it, send it "
               "again (answer, mark or points).")
PERSONS_REQUEST = "Not an answer held for an agent: only a person can run it again or drop it."
# FOR_PERSON: the agent's part is done, and what is left waits for a person.
DONE, FAILED, USAGE, ANSWER, RUNNING, FOR_PERSON, INTERRUPTED = 0, 1, 2, 3, 4, 5, 130


STILL_SECONDS = 1800    # without --wait: this long with nothing changed is standing still


class Unfinished(Exception):
    """A wait that ran out of time; the work goes on."""


class Wrong(Exception):
    """The caller asked for something that cannot be done; the message says what to do."""


ABSENT = (404, 409)     # no such thing, or not there yet (a person being tracked again has no report)


class Refusal(SystemExit):
    """What rigctl's call raises. status: the HTTP status, None when no answer came.
    said: the server answered with its own message."""

    def __init__(self, message, status, again=None, said=False):
        super().__init__(message)
        self.status, self.again, self.said = status, again, said


class Silence(Exception):
    """A waiting command whose time ran out while the server did not answer."""

    def __init__(self, detail):
        super().__init__(f"The clip2rig server did not answer (timed out); the work may still be running. [{detail}]")


def unanswered(error):
    """No connection, a gateway's word or a server error without one: nothing is known. An error the server
    explains is a failure."""
    status = getattr(error, "status", 0)
    if status is None or status in (502, 504) or status == 503 and getattr(error, "again", None) is not None:
        return True         # nothing heard, or busy and saying when to ask again
    return status >= 500 and not getattr(error, "said", False)


# How long a command that waits for nothing asks again while the server says it is busy.
BUSY_SECONDS = 30


def steady(read, until, refusals, cap=None):
    """read() again while the server does not answer, until the clock reaches `until` (None: once).
    A busy answer (503 with Retry-After, on the refusal as `again`) says when to ask again: that is
    done until the same deadline, without one for BUSY_SECONDS and never past `cap`; then the
    refusal stands. This is the only place anything is asked again. Only for reads: a write is never
    sent twice."""
    told, busy_until = False, until
    while True:
        try:
            return read()
        except refusals as error:
            if (again := getattr(error, "again", None)) is not None:
                busy_until = busy_until or min(time.monotonic() + BUSY_SECONDS, cap or float("inf"))
                left = busy_until - time.monotonic()
                if left <= 0:
                    raise
                print(f"The server is busy, asking again in {again} seconds.", file=sys.stderr, flush=True)
                time.sleep(min(again, left))
                continue
            if until is None or not unanswered(error):
                raise
            if time.monotonic() >= until:
                raise Silence(str(error)) from None
            if not told:
                print("the server does not answer, trying again...", file=sys.stderr, flush=True)
                told = True
            time.sleep(POLL_SECONDS)


def lost_write(detail):
    """A request that changes something and got no good answer."""
    return (f"{detail}. This write may or may not have been done: read the state (scene, status, scenes) before "
            "sending it again.")


def waits_its_turn(found):
    """Whether a view says the work is waiting for the queue or the card: that is not standing still."""
    if not isinstance(found, dict):
        return False
    if found.get("detail") == "queued" or found.get("status") == "running" and found.get("note"):
        return True
    people = [p for b in found.get("builds") or [] if b.get("pending") for p in b.get("people", [])]
    return any(isinstance(part, dict) and (part.get("queuePlace") or part.get("queued") or part.get("place"))
               for part in (found, found.get("job"), *people))


def moved(follows, path, method, found):
    """A write, or a read that says something new, is work moving; STILL_SECONDS of the same answers is work
    standing still. follows: {"seen": {path: answer}, "at": when it stands still}."""
    now = time.monotonic()
    if method != "GET" or follows["seen"].get(path) != found or waits_its_turn(found):
        follows["seen"][path], follows["at"] = found, now + STILL_SECONDS
    elif now >= follows["at"]:
        raise Unfinished


def watch(read, busy, line, say, seconds):
    """Read until it is no longer busy, saying each new line. Raises Unfinished after seconds."""
    deadline, shown = time.monotonic() + seconds, None
    while True:
        found = read()
        if not busy(found):
            return found
        now = line(found)
        if now and now != shown:
            say(now)
            shown = now
        if time.monotonic() >= deadline:
            raise Unfinished
        time.sleep(POLL_SECONDS)


def how_far(state):
    """How a job stands: one that waits for its turn or for the card is said to wait, not to run at 0%."""
    if state["status"] == "running":
        if state.get("queuePlace"):
            return f"waiting: place {state['queuePlace']} in line, after {state.get('queueBehind') or 'other work'}"
        if state.get("note"):
            return f"waiting: {state['note']}"
    return f"{state['status']} {round(state.get('progress', 0) * 100)}%"


def person_line(person):
    parts = [f"{person['name']}: {person['state']}"]
    if person.get("stage"):
        parts.append(" ".join(str(person[key]) for key in ("stage", "count") if person.get(key)))
    if person.get("left") is not None:
        parts.append(f"~{round(person['left'])}s left")
    if person.get("place"):
        parts.append(f"place {person['place']} in line")
    if person.get("note"):
        parts.append(person["note"])
    if person.get("error"):
        parts.append(f"ERROR {person['error']}")
    return " · ".join(parts)


def overview(get, scene):
    """Everything about a scene. get(path) returns None where the server refuses."""
    base = f"/api/scenes/{scene}"
    found = get(base)
    if found is None:
        raise Wrong(f"There is no scene {scene}. See the list: scenes.")
    people = [{"id": m["id"], "name": m["label"], "job": m["job"]} for m in found["members"]]
    builds = [b for b in (get("/api/scene-builds") or {}).get("builds", []) if b.get("scene") == scene]
    build = next((b for b in builds if b.get("pending")), None)
    failed = [{"name": p["name"], "error": p.get("error"), "video": b["video"], "again": not p.get("chooseAgain")}
              for b in builds for p in b["people"] if p["state"] == "failed"]
    job = people[0]["job"]
    camera = get(f"/api/videos/{job}/camera") or {"status": "none"}
    shots = (camera.get("camera") or {}).get("shots", [])
    camera = {**{key: camera.get(key) for key in ("status", "progress", "detail", "error", "queuePlace", "held")},
              "shots": [{"shot": s["index"], "frames": [s["start"], s["end"]], "kind": s["kind"],
                         "confidence": s["confidence"], "warnings": s.get("warnings", [])} for s in shots]}
    cast = get(f"{base}/cast?for=agent") or {"status": "error", "error": "could not be read", "questions": []}
    # the shot of a person's failed pick is theirs to answer again, not one more question for the agent
    stuck = {(p.get("job"), p.get("start"), p.get("end")) for p in cast.get("failedPicks", []) if "ask" in p or "stop" in p}
    cast = {**{key: cast.get(key) for key in ("status", "detail", "progress", "error")},
            "open": sum((q.get("job"), q.get("start"), q.get("end")) not in stuck or q.get("job") is None
                        for q in cast.get("questions", [])), "notFound": cast.get("notFound", []),
            "correctedJoints": cast.get("correctedJoints", []),
            "failedPicks": cast.get("failedPicks", []), "unsure": cast.get("unsure", []), "notRigged": cast.get("notRigged", []),
            "stillMissing": cast.get("stillMissing", []), "saidNo": cast.get("saidNo", []),
            "markFrames": cast.get("markFrames", {}), "taken": cast.get("taken", [])}
    quality = get(f"{base}/motion/quality") or {"verdict": "UNCHECKED", "job": {"state": "idle"}}
    mine, theirs = split(quality)
    # counted by split, as theirs are: "open" counts a grouped finding once, split() counts its places
    person, blocked = len(theirs), blocking(quality)
    mine = len(mine) if mine or theirs else quality.get("open") or 0
    quality = {**{key: quality.get(key) for key in ("verdict", "label", "scopes", "open", "confirmed", "reason",
                                                    "unchecked", "motionSha256", "cameraSolved", "job", "mend")},
               "person": person, "mine": mine, "blocked": blocked, "counted": counted_line(quality)}
    film = get(f"{base}/motion/film") or {}
    bare = unrigged(get, people, cast["notRigged"], cast.get("markFrames"))
    wanted = " ".join(f"{q['shot']}:{q['member']}" for q in found.get("questions") or [])
    state = {"asked": len(found.get("questions") or []), "wanted": wanted, "unrigged": bare, "scene": scene, "name": found["name"], "job": job, "people": people, "build": build, "camera": camera,
             "cast": cast, "quality": quality, "film": bool(film.get("ready")), "failed": failed, "holes": [],
             "stopped": found.get("stopped", []), "toCheck": found.get("toCheck") or [],
             "stale": found.get("stale") or [], "staleCamera": found.get("staleCamera"),
             "waitingAnswers": found.get("waitingAnswers") or []}
    state["heldRuns"] = held_runs(get, state)
    if not busy(state):     # reads every member's rig on the server: once, for the state that stays
        figures = {m["id"]: m for m in (get(f"{base}/coverage") or {}).get("members", [])}
        for person in people:
            person.update({key: value for key, value in figures.get(person["id"], {}).items()
                           if key in ("frames", "visible_ratio", "held_by_other")})
    return state


def split(found):
    """(ids the agent can answer now, ids that wait for a person) of a quality view. Grouped findings are
    answered by place. Who has to be rigged, and a fault a person once confirmed, are a person's to judge."""
    mine, theirs = [], []
    for item in found.get("findings", []):
        decidable = item["severity"] == "medium" or item.get("decidable")
        for part in item.get("ranges") or [item]:
            if part.get("decision"):
                continue
            if part.get("unsure"):          # said once by an agent: a person's from then on
                theirs.append(part["id"])
                continue
            if not decidable:
                continue
            before = part.get("earlier") or {}
            person = item.get("person_only") or before.get("by") == "person" and before.get("decision") == "confirmed"
            (theirs if person else mine).append(part["id"])
    return mine, theirs


def blocking(found):
    """Whether a quality view holds a fault the agent can still fix in the data: a check that fails or did not
    run (BLOCKED), or a confirmed fault. While one stands the agent's part is not over, with or without a person's
    open question."""
    blockers = found.get("blockers") or []
    return bool(found.get("confirmed") or any(not item.get("waits") for item in blockers)
                or found.get("verdict") == "FAIL" and not blockers)


def counted_line(found):
    """How much of a quality view is still to look at: the one count, said the same by scene and quality."""
    mine, theirs = split(found)
    total = len(mine) + len(theirs) or found.get("open") or 0
    return f"{counted(total, 'item')} to look at" + (f" ({len(mine)} for you, {len(theirs)} for a person)" if mine or theirs else "")


def counted(count, noun):
    return f"{count} {noun}" + ("" if count == 1 else "s")


def for_person(count):
    return f"agent's part done, {counted(count, 'question')} left for a person"


WHY_MISSING = {"pose_rejected": "seen, but the joints could not be read (cut off, hidden or blurred)",
               "out_of_view": "not in the picture", "lost_track": "lost", "unconfirmed": "nobody sure to be them"}


def missing_words(missing):
    """Why some frames have no skeleton although nobody is asked about them; "" when that is not known."""
    return "Frames without a skeleton: " + ", ".join(
        f"{count} {WHY_MISSING.get(why, why)}" for why, count in sorted(missing.items(), key=lambda one: -one[1])) \
        + ". A mark does not help there." if missing else ""


def with_holes(get, state):
    """Add who has tiles to answer. Asked only when nothing runs: the server draws them then."""
    for person in state["people"]:
        queue = get(f"/api/videos/{person['job']}/agent")
        tiles = [*queue["tasks"], *queue["checks"]] if queue else []
        person["missing"] = queue.get("missing") if queue and not tiles else None
        if tiles and not queue["stop"]:
            state["holes"].append({"name": person["name"], "job": person["job"], "tiles": len(tiles)})
    return state


def settle(get, scene, say, seconds):
    """The state of a scene once nothing runs for it, or as it is when the time is up."""
    try:
        state = watch(lambda: overview(get, scene), busy, busy_line, say, seconds)
    except Unfinished:
        state = overview(get, scene)
    return state if busy(state) else with_holes(get, state)


def unrigged(get, people, ids, frames=None):
    """[{name, job, marked, frame}] of the members ids, who have no rig at all; frame: where an agent may put a
    first mark (the server's word), None when that is a person's everywhere."""
    return [{"name": p["name"], "job": p["job"], "frame": (frames or {}).get(p["id"], 0),
             "marked": any(not a.get("auto") for a in (get(f"/api/videos/{p['job']}") or {}).get("subjectAnchors") or [])}
            for p in people if p["id"] in ids]


def rig_step(scene, person):
    """(why, rigctl command, MCP tool, arguments) that gives this member a rig, or None when only a person can."""
    job = person["job"]
    if person["marked"]:
        return (f"{person['name']} has no skeleton yet: track with the marks there are (film with several shots: point first; MCP: "
                "rig_point then rig_point_answer with answers {} and run=true)",
                f"track {job}", "rig_point", {"scene": scene})
    if (frame := person.get("frame", 0)) is None:
        return None
    return (f"{person['name']} has no skeleton yet and no mark: look at the person on the frame, then track {job} --add FRAME:X,Y",
            f"candidates {job} {frame}", "rig_people", {"job": job})


def who_answers(state):
    """Who of the persons answers what, and by which way that exists."""
    said, scene = [], state["scene"]
    if count := state["quality"]["person"]:
        said.append(f"{counted(count, 'quality question')}: a person answers on the web")
    if count := state.get("asked"):
        said.append(f"{counted(count, 'point question')}: a person types rigctl.py point-confirm {scene} "
                    f"{state.get('wanted') or 'SHOT:MEMBER'} --person")
    said += [f"{pick['label']} frame {pick['frame']}: {pick['ask']}"
             for pick in state["cast"].get("failedPicks", []) if "ask" in pick]
    said += [still_line(item) for item in state["cast"].get("stillMissing", [])]
    said += [said_no_line(item) for item in state["cast"].get("saidNo", [])]
    said += [unsure_line(item) for item in state["cast"].get("unsure", [])]
    said += [f"{left['name']}: {left['ask']}" for left in state.get("stopped", []) if "ask" in left]
    said += [stale_line(left) for left in state.get("stale", []) if "ask" in left]
    if waiting_answers(state):
        said.append(waiting_line(state))
    return "; ".join(said)


def still_line(item):
    where = ", ".join(f"{start}-{end - 1}" for start, end in item["gone"])
    return f"picked, still no skeleton yet: {item['label']} frame {where} (a person looks and points on the web)"


def stale_line(left):
    return f"{left['label']}: the rig does not follow the fixed cut, only a person can track it again ({left['ask']})"


def left_run(left):
    return f"{left['name']}: the answer sent has not run ({left['reason']})"


def failed_pick(pick):
    return f"{pick['label']}: the pick at frame {pick['frame']} failed ({pick['error']})"


def said_no_line(item):
    return (f"a person removed the mark or said absent, an agent may not pick instead: {item['label']} frame "
            f"{item['start']}-{item['end'] - 1} (a person picks on the web)")


def unsure_line(item):
    return (f"the agent is not sure who {item['label']} is at frames {item['start']}-{item['end'] - 1} (looked at "
            f"{item['seen']} people offered; reason: {item['reason']}): a person picks on the web")


def waiting_answers(state):
    """A person's pointed answers that are stored and not yet in any video: theirs to run."""
    return [] if busy(state) else state.get("waitingAnswers") or []


def waiting_line(state):
    who = ", ".join(f"{w['label']} (frame {w['frames'][0]}-{w['frames'][1] - 1})" for w in waiting_answers(state))
    return (f"an answer a person gave for {who} is not tracked yet: a person types "
            f"rigctl.py point-answer {state['scene']} --run --person")


def persons_count(state):
    """How much waits for a person: quality findings, open point questions, their own picks that failed."""
    return (state["quality"]["person"] + state.get("asked", 0)
            + sum("repeat" not in pick and "stop" not in pick for pick in state["cast"].get("failedPicks", []))
            + len(state["cast"].get("stillMissing", [])) + len(state["cast"].get("saidNo", []))
            + len(state["cast"].get("unsure", []))
            + sum("ask" in left for left in [*state.get("stopped", []), *state.get("stale", [])])
            + len(waiting_answers(state)))


def mend_step(quality, ident, scene):
    """(command, MCP tool, arguments) of the one thing left to try on faults no answer takes away."""
    mend, flag = quality["mend"], " --scene" if scene else ""
    job = mend.get("job") or ident
    if mend["kind"] == "camera":
        if mend.get("running"):     # asking again would be refused: wait for the one there is
            return f"camera {job} --show", "rig_camera_read", {"job": job}
        return f"camera {job}", "rig_camera_solve", {"job": job}
    if mend["kind"] == "rig":
        return f"track {job} --keep-auto", "rig_track", {"job": job}
    return (f"quality {ident}{flag} --recheck", "rig_quality",
            {"scene" if scene else "job": ident, "recheck": True})


VERDICT_BESIDE = "each file gets a .quality.json that says it did not pass"


def failed_words(quality, ident, scene):
    """What is said once nothing is left to try."""
    flag, why = " --scene" if scene else "", quality["mend"].get("why")
    done = f". Not run again: {why}" if why else " (redone without a change). Do not run it again"
    if left := quality["mend"].get("left"):
        done += f". Not run again: {'; '.join(left)}"
    return (f"OUTPUT NOT PASSED: {'; '.join(quality['mend']['faults'])}{done}. "
            f"It can still be exported: motion-export {ident}{flag} --format all --out DIR ({VERDICT_BESIDE}). "
            "You must tell the user these faults, with who and when.")


def given_up(quality):
    """Nothing to answer and nothing to try: the fault stays in the output."""
    return bool(quality.get("blocked") and not quality.get("mine") and quality.get("verdict") != "UNCHECKED"
                and (quality.get("mend") or {}).get("tried"))


def dead_lines(state):
    """Picks that crash the same way every time: nobody's to run again, to be told to the user."""
    said = [f"  FAILED: {failed_pick(pick)}. {pick['stop']}"
            for pick in state["cast"].get("failedPicks", []) if "stop" in pick]
    quality = state.get("quality") or {}
    said += held_lines(state)
    return said + ([f"  {failed_words(quality, state['scene'], True)}"] if given_up(quality) else [])


def persons_lines(state):
    scene, lines = state["scene"], []
    if count := state["quality"]["person"]:
        lines.append(f"  waiting for a person: {counted(count, 'quality question')} (a person answers on the web)")
    if state.get("asked"):
        lines.append(f"  waiting for a person: {counted(state['asked'], 'point question')} (see: point {scene} --out DIR; a person types "
                     "point-confirm ... --person)")
    lines += [f"  waiting for a person: {failed_pick(pick)}. {pick['ask']}"
              for pick in state["cast"].get("failedPicks", []) if "ask" in pick]
    lines += [f"  waiting for a person: {still_line(item)}" for item in state["cast"].get("stillMissing", [])]
    lines += [f"  waiting for a person: {said_no_line(item)}" for item in state["cast"].get("saidNo", [])]
    lines += [f"  waiting for a person: {unsure_line(item)}" for item in state["cast"].get("unsure", [])]
    lines += [f"  waiting for a person: {left_run(left)}. {left['ask']}" for left in state.get("stopped", []) if "ask" in left]
    lines += [f"  waiting for a person: {stale_line(left)}" for left in state.get("stale", []) if "ask" in left]
    if waiting_answers(state):
        lines.append(f"  waiting for a person: {waiting_line(state)}")
    return lines


def unasked(item):
    """A shot a member has no rig in and nobody is offered for: who, which frames, who holds the bodies."""
    return f"{item['label']} at frames {item['start']}-{item['end'] - 1} (the bodies there are marks of {', '.join(item['by'])})"


def held_runs(get, state):
    """{job: corrected joints} of the videos some step of open_items would track again."""
    again = [*(left for left in state.get("stale") or [] if "ask" not in left),
             *(left for left in state.get("stopped") or [] if "repeat" in left),
             *(pick for pick in state["cast"].get("failedPicks", []) if "repeat" in pick)]
    held = {}
    for job in dict.fromkeys(item["job"] for item in again if item.get("job")):
        if count := (get(f"/api/videos/{job}") or {}).get("correctedPoints"):
            held[job] = count
    return held


def held_lines(state):
    return [f"  not running {job} again: it would drop {count} fixed joints, tell the user what is left undone. Two ways: "
            f"keep fixing joints (worklist {job}, then correct), or run again knowing they are lost: rigctl.py track {job} "
            "--keep-auto" for job, count in (state.get("heldRuns") or {}).items()]


def open_items(state):
    """[(failed?, why, rigctl command, MCP tool, arguments)]: everything that waits for the agent, in order."""
    scene, job, quality = state["scene"], state["job"], state["quality"]
    camera, cast, items = state["camera"], state["cast"], []
    held = state.get("heldRuns") or {}
    for person in state["failed"]:
        way = "retry" if person["again"] else "drop"
        other = f" (or remove them and pick another point: build {person['video']} --drop {person['name']})" if person["again"] else ""
        items.append((True, f"{person['name']} failed: {person['error']}{other}", f"build {person['video']} --{way} {person['name']}",
                      "rig_build", {"job": person["video"], way: person["name"]}))
    # the camera reads the rigs: with several people it comes after they are named and tracked again
    solves = []
    if camera["status"] in ("none", "error"):
        solves.append((camera["status"] == "error",
                       "no camera yet" + (f": {camera['error']}" if camera.get("error") else ""),
                       f"camera {job}", "rig_camera_solve", {"job": job}))
    several = len(state.get("people") or ()) > 1
    if not several:
        items += solves
    for pick in cast.get("failedPicks", []):      # a person's is theirs to repeat: see persons_lines()
        if "repeat" in pick and pick.get("job") not in held:
            items.append((True, failed_pick(pick), pick["repeat"], "rig_queue", {"scene": scene}))
    items += [(True, left_run(left), left["repeat"], "rig_run_again", {"job": left["job"], "request": left["id"]})
              for left in state.get("stopped", []) if "repeat" in left and left["job"] not in held]
    if unseen := state.get("toCheck"):
        items.append((False, f"{len(unseen)} shots: the answers are not checked yet, so nothing is tracked",
                      f"point-check {scene}", "rig_point_check", {"scene": scene}))
    items += [(False, f"{left['label']}: the rig does not follow the fixed cut (frames {', '.join(map(str, left['frames']))}), "
                      "track again (MCP: rig_point then rig_point_answer with answers {} and run=true)",
               f"track {left['job']}", "rig_point", {"scene": scene})
              for left in state.get("stale", []) if "ask" not in left and left["job"] not in held]
    if old := state.get("staleCamera"):
        (solves if several else items).append(
            (False, f"the camera was solved before the cut was changed (frames {', '.join(map(str, old['frames']))}): solve again",
             f"camera {old['job']}", "rig_camera_solve", {"job": old["job"]}))
    if cast["status"] == "error":
        items.append((True, "the who-is-who scan failed, call again", f"cast {scene}", "rig_queue", {"scene": scene}))
    elif cast["open"]:
        first = " (film with several shots and nobody pointed out per shot yet: point first)" if len(camera.get("shots", [])) > 1 else ""
        items.append((False, f"{counted(cast['open'], 'who-is-who question')}{first}", f"cast {scene}", "rig_queue", {"scene": scene}))
    if cast.get("taken"):
        items.append((False, "no skeleton yet and cannot be asked: " + "; ".join(map(unasked, cast["taken"])),
                      f"cast {scene}", "rig_queue", {"scene": scene}))
    items += [(False, *step) for person in state.get("unrigged", []) if (step := rig_step(scene, person))]
    for hole in state["holes"]:
        items.append((False, f"{hole['name']}: {hole['tiles']} gaps or marks to look at", f"queue {hole['job']}",
                      "rig_queue", {"job": hole["job"]}))
    if several:
        items += solves
    if state.get("unrigged"):
        return with_corrected(state, items)
    if camera.get("held"):      # nothing above is left, or it is last: the server starts it, or one asks now
        if persons_count(state) - quality["person"]:    # a name is a person's: asking now would solve before it
            return with_corrected(state, items)
        items.append((False, "the camera waits for who-is-who; when that is all done it is solved at once", f"camera {job}",
                      "rig_camera_solve", {"job": job}))
        return with_corrected(state, items)
    if quality["verdict"] == "UNCHECKED" or quality["mine"]:
        why = ("quality not checked yet" if quality["verdict"] == "UNCHECKED"
               else f"{counted(quality['mine'], 'quality item')} you (agent) can answer")
        items.append((False, why, f"quality {scene} --scene", "rig_quality", {"scene": scene}))
    elif quality["blocked"] and not given_up(quality):
        why = f"verdict {quality['verdict']}: there are still faults in the data (BLOCKED lines / confirmed faults)"
        if quality.get("mend"):
            items.append((False, f"{why}: {'; '.join(quality['mend']['faults'])}; try one command, then check again",
                          *mend_step(quality, scene, True)))
        else:
            items.append((False, f"{why}, fix the data, then check again", f"quality {scene} --scene --recheck",
                          "rig_quality", {"scene": scene, "recheck": True}))
    return with_corrected(state, items)


def exit_code(state):
    if busy(state):
        return RUNNING
    items = open_items(state)
    if any(item[0] for item in items) or any("stop" in p for p in state["cast"].get("failedPicks", [])):
        return FAILED
    if items:
        return ANSWER
    if state.get("heldRuns"):
        return FAILED
    return FOR_PERSON if persons_count(state) else DONE


STATE_WORDS = {DONE: "done", FAILED: "failed", ANSWER: "needs_answer", RUNNING: "running",
               FOR_PERSON: "waiting_for_person"}


def camera_missing(shots):
    """"5 of 6 shots (no camera: shot 5, frame 275-330)"; "" when no shot lacks its camera. A black shot has none to find."""
    seen = [shot for shot in shots if shot["kind"] != "blank"]
    failed = [shot for shot in seen if shot["kind"] == "failed"]
    where = "; ".join(f"shot {shot['shot']}, frame {shot['frames'][0]}-{shot['frames'][1]}" for shot in failed)
    return f"{len(seen) - len(failed)} of {len(seen)} shots (no camera: {where})" if failed else ""


def busy(state):
    camera = state["camera"]      # a held one runs nothing: what it waits for is listed as open
    return bool(state["build"] or camera["status"] == "running" and not camera.get("held")
                or state["cast"]["status"] == "running"
                or (state["quality"]["job"] or {}).get("state") == "running")


def busy_line(state):
    if state["build"]:
        # said again only when somebody's state changes, not for the seconds left
        return "building the scene: " + "; ".join(
            " ".join(str(p[key]) for key in ("name", "state", "stage") if p.get(key)) for p in state["build"]["people"])
    camera, cast, check = state["camera"], state["cast"], state["quality"]["job"] or {}
    said = []
    if camera["status"] == "running" and not camera.get("held"):
        place = f", place {camera['queuePlace']} in line" if camera.get("queuePlace") else ""
        said.append(f"camera {round((camera.get('progress') or 0) * 100)}% {camera.get('detail') or ''}{place}")
    if cast["status"] == "running":
        said.append(f"who is who {round((cast.get('progress') or 0) * 100)}% {cast.get('detail') or ''}")
    if check.get("state") == "running":
        said.append(f"quality check {round((check.get('progress') or 0) * 100)}% {check.get('detail') or ''}")
    return " | ".join(said)


def steps_of(state):
    """[(why, rigctl command, MCP tool, arguments)], the first is the one to do."""
    scene, quality = state["scene"], state["quality"]
    if state["build"]:
        return [("people are still being added", f"build {state['build']['video']}", "rig_build",
                 {"job": state["build"]["video"]})]
    if busy(state):
        return [(f"still running: {busy_line(state)}", f"scene {scene}", "rig_scene", {"scene": scene})]
    steps = [item[1:] for item in open_items(state)]
    export = ("export", f"motion-export {scene} --scene --format all --out DIR", "rig_motion_export",
              {"scene": scene, "format": "all", "out": "DIR"})
    waiting = persons_count(state)
    if quality["verdict"] == "PASS":
        if waiting:
            export = (f"{for_person(waiting)} ({who_answers(state)}); export the finished part", *export[1:])
        steps += [export, ("comparison film to watch", f"film {scene} --scene", "rig_motion_export",
                           {"scene": scene, "format": "film", "out": "FILM.mp4"})]
    elif waiting and quality["verdict"] != "UNCHECKED" and not quality["mine"] \
            and not quality["blocked"]:
        said = (f"{for_person(waiting)} ({who_answers(state)}); currently {quality['verdict']}, "
                f"it can be exported as it is: {VERDICT_BESIDE}")
        steps += [(said, *export[1:])]
    elif quality["verdict"] != "UNCHECKED" and not quality["mine"]:
        # nothing left to decide: fix the data (the open item above) or hand it over as it is
        steps += [export] if quality["blocked"] else [
            (f"verdict {quality['verdict']}", f"quality {scene} --scene", "rig_quality", {"scene": scene}), export]
    return steps


def will_line(who, count):
    """Said before a run's outcome is known: nothing is taken yet, and there is nothing to undo."""
    return (f"{who}: if the new run succeeds it drops {count} fixed joints (joints only marked ok not counted); "
            "nothing is dropped yet, there is nothing to undo now.")


def aside_line(who, job, taken):
    """What a run did take (taken: the job's "setAside"), and the way back. The undo names its step, so
    that it can take back nothing else."""
    said = f"{who}: dropped {taken['joints']} fixed joints (agent {taken['agent']}, person {taken['person']})"
    if not taken["restorable"]:
        return f"{said}. They cannot be placed again by themselves: the new follow reads the video differently; fix again with correct if wanted."
    command = f"rigctl.py correct {job} --undo --step {taken['step']} --version {taken['version']}"
    if taken["by"] == "user":
        return (f"{said}. This step is a person's: only a person can undo it (an agent's is refused). "
                f"A person types: {command} --person")
    return f"{said}. Undo: {command}"


def after_line(who, job, count, found):
    """Once the run is over. found: the job as the server says it now."""
    if taken := found.get("setAside"):
        return aside_line(who, job, taken)
    return (f"{who}: the run dropped no joint: {found.get('correctedPoints', 0)} fixed joints are still there, "
            "nothing to undo.")


def corrected_lines(state):
    lines = []
    for item in state["cast"].get("correctedJoints") or []:
        name = item.get("label") or item["job"]
        who = f"{name} (job {item['job']})"
        if taken := item.get("setAside"):
            lines.append(aside_line(who, item["job"], taken))
        else:
            lines.append(f"{who}: {item['joints']} fixed joints (agent {item['agent']}, person {item['person']}), "
                         "tracking this person again successfully drops them"
                         + ("; an agent may not run it again (a person's points are there)" if item["person"] else ""))
    return lines


def with_corrected(state, items):
    """The open items whose answer can track somebody again say whose corrected joints that would take."""
    found = [i for i in state["cast"].get("correctedJoints") or [] if i["joints"]]
    said = ", ".join(f"{i.get('label') or i['job']} {i['joints']} fixed joints (agent {i['agent']}, person "
                     f"{i['person']}{'; an agent answer that tracks this person again will be refused' if i['person'] else ''})"
                     for i in found)
    if not said:
        return items
    return [(failed, f"{why} [an answer that tracks again drops: {said}]" if tool in ("rig_queue", "rig_point",
                                                                                  "rig_point_check") else why,
             command, tool, arguments) for failed, why, command, tool, arguments in items]


def scene_lines(state):
    camera, quality = state["camera"], state["quality"]
    lines, tiles = [f"scene {state['scene']} \"{state['name']}\""], {hole["job"]: hole["tiles"] for hole in state["holes"]}
    for person in state["people"]:
        share = person.get("visible_ratio")
        held = person.get("held_by_other")
        said = (("coverage is computed when the machine ends · " if busy(state) else "no result yet (running again or failed) · ")
                if share is None else f"skeleton on {share * 100:.0f}% of {person.get('frames')} frames "
                + (f"({held} frames are another person's body in the scene, not drawn) " if held else "") + "· ")
        gaps = f" · {counted(tiles[person['job']], 'gap or mark')} to look at: queue {person['job']}" if person["job"] in tiles else ""
        lines.append(f"  {person['id']} {person['name']}: {said}job {person['job']}{gaps}")
        if not gaps and (why := missing_words(person.get("missing"))):
            lines.append(f"    {why}")
    lines.append("camera: solved only after naming is done" if camera.get("held")
                 else f"camera: {camera['status']} {camera.get('error') or camera_missing(camera['shots'])}".rstrip())
    for shot in camera["shots"]:
        lines.append(f"  shot {shot['shot']}: frame {shot['frames'][0]}-{shot['frames'][1]} {shot['kind']}, "
                     f"confidence {shot['confidence']}" + "".join(f"\n    ! {w}" for w in shot["warnings"]))
    lines.append(f"who is who: {state['cast']['status']}, {counted(state['cast']['open'], 'open question')} "
                 f"{state['cast'].get('error') or ''}".rstrip())
    lines += [f"  not asked {unasked(item)}" for item in state["cast"].get("taken", [])]
    for item in state["cast"]["notFound"]:
        lines.append(f"  {item['label']} not seen at frames {item['shots']}")
    lines += [f"  {line}" for line in corrected_lines(state)]
    lines.append(f"quality: {quality['verdict']} ({quality.get('label')}), {quality.get('counted') or counted_line(quality)}"
                 + (f" [{quality['reason']}]" if quality.get("reason") else ""))
    if quality.get("unchecked"):
        lines.append(f"  {quality['unchecked']}")
    lines += [*dead_lines(state), *persons_lines(state)]
    lines.append(f"comparison film: {'made' if state['film'] else 'not made yet'} (film {state['scene']} --scene)")
    if busy(state):
        lines.append(f"STILL RUNNING: {busy_line(state)}")
        if quality["verdict"] == "UNCHECKED" and (quality["job"] or {}).get("state") != "running":
            lines.append("  quality not checked: wait for the work above, then run scene, it names the command to run")
        return lines
    items, waiting = open_items(state), persons_count(state)
    if items:
        lines.append("STILL OPEN:")
        lines += [f"  {n}. {why}: rigctl.py {command}" for n, (_failed, why, command, _t, _a) in enumerate(items, 1)]
        if waiting:
            lines.append(f"WAITING FOR A PERSON: {counted(waiting, 'question')} ({who_answers(state)})")
    elif waiting:
        lines.append(f"STILL OPEN: {for_person(waiting)} ({who_answers(state)}).")
    else:
        lines.append("STILL OPEN: nothing waits for an answer.")
    return lines
