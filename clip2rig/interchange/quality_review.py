"""A person's or an agent's word on the findings, and mending what a report names."""

import json
import time
from collections import Counter
from contextlib import suppress
from pathlib import Path

from clip2rig import atomic
from clip2rig.camera import service as camera_service
from tools import rig_qa_cast, rig_qa_verdict
from tools.rig_qa_report import CHECK_NAMES
from clip2rig.interchange import quality


HISTORY = 10        # earlier answers kept under one name, for undo
PERSON_DECIDED = "{}: a person has decided this item, an agent cannot change it."
SAID_UNSURE = "{}: an agent said it is not sure, this item now waits for a person."
PERSON_ONLY = "{}: who needs a skeleton is a question for a person, an agent cannot dismiss it."
NOT_BY_PICTURE = ("{}: \"{}\" is measured from the data, not something to decide by looking, so do not send \"unsure\". "
                  "Do this instead: {}, then quality ... --recheck (medium items can still be confirmed/dismissed if "
                  "you have checked them).")
_SOLVE, _TRACK = "solve the camera again (camera JOB)", "track the missing person"
WHAT_INSTEAD = {**dict.fromkeys(("camera_jump", "camera_halved", "camera_unmeasured", "camera_drift",
                                 "camera_roll", "world_jump", "reprojection"), _SOLVE),
                "cast": _TRACK, "missing_character": _TRACK,
                "mismatch": "export or compute the data again so it matches the video"}


def _stored_name(item):
    """The name an answer is stored under; a kept confirmation keeps its first one."""
    return item["id"].removeprefix("kept:") if item.get("kept") else item["id"]


# What a re-solve of the camera could mend; everything else is mended by reading the people again.
CAMERA_FAULTS = frozenset(("camera_jump", "camera_halved", "camera_roll", "camera_drift", "camera_unmeasured",
                           "world_jump", "reprojection", "mismatch", "camera", "drift", "contract"))
MEND = "mend.json"
SAME_RUN = "a new run would read the same video with the same marks and change nothing"
PLACES_NAMED = 2    # places written out behind one fault


def _faults(found, report):
    """[(kind, code, person, start, end)] of what stands in the way and no answer takes away."""
    parts = [(item["check"], part, part.get("severity", item["severity"])) for item in found["findings"]
             for part in item.get("ranges") or [item]]
    out = [(code, part) for code, part, _severity in parts if part.get("decision") == "confirmed"]
    faults = []
    for blocker in found.get("blockers", ()):
        if blocker.get("waits"):
            continue
        codes = report["checks"].get(blocker["name"], {}).get("codes", ())
        mine = [(code, part) for code, part, severity in parts
                if code in codes and severity == "high" and part.get("decision") != "dismissed"]
        if blocker["status"] == "NOT_CHECKED":
            faults.append(("check", blocker["name"], "", 0, 0))
        elif mine:
            out += mine
        else:       # fails by itself: a share, not a place
            faults.append(("camera" if blocker["name"] in CAMERA_FAULTS else "rig", blocker["name"], "", 0, 0))
    faults += [("camera" if code in CAMERA_FAULTS else "rig", code, part.get("person", ""), part["start"], part["end"])
               for code, part in out]
    return sorted(set(faults))


def _at_fault(found):
    """{person: how many of the standing findings lie with them}; "P2>P1" is P2 on the body of P1, so P2's."""
    count = Counter()
    for item in found["findings"]:
        for part in item.get("ranges") or [item]:
            who = (part.get("way") or part.get("person") or "").split(">")[0]
            if part.get("decision") != "dismissed" and "+" not in who:
                count[who] += 1
    return count


def _said(faults, labels):
    """The faults in words, once each, with who and where on the film."""
    places = {}
    for _kind, code, person, start, end in faults:
        words = quality.FAULTS.get(code) or quality.FAILED.get(code) or rig_qa_verdict.PARTS.get(code, code)
        who = " and ".join(labels[name] for name in person.split("+") if name in labels)
        places.setdefault(words.rstrip("."), []).extend(
            [f"{who or 'somebody'}, film frames {start + 1}-{end + 1}"] if person else [])
    return [words + (f" ({'; '.join(there[:PLACES_NAMED])}"
                     f"{f'; {len(there) - PLACES_NAMED} more' if len(there) > PLACES_NAMED else ''})" if there else "")
            for words, there in places.items()]


def _written(path):
    try:
        return Path(path).stat().st_mtime_ns
    except OSError:
        return None


def _solve_failed(error):
    """Whether a solve's error is its answer about this video: a busy card or a restart says nothing."""
    return bool(error) and error not in (camera_service.UNFIT_KEPT, camera_service.RESTARTED) \
        and not error.startswith(camera_service.NO_ROOM)


def mend(target, found, report, solve=None, held=None, failed=None, same=()):
    """For a view that blocks: {"kind": "camera" | "rig" | "check", "job", "tried", "faults"}. tried: what
    could mend each fault has written its file again since the fault was first named, and the fault is still
    there (the very same places, or the same kind twice over): there is nothing left to try. None when nothing
    of the data stands in the way.

    solve: {"status", "error"} of the camera's solve. Only a finished one counts: camera.json rewritten, or
    one that kept the earlier, better camera. A queued one is "running"; one that failed since the fault was
    named is the end, with its error as "why".

    held, failed: {person: why} a member is not to be run again. The others of a fault are; with none left
    that is the end, and "left" names those passed over. same: the members a new run would read exactly as the
    last one did. Of those who can be run the one most at fault comes first."""
    held, failed, blame = held or {}, failed or {}, _at_fault(found)
    faults = _faults(found, report)
    if not faults:
        return None
    store = Path(target["store"])
    folder = store / found["motionSha256"]
    path = store / MEND
    with quality.publishing:
        try:
            kept = json.loads(path.read_text(encoding="utf-8"))
            kept = kept if isinstance(kept, dict) else {}
        except (OSError, ValueError):
            kept = {}
        before, records, left = json.dumps(kept, sort_keys=True), [], []
        for kind in ("camera", "rig", "check"):
            mine = [fault for fault in faults if fault[0] == kind]
            if not mine:
                continue
            people = {name for fault in mine for name in fault[2].split("+")}
            key = f"{found['scope']}:{kind}"
            old = kept.get(key)
            old = old if isinstance(old, dict) else None
            if kind == "camera":
                state = _written(Path(target["camera_dir"]) / camera_service.STATE_FILE)
                error = (solve or {}).get("error")
                ended = (solve or {}).get("status") != "running"
                before_it = old["made"][1] if old and len(old.get("made") or ()) == 2 else None
                made = [_written(Path(target["camera_dir"]) / camera_service.CAMERA_FILE),
                        state if ended and error == camera_service.UNFIT_KEPT else before_it]
            elif kind == "rig":
                members = [m for m in target["members"] if m[0] in people] or target["members"]
                made = [_written(Path(rig) / "rig.json") for _person, _label, rig in members]
            else:
                made = [_written(folder / "qa" / "report.json")]
            exact = [list(fault) for fault in mine]
            coarse = sorted({f"{fault[1]} {fault[2]}" for fault in mine})
            if not old or old.get("coarse") != coarse and old.get("exact") != exact:
                old = {"exact": exact, "coarse": coarse, "made": made, "redone": 0, "tried": False,
                       **({"state": state} if kind == "camera" else {"first": made})}
            elif old["made"] != made:
                redone = old["redone"] + 1
                first = old.get("first") or old["made"]
                old = {"exact": exact, "coarse": coarse, "made": made, "redone": redone,
                       "tried": old["tried"] or exact == old["exact"] or redone >= 2,
                       **({"state": old.get("state")} if kind == "camera" else {"first": first})}
            if kind == "camera" and ended and _solve_failed(error) and state != old.get("state"):
                old = {**old, "tried": True, "why": error}
            runner, why, tried = None, old.get("why"), old["tried"]
            if kind == "rig":
                eligible = [(i, m[0]) for i, m in enumerate(members) if m[0] not in {*held, *failed, *same}]
                eligible.sort(key=lambda one: -blame[one[1]])
                first = old.get("first") or []
                waiting = [name for i, name in eligible if len(first) == len(made) and made[i] == first[i]]
                if broke := [failed[m[0]] for m in members if m[0] in failed and m[0] not in held]:
                    # kept: a restart forgets the run's error
                    if not eligible and not any(m[0] in same for m in members):
                        old = {**old, "tried": True, "why": "; ".join(broke)}
                        tried, why = True, old["why"]
                if waiting and not old.get("why"):      # somebody who may be run has not been
                    tried = False
                runner = (waiting or [name for _i, name in eligible] or [None])[0]
                again = [m[1] for m in members if m[0] in same and m[0] not in {*held, *failed}]
                again = [f"{' and '.join(again)}: {SAME_RUN}"] if again else []
                if not eligible and not tried:          # not kept: a correction can be taken back
                    tried, why = True, "; ".join([held[m[0]] for m in members if m[0] in held] + broke + again)
                elif not eligible:
                    why = "; ".join([held[m[0]] for m in members if m[0] in held] + ([why] if why else broke) + again) or None
                passed = [held.get(m[0]) or failed.get(m[0]) for m in members if m[0] in held or m[0] in failed]
                left += passed if eligible else []
            kept[key] = old
            records.append((kind, mine, tried, why, runner))
        if json.dumps(kept, sort_keys=True) != before:
            with suppress(OSError):
                atomic.write_text(path, json.dumps(kept))
    kind, mine, _tried, _why, runner = next((r for r in records if not r[2]), records[0])
    person = runner or next((name for fault in mine for name in fault[2].split("+") if name), "")
    jobs = target.get("jobs", {})
    tried = all(r[2] for r in records)
    why = next((r[3] for r in records if r[3]), None)
    return {"kind": kind, "tried": tried, "faults": _said(faults, {m[0]: m[1] for m in target["members"]}), **({"why": why} if tried and why else {}),
            **({"left": left} if left else {}),
            **({"running": True} if kind == "camera" and not tried
               and (solve or {}).get("status") == "running" else {}),
            "job": jobs.get("camera" if kind == "camera" else person) or next(iter(jobs.values()), None)}


def way_out(target, found, solve=None, held=None, failed=None, same=()):
    """mend() of a view of state() that blocks, else None. Asked for by whoever shows the view to be acted
    on: it notes what was seen, which state() itself never does."""
    if not found.get("findings") and not found.get("blockers") or not _blocks(found):
        return None
    report = quality.load_report(Path(target["store"]) / found["motionSha256"])
    return report and mend(target, found, report, solve, held, failed, same)


def _blocks(found):
    """As rig_route_state.blocking says it of a view."""
    blockers = found.get("blockers") or []
    return bool(found.get("confirmed") or any(not item.get("waits") for item in blockers)
                or found.get("verdict") == "FAIL" and not blockers)


def decide(folder, decisions, by=None):
    """Store decisions [{id, decision, reason}] in rig_qa's review.json. A grouped
    finding is decided place by place, by the ids in its "ranges". by: "person",
    or else the answers are an agent's, which never change a person's. A person
    can also send "undo": the answer under that id is taken back and what it
    replaced returns."""
    with quality.publishing:           # two answers at once: neither overwrites the other
        return _decide(folder, decisions, "person" if by == "person" else "agent")


def _decide(folder, decisions, by):
    found = quality.view(folder)
    if found is None:
        raise quality.Refused("There is no report for the current data yet. Run the check first.")
    if not isinstance(decisions, list) or not decisions or len(decisions) > 500:
        raise quality.QualityError("A list of decisions is needed.")
    items = {f["id"]: f for f in found["findings"] if "ranges" not in f}
    groups = {f["id"] for f in found["findings"] if "ranges" in f}
    items.update({r["id"]: {**r, "check": f["check"], "severity": f["severity"], "owner": f.get("owner"),
                            "decidable": f.get("decidable"),
                              "picture": f.get("picture")}
                  for f in found["findings"] for r in f.get("ranges", ())})
    made, undone = {}, []
    for entry in decisions:
        if isinstance(entry, dict) and entry.get("decision") == "undo":
            if by != "person":
                raise quality.Refused("Only a person can undo.")
            if not isinstance(entry.get("answer"), str) or ":" not in entry["answer"]:
                raise quality.Refused("This answer has changed. Reload, then undo.")
            undone.append(entry["answer"])
            continue
        item = items.get(entry.get("id")) if isinstance(entry, dict) and isinstance(entry.get("id"), str) else None
        if item is None and isinstance(entry, dict) and str(entry.get("id")) in groups:
            raise quality.QualityError(f"{entry['id']} is a grouped item: decide each range, by the ids in ranges.")
        if item is None:
            kind = quality.Refused if isinstance(entry, dict) and isinstance(entry.get("id"), str) else quality.QualityError
            raise kind("There is no such item in the report.")
        choice, reason = entry.get("decision"), str(entry.get("reason", "")).strip()
        unsure = choice == rig_qa_verdict.UNSURE and by == "agent"
        if not unsure and choice not in rig_qa_verdict.DECISIONS:
            raise quality.QualityError("A decision must be confirmed (a real fault) or dismissed (false alarm).")
        if not rig_qa_verdict.MIN_REASON <= len(reason) <= 500:
            raise quality.QualityError(f"The reason needs {rig_qa_verdict.MIN_REASON} to 500 characters.")
        if by == "agent" and item.get("unsure"):
            raise quality.Refused(SAID_UNSURE.format(item["id"]))
        if unsure and not rig_qa_verdict.pictures_decide(item):
            raise quality.Refused(NOT_BY_PICTURE.format(item["id"], CHECK_NAMES.get(item["check"], item["check"]),
                                                WHAT_INSTEAD.get(item["check"], "fix the data")))
        if unsure and item.get("decision"):
            raise quality.Refused(f"{item['id']}: already answered, it is no longer an open doubt.")
        if not unsure and not rig_qa_verdict.decidable(item):
            raise quality.QualityError(f"{item['id']}: a high fault cannot be approved, fix the data.")
        before = item.get("earlier", {})        # a person confirmed this place: only a person answers it
        if by == "agent" and (item.get("by") == "person"
                              or before.get("by") == "person" and before["decision"] == "confirmed"):
            raise quality.Refused(PERSON_DECIDED.format(item["id"]))
        if by == "agent" and choice == "dismissed" and item.get("person_only"):
            raise quality.Refused(PERSON_ONLY.format(item["id"]))
        # A kept confirmation is answered under the name it was stored by.
        name = _stored_name(item)
        made[name] = {"id": name, **{k: item[k] for k in ("check", "person", "start", "end")},
                      **{k: item[k] for k in ("way", "owner") if item.get(k)},
                      **({"fact": item["fact"]} if "fact" in item else {}),
                      "decision": choice, "reason": reason, "by": by, "at": time.time(), "kept": bool(item.get("kept")),
                      "format": rig_qa_verdict.FORMAT}
    path = Path(folder) / "review.json"
    old, _note = rig_qa_verdict.load_review(path, Path(folder).name)
    merged = {}
    for entry in old:           # of two stored under one name, never lose the person's
        key = rig_qa_verdict.entry_key(entry)
        if rig_qa_verdict.by_person(entry) or key not in merged or not rig_qa_verdict.by_person(merged[key]):
            merged[key] = entry
    for name, entry in made.items():
        stored = merged.get(name, {})
        # A place kept under an agent's name may hold a person's answer under another.
        real = [f for f in found["findings"] if not f.get("kept")]
        stored_by_person = [old for old in (merged.values() if entry["kept"] else ())
                            if _same_place(old, entry) and old["decision"] == "confirmed"
                            and not rig_qa_verdict._targets(old, real)]
        stored_by_person = [old for old in [*stored_by_person, stored]
                            if old and rig_qa_verdict.by_person(old) and not old.get("withdrawn")]
        entry = {k: v for k, v in entry.items() if k != "kept"}
        if by == "agent" and stored_by_person:
            raise quality.Refused(PERSON_DECIDED.format(name))
        earlier = [*stored.get("history", ()), {k: v for k, v in stored.items() if k != "history"}] if stored else []
        if by == "person":      # what was answered here about a fact that is gone is replaced, not kept beside
            for key in [key for key, old in merged.items() if key != name and _replaced(old, entry, items.values())]:
                old = merged.pop(key)
                earlier += [*old.get("history", ()), {k: v for k, v in old.items() if k != "history"}]
        merged[name] = {**entry, "history": earlier[-HISTORY:]} if earlier else entry
    for token in undone:
        _undo(merged, token)
    before = {key for key, entry in merged.items() if entry.get("withdrawn")}
    entries = list(merged.values())
    # An agent's call never marks what a person confirmed, and an undo alone puts back what was, no more.
    if by == "person" and made:
        entries = rig_qa_verdict.withdraw(found["findings"], entries)
    withdrew = [key for key, entry in zip(merged, entries) if entry.get("withdrawn") and key not in before]
    if withdrew:            # undoing what was just answered brings these back
        entries = [{**e, "withdrew": withdrew} if key in made else e
                   for key, e in zip(merged, entries)]
    quality.write(path, json.dumps({"motion_sha256": Path(folder).name, "items": entries},
                            ensure_ascii=False, indent=1))
    # What takes each answer back, also one whose row is gone from the list.
    answered = {name: f"{entry['at']}:{name}" for name, entry in made.items() if by == "person"}
    return {**quality.view(folder), "answered": answered}


def _same_place(one, other):
    return all(one.get(k) == other.get(k) for k in ("check", "person", "start", "end"))


def _replaced(old, new, items):
    """Is old a stored answer at the place of new, about a fact no item there has any more?"""
    place = lambda entry: tuple(entry.get(k) for k in ("check", "person", "start", "end", "way"))  # noqa: E731
    return bool(old.get("format")) and place(old) == place(new) and old.get("fact") != new.get("fact") \
        and not any(place(item) == place(old) and item.get("fact") == old.get("fact") and not item.get("kept")
                    for item in items)


def _undo(merged, token):
    """Take back a person's answer, named by the "answer" its row showed: what it
    replaced returns, and so does a confirmation it had withdrawn."""
    at, name = token.split(":", 1)
    stored = merged.get(name, {})
    if not (stored.get("format") and rig_qa_verdict.by_person(stored) and str(stored.get("at")) == at):
        raise quality.Refused(f"{name}: this answer has changed or is gone. Reload, then undo.")
    history = stored.get("history", [])
    if history:
        merged[name] = {**history[-1], **({"history": history[:-1]} if len(history) > 1 else {})}
    else:
        del merged[name]
    for key in stored.get("withdrew", ()):
        if key in merged:
            merged[key] = {k: v for k, v in merged[key].items() if k != "withdrawn"}


def save_cast(store, cast):
    """Who must be rigged, sent by the client; rig_qa_cast checks its shape.
    Returns whether it differs from the one kept."""
    try:
        rig_qa_cast.validate(cast)
    except (rig_qa_cast.CastError, TypeError, AttributeError, KeyError) as error:
        raise quality.QualityError(f"The list of people is not valid: {error}") from None
    Path(store).mkdir(parents=True, exist_ok=True)
    path = Path(store) / "cast.json"
    before = rig_qa_verdict.cast_digest(path)
    quality.write(path, json.dumps(cast, ensure_ascii=False))
    return rig_qa_verdict.cast_digest(path) != before
