"""Three verdicts. FAIL: a high finding, a check that could not run, or a fault
a reviewer confirmed. LOOK: only medium findings, each still to be confirmed or
dismissed by eye with a written reason. PASS. A review file holds those decisions; it names the motion.json by
hash, so the decisions lapse when the data changes.

  {"motion_sha256": "...", "items": [{"check": "...", "person": "...",
   "start": 0, "end": 9, "decision": "dismissed", "reason": "...",
   "id": "swap:P1:0-9:tay"}]}

"id" (or "note", by hand) names the one finding the decision is for. Without
either, it settles what it covers only where that cannot be mistaken.
"""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

DECISIONS = ("confirmed", "dismissed")
# An agent cannot tell from the pictures: no answer, and no longer a question for an agent.
UNSURE = "unsure"
# What somebody asked for: rig and camera together, the people only, the camera only.
SCOPES = ("all", "characters", "camera")
CAMERA_CHECKS = ("camera", "drift")     # about the camera alone
SHARED_CHECKS = ("contract", "cuts")    # a finding belongs to the side its owner names
BOTH_CHECKS = ("world",)                # needs the people and the camera
OTHER_SIDE = {"characters": "camera", "camera": "rig"}
NOT_ASKED = {"characters": "Rig check only: the camera is not looked at.", "camera": "Camera check only: people are not looked at."}
MIN_REASON = 12
WORDS = {"PASS": "Passed", "LOOK": "Needs a look", "FAIL": "Not passed"}
# What a verdict did not look at, in the reader's words: by check, and by the
# finding that says something could not be measured.
PARTS = {"off_body": "skeleton in the right place", "jumps": "jumps", "flicker": "flicker", "swap": "left/right swaps",
         "person_without_rig": "number of people", "rig_without_person": "number of people", "coverage": "number of people",
         "camera": "camera", "drift": "camera", "world": "motion in space",
         "readers_disagree": "two joint readers", "cast": "list of people", "contract": "frame count and picture size",
         "cuts": "cuts", "identity": "person swaps", "duplicate": "overlapping skeletons"}
UNMEASURED_PARTS = {"mask_unmeasured": "rebuilt skeleton inside the person's outline",
                    "detector_blind": "number of people", "flow_unmeasured": "arms and legs against the picture",
                    "foot_unmeasured": "feet on the floor", "body_unmeasured": "two skeletons on one person",
                    "camera_unmeasured": "camera"}
# Which rig lies on whose body, as written in findings from before they were grouped.
WAY = re.compile(r"skeleton (\S+) lies on the body of (\w+)")
KEPT_NOTE = "a real fault confirmed earlier, this report no longer has that stretch"
# Stamped on every answer the app stores: it is for its own item and no other.
# Only entries without the stamp, written before it, also cover what they contain.
FORMAT = 2


# The pictures of a report count too: a stored strip is what a reviewer reads.
RULE_FILES = ("rig_qa", "rig_qa_body", "rig_qa_cast", "rig_qa_common", "rig_qa_detect", "rig_qa_flow", "rig_qa_motion",
              "rig_qa_identity", "rig_qa_people", "rig_qa_pins", "rig_qa_report", "rig_qa_scene", "rig_qa_verdict",
              "rig_qa_world")


def _rules_version():
    """A digest of the code that judges: a report of older rules is not current."""
    code = hashlib.sha256()
    for name in RULE_FILES:
        code.update(name.encode() + b"\0" + Path(__file__).with_name(f"{name}.py").read_bytes())
    return code.hexdigest()[:12]


QA_VERSION = _rules_version()     # read once: a process keeps the code it loaded


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cast_digest(path):
    """Of what a cast file says; None without one."""
    if not path or not Path(path).is_file():
        return None
    cast = json.loads(Path(path).read_text(encoding="utf-8"))
    return hashlib.sha256(json.dumps(cast, sort_keys=True).encode("utf-8")).hexdigest()


def stamp(cast_path):
    """What a report says about how it was made."""
    return {"qa_version": QA_VERSION, "cast_sha256": cast_digest(cast_path)}


def gate(rules, found, coverage, camera, not_run, limits):
    """rules: {check: (finding codes, pass condition)}; not_run: {check: why};
    limits: (min coverage, max share of frames without camera)."""
    checks = {}
    for name, (codes, rule) in rules.items():
        items = [i for i in found if i["check"] in codes]
        high = sum(i["severity"] == "high" for i in items)
        medium = sum(i["severity"] == "medium" for i in items)
        why = not_run.get(name)
        if name == "coverage" and coverage.get("share") is None and coverage.get("decides", True) \
                and name not in coverage.get("not_applicable", ()):
            why = why or "The detector sees nobody large enough."
        failed, detail = high > 0, f"{high} high, {medium} medium" if high or medium else ""
        if name == "coverage" and not why and coverage.get("decides", True):
            failed = coverage["share"] < limits[0]
            detail = f"{coverage['with_rig']}/{coverage['sampled_people']} detected people have a skeleton ({coverage['share']:.1%})"
        if name == "camera" and not why:
            share = camera["no_camera_share"]
            failed = failed or share > limits[1]
            detail = f"{detail} {share:.1%} of frames unmeasured".strip()
        # would it fail with no finding at all: then no word about a finding leaves it to a person
        stands = bool(why) or (name == "coverage" and coverage.get("decides", True)
                               and coverage["share"] < limits[0]) \
            or (name == "camera" and camera["no_camera_share"] > limits[1])
        status = "FAIL" if failed else "NOT_CHECKED" if why else "LOOK" if medium else "PASS"
        if name in coverage.get("not_applicable", ()) and not failed:
            status = "NOT_APPLICABLE"
            why = why or (coverage.get("unchecked") if name == "coverage" else None)
        checks[name] = {"status": status, "codes": list(codes), "rule": rule, "stands": bool(stands),
                        "detail": "; ".join(filter(None, [detail, why]))}
        if name == "coverage" and coverage.get("unchecked"):
            checks[name]["unchecked"] = True
    return verdict(checks), checks


def verdict(checks):
    states = {c["status"] for c in checks.values()}
    return "FAIL" if states & {"FAIL", "NOT_CHECKED"} else "LOOK" if "LOOK" in states else "PASS"


def narrow(found, checks, scope, camera_only=None):
    """(findings, checks) of one scope, derived from a check of everything.
    camera_only: the camera check as judged without any rig (the frames it must
    measure are not only those where a rig is shown)."""
    if scope == "all":
        return found, checks
    other = OTHER_SIDE[scope]
    foreign = {name for name in checks if name in BOTH_CHECKS
               or name not in SHARED_CHECKS and (name in CAMERA_CHECKS) == (scope == "characters")}
    codes = {code for name in foreign for code in checks[name]["codes"]}
    shared = {code for name in SHARED_CHECKS if name in checks for code in checks[name]["codes"]}
    kept = [i for i in found if i["check"] not in codes
            and not (i["check"] in shared and i.get("owner") == other)]
    out = {}
    for name, check in checks.items():
        if name in foreign:
            check = {**{k: v for k, v in check.items() if k != "unchecked"},
                     "status": "NOT_APPLICABLE", "detail": NOT_ASKED[scope]}
        elif name in SHARED_CHECKS and check["status"] in ("FAIL", "LOOK"):
            mine = [i for i in kept if i["check"] in check["codes"]]
            high = sum(i["severity"] == "high" for i in mine)
            medium = sum(i["severity"] == "medium" for i in mine)
            check = {**check, "status": "FAIL" if high else "LOOK" if medium else "PASS",
                     "detail": f"{high} high, {medium} medium" if high or medium else ""}
        elif name == "camera" and scope == "camera" and camera_only:
            check = camera_only
        out[name] = check
    return kept, out


def load_review(path, motion_hash):
    """(decisions, note). A missing or stale file gives no decisions."""
    if not path or not Path(path).is_file():
        return [], None
    review = json.loads(Path(path).read_text(encoding="utf-8"))
    if review.get("motion_sha256") != motion_hash:
        return [], "The review file belongs to another motion.json, all decisions have expired."
    good = [i for i in review.get("items", []) if i.get("decision") in (*DECISIONS, UNSURE)
            and len(str(i.get("reason", "")).strip()) >= MIN_REASON]
    skipped = len(review.get("items", [])) - len(good)
    return good, f"{skipped} decisions without a reason or badly formed were skipped." if skipped else None


def identify(found):
    """Give every finding its own "id", the same each time for one report: two
    findings can share check, person and frames and differ in their note."""
    seen = Counter()

    def numbered(key, of):
        if "fact" in of:        # another fact is another question, under a name of its own
            key += "~" + hashlib.sha256(json.dumps(of["fact"], sort_keys=True).encode()).hexdigest()[:6]
        seen[key] += 1
        return key if seen[key] == 1 else f"{key}#{seen[key]}"

    for item in found:
        key = f"{item['check']}:{item['person']}"
        if "ranges" in item:
            # Named for what is asked, not for its places: they are named one by one.
            item["id"] = numbered(f"{key}:group", item)
            item["ranges"] = [{**{k: v for k, v in r.items() if k != "review"},
                               "id": numbered(f"{item['check']}:{r['person']}:{r['start']}-{r['end']}"
                                              + (f":{r['way']}" if r.get("way") else ""), r)}
                              for r in item["ranges"]]
            continue
        key += f":{item['start']}-{item['end']}"
        item["id"] = numbered(key + (f":{item['note']}" if item.get("note") else ""), item)
    return found


def decidable(item):
    """Medium findings, and a high one that asks which of two things is true."""
    return item["severity"] == "medium" or bool(item.get("decidable"))


# What a person settles by looking at the same pictures the agent had. Everything else is measured from
# data (camera numbers, files, the cast list): "unsure" there would hand a person nothing to decide.
JUDGED_BY_PICTURE = frozenset((
    "off_body", "unmeasured", "lost_measured", "mask_unmeasured", "readers_disagree", "root_jump", "limb_jump",
    "size_jump", "flow_mismatch", "flow_unmeasured", "flicker_on", "flicker_off", "swap", "person_without_rig",
    "rig_without_person", "held_over", "people_unmatched", "detector_blind", "extra_people", "duplicate",
    "two_on_body", "body_unmeasured", "wrong_person", "identity_unsure", "foot_slide", "foot_unmeasured",
    "cut_mismatch"))
# the camera ones an agent does judge: by the pins or the horizon on the picture that was drawn for it
JUDGED_WITH_ITS_PICTURE = frozenset(("camera_drift", "camera_roll"))


def pictures_decide(item):
    return item["check"] in JUDGED_BY_PICTURE \
        or item["check"] in JUDGED_WITH_ITS_PICTURE and bool(item.get("picture"))


def _way(entry):
    if entry.get("way"):
        return entry["way"]
    told = WAY.search(f"{entry.get('note') or ''} {entry.get('id') or ''}")
    return f"{told[1]}>{told[2]}" if told else None


def _places_for(decision, places):
    """Ranges of grouped items an unstamped decision is for. places: [(item, range)]."""
    named = [r for _item, r in places if r["id"] == decision.get("id")]
    if named:
        return named
    way = _way(decision)
    mine = [r for item, r in places if (item["check"], r["person"]) == (decision["check"], decision["person"])
            and (not way or not r.get("way") or r["way"] == way)]
    same = [r for r in mine if (r["start"], r["end"]) == (decision["start"], decision["end"])]
    if same:
        return same if len(same) == 1 else []
    return [r for r in mine if decision["start"] <= r["start"] and r["end"] <= decision["end"]]


def _still_confirmed(part):
    """Confirmed by a person about what was measured before, and not answered since: shown as one question
    with that answer beside it, and still a fault until a person says otherwise."""
    earlier = part.get("earlier", {})
    return "review" not in part and earlier.get("decision") == "confirmed" and earlier.get("by") == "person"


def _confirmed(item):
    return any(part.get("review", {}).get("decision") == "confirmed" or _still_confirmed(part)
               for part in [item, *item.get("ranges", [])])


def _made_for(decision, found):
    """Plain findings an unstamped decision is for."""
    covered = [i for i in found if decidable(i) and "ranges" not in i
               and (decision["check"], decision["person"]) == (i["check"], i["person"])
               and decision["start"] <= i["start"] and i["end"] <= decision["end"]]
    # Kind, people and range say which finding; the note only between several.
    same = [i for i in covered if (i["start"], i["end"]) == (decision["start"], decision["end"])]
    if len(same) == 1:
        return same
    if "id" in decision:
        return [i for i in covered if i["id"] == decision["id"]]
    if same:
        return [i for i in same if "note" in decision and i.get("note", "") == decision["note"]]
    if "note" in decision:
        return [i for i in covered if i.get("note", "") == decision["note"]]
    frames = Counter((i["start"], i["end"]) for i in covered)
    return [i for i in covered if frames[i["start"], i["end"]] == 1]


def _in_place(decision, found):
    """Findings and ranges of the decision's check, people, frames and way."""
    key = (decision["check"], decision["person"], decision["start"], decision["end"], decision.get("way"))
    places = [(i["check"], part) for i in found if decidable(i) for part in i.get("ranges", [i])]
    return [part for check, part in places
            if (check, part["person"], part["start"], part["end"], part.get("way")) == key]


def _own(decision, found):
    """The one finding or range a stamped decision is for, if it is still there
    and still says the same: "fact" is what was measured, not how it is worded."""
    same = [part for part in _in_place(decision, found) if part.get("fact") == decision.get("fact")]
    return same if len(same) == 1 else [part for part in same if part["id"] == decision.get("id")]


def entry_key(decision):
    """What one stored answer is about: a newer one with the same key replaces it."""
    way = f":{decision['way']}" if decision.get("way") else ""
    return decision.get("id") or (f"{decision['check']}:{decision['person']}:"
                                  f"{decision['start']}-{decision['end']}{way}")


def _keep(decision, found):
    """A confirmed fault never disappears: one that fits nothing stays as its own."""
    check, person, start, end = (decision[k] for k in ("check", "person", "start", "end"))
    if any(i["severity"] == "high" and not i.get("decidable")
           and (i["check"], i["person"], i["start"], i["end"]) == (check, person, start, end) for i in found):
        return []
    # A question at the same place, unanswered or answered by a person, stands for it: the old
    # answer is shown beside it, and one place is never two items.
    if decision.get("format") and any("review" not in part or part["review"]["by"] == "person"
                                      for part in _in_place(decision, [i for i in found if not i.get("kept")])):
        return []
    way = _way(decision)
    return [{"check": check, "person": person, "start": start, "end": end, "severity": "medium",
             "owner": decision.get("owner") or "unclear", "kept": True, "note": KEPT_NOTE,
             "id": f"kept:{entry_key(decision)}", **({"way": way} if way else {}),
             **({"fact": decision["fact"]} if "fact" in decision else {}), "review": _said(decision)}]


def _said(answer):
    """An answer as it shows on what it is about. A person's "answer" names this
    very one, so that taking it back takes back what was on screen and no other."""
    person = by_person(answer)
    token = {"answer": f"{answer.get('at')}:{entry_key(answer)}"} if person and answer.get("format") else {}
    return {"decision": answer["decision"], "reason": answer["reason"], "by": "person" if person else "agent",
            **token}


def _targets(decision, found):
    """The findings and ranges one stored answer is for."""
    if decision.get("format"):
        return _own(decision, found)
    places = [(i, r) for i in found if "ranges" in i and decidable(i) for r in i["ranges"]]
    return [*_made_for(decision, found), *_places_for(decision, places)]


def withdraw(found, entries):
    """Mark, for good, each confirmation from before the stamp whose findings have
    all since been dismissed by a person through the app: new ranges must not
    bring it back. An agent's dismissal withdraws nothing."""
    found = [i for i in found if not i.get("kept")]    # kept items are answers, not findings
    dismissed = {id(t) for d in entries if d.get("format") and d["decision"] == "dismissed" and by_person(d)
                 for t in _own(d, found)}
    marked = []
    for d in entries:
        if not d.get("format") and d["decision"] == "confirmed":
            targets = _targets(d, found)
            if targets and all(id(t) in dismissed for t in targets):
                d = {**d, "withdrawn": True}
        marked.append(d)
    return marked


def unchecked_line(verdict, found, checks):
    """The verdict with what stands behind it, in one line: what it did not look
    at, and how many findings an agent dismissed. None if there is neither. It
    changes neither the verdict nor what may be sent."""
    parts = [PARTS.get(name, name) for name, check in checks.items()
             if check["status"] == "NOT_CHECKED" or check.get("unchecked")]
    parts += [UNMEASURED_PARTS[i["check"]] for i in found
              if i["check"] in UNMEASURED_PARTS and i["severity"] != "low"]
    said = [f"not checked: {', '.join(dict.fromkeys(parts))}"] if parts else []
    by_agent = sum(part.get("review", {}).get("decision") == "dismissed" and part["review"].get("by") == "agent"
                   for item in found if decidable(item) for part in item.get("ranges", [item]))
    if by_agent:
        said.append(f"{by_agent} items dismissed by an agent")
    if unsure := sum("unsure" in part for _item, part in places(found)):
        said.append(f"{unsure} items an agent is unsure of")
    if not said:
        return None
    joint = ", but" if verdict == "PASS" else ";"
    return f"{WORDS[verdict]}{joint} {'; '.join(said)}"


def by_person(answer):
    """Person above agent. An answer that does not say who gave it is a person's
    if it confirms a fault, and an agent's if it takes one away."""
    return answer.get("by", "person" if answer.get("decision") == "confirmed" else "agent") == "person"


def attach(found, decisions):
    """Name every finding and put each decision where it belongs. On one item a
    person's answers put the agent's aside. Among the rest the newest stamped one
    wins, wherever it is written; without any, a confirmation from before the
    stamp is never undone."""
    identify(found)
    unsure = [d for d in decisions if d.get("decision") == UNSURE]
    decisions = [d for d in decisions if d.get("decision") != UNSURE]
    # What a person confirmed about a fact that is measured otherwise now, at a place that still asks:
    # one row, the new question with that answer beside it. No agent's answer stands there.
    carried = [d for d in decisions if d.get("format") and not d.get("withdrawn") and d["decision"] == "confirmed"
               and by_person(d) and _in_place(d, found) and not _own(d, found)]
    asked_again = {id(part) for d in carried for part in _in_place(d, found)}
    on, lost = {}, []
    for n, d in enumerate(decisions):
        if d.get("withdrawn"):
            continue
        targets = _targets(d, found)
        for target in targets:
            on.setdefault(id(target), (target, []))[1].append((n, d))
        if not targets and d["decision"] == "confirmed":
            lost.append(d)
    for target, answers in on.values():
        if id(target) in asked_again:
            answers = [(n, d) for n, d in answers if by_person(d)]
            if not answers:
                continue
        if target.get("person_only"):
            answers = [(n, d) for n, d in answers if by_person(d) or d["decision"] != "dismissed"]
            if not answers:
                continue
        answers = [(n, d) for n, d in answers if by_person(d)] or answers
        stamped = [(d.get("at", 0), n, d) for n, d in answers if d.get("format")]
        last = max(stamped)[2] if stamped else next(
            (d for _n, d in answers if d["decision"] == "confirmed"), answers[0][1])
        target["review"] = _said(last)
    for item in found:
        _answered_one_by_one(item, decisions)
    # An answer about another fact does not count; it is shown beside the question.
    for d in sorted((d for d in decisions if d.get("format") and not d.get("withdrawn")),
                    key=lambda d: (by_person(d), d.get("at", 0))):
        there = _in_place(d, found)
        if len(there) != 1:
            there = [part for part in there if part["id"] == d.get("id")]
        for part in there:
            if "review" not in part and part.get("fact") != d.get("fact"):
                part["earlier"] = _said(d)
    for d in carried:
        for part in _in_place(d, found):
            if "review" not in part:
                part["earlier"] = _said(d)
    for item in found:
        made = [part.get("review") for part in item.get("ranges", ())]
        if made and all(made):
            item["review"] = next((r for r in made if r["decision"] == "confirmed"), made[0])
    for d in lost:
        found += _keep(d, found)
    _say_unsure(found, unsure)


def places(found):
    """[(finding, place)] of everything a view shows that can be answered or said unsure, grouped ones by place."""
    return [(item, part) for item in found if item["severity"] in ("high", "medium")
            for part in item.get("ranges", [item])]


def _say_unsure(found, unsure):
    """"unsure" on the place it was said of, while that says the same and nobody has answered it: also on a
    high fault, which no answer can reach."""
    for d in unsure:
        for item, part in places(found):
            if not (item.get("kept") or "review" in item or "review" in part) \
                    and (item["check"], part["person"], part["start"], part["end"], part.get("way"),
                         part.get("fact")) \
                    == (d["check"], d["person"], d["start"], d["end"], d.get("way"), d.get("fact")):
                part["unsure"] = {"by": "agent", "reason": d["reason"]}


def _answered_one_by_one(item, decisions):
    """A note that names several people ("of") is dismissed by a person who has dismissed each of them
    for the same frames, as was asked before they were one note. Otherwise it is asked."""
    if "of" not in item or item.get("review", {}).get("by") == "person":
        return
    said = []
    for who in item["of"]:
        key = (item["check"], who["person"], who["start"], who["end"])
        mine = [d for d in decisions if not d.get("withdrawn") and by_person(d)
                and (d["check"], d["person"], d["start"], d["end"]) == key]
        said.append(max(mine, key=lambda d: d.get("at", 0), default=None))
    if all(d and d["decision"] == "dismissed" for d in said):
        item["review"] = _said(max(said, key=lambda d: d.get("at", 0)))


def judge(found, checks):
    """(verdict, counts) of findings with their decisions attached. "settled":
    checks that fail only by a question which has been dismissed."""
    open_items = [i for i in found if decidable(i) and "review" not in i]
    confirmed = [i for i in found if _confirmed(i)]
    settled = []
    for name, check in checks.items():
        high = [i for i in found if i["severity"] == "high" and i["check"] in check.get("codes", ())]
        if check["status"] == "FAIL" and high and all(
                i.get("decidable") and i.get("review", {}).get("decision") == "dismissed" for i in high):
            settled.append(name)
    final = verdict(settle(checks, settled))
    if confirmed:
        final = "FAIL"      # a confirmed fault is a fault, not something to look at
    elif final == "LOOK" and not open_items:
        final = "PASS"
    # One count, by place: what nobody has answered, the high ones an agent could not tell among it.
    unanswered = [part for item, part in places(found) if "review" not in item and "review" not in part
                  and (decidable(item) or "unsure" in part)]
    return final, {"open": len(unanswered), "unsure": sum("unsure" in part for part in unanswered),
                   "confirmed": len(confirmed), "settled": settled,
                   "sendable": final != "FAIL" and not open_items}


def settle(checks, names):
    return {name: {**check, "status": "LOOK"} if name in names else check for name, check in checks.items()}


def review(found, checks, decisions):
    """Attach decisions and settle the LOOK checks. High findings and checks that
    did not run cannot be dismissed, a high question (decidable) excepted."""
    attach(found, decisions)
    return judge(found, checks)
