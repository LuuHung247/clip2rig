"""The quality gate of one export: tools/rig_qa on the motion.json a download
would carry, and the comparison film of the same document.

Everything is stored under the sha256 of that motion.json, so a report or a film
of other data is never shown as current. `source` (the name of the scene or
video) is left out of the hashed document: renaming changes no motion.

  <store>/<sha>/motion.json     what was checked
  <store>/<sha>/qa/             report.json, report.md, sheets and strips
  <store>/<sha>/review.json     decisions on the medium findings
  <store>/<sha>/film.mp4        tools/scene_film
  <store>/cast.json             who must be rigged (optional)

  <store>/<sha>/made.json       what it was prepared for: its group

When a check or a film ends, older folders of its group are swept (quality_store).

rig_qa and the film run as child processes on the CPU: they never hold the GPU
lock and their memory goes back to the system when they end.

A target is a dict: members [(id, label, rig folder)], camera_dir, video, store,
name, motion (the loader of fixed and measured bones).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import zipfile
from contextlib import suppress
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock, RLock, get_ident

from clip2rig import single_flight
from clip2rig.camera import service as camera_service
from clip2rig.camera.service import code_version
from clip2rig.interchange import schema, service
from clip2rig.interchange.names import joint_name
from clip2rig.motion.motion_filter import DEFAULT_SMOOTH
from tools import rig_qa_verdict
from tools.rig_qa_report import CHECK_NAMES


log = logging.getLogger(__name__)

CODE = Path(__file__).resolve().parents[2]
MOTION_CODE = ("clip2rig/motion", "clip2rig/pose/head_point.py", "clip2rig/pose/head_mark.py",
               "clip2rig/pipeline.py", "clip2rig/single_flight.py")
UNCHECKED = "UNCHECKED"
# Only a PASS goes out unlabelled: (what a person reads, what a file name gets).
LABELS = {"PASS": ("passed", ""), "LOOK": ("not passed", "-not-passed"), "FAIL": ("not passed", "-not-passed"),
          UNCHECKED: ("not checked", "-unchecked")}
PICTURE = re.compile(r"(sheet|strip)_\d{2,3}\.jpg\Z")
FILM = "film.mp4"
HALF_FILM = "film.build.mp4"      # what tools.scene_film writes before it is whole
# Beside a film: the version of the code that drew it.
FILM_MARK = ".version"
HEADER_STRETCHES = 12
INDEX, REMEMBERED = "index.json", 32
# A check or a film that runs this long is stuck. Both work through every frame,
# so a long video gets more: drawing took .27 s a frame, the check .1 s.
CHECK_SECONDS, FILM_SECONDS = 3600, 3600
CHECK_FAILED = "The quality check failed. Run the check again; if it still fails, tell whoever runs clip2rig."
FILM_FAILED = "Making the film failed. Make it again; if it still fails, tell whoever runs clip2rig."
WAITING_IDLE = "Waiting for the machine to be free"


SCOPES = rig_qa_verdict.SCOPES
NO_CAMERA = "Camera not solved"
# Checks that cannot run without a camera.
NEEDS_CAMERA = (*rig_qa_verdict.CAMERA_CHECKS, *rig_qa_verdict.BOTH_CHECKS)


class QualityError(ValueError):
    pass


class Refused(QualityError):
    """An answer that no longer fits what is there: read again before answering."""


class Busy(RuntimeError):
    pass


class Stopped(RuntimeError):
    """An automatic run gave way to what a person asked for."""


_hashes = {}
_hash_lock = Lock()
# Held while a report is read, decided on or swapped for a newer one.
publishing = RLock()


# Fields that only say how a figure is drawn: nothing judged moves with them.
DISPLAY_FIELDS = ("drawAsGuess", "missingReason", "headState")


def bare(doc):
    """The document without the names of where it came from: "video" says which
    file, not what moves in it."""
    return {**{k: v for k, v in doc.items() if k != "video"}, "source": None}


def checked_text(doc):
    """The motion.json that is checked and hashed. Display fields are left out, so
    that stored reports and decisions stay current when only the style changes."""
    characters = [{k: v for k, v in c.items() if k not in DISPLAY_FIELDS} for c in doc["characters"]]
    # Hashed under the former format name: stored reports and decisions are found by this hash.
    return schema.dumps({**bare(doc), "format": schema.FORMER, "characters": characters})


def current(target, smooth=DEFAULT_SMOOTH, fixed=True, version="", fresh=False):
    """(sha256, text) of the motion.json these options export; the text is None
    when the hash is remembered. The camera is in it whenever one is solved:
    leaving it out of a download changes no rig.

    The hash of unchanged files is remembered, also in <store>/index.json: a
    restarted server must not build every document again to list the scenes.
    fresh: build it whatever is remembered."""
    members, camera_dir = target["members"], target["camera_dir"]
    key = repr((service._stamp(members, camera_dir, version, service.document_version()), _motion_code(), smooth, service.bone_mode(fixed)))
    store = Path(target["store"])
    if not fresh:
        with _hash_lock:
            found = _hashes.get(str(store) + key) or _index(store).get(key)
        if found:
            _remember(store, key, found)
            return found, None

    def build():
        doc = service.export_document(members, camera_dir, service.has_camera(camera_dir), smooth, fixed,
                                      None, target.get("motion", service.load_motion))
        text = checked_text(doc)
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        _remember(store, key, sha)
        return sha, text

    # A panel polled while the first build of new data runs asks for the same document again.
    return build() if fresh else single_flight.join(("motion", str(store), key), build)


def _remember(store, key, sha):
    """In memory, and in <store>/index.json once there is a store."""
    with _hash_lock:
        _hashes[str(store) + key] = sha
        kept = _index(store) if store.is_dir() else None
        if kept is not None and kept.get(key) != sha:
            kept.pop(key, None)
            write(store / INDEX, json.dumps(dict([*kept.items(), (key, sha)][-REMEMBERED:])))


@lru_cache(maxsize=1)
def _motion_code():
    """The code between rig.json and the document, apart from service.DOCUMENT_CODE."""
    return code_version([CODE / name for name in MOTION_CODE])


def _index(store):
    try:
        found = json.loads((store / INDEX).read_text(encoding="utf-8"))
        return found if isinstance(found, dict) else {}
    except (OSError, ValueError):
        return {}


def load_report(folder):
    """The report in <store>/<sha>, or None. It must name that very motion.json
    and come from the rules of this version."""
    try:
        with publishing:
            report = json.loads((Path(folder) / "qa" / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    made = report.get("motion_sha256"), report.get("qa_version")
    return report if made == (Path(folder).name, rig_qa_verdict.QA_VERSION) else None


def _cast_current(folder, report):
    """Was the report made with the cast the store holds now? One that looked for nobody (the camera
    alone) has none."""
    return not report.get("characters") or report.get("cast_sha256") == rig_qa_verdict.cast_digest(Path(folder).parent / "cast.json")


def _pictures(found, strips):
    """{finding id: strip file}. Strips of the same frames are in the order of
    their findings, high ones first (rig_qa_report.pick_strips)."""
    files = {}
    for strip in strips:
        files.setdefault((strip["check"], strip["person"], strip["start"], strip["end"]), []).append(strip["file"])
    made = {}
    for item in sorted(found, key=lambda item: item["severity"] != "high"):
        waiting = files.get((item["check"], item["person"], item["start"], item["end"]))
        if waiting:
            made[item["id"]] = waiting.pop(0)
    return made


def content_scope(key, camera, solved):
    """The scope of what a motion export really holds. camera: True, False or
    None (include it when there is one), as service.wants_camera."""
    adapter = service.adapter_for(key)
    if "characters" not in adapter.FORMAT["carries"]:
        return "camera"
    return "all" if service.wants_camera(adapter, camera, solved) else "characters"


# What each finding says is wrong; a check's own "rule" says what would pass it.
FAULTS = {
    "readers_disagree": "The two readers put a joint in two different places.",
    "cast": "Nobody has said who needs a skeleton.", "missing_character": "A person on the list has no skeleton.",
    "mismatch": "Video, rig and camera differ in frame count, aspect or fps.",
    "cut_mismatch": "A cut does not match the cut seen in the video.",
    "foot_slide": "A foot stands still on the picture but slides in space.",
    "world_jump": "A person jumps position in space.", "reprojection": "The reprojected skeleton is off the picture.",
    "foot_unmeasured": "Could not measure whether a foot slides.",
    "camera_drift": "The camera drifts against the background.", "camera_unmeasured": "Could not measure the camera in this stretch.",
    "wrong_person": "The clothing colour under a skeleton belongs to someone else.",
    "identity_unsure": "People dressed alike cross each other: skeletons may have swapped person.",
    "duplicate": "Two skeletons sit on each other.", "two_on_body": "Two skeletons are on one person.",
    "body_unmeasured": "Could not measure whether two skeletons are on one person.",
    "off_body": "A skeleton is off the person.",
    "mask_unmeasured": "Could not check that a rebuilt skeleton lies inside the person's outline.",
    "extra_people": "Some people have no skeleton: do they need one?", "unmeasured": "A skeleton is drawn with no joint measured.",
    "lost_measured": "Joints were measured but the skeleton is hidden.",
    "root_jump": "A skeleton's body jumps suddenly.", "limb_jump": "An arm or leg jumps suddenly.",
    "size_jump": "A skeleton's size jumps suddenly.", "flow_mismatch": "An arm or leg moves in another direction than the picture.",
    "flow_unmeasured": "Could not measure whether arms and legs follow the picture.",
    "flicker_on": "A skeleton appears and vanishes at once.", "flicker_off": "A skeleton vanishes for a beat and comes back.",
    "swap": "Left and right limbs are swapped.", "person_without_rig": "A person on the picture has no skeleton.",
    "rig_without_person": "A skeleton stands where there is nobody.", "held_over": "A skeleton stays still over another person.",
    "people_unmatched": "No skeleton matches the people the detector sees.",
    "detector_blind": "The person detector sees nobody, so missing or extra skeletons are not checked.",
    "camera_jump": "The camera jerks within a shot.", "camera_halved": "The camera was solved while the GPU was full, so solve it again.",
    "camera_roll": "The camera tilt of a shot does not match the horizon on the picture: look at it.",
}
# What is wrong when a check fails with no finding that says it.
FAILED = {"coverage": "Many people on the picture have no skeleton.",
          "camera": "The camera could not be measured on too many frames."}


def _answered(part):
    """What a row says about taking an answer back: its own, or the one given for
    what the finding used to say."""
    token = part.get("review", {}).get("answer")
    return {**({"undo": True, "answer": token} if token else {}),
            **({"fact": part["fact"]} if "fact" in part else {}),
            **({"earlier": part["earlier"]} if "earlier" in part else {}),
            **({"unsure": part["unsure"]} if "unsure" in part else {})}


def _blocked(name, check, found):
    """The fault that stops a pass, in words; never the condition for one."""
    part = rig_qa_verdict.PARTS.get(name, name)
    if check["status"] == "NOT_CHECKED":
        return f"Not checked: {part}."
    faults = dict.fromkeys(FAULTS[i["check"]] for i in found
                           if i["severity"] == "high" and i["check"] in check.get("codes", ()) and i["check"] in FAULTS)
    return " ".join(faults) or FAILED.get(name, f"Not passed: {part}.")


def _all_unsure(check, found):
    """Whether a failed check fails only by faults an agent could not tell: it waits for a person."""
    high = [part for item, part in rig_qa_verdict.places(found)
            if item["severity"] == "high" and item["check"] in check.get("codes", ())]
    # "stands" is gate()'s own word that the check fails without any finding
    theirs = [bool("unsure" in part or item.get("person_only") and item.get("decidable"))
              for item, part in rig_qa_verdict.places(found)
              if item["severity"] == "high" and item["check"] in check.get("codes", ())]
    return check["status"] == "FAIL" and check.get("stands") is False and bool(high) and all(theirs)


def _chosen(path):
    """How many people the person chose, when the cast is made of a scene's members; else None."""
    try:
        cast = json.loads(path.read_text(encoding="utf-8"))
        return len(cast["rig"]) if cast.get("derived") else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def view(folder, scope="all", report=None):
    """The stored report with its review applied, judged for one scope, or None."""
    with publishing:
        return _view(folder, scope, report)


def _view(folder, scope, report):
    report = report or load_report(folder)
    # The camera is judged without a cast; everything else only with the current one.
    if report is None or scope != "camera" and not _cast_current(folder, report):
        return None
    found = [{k: v for k, v in item.items() if k not in ("review", "earlier")}
             for item in report["findings"] if not item.get("kept")]
    decisions, _note = rig_qa_verdict.load_review(Path(folder) / "review.json", report["motion_sha256"])
    rig_qa_verdict.attach(found, decisions)    # before narrowing: nothing of another side looks lost
    found, checks = rig_qa_verdict.narrow(found, report["checks"], scope, report.get("camera_only"))
    verdict, reviewed = rig_qa_verdict.judge(found, checks)
    checks = rig_qa_verdict.settle(checks, reviewed["settled"])
    rules = {code: check["rule"] for check in checks.values() for code in check.get("codes", ())}
    pictures = _pictures(found, report["strips"])
    findings = [{"id": item["id"], "check": item["check"], "name": CHECK_NAMES.get(item["check"], item["check"]),
                 "meaning": rules.get(item["check"], ""), "fault": FAULTS.get(item["check"]), "person": item["person"], "start": item["start"],
                 "end": item["end"], "severity": item["severity"], "note": item.get("note"),
                 "decision": item.get("review", {}).get("decision"), "reason": item.get("review", {}).get("reason"),
                 "by": item.get("review", {}).get("by"),
                 **(_answered(item) if "ranges" not in item else {}),
                 "picture": pictures.get(item["id"]), "owner": item.get("owner"),
                 **{k: item[k] for k in ("decidable", "kept", "way", "about", "person_only", "whole") if item.get(k)},
                 **({"ranges": [{"id": r["id"], "start": r["start"], "end": r["end"], "person": r["person"],
                                 "note": r.get("note"), **({"way": r["way"]} if r.get("way") else {}), "decision": r.get("review", {}).get("decision"),
                                 "reason": r.get("review", {}).get("reason"),
                                 "by": r.get("review", {}).get("by"),
                                 **_answered(r)} for r in item["ranges"]]}
                    if "ranges" in item else {})}
                # A note about the whole clip stands below the faults that have a place.
                for item in sorted(found, key=lambda i: bool(i.get("whole")))
                if item["severity"] in ("high", "medium")]
    # A check can fail with no frame range: coverage, camera, or it did not run.
    blockers = [{"name": name, "rule": check["rule"], "detail": check["detail"], "status": check["status"],
                 "fault": _blocked(name, check, found), **({"waits": True} if _all_unsure(check, found) else {})}
                for name, check in checks.items() if check["status"] in ("FAIL", "NOT_CHECKED")]
    # Only the camera is missing: that is not a fault of what was rigged.
    missing = (scope != "characters" and not report.get("camera", {}).get("present", True)
               and not reviewed["confirmed"] and all(b["name"] in NEEDS_CAMERA for b in blockers))
    return {"verdict": verdict, "label": LABELS[verdict][0], "scope": scope,
            "reason": NO_CAMERA if missing else None,
            "chosen": None if scope == "camera" else _chosen(Path(folder).parent / "cast.json"),
            "unchecked": rig_qa_verdict.unchecked_line(verdict, found, checks), "motionSha256": report["motion_sha256"],
            "fps": report["fps"], "open": reviewed["open"], "unsure": reviewed["unsure"],
            "confirmed": reviewed["confirmed"],
            "sendable": reviewed["sendable"], "findings": findings, "blockers": blockers,
            # What each check did and did not look at, passed or not.
            "checks": [{"name": name, "status": check["status"], "detail": check["detail"]}
                       for name, check in checks.items()],
            "pictures": [*report["sheets"], *(s["file"] for s in report["strips"])],
            "checkedAt": (Path(folder) / "qa" / "report.json").stat().st_mtime}


def has_reports(store):
    """Is there any report this version of the checker made?"""
    return Path(store).is_dir() and any(load_report(path.parents[1]) for path in Path(store).glob("*/qa/report.json"))


@lru_cache(maxsize=64)
def _reasons(path, _changed):
    """(fps of a rig, ((start, end, reason), ...) of the frames it hides on purpose,
    end included)."""
    found = []
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for t, frame in enumerate(data["frames"]):
        why = frame.get("unavailableReason")
        if not why:
            continue
        if found and found[-1][1] == t - 1 and found[-1][2] == why:
            found[-1] = (found[-1][0], t, why)
        else:
            found.append((t, t, why))
    return data.get("fps"), tuple(found)


def _rig(folder):
    path = Path(folder) / "rig.json"
    return _reasons(str(path), path.stat().st_mtime_ns) if path.is_file() else (None, ())


def frame_rate(target):
    """fps of what the target exports, else None: a frame number is no time without it."""
    for _person, _label, folder in target["members"]:
        if fps := _rig(folder)[0]:
            return fps
    if service.has_camera(target["camera_dir"]):
        return camera_service.load_camera(target["camera_dir"])["fps"]
    return None


def hidden_frames(members):
    """[{person, start, end, reason}] so that nobody judges an empty stretch
    without knowing that it was hidden, and why."""
    return [{"person": person, "start": start, "end": end, "reason": reason}
            for person, _label, folder in members for start, end, reason in _rig(folder)[1]]


def state(target, smooth=DEFAULT_SMOOTH, fixed=True, version="", scope="all"):
    """The verdict of what an export would hold now, for what was asked (SCOPES).
    Never raises: a download must go out labelled, whatever is wrong with the
    check. One check covers every scope; "scopes" says the verdict of each."""
    result = {"verdict": UNCHECKED, "label": LABELS[UNCHECKED][0], "scope": scope, "reason": None, "unchecked": None,
              "motionSha256": None, "stale": False}
    try:
        result["fps"] = frame_rate(target)
        if hidden := hidden_frames(target["members"]):
            result["hidden"] = hidden
        solved = service.has_camera(target["camera_dir"])
        result["cameraSolved"] = solved
        if solved:
            result["cameraShots"] = [{"shot": shot["index"], "frames": [shot["start"], shot["end"]], "kind": shot["kind"]}
                                     for shot in camera_service.load_camera(target["camera_dir"])["shots"]]
        result["reason"] = None if solved or scope == "characters" else NO_CAMERA
        # A video nobody is rigged in can only be asked about its camera.
        names = SCOPES if target["members"] else ("camera",)
        result["scopes"] = {name: _short(UNCHECKED, None if solved or name == "characters" else NO_CAMERA)
                            for name in names}
        if not solved and not target["members"]:
            return result               # nothing to export, so nothing to check
        sha, _text = current(target, smooth, fixed, version)
        folder = Path(target["store"]) / sha
        report = load_report(folder)
        views = {name: view(folder, name, report) if report else None for name in {*names, scope}}
        result["scopes"].update({name: _short(views[name]["verdict"], views[name]["reason"], views[name]["unchecked"])
                                 for name in names if views[name]})
        if views[scope]:
            return {**result, **views[scope]}
        # Checked before, but of older data, another cast or older rules.
        old = previous(Path(target["store"]), scope)
        return {**result, "motionSha256": sha, "stale": old is not None,
                **({"previous": old} if old else {})}
    except Exception:
        log.exception("Cannot tell the quality of %s", target.get("name"))
        return result


def previous(store, scope):
    """What the newest stored report said, for showing as out of date; None without one."""
    reports = []
    for path in Path(store).glob("*/qa/report.json"):
        with suppress(OSError):     # swept since it was found
            reports.append((path.stat().st_mtime, path, path.read_text(encoding="utf-8")))
    if not reports:
        return None
    _at, newest, text = max(reports)
    report = json.loads(text)
    try:
        found = [{k: v for k, v in i.items() if k != "review"} for i in report["findings"] if not i.get("kept")]
        decisions, _note = rig_qa_verdict.load_review(newest.parents[1] / "review.json", report["motion_sha256"])
        rig_qa_verdict.attach(found, decisions)
        found, checks = rig_qa_verdict.narrow(found, report["checks"], scope, report.get("camera_only"))
        return rig_qa_verdict.WORDS[rig_qa_verdict.judge(found, checks)[0]]
    except (KeyError, TypeError, ValueError):       # a report of another shape
        return rig_qa_verdict.WORDS.get(report.get("verdict"))


def _short(verdict, reason, unchecked=None):
    return {"verdict": verdict, "label": LABELS[verdict][0], "reason": reason, "unchecked": unchecked}


def named(value):
    """A report as it leaves the tool: every "fact" says joints in the words of the
    exports, so a finding can be matched to a joint of the file. The stored report
    and review keep the tracker's names; a word the table lacks stays."""
    if isinstance(value, list):
        return [named(item) for item in value]
    if not isinstance(value, dict):
        return value
    return {key: _words(item) if key == "fact" else named(item) for key, item in value.items()}


def _words(fact):
    if isinstance(fact, list):
        return [_words(item) for item in fact]
    return joint_name(fact) if isinstance(fact, str) else fact


def summary(found):
    """quality.json: what travels beside an export."""
    keep = ("verdict", "label", "scope", "reason", "unchecked", "scopes", "motionSha256", "checkedAt", "open", "unsure", "confirmed", "blockers", "checks", "hidden")
    out = {key: found[key] for key in keep if key in found}
    out["findings"] = [f for f in found.get("findings", ()) if f["decision"] != "dismissed"]
    return named(out)


def headers(found):
    hidden = found.get("hidden")
    return {"X-Quality-Scope": found["scope"], "X-Quality-Verdict": found["verdict"], "X-Quality-Label": LABELS[found["verdict"]][1].lstrip("-") or "passed",
            "X-Quality-Motion-Sha256": found["motionSha256"] or "",
            # where only, and only the first stretches: a header must stay short; why is in the answer's body
            **({"X-Rig-Hidden-Frames": json.dumps([{k: gap[k] for k in ("person", "start", "end")}
                                                    for gap in hidden[:HEADER_STRETCHES]])} if hidden else {})}


def labelled(name, found):
    """The download name: unchanged only for a PASS."""
    path = Path(name)
    return f"{path.stem}{LABELS[found['verdict']][1]}{path.suffix}"


def with_summary(archive, found):
    """A copy of a .zip export with quality.json in it."""
    out = BytesIO(Path(archive).read_bytes())
    with zipfile.ZipFile(out, "a", zipfile.ZIP_DEFLATED) as packed:
        packed.writestr("quality.json", json.dumps(summary(found), ensure_ascii=False, indent=1))
    out.seek(0)
    return out


def write(path, text):
    """All of the file or none of it."""
    staged = path.with_name(f"{path.name}.{os.getpid()}.{get_ident()}.tmp")
    try:
        staged.write_text(text, encoding="utf-8")
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def publish(build, folder):
    """Put build in place of the qa folder, with no moment without a report."""
    old = folder / "qa.old"
    shutil.rmtree(old, ignore_errors=True)
    with publishing:
        if (folder / "qa").is_dir():
            (folder / "qa").replace(old)
        build.replace(folder / "qa")
    shutil.rmtree(old, ignore_errors=True)
