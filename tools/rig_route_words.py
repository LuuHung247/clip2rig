"""What the route says: parsing a person, and the lines about a build, a scene and its quality."""

from collections import Counter
import contextlib
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlencode
from uuid import uuid4

try:
    from tools.rig_route_state import (DONE, FAILED, USAGE, ANSWER, RUNNING, FOR_PERSON, INTERRUPTED,
                                       Wrong, watch, person_line, split, counted, for_person, blocking, unasked, mend_step, failed_words, will_line, VERDICT_BESIDE)
except ImportError:     # run as a script
    from rig_route_state import (DONE, FAILED, USAGE, ANSWER, RUNNING, FOR_PERSON, INTERRUPTED,
                                       Wrong, watch, person_line, split, counted, for_person, blocking, unasked, mend_step, failed_words, will_line, VERDICT_BESIDE)


# Exit codes of the commands that start or wait for work.
EXIT_HELP = f"""EXIT CODES
  {DONE}    done; nothing waits for anybody (the quality verdict is in the text: done is not "passed")
  {FAILED}    failed or refused; the message says what to do
  {USAGE}    the command line is wrong
  {ANSWER}    done, and something needs an answer or a next step from you (listed under STILL OPEN or NEXT)
  {RUNNING}    still running on the server (--wait ran out, or --no-wait): run the same command again
  {FOR_PERSON}    your part is done; what is left waits for a person (point questions, their failed picks,
       quality findings only they judge): tell them, do not try to answer. {ANSWER} wins while you still have
       something; a FAIL or a BLOCKED line is {ANSWER} until the one thing to try was tried
  {INTERRUPTED}  you interrupted the watching; the work goes on
"""

ROUTE_HELP = """THE ROUTE, from a video file to a checked export (each command prints the likely next one):
Marks: [CARD] starts work on the graphics card   [CPU] starts work on the server without it
       [READ] only reads or watches              [SAVE] records an answer, starts nothing
  1 [CARD] rigctl.py upload VIDEO [--name NAME]  -> job id; says so when a film frame rate is suggested
    [CARD] rigctl.py film-rate JOB film|file     -> the person's choice, only right after upload (file undoes it)
  2 [CARD] rigctl.py candidates JOB              -> picture of the people, numbered, on the frame that shows most
  3 [CARD] rigctl.py build JOB Ann=0:1 Ben=0:0   -> NAME=FRAME:NUMBER (or NAME=FRAME:X,Y); tracks each, makes the
                                                    scene, waits for camera, who-is-who and check, lists what is open
    [CPU]  rigctl.py declare JOB Ann=0:1 Ben=0:0     -> a scene from boxes alone, nobody tracked yet (then point)
    [READ] rigctl.py build JOB                   -> wait again for a build; --retry NAME, --drop NAME, --cancel
  4 [READ] rigctl.py scene SCENE                 -> the same state and open list, any time
  5 [CARD] rigctl.py point SCENE --out DIR       -> films with several shots, before who is who: pictures that ask
                                                    where each person is, shot by shot
    [CARD] rigctl.py point-answer SCENE DIR/answers.json        -> the answers are stored; an agent's are not tracked yet
    [CARD] rigctl.py point-check SCENE --out DIR     -> an agent's answers drawn back on their frames (a person's
                                                    need no check): best read by someone who did not answer
    [CARD] rigctl.py point-checked SCENE DIR/checked.json       -> right, or a new answer, per shot; then tracked
    [CARD] rigctl.py point-uncut SCENE FRAME         -> take back a shot change added while pointing, while nothing
                                                    is answered beside it (a person's only with --person)
    [CARD] rigctl.py point-confirm SCENE SHOT:MEMBER --person   (a person only)
  6 [CARD] rigctl.py cast SCENE                  -> who is who in other shots (the first call scans the video)
    [CARD] rigctl.py cast-answer SCENE ID N|not_here|undo       -> N tracks that person again
           (several at once: ID N ID N ...; each person is tracked once)
    [CARD] rigctl.py cast-answer SCENE last undo_last           -> take back the newest answer
    [CARD] rigctl.py queue JOB  / answer JOB '{"t1": 0}'        -> one person: stretches without a skeleton
  7 [READ] rigctl.py camera JOB --show           -> camera per shot
    [CARD] rigctl.py camera JOB                  -> solve the camera again
  8 [CPU]  rigctl.py quality SCENE --scene       -> verdict, open items with pictures, what to do
    [SAVE] rigctl.py quality-review SCENE decisions.json --motion SHA --scene
  9 [CPU]  rigctl.py film SCENE --scene          -> comparison film to look at
    [READ] rigctl.py head-size JOB --sheet       -> head circle too big or small? then --set FRAME R [SAVE]
 10 [CPU]  rigctl.py motion-export SCENE --scene --format all --out DIR   (or --format blender --out FILE)
    [READ] rigctl.py scenes [--name TEXT] / scene SCENE
    [SAVE] rigctl.py remove SCENE --person  (a person only)
    [CPU]  rigctl.py member SCENE NAME --rename NEW | --remove  (only what no person set)
Every command that starts or watches work waits until it ends, however long, and gives up (exit 4) only when
nothing has changed for 30 minutes or the server stays silent for 9. --wait SECONDS sets a limit instead, --no-wait
returns at once. Giving up is exit 4 and stops nothing on the server, as does interrupting. A tool that kills a
long command: run it in the background, or give --wait and repeat on exit 4.
Frames count from 0 in commands and data; films and the web page count from 1.
""" + EXIT_HELP

EVERYDAY = """rigctl: from a video to a checked skeleton per person and a camera. Each command prints the likely NEXT one: follow it.

  upload VIDEO                             a video in: prints JOB
  candidates JOB [FRAME]                   the people, numbered; no FRAME: the one that shows most of them, F
  build JOB Ann=F:1 Ben=F:0                one shot: NAME=FRAME:NUMBER; tracks everybody, makes the SCENE, checks it
  declare JOB Ann=F:1 Ben=F:0              several shots: the SCENE without tracking, then
  point SCENE --out DIR                      pictures that ask who is where, shot by shot
  point-answer SCENE DIR/answers.json        your answers
  point-check SCENE --out DIR                the same drawn back, to be looked at
  point-checked SCENE DIR/checked.json       right or not; then everybody is tracked
  scene SCENE                              what is done, what is open, what is next, at any time
  cast SCENE, cast-answer SCENE ID N       who is who in shots that are not sure
  queue JOB, answer JOB '{"t1": 0}'        one person: stretches without a skeleton
  quality SCENE --scene                    verdict and the 3 worst doubts with their pictures
  quality-review SCENE decisions.json --motion SHA --scene
  film SCENE --scene                       the video with the skeletons on it
  motion-export SCENE --scene --format all --out DIR      (or --format blender --out FILE)

Frames count from 0 (films and the web from 1). Commands wait until the work ends; --no-wait returns at once.
Exit code: 0 done · 1 failed, the message says what to do · 2 wrong command line · 3 something for you, under NEXT
· 4 still running, ask again · 5 only a person can go on.
More: COMMAND --help (its options), --help all (every command, 3,500 tokens)."""

MIN_REASON = 12         # as the server asks of a quality decision


# ---- people and building -------------------------------------------------

def parse_person(text):
    """'Ann=12:1' or 'Ann=12:640,300' -> {"name", "frame", "box" | "point"}."""
    name, _, place = text.rpartition("=")
    frame, _, where = place.partition(":")
    try:
        found = {"name": name.strip(), "frame": int(frame)}
        if "," in where:
            x, y = where.split(",")
            found["point"] = [float(x), float(y)]
        else:
            found["box"] = int(where)
        if not found["name"]:
            raise ValueError
    except ValueError:
        raise Wrong(f"Cannot read '{text}'. Write NAME=FRAME:NUMBER (the number of the blue box on the candidates picture) "
                    "or NAME=FRAME:X,Y (video pixels), for example Ann=0:1.") from None
    return found


def boxed(get, job, people):
    """The marks of people named NAME=FRAME:NUMBER, a name given again being one more mark of that person."""
    boxes, found = {}, {}
    for person in people:
        frame = person["frame"]
        if "box" not in person:
            raise Wrong("declare needs a person box: NAME=FRAME:NUMBER (the number of the blue box on the candidates picture).")
        if frame not in boxes:
            boxes[frame] = get(f"/api/videos/{job}/candidates?frame={frame}")["candidates"]
        box = next((c for c in boxes[frame] if c["index"] == person["box"]), None)
        if box is None:
            there = ", ".join(str(c["index"]) for c in boxes[frame]) or "nobody"
            raise Wrong(f"Frame {frame} has no box number {person['box']} (there are: {there}). Look again: candidates {job} {frame}.")
        found.setdefault(person["name"], []).append({"frame": frame, "box": box["box"]})
    return found


def declared(get, send, drop, counted, job, people, name, by):
    """A scene from marks alone, nobody tracked. people: {name, frame, box: number on the candidates picture}."""
    marks = boxed(get, job, people)
    stamp = counted(job)
    members, token = [], uuid4().hex     # the server takes back only what carries this request's mark
    try:
        for label, own in marks.items():
            mine = send(f"/api/videos/{job}/copy", {"name": label, "declare": token})["id"] if members else job
            members.append({"job": mine, "label": label, "marks": own})
        return send("/api/scenes", {"name": name or ", ".join(marks), "by": by, "members": members, **stamp})
    except BaseException as error:      # refused: the copies made here are taken back, nothing else
        if 400 <= (getattr(error, "status", None) or 0) < 500:
            for member in members[1:]:
                drop(f"/api/videos/{member['job']}/copy", {"declare": token})
        raise


def placed(get, job, people):
    """People as the server takes them: a box number becomes a click in the middle of that box."""
    boxes, found = {}, []
    for person in people:
        point = person.get("point")
        if point is None:
            frame = person["frame"]
            if frame not in boxes:
                boxes[frame] = get(f"/api/videos/{job}/candidates?frame={frame}")["candidates"]
            box = next((c for c in boxes[frame] if c["index"] == person.get("box")), None)
            if box is None:
                there = ", ".join(str(c["index"]) for c in boxes[frame]) or "nobody"
                raise Wrong(f"Frame {frame} has no box number {person.get('box')} (there are: {there}). Look again: "
                            f"candidates {job} {frame}, or point instead with NAME={frame}:X,Y.")
            point = box["centre"]
        found.append({"name": person["name"], "frame": person["frame"], "point": point})
    return found


def latest_build(get, job):
    builds = get(f"/api/scene-builds?{urlencode({'video': job})}")["builds"]
    return builds[-1] if builds else None


def build_lines(view):
    return "\n".join(person_line(person) for person in view["people"])


def building(view):
    return view["pending"]


PROGRESS_SECONDS = 60   # a build says where each person is at least this often


def build_changes():
    """A line function for watch: the people whose state or stage changed, so that seconds left say nothing."""
    seen = {}

    def line(view):
        changed = []
        for person in view["people"]:
            now = (person["state"], person.get("stage"), int(time.monotonic() // PROGRESS_SECONDS))
            if seen.get(person["job"]) != now:
                seen[person["job"]] = now
                changed.append(person_line(person))
        return "\n".join(changed)
    return line


def build_next(view):
    """The commands that fit a build which is no longer running, most likely first."""
    job, steps = view["video"], []
    for person in view["people"]:
        if person["state"] == "failed":
            if not person.get("chooseAgain"):
                steps.append(f"build {job} --retry {person['name']}")
            steps.append(f"build {job} --drop {person['name']}  (then pick the point again: build {job} "
                         f"{person['name']}=FRAME:X,Y" + (f" --scene {view['scene']}" if view.get("scene") else "") + ")")
    if view.get("scene"):
        return [f"scene {view['scene']}", *steps]
    return steps or [f"build {job}"]


def answer_line(found):
    """The short of what the server says to a who-is-who answer (a run answers with the whole job)."""
    if found.get("status") == "running":
        lost = found.get("lost")
        return (f"recorded; following {found.get('name') or found.get('id')} again"
                + (f" · others lose that stretch: {json.dumps(lost, ensure_ascii=False)}" if lost else ""))
    if "manual" in found:
        manual = found["manual"]
        return f"must be pointed by hand: job {manual['job']}, frames {manual['frames'][0]}-{manual['frames'][1]}"
    said = {key: found[key] for key in ("recorded", "undone") if key in found}
    return "recorded: " + ", ".join(f"{key} {value}" for key, value in said.items()) if said else \
        json.dumps(found, ensure_ascii=False)[:200]


def change_member(get, put, scene, who, rename=None, remove=False, by="agent"):
    """Rename or take out one person of a finished scene, through PUT /api/scenes, which refuses an agent
    where a person had a say. Returns the new members."""
    found = get(f"/api/scenes/{scene}")
    member = next((m for m in found["members"] if who in (m["id"], m["label"])), None)
    if member is None:
        raise Wrong(f"The scene has no '{who}'; it has: {', '.join(m['label'] for m in found['members'])}.")
    if remove and len(found["members"]) < 2:
        raise Wrong("The scene has only one person left: they cannot be removed.")
    members = [{"job": m["job"], "label": rename if rename and m is member else m["label"]}
               for m in found["members"] if not (remove and m is member)]
    return put(f"/api/scenes/{scene}", {"members": members, "by": by})["members"]


# ---- the quality verdict ---------------------------------------------------

PICTURES_SHOWN, PICTURE_WIDTH = 3, 1280      # of the quality check: at a time, px (a fault still reads there)
WRONG_BODY = ("wrong_person", "two_on_body", "duplicate", "held_over")      # worse than a joint that is off
ID_TO_FRAMES = re.compile(r".*?:\d+-\d+(?::P\d+>P\d+)?")


def places_of(found):
    return [part for item in found.get("findings", ()) for part in item.get("ranges") or [item]]


def short_ids(found):
    """{id: what is shown of it}: up to its frames where no other id is alike, else all of it."""
    ids = [part["id"] for part in places_of(found)]
    cut = {one: match.group() if (match := ID_TO_FRAMES.match(one)) else one for one in ids}
    count = Counter(cut.values())
    return {one: text if count[text] == 1 else one for one, text in cut.items()}


def with_full_ids(decisions, found):
    """Answers as the server knows their items, whichever form of the id they carry."""
    full = {text: one for one, text in short_ids(found).items()}
    return [{**answer, "id": full.get(answer.get("id"), answer.get("id"))} if isinstance(answer, dict) else answer
            for answer in decisions]


def sorted_findings(found):
    """(findings the agent may answer, worst first; those that wait for a person; {word: ids} of what is settled)."""
    mine, theirs = map(set, split(found))
    ranked = sorted(found.get("findings", ()), key=lambda item: (item["severity"] != "high", item.get("check") not in WRONG_BODY,
                                                                    item.get("picture") or "~"))
    of = lambda ids: [item for item in ranked if ids & {part["id"] for part in item.get("ranges") or [item]}]   # noqa: E731
    first = of(mine)
    settled = {word: [part["id"] for part in places_of(found) if part["decision"] == word] for word in ("confirmed",)}
    failing = [part["id"] for part in places_of(found) if not part["decision"] and part["id"] not in mine | theirs]
    return first, [item for item in of(theirs) if item not in first], {"faults to repair in the data, no answer": failing, **settled}


def looked_at(found):
    """What each check did and did not look at, for who hands the result over; its counts are the findings already told."""
    said = [{**check, "detail": re.sub(r"^\d+ high, \d+ medium(; )?", "", check["detail"])} for check in found.get("checks", ())]
    return [check for check in said if check["detail"]]


def with_pictures(items, limit):
    """(the first items whose pictures are within the limit, those pictures); no limit: all."""
    names = list(dict.fromkeys(item["picture"] for item in items if item["picture"]))[:limit]
    return [item for item in items if not item["picture"] or item["picture"] in names], names


def quality_advice(found, ident, scene):
    """What to do with a verdict, as rigctl commands."""
    flag = " --scene" if scene else ""
    export = f"motion-export {ident}{flag} --format all --out DIR"
    if (found.get("job") or {}).get("state") == "running":
        return [f"still being checked: quality {ident}{flag}"]
    if found["verdict"] == "PASS":
        return [f"passed, export: {export}", f"watch the film: film {ident}{flag}"]
    if found["verdict"] == "UNCHECKED":
        said = [f"not checked: quality {ident}{flag} --recheck"]
    elif found.get("open") and (split(found)[0] or not split(found)[1]):
        said = ["look at each item's picture, then write decisions.json: [{\"id\": ..., \"decision\": \"confirmed\" (a real fault) "
                f"or \"dismissed\" (false alarm), \"reason\": \"what you saw, {MIN_REASON}+ characters\"}}]",
                f"quality-review {ident} decisions.json --motion {found.get('motionSha256')}{flag}",
                "cannot decide from the picture: \"decision\": \"unsure\" (once, with a reason), the item goes to a person; do not "
                "dismiss what you have not looked at"]
        if split(found)[1]:
            said.append(f"{counted(len(split(found)[1]), 'question')} WAITING FOR A PERSON (on the web), not yours")
    elif split(found)[1] and not blocking(found):
        said = [f"{for_person(len(split(found)[1]))}: ask them, answered on the web",
                f"it can be exported as it is ({VERDICT_BESIDE}), tell the user clearly: {export}"]
    else:
        kept = f"if it cannot be fixed it can still be exported ({VERDICT_BESIDE}), tell the user clearly: {export}"
        mend = found.get("mend")
        if mend and mend["tried"]:
            said = [failed_words(found, ident, scene)]
        elif mend:
            said = [f"no item left to review; faults remain in the data: {'; '.join(mend['faults'])}. Try one command: "
                    f"{mend_step(found, ident, scene)[0]}, then: quality {ident}{flag} --recheck", kept]
        else:
            said = [f"no item left to review. Fix the data as the BLOCKED lines / confirmed faults say, then: quality "
                    f"{ident}{flag} --recheck (do not re-pose joints only because the result is low)", kept]
        if split(found)[1]:
            said.append(f"{counted(len(split(found)[1]), 'question')} WAITING FOR A PERSON (on the web), not yours")
        if mend and not mend["tried"] and mend.get("left"):
            said.append("not run again: " + "; ".join(mend["left"]))
    if found.get("cameraSolved") is False:
        said.insert(0, f"camera not solved: {f'scene {ident}' if scene else f'camera {ident}'}")
    return said


# ---- film and export -------------------------------------------------------

def film(get, post, base, say, seconds):
    """Draw the comparison film of the current data if it has none; returns once it is there."""
    url = f"{base}/motion/film"
    found = get(url)
    if not found["ready"]:
        job = found["job"]
        # One nobody asked for waits behind all the others like it: asking moves it ahead.
        if job["state"] != "running" or job.get("waiting") or job.get("automatic"):
            found = post(url, {})

        def going(now):
            if now["job"]["state"] == "error":
                raise Wrong(f"Making the film failed: {now['job']['error']}")
            return not now["ready"]

        watch(lambda: get(url), going, lambda now: f"making the film {round(now['job']['progress'] * 100)}% "
              f"{now['job'].get('detail') or ''}", say, seconds)


def formats_for(get, base, camera=True):
    """The formats that can hold what this scene has: [(key, extension)]."""
    found = get(f"{base}/motion/formats")
    solved = found["hasCamera"] and camera
    return [(f["key"], f["extension"]) for f in found["formats"] if "characters" in f["carries"] or solved]


def container(out, data):
    """A BVH of several people, or with its list of guesses, comes as a zip: under
    the name .bvh no importer would open it."""
    path = Path(out)
    return path.with_suffix(".zip") if path.suffix.lower() == ".bvh" and data[:2] == b"PK" else path


def export_name(key, extension, data):
    # several people in a format that holds one come as a zip
    if data[:2] == b"PK" and key != "moho":
        extension = ".zip"
    return f"motion-{key}{extension}"


# ---- rigctl ----------------------------------------------------------------

def follow_up(name, args, wrote):
    """The command that reads what an accepted write started; never one that sends it again."""
    job = next((found["id"] for path, found in wrote if path == "/api/videos"), getattr(args, "job", None))
    scene = getattr(args, "scene", None)
    if name == "upload":
        return f"status {job}  (upload only uploads, tracking has not run)"
    if name in ("build", "camera"):
        return f"build {job}" if name == "build" else f"camera {job} --show"
    if name == "cast-answer":
        return f"scene {scene}"
    if name == "quality":
        return f"quality {job}" + (" --scene" if scene else "")
    if name == "blender3d":
        return f"blender3d {job} --out DIR"
    if name == "film" and scene:
        return f"scene {job}"
    return f"status {job}"


def aside():
    """Hints of a command that had its own output go to stderr: scripts read stdout."""
    return contextlib.redirect_stdout(sys.stderr)


def short_answer(found):
    """What cast-answer prints on stdout, as JSON."""
    if found.get("status") == "running":
        return {key: found[key] for key in ("status", "id", "name", "lost", "correctionsWillSetAside") if key in found}
    return {key: found[key] for key in ("manual", "recorded", "undone", "correctionsWillSetAside") if key in found} or found


def taken_lines(scene, taken):
    """What can be done about shots not asked about, each command as it runs."""
    lines = []
    for item in taken:
        lines.append(f"not asked {unasked(item)}, and this person has no skeleton there yet.")
        for mark in item.get("marks", []):
            where = f"mark at frame {mark['frame']} of {mark['label']}"
            if mark["by"] == "user":
                lines.append(f"  {where} is a person's: an agent cannot change it; if it looks wrong, ask the user.")
                continue
            lines.append(f"  if the {where} (placed by the agent) is wrong, move it: `rigctl.py cast-answer {scene} {mark['job']} at "
                         f"--at {mark['frame']}:X,Y`")
            if not mark["only"]:
                lines.append(f"  if {mark['label']} is not in that shot, remove the mark: `rigctl.py track {mark['job']} "
                             f"--remove {mark['frame']} --keep-auto`")
    if taken:
        answers = " ".join(f"{item['id']} not_here" for item in taken)
        lines.append(f"  If those marks are right, this person is not there: `rigctl.py cast-answer {scene} {answers}`")
    return lines


def batch_lines(found):
    """What became of answers sent together: the refused and the lost, then who is tracked again."""
    lines = [f"{result['id']}: {result['error']}" for result in found["results"] if "error" in result]
    lines += [f"{run['name']}: NOT run again ({run['error']})" for run in found.get("notStarted", [])]
    lines += [f"{result['id']}: others lose that stretch: {json.dumps(result['lost'], ensure_ascii=False)}"
              for result in found["results"] if result.get("lost")]
    lines += [f"{result['id']}: must be pointed by hand: job {result['manual']['job']}, frames "
              f"{result['manual']['frames'][0]}-{result['manual']['frames'][1]}"
              for result in found["results"] if "manual" in result]
    lines += [will_line(run["name"], run["correctionsWillSetAside"])
              for run in found["runs"] if run.get("correctionsWillSetAside")]
    taken = sum("error" not in result for result in found["results"])
    lines.append(f"recorded {taken}/{len(found['results'])} answers"
                 + (f"; following again: {', '.join(run['name'] for run in found['runs'])}" if found["runs"] else ""))
    return lines


def say(line):
    """Progress that can be read while the command still runs, also through a pipe."""
    print(line, flush=True)
