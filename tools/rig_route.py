"""The scene route of rigctl and the MCP server: file -> people -> scene -> questions -> camera ->
quality -> film -> export. Standard library only. rigctl.py calls register(); what both tools share
takes a `get(path)` or `send(path, method, body)` function, so that each keeps its own error handling.

Frames count from 0 here, in every command and in the data; films and the web page count from 1.
"""

import argparse
import json
import shlex
from pathlib import Path
import sys
import time
from urllib.parse import urlencode

try:        # imported as tools.rig_route by the tests, run as a script otherwise
    from tools.rig_route_state import (POLL_SECONDS, DONE, FAILED, USAGE, ANSWER, RUNNING, FOR_PERSON, INTERRUPTED, ABSENT,
                                       NOT_APPLIED, PERSONS_REQUEST, Refusal, Silence, STILL_SECONDS, moved, Unfinished, Wrong,
                                       watch, how_far, person_line, settle, steady,
                                       lost_write, unanswered, open_items, exit_code, STATE_WORDS, busy, steps_of,
                                       scene_lines, split, counted, for_person, blocking, counted_line,
                                       persons_lines, unrigged, rig_step, unasked, mend_step, failed_words, aside_line, will_line, after_line, missing_words)
except ImportError:
    from rig_route_state import (POLL_SECONDS, DONE, FAILED, USAGE, ANSWER, RUNNING, FOR_PERSON, INTERRUPTED, ABSENT, Refusal,
                                 NOT_APPLIED, PERSONS_REQUEST,
                                 Silence, Unfinished, Wrong, STILL_SECONDS, moved, watch, how_far, person_line, settle, steady, lost_write,
                                 open_items, exit_code, STATE_WORDS, busy, steps_of, scene_lines, split, counted, for_person,
                                 blocking, persons_lines, unrigged, rig_step, unasked, counted_line, mend_step,
                                 failed_words, aside_line, will_line, after_line, missing_words)
try:
    from tools import rig_route_words
except ImportError:     # run as a script
    import rig_route_words

WAIT_SECONDS = 540      # how long a server that says nothing is asked again


def register(parser, sub, ctl):
    """Add the route's commands to rigctl's parser. ctl: the rigctl module."""
    parser.description = rig_route_words.ROUTE_HELP + "\n" + parser.description
    cli = Cli(ctl)

    def command(name, run, help_text):
        found = sub.add_parser(name, help=help_text, description=help_text)
        found.set_defaults(run=run)
        return found

    one = command("film-rate", cli.film_rate, "film: save the film at the suggested original frame rate; file: back to the file's rate")
    one.add_argument("job")
    one.add_argument("rate", choices=("film", "file"))
    one = command("build", cli.build, "build JOB NAME=FRAME:NUMBER ... : build a skeleton for each person and join them into a scene; "
                  "with nobody: keep waiting for the running build. Frames count from 0.")
    one.add_argument("job", help="job of the uploaded video")
    one.add_argument("people", nargs="*", help="NAME=FRAME:NUMBER (number on the candidates picture) or NAME=FRAME:X,Y")
    one.add_argument("--scene", help="add people to an existing scene")
    what = one.add_mutually_exclusive_group()
    what.add_argument("--retry", metavar="NAME", help="run a failed person again")
    what.add_argument("--drop", metavar="NAME", help="remove a person who is not in the scene yet")
    what.add_argument("--cancel", action="store_true", help="cancel the build")
    ctl.rigctl_server.add_who(one)
    one = command("declare", cli.declare, "declare JOB NAME=FRAME:NUMBER ... : join a scene from person boxes only, nobody "
                  "tracked yet (film with several shots: then point). Name a person again to add a box (1-4 boxes each).")
    one.add_argument("job", help="job of the uploaded video, not tracked")
    one.add_argument("people", nargs="+", help="NAME=FRAME:NUMBER (number on the candidates picture)")
    one.add_argument("--name", help="scene name")
    ctl.rigctl_server.add_who(one)
    one = command("scene", cli.scene, "state of a scene: people, camera, who is who, quality and the next command")
    one.add_argument("scene")
    one = command("scenes", cli.scenes, "list of built scenes")
    one.add_argument("--name", help="only names containing this text")
    one.add_argument("--videos", action="store_true", help="also one-video products (not a scene yet)")
    one = command("remove", cli.remove, "move a scene to the trash (files stay, restore on the web). User only")
    one.add_argument("id")
    one.add_argument("--kind", choices=("scene", "video"), default="scene")
    ctl.rigctl_server.add_who(one)
    one = command("film", cli.film, "film comparing video and rig of the current data (frames on the film count from 1)")
    one.add_argument("job", help="job id, or scene id with --scene")
    one.add_argument("--scene", action="store_true")
    one.add_argument("--out")

    one = command("member", cli.member, "rename or remove a person in a built scene (only one an agent placed)")
    one.add_argument("scene")
    one.add_argument("name", help="name or P1, P2")
    what = one.add_mutually_exclusive_group(required=True)
    what.add_argument("--rename", metavar="NEW_NAME")
    what.add_argument("--remove", action="store_true")
    ctl.rigctl_server.add_who(one)

    reply = sub.choices["cast-answer"]
    reply.add_argument("more", nargs="*", metavar="ID N", help="more answers, one pair each: sent once, each person is followed again once")
    reply.add_argument("--at", metavar="FRAME:X,Y", help="with the answer 'at' (ID is that person's job): the person is here")
    next(a for a in reply._actions if a.dest == "answer").help = (
        "candidate number, not_here, other, at, undo (ID in notHere), or undo_last (ID is 'last')")
    sub.choices["motion-export"].epilog = "--format all --out FOLDER: every format that suits the scene, each with a .quality.json"
    after = {"point": cli.point, "point-answer": cli.point, "point-confirm": cli.point,
             "point-check": cli.point_check, "point-checked": cli.point, "point-uncut": cli.point_uncut,
             "upload": cli.after_upload, "candidates": cli.after_candidates, "cast": cli.after_cast,
             "queue": cli.after_queue, "quality": cli.after_quality, "quality-review": cli.after_quality,
             "cast-answer": cli.cast_answer, "motion-export": cli.motion_export, "camera": cli.after_camera,
             "track": cli.after_start, "answer": cli.after_start, "refine": cli.after_start,
             "correct": cli.after_start, "head-size": cli.after_head_size}
    parser.commands = sub.choices
    for name, found in sub.choices.items():
        if name in WAITING:
            if "--wait" not in found._option_string_actions:
                found.add_argument("--wait", type=int,
                                   help="limit in seconds on waiting for the work; when it runs out, exit 4 and the work goes on (empty: wait "
                                        "until done or unchanged for 30 minutes); does not limit how long the server takes to answer "
                                        "each read")
            if "--no-wait" not in found._option_string_actions:
                found.add_argument("--no-wait", action="store_true", help="start (or look) and return at once")
        run = found.get_default("run")
        found.set_defaults(run=cli.guarded(name, after[name](run) if name in after else run))


class Cli:
    def __init__(self, ctl):
        self.ctl = ctl

    def guarded(self, name, run):
        """Errors say what to do; an interrupted wait says how to resume."""
        def guarded_run(args):
            job = getattr(args, "job", None)
            # a command that waits asks again while the server does not answer, as long as it waits
            waits = name in WAITING and not getattr(args, "no_wait", False)
            if getattr(args, "no_wait", False):
                args.wait = 0
            follows = name in WAITING and getattr(args, "wait", None) is None
            if follows:
                args.wait = float("inf")
            self.ctl.rigctl_server.DEADLINE = time.monotonic() + args.wait if name in WAITING else None
            self.ctl.rigctl_server.FOLLOWS = {"seen": {}, "at": time.monotonic() + STILL_SECONDS} if follows else None
            self.ctl.rigctl_server.PATIENCE = None if not waits else \
                time.monotonic() + WAIT_SECONDS if follows else self.ctl.rigctl_server.DEADLINE
            self.ctl.rigctl_server.WAITS = name in LOOKS or name == "build" and not args.people
            self.ctl.rigctl_server.WROTE = []
            scene, flag = getattr(args, "scene", ""), " --scene" if getattr(args, "scene", False) is True else ""
            resume = {"upload": "status JOB (the job printed above)", "build": f"build {job}", "shots": f"shots {job}",
                      "scene": f"scene {scene}", "camera": f"camera {job} --show", "cast": f"cast {scene}",
                      "cast-answer": f"scene {scene}", "quality": f"quality {job}{flag}", "film": f"film {job}{flag}",
                      "track": f"status {job}", "answer": f"status {job}", "film-rate": f"status {job}",
                      "refine": f"status {job}", "correct": f"status {job}", "point": f"point {scene}",
                      "point-answer": f"scene {scene}", "point-confirm": f"scene {scene}",
                      "point-check": f"point-check {scene}", "point-checked": f"scene {scene}",
                      "blender3d": f"blender3d {job} --out {getattr(args, 'out', None)}"}.get(name)
            member = getattr(args, "member", None) if name == "quality" else None
            if member:
                resume += f" --member {member}"

            def unsent():
                """What a quality command still had to send when its time ran out."""
                if name != "quality" or self.ctl.rigctl_server.WROTE:
                    return ""
                cast = getattr(args, "cast", None)
                return (" --recheck" if args.recheck else "") + (f" --cast {shlex.quote(cast)}" if cast else "")

            try:
                return run(args)
            except Wrong as error:
                sys.exit(str(error))
            except Silence as error:
                after = (f"The server took the command: do not run it again. See the state: rigctl.py "
                         f"{rig_route_words.follow_up(name, args, self.ctl.rigctl_server.WROTE)}" if self.ctl.rigctl_server.WROTE else "Run this command again to see.")
                print(f"{error} {after}", file=sys.stderr)
                return RUNNING
            except Unfinished:
                waited = "Not waiting (--no-wait)" if getattr(args, "no_wait", False) else \
                    f"Unchanged for {STILL_SECONDS // 60} minutes" if follows else f"Not done after {args.wait}s"
                print(f"{waited}, still running on the server. Look again: rigctl.py {resume + unsent() if resume else name + ' (the last command)'}")
                return RUNNING
            except KeyboardInterrupt:
                print(f"\nStopped watching; still running on the server. Continue: rigctl.py {resume + unsent() if resume else 'run the last command again'}")
                sys.exit(INTERRUPTED)
            except SystemExit as error:
                hint = self.hint(error.code, job)
                if hint:
                    sys.exit(f"{error.code}\n{hint}")
                raise
            finally:        # its clocks end with it: whatever this process does next is not held to them
                self.ctl.rigctl_server.DEADLINE = self.ctl.rigctl_server.PATIENCE = self.ctl.rigctl_server.FOLLOWS = None
                self.ctl.rigctl_server.WAITS = False
        return guarded_run

    @staticmethod
    def hint(message, job):
        if not isinstance(message, str):
            return None
        if "being built" in message:
            return f"Follow the running work: build {job}  (cancel: build {job} --cancel)"
        if "video's frame count" in message:
            return f"Look at the pictures again, then send again: candidates {job}"
        if message.startswith("Error 404"):
            return "Check the id: list (videos), scenes (scenes)."
        return None

    def get(self, path):
        return self.ctl.rigctl_server.call(path)

    def tried(self, path):
        """None where there is nothing (ABSENT): a member being tracked again has no report or check yet."""
        try:
            return self.ctl.rigctl_server.call(path)
        except Refusal as error:
            if error.status in ABSENT:
                return None
            raise

    def send(self, path, body, method="POST"):
        return self.ctl.rigctl_server.call(path, method, json.dumps(body).encode(), {"Content-Type": "application/json"})

    def heard(self, run, args, wanted):
        """Run an existing command and return its last answer that wanted() knows: nothing is asked twice."""
        heard, call = [None], self.ctl.rigctl_server.call

        def noting(*a, **k):
            found = call(*a, **k)
            if isinstance(found, dict) and wanted(a, found):
                heard[0] = found
            return found

        self.ctl.rigctl_server.call = noting
        try:
            run(args)
        finally:
            self.ctl.rigctl_server.call = call
        return heard[0]

    def next(self, *commands):
        for n, text in enumerate(commands):
            print(f"{'NEXT:' if not n else '  or:'} rigctl.py {text}" if text.split()[0] in COMMANDS
                  else f"{'NEXT:' if not n else '     '} {text}")

    # ---- after an existing command ----------------------------------------

    def after_upload(self, run):
        def upload(args):
            if args.no_wait:
                run(args)
                return RUNNING
            job = []

            def seen(a, found):
                if a[:2] == ("/api/videos", "POST"):
                    job.append(found["id"])
                return "status" in found and "progress" in found

            state = self.heard(run, args, seen)
            with rig_route_words.aside():       # the job id stays the last line of stdout
                if state["status"] == "error":
                    raise Wrong(f"The video could not be prepared: {state.get('error')}. Try another file.")
                film = (state.get("media") or {}).get("filmRate")
                if film:
                    print(f"Frame rate SUGGESTION: the film seems to be made at {film['fps']:.3f} frames per second (stored "
                          f"{state['media']['fps']:.3f}). Nothing changed yet. The user decides; if you cannot ask, keep "
                          f"it. To change (only possible now): film-rate {job[0]} film")
                self.next(f"candidates {job[0]}")
            return ANSWER if film else DONE
        return upload

    def after_candidates(self, run):
        def candidates(args):
            found = self.heard(run, args, lambda _a, said: "candidates" in said)
            self.ctl.rigctl_server.looked(args.job)
            with rig_route_words.aside():
                print(f"frame {args.frame} (from 0). Someone missing: candidates {args.job} OTHER_FRAME (shots {args.job} lists the shots), "
                      "and give them from there.")
                people = f"{args.job} NAME={args.frame}:NUMBER NAME2={args.frame}:NUMBER"
                cuts, steps = (found.get("shots") or 1) > 1, [f"build {people}  (one shot: tracks at once)",
                                                              f"declare {people}  (several shots: you point at them shot by shot)"]
                self.next(*steps[1:] if cuts else steps[:1] if found.get("shots") else steps)
        return candidates

    def after_cast(self, run):
        def cast(args):
            found = self.heard(run, args, lambda _a, said: "questions" in said)
            with rig_route_words.aside():
                return hint(args, found)

        def hint(args, found):
            if found.get("last"):
                print(f"undo the latest answer (a person's can only be dropped by a person): cast-answer {args.scene} last undo_last")
            if found["status"] == "error":
                raise Wrong(f"{found.get('error')} Scan again: cast {args.scene}")
            if found["status"] != "ready":
                self.next(f"cast {args.scene}")
                return RUNNING
            failed = found.get("failedPicks", [])
            for pick in failed:
                print(f"A PICK COULD NOT RUN: {pick['label']} frame {pick['frame']}: {pick['error']}"
                      + "".join(f" {pick[key]}" for key in ("ask", "stop") if key in pick))
            # only an agent's own pick comes with a command; a person's is theirs to repeat
            repeats = [pick["repeat"] for pick in failed if "repeat" in pick]
            dead = any("stop" in pick for pick in failed)
            if ids := found.get("notRigged"):     # nobody is asked about until everybody has a rig
                members = [{"id": m["id"], "name": m["label"], "job": m["job"]}
                           for m in self.get(f"/api/scenes/{args.scene}")["members"]]
                steps = [step for person in unrigged(self.get, members, ids, found.get("markFrames"))
                         if (step := rig_step(args.scene, person))]
                for step in steps:
                    print(step[0])
                if not steps and not repeats and not dead:       # what is left is a person's: say so as the scene does
                    return self.report(args.scene, args.wait)
                self.next(*repeats, *(step[1] for step in steps))
                return FAILED if repeats or dead else ANSWER
            taken = found.get("taken") or []
            for line in rig_route_words.taken_lines(args.scene, taken):
                print(line)
            asked = found.get("asked", [])
            if asked:
                print(f"WAITING FOR A PERSON: {counted(len(asked), 'point question')}. An agent does not answer for them; a person types rigctl.py "
                      f"point-confirm {args.scene} {' '.join(asked)} --person (see: point {args.scene} --out DIR)")

            def nothing_to_ask():
                """What this command ends with when it has no question for the agent."""
                if repeats:
                    self.next(*repeats)
                    return FAILED
                if dead:
                    return FAILED
                if taken:       # taken_lines() has said the commands of those shots
                    return ANSWER
                return self.report(args.scene, args.wait)     # as the scene stands
            if not found["questions"]:
                if not taken:
                    print("no who-is-who question left.")
                return nothing_to_ask()
            # a pick that keeps failing must not stand in front of the other questions
            stuck = {(pick["job"], pick["start"], pick["end"]) for pick in failed}
            open_ones = [q for q in found["questions"] if (q.get("job"), q.get("start"), q.get("end")) not in stuck]
            if not open_ones:
                return nothing_to_ask()
            first = open_ones[0]
            self.next(*repeats,
                      f"cast-answer {args.scene} {first['id']} N|not_here [ID N|not_here ...]  (all questions "
                      "you looked at in one call: each person is followed again only once, the command waits)",
                      f"cast-answer {args.scene} {first.get('job', 'JOB')} at --at FRAME:X,Y  (the person is elsewhere than the picture offers)",
                      f"cast-answer {args.scene} {first['id']} unsure --reason \"...\"  (cannot decide from the picture: "
                      "goes to a person, once)")
            return FAILED if repeats or dead else ANSWER
        return cast

    def cast_answer(self, _run):
        def number(text):
            return int(text) if text.isdigit() else text

        def cast_answer(args):
            if args.more:
                return together(args)
            answer = number(args.answer)
            body = {"id": args.id, "answer": answer, "by": self.ctl.rigctl_server.who(args)}
            if answer == "unsure":
                body["reason"] = args.reason
            if answer == "at":
                try:
                    frame, point = self.ctl.parse_anchor(args.at or "")
                except ValueError:
                    raise Wrong("'at' needs --at FRAME:X,Y and ID must be that person's job.") from None
                body.update(frame=frame, point=point, **self.ctl.rigctl_server.counted(args.id))
            found = self.send(f"/api/scenes/{args.scene}/cast", body)
            print(json.dumps(rig_route_words.short_answer(found), ensure_ascii=False), flush=True)
            with rig_route_words.aside():
                if count := found.get("correctionsWillSetAside"):
                    print(will_line(found.get("name") or found["id"], count))
                return followed(args, found)

        def together(args):
            said = [args.id, args.answer, *args.more]
            if len(said) % 2 or {"at", "undo_last"} & set(said[1::2]):
                raise Wrong("Several answers: one ID ANSWER pair each. 'at' and undo_last are sent one at a time.")
            found = self.send(f"/api/scenes/{args.scene}/cast", {
                "answers": [{"id": key, "answer": number(value),
                             **({"reason": args.reason} if value == "unsure" else {})}
                            for key, value in zip(said[::2], said[1::2])],
                "by": self.ctl.rigctl_server.who(args)})
            print(json.dumps(found, ensure_ascii=False), flush=True)
            with rig_route_words.aside():
                for line in rig_route_words.batch_lines(found):
                    print(line)
                refused = any("error" in result for result in found["results"])
                if not found["runs"]:
                    if refused:
                        self.next(f"cast {args.scene}")
                        return ANSWER
                    return state_code(args)
                code = rerun(args, found["runs"])
                return ANSWER if refused and code in (DONE, FOR_PERSON, RUNNING) else code

        def rerun(args, runs):
            """Wait for the runs these answers started, and for nothing else; say what goes on."""
            if args.no_wait:
                self.next(f"scene {args.scene}")
                return RUNNING
            done = watch(lambda: [self.get(f"/api/videos/{run['id']}") for run in runs],
                         lambda states: any(state["status"] == "running" for state in states),
                         lambda states: "following again " + ", ".join(
                             f"{run['name']} {round(state.get('progress', 0) * 100)}%"
                             for run, state in zip(runs, states) if state["status"] == "running"),
                         rig_route_words.say, args.wait)
            failed = [f"{run['name']}: the new run failed: {state['error']}" for run, state in zip(runs, done)
                      if state.get("error")]
            for run, state in zip(runs, done):
                if count := run.get("correctionsWillSetAside"):
                    print(after_line(run["name"], run["id"], count, state))
            for line in failed:
                print(f"{line} (the mark of a failed run is not saved: see cast {args.scene}; the pick still missing "
                      "is listed there with how to do it again)")
            code = self.report(args.scene, 0)
            return FAILED if failed else code
        def state_code(args):
            """Nothing was started: say how the scene stands now and end with its code."""
            return self.report(args.scene, 0 if args.no_wait else args.wait)

        def followed(args, found):
            print(rig_route_words.answer_line(found))
            if "manual" in found:
                job, frame = found["manual"]["job"], found["manual"]["frames"][0]
                self.next(f"candidates {job} {frame}", f"cast-answer {args.scene} {job} at --at FRAME:X,Y")
                return ANSWER
            if found.get("status") != "running":
                return state_code(args)
            return rerun(args, [{"id": found.get("id"), "name": found.get("name") or found.get("id"),
                                 **{k: found[k] for k in ("correctionsWillSetAside",) if k in found}}])
        return cast_answer

    def after_queue(self, run):
        def queue(args):
            found = self.heard(run, args, lambda _a, said: "tasks" in said)
            with rig_route_words.aside():
                return hint(args, found)

        def hint(args, found):
            tiles = [*found["tasks"], *found["checks"]]
            if tiles:
                example = ", ".join(f'"{t["id"]}": ' + ('"ok"' if t in found["checks"] else '"skip"') for t in tiles[:3])
                only = ", ".join(t["id"] for t in found["checks"] if t.get("only"))
                self.next(f"answer {args.job} '{{{example}}}'  (every item: blue box number, {{\"point\": [x, y], \"size\": [w, h] of the item}} for a look item, \"ok\", \"wrong\" when item c stands on someone else, \"skip\")" + (f"  (item {only}: the only mark, cannot be answered wrong)" if only else ""),
                          *(["2 rounds done: answer more or leave it"] if found["stop"] else []))
            else:
                print(f"nothing to point at for this person. {missing_words(found.get('missing'))}".rstrip())
                self.next("scene SCENE  (what is open for everybody)")
            return ANSWER if tiles and not found["stop"] else DONE
        return queue

    def after_quality(self, run):
        def quality(args):
            found = self.heard(run, args, lambda _a, said: "verdict" in said)
            with rig_route_words.aside():
                self.next(*rig_route_words.quality_advice(found, args.job, args.scene))
            if (found.get("job") or {}).get("state") == "running":
                return RUNNING
            mine, theirs = split(found)
            tried = not mine and (found.get("mend") or {}).get("tried")
            if mine or found.get("open") and not theirs or blocking(found) and not tried \
                    or found["verdict"] == "UNCHECKED":
                return ANSWER
            if not args.scene:
                return FOR_PERSON if theirs else DONE
            # a scene may wait for somebody for more than its findings
            state = settle(self.tried, args.job, rig_route_words.say, 0)
            code = exit_code(state)
            if code != DONE:
                with rig_route_words.aside():
                    for line in persons_lines(state):
                        print(line)
                    self.next(f"scene {args.job}")
            return code
        return quality

    def after_camera(self, run):
        def camera(args):
            found = self.heard(run, args, lambda _a, said: "status" in said)
            return RUNNING if found and found["status"] == "running" else DONE
        return camera

    def after_start(self, run):
        def started(args):
            sent = self.heard(run, args, lambda _a, said: "started" in said)
            if not args.no_wait or sent and not sent["started"]:
                return DONE
            with rig_route_words.aside():
                print(f"Sent, not waiting (--no-wait). Look again: rigctl.py status {args.job}")
            return RUNNING
        return started

    def after_head_size(self, run):
        def head_size(args):
            run(args)
            with rig_route_words.aside():
                hint(args)
            return DONE

        def hint(args):
            if args.sheet:
                self.next(f"head-size {args.job} --set FRAME R  (if the circle is too large or small; if it fits set nothing)")
            elif args.set or args.remove or args.undo or args.clear:
                self.next(f"head-size {args.job} --sheet  (look again; old film and check result: film, quality --recheck)")
        return head_size

    def member(self, args):
        members = rig_route_words.change_member(self.get, lambda path, body: self.send(path, body, "PUT"), args.scene, args.name,
                                args.rename, args.remove, self.ctl.rigctl_server.who(args))
        print("people in the scene: " + ", ".join(f"{m['id']} {m['label']}" for m in members))
        self.next(f"scene {args.scene}")

    def point_uncut(self, run):
        def point_uncut(args):
            run(args)
            with rig_route_words.aside():
                self.next(f"point {args.scene}")
            return ANSWER
        return point_uncut

    def point_check(self, run):
        def point_check(args):
            found = self.heard(run, args, lambda _a, said: "status" in said and "shots" in said)
            folder = args.out or str(self.ctl.rigctl_server.OUT / f"point-{args.scene[:8]}")
            with rig_route_words.aside():
                if found["status"] == "running":
                    self.next(f"point-check {args.scene}")
                    return RUNNING
                if not found["shots"]:
                    self.next(f"point {args.scene}")
                    return DONE
                self.next(f"point-checked {args.scene} {folder}/checked.json  (read {folder}/check.txt, look at every picture)")
                return ANSWER
        return point_check

    def point(self, run):
        """The exit code and next command of point, point-answer, point-checked and point-confirm."""
        def point(args):
            scene = args.scene
            found = self.heard(run, args, lambda _a, said: "recorded" in said or "shots" in said)
            ignored = found.get("ignored")
            if found.get("started"):
                if args.no_wait:
                    self.next(f"scene {scene}")
                    return RUNNING
                failed = self.pointed(scene, found["started"], args.wait)
                self.said_after(scene, found.get("correctionsWillSetAside"))
                found = {**self.get(f"/api/scenes/{scene}/point"), "failed": [*found.get("failed", []), *failed],
                         "ignored": ignored}
            elif "recorded" in found and not found.get("failed"):
                # a POST says how many shots are open; a GET lists them
                found = {**found, "shots": []}
            with rig_route_words.aside():
                return self.point_next(args, found)
        return point

    def pointed(self, scene, started, seconds):
        """Wait for the runs a point answer started. [{"member", "error"}] of those that failed."""
        jobs = {m["id"]: m["job"] for m in self.get(f"/api/scenes/{scene}")["members"]}
        watch(lambda: self.get(f"/api/scenes/{scene}/point"), lambda view: view["status"] == "running",
              lambda view: "tracking from the answers", rig_route_words.say, seconds)
        return [{"member": member, "error": error} for member in started
                if (error := self.get(f"/api/videos/{jobs[member]}").get("error"))]

    def said_after(self, scene, taken):
        """Once a point answer's runs are over: what each did take. taken: {member: count it might}."""
        if not taken:
            return
        for member in self.get(f"/api/scenes/{scene}")["members"]:
            if count := taken.get(member["id"]):
                print(after_line(member["label"], member["job"], count, self.get(f"/api/videos/{member['job']}")))

    def point_next(self, args, found):
        scene = args.scene
        folder = getattr(args, "out", None) or str(self.ctl.rigctl_server.OUT / f"point-{scene[:8]}")
        if found.get("failed"):
            for failed in found["failed"]:
                print(f"{failed['member']}: {failed['error']}")
            self.next(f"scene {scene}")
            return FAILED
        if found.get("ignored"):
            self.next(f"point {scene}  (the ignored answers above are not saved; do not send again, ask the person)")
            return FAILED
        if found.get("status") == "running":
            self.next(f"point {scene}")
            return RUNNING
        if found.get("between"):     # the command above said where the pictures are and what to send
            self.next(f"point-answer {scene} {folder}/answers.json  (answer where the shot changes)")
        elif found.get("split"):
            self.next(f"point {scene}")
        elif found.get("shots"):
            self.next(f"point-answer {scene} {folder}/answers.json  (read {folder}/task.txt, look at every picture)")
        elif found.get("toCheck"):
            self.next(f"point-check {scene} --out {folder}  (nothing is tracked before the check; best if someone other than "
                      "who answered reads it)")
        elif found.get("status") != "ready" and found.get("open"):
            self.next(f"point {scene}")
        elif found.get("unrun"):
            version = found.get("version") or self.get(f"/api/scenes/{scene}/point").get("version", "")
            empty = Path(folder) / "run.json"
            empty.parent.mkdir(parents=True, exist_ok=True)
            empty.write_text("{}", encoding="utf-8")
            (empty.parent / "version.txt").write_text(version, encoding="utf-8")
            self.next(f"point-answer {scene} {empty} --run")
        elif found.get("followUnchecked") and not found.get("questions"):
            self.next(f"scene {scene}  (some people are not tracked yet)")
        else:       # a person's questions do not hold the agent: tell them, and go on to who-is-who
            if asked := found.get("questions"):
                wanted = " ".join(f"{q['shot']}:{q['member']}" for q in asked)
                print(f"waiting for a person: {counted(len(asked), 'point question')}, pictures in {folder}; show the user, they type: "
                      f"rigctl.py point-confirm {scene} {wanted} --person")
                print("  when that person is tracked again, a shot with an open question keeps only a person's marks: marks the agent "
                      "placed there before are removed.")
            # nothing left to point at: the command ends as `scene` would, 0 only when the agent has nothing left
            return self.report(scene, args.wait)
        return ANSWER

    def report(self, scene, seconds):
        """Wait until nothing runs for the scene, then say its state and everything open."""
        state = settle(self.tried, scene, rig_route_words.say, seconds)
        if busy(state):
            print(f"still running: call again scene {scene}")
        print("\n".join(scene_lines(state)))
        steps = steps_of(state)
        if steps:
            self.next(steps[0][1])
            print(f"  (because: {steps[0][0]})")
        return exit_code(state)

    def motion_export(self, run):
        def motion_export(args):
            base = f"/api/{'scenes' if args.scene else 'videos'}/{args.job}"
            if args.format != "all":
                run(args)
            else:
                folder = Path(args.out)
                if folder.is_file():
                    raise Wrong(f"--format all needs --out to be a folder, {folder} is a file.")
                for key, extension in rig_route_words.formats_for(self.get, base, camera=not args.no_camera):
                    query = {"format": key, "fixed": "0" if args.stretch else "1", "smooth": str(args.smooth),
                             **({"camera": "0"} if args.no_camera else {})}
                    data = self.ctl.rigctl_server.call(f"{base}/motion/export?{urlencode(query)}", raw=True)
                    path = self.ctl.rigctl_server.save(data, "", folder / rig_route_words.export_name(key, extension, data))
                    found = self.get(f"{base}/motion/quality?{urlencode(query)}")
                    self.ctl.rigctl_server.save(json.dumps(found, ensure_ascii=False).encode(), "", f"{path}.quality.json")
                    print(f"saved {path} ({len(data) // 1024} KB) · quality {found['verdict']}")
            with rig_route_words.aside():
                self.next("scenes  (the scene can be opened later)" if args.scene else "scenes --videos")
        return motion_export

    # ---- the route's own commands -----------------------------------------

    def film_rate(self, args):
        url = f"/api/videos/{args.job}"
        self.send(f"{url}/film-rate", {"rate": args.rate})
        # frame numbers seen before mean other moments now
        (self.ctl.rigctl_server.OUT / f"{args.job}.fps").unlink(missing_ok=True)
        state = watch(lambda: self.get(url), lambda s: s["status"] == "preparing",
                      lambda s: f"changing the frame rate {round(s.get('progress', 0) * 100)}%", rig_route_words.say, args.wait)
        media = state["media"]
        print(f"the video is now at {media['fps']:.3f} frames per second, {media['frameCount']} frames. Back to before (while nobody "
              f"is built): film-rate {args.job} {'file' if args.rate == 'film' else 'film'}")
        self.next(f"candidates {args.job}")
        return DONE

    def declare(self, args):
        """A scene from marks alone: nobody is tracked, so that films of several shots are pointed at first."""
        found = rig_route_words.declared(self.get, self.send, lambda path, body: self.send(path, body, "DELETE"), self.ctl.rigctl_server.counted, args.job,
                         [rig_route_words.parse_person(t) for t in args.people], args.name, self.ctl.rigctl_server.who(args))
        print(f"scene {found['id']}: " + ", ".join(f"{m['id']} {m['label']}" for m in found["members"])
              + " (nobody tracked yet)")
        self.next(f"point {found['id']} --out DIR")
        return ANSWER

    def build(self, args):
        by = self.ctl.rigctl_server.who(args)
        if args.people:
            people = rig_route_words.placed(self.get, args.job, [rig_route_words.parse_person(text) for text in args.people])
            view = self.send("/api/scene-builds", {"video": args.job, "people": people, "by": by,
                                                   **({"scene": args.scene} if args.scene else {}),
                                                   **self.ctl.rigctl_server.counted(args.job)})
        else:
            view = rig_route_words.latest_build(self.get, args.job)
            if view is None:
                raise Wrong(f"This video has no scene build yet. Pick people: candidates {args.job}, then "
                            f"build {args.job} NAME=0:NUMBER ...")
            if args.retry or args.drop or args.cancel:
                view = self.change_build(args, view, by)
                if view is None:
                    return
        url = f"/api/scene-builds/{view['id']}"
        deadline = time.monotonic() + args.wait
        view = watch(lambda: self.get(url), rig_route_words.building, rig_route_words.build_changes(), rig_route_words.say, args.wait) if view["pending"] else view
        print(rig_route_words.build_lines(view))
        if not view.get("scene"):
            self.next(*rig_route_words.build_next(view))
            return FAILED if any(p["state"] == "failed" for p in view["people"]) else RUNNING
        print(f"scene {view['scene']}" + ("" if view["finished"] else " (people still missing)"))
        # the server asks for the camera just after it names the scene
        for _ in range(3):
            if self.tried(f"/api/videos/{view['video']}/camera") != {"status": "none"}:
                break
            time.sleep(POLL_SECONDS)
        return self.report(view["scene"], max(0, deadline - time.monotonic()))

    def change_build(self, args, view, by):
        if view.get("by") == "user" and by != "user" and not args.retry:
            raise Wrong("A person started this build: only a person can cancel it or remove people. Ask them (--person).")
        url = f"/api/scene-builds/{view['id']}"
        if args.cancel:
            self.send(url, {"by": by}, "DELETE")
            print("build cancelled; people already built are reused if you build again with the same point.")
            self.next(f"candidates {args.job}")
            return None
        name = args.retry or args.drop
        person = next((p for p in view["people"] if p["name"] == name), None)
        if person is None:
            raise Wrong(f"There is no '{name}' in the build; there are: {', '.join(p['name'] for p in view['people'])}.")
        if args.retry:
            return self.send(f"{url}/people/{person['job']}", {"by": by})
        self.send(f"{url}/people/{person['job']}", {"by": by}, "DELETE")
        print(f"removed {name}.")
        after = rig_route_words.latest_build(self.get, args.job)
        if after is None:
            self.next(f"candidates {args.job}")
        return after

    def scene(self, args):
        return self.report(args.scene, args.wait)

    def scenes(self, args):
        found = [p for p in self.get("/api/outputs?view=list")["products"]
                 if (args.videos or p["kind"] == "scene") and (args.name or "").lower() in p["name"].lower()]
        for item in found:
            quality = (item.get("quality") or {}).get("text") or "-"
            print(f"{item['kind']:5s} {item['id']}  {item['name']}  people: "
                  f"{', '.join(p['label'] for p in item['people']) or '-'}  quality: {quality}  "
                  f"state: {item['state']['code']}  web: {self.ctl.rigctl_server.BASE}{item['url']}")
        if not found:
            print("no scene matches.")
            return
        first = found[0]
        self.next(f"scene {first['id']}" if first["kind"] == "scene" else f"status {first['id']}")

    def remove(self, args):
        if not args.person:
            raise Wrong("Only the user deletes products; an agent does not. Ask them to press delete on the web, or to run: "
                        f"rigctl.py remove {args.id} --kind {args.kind} --person")
        self.send(f"/api/outputs/{args.kind}/{args.id}", {"by": "user"}, "DELETE")
        print("moved to the trash; the files are intact, restore on the web.")

    def film(self, args):
        base = f"/api/{'scenes' if args.scene else 'videos'}/{args.job}"
        rig_route_words.film(self.get, self.send, base, rig_route_words.say, args.wait)
        data = self.ctl.rigctl_server.call(f"{base}/motion/film/video", raw=True)
        path = self.ctl.rigctl_server.save(data, f"{args.job}-film.mp4", args.out)
        print(f"saved {path} ({path.stat().st_size // 1024} KB); frames on the film count from 1. Watch the whole film before handing over.")
        flag = " --scene" if args.scene else ""
        found = self.tried(f"/api/scenes/{args.job}") if args.scene else None
        jobs = [(m["label"], m["job"]) for m in found["members"]] if found else [("this person", args.job)]
        for name, job in jobs:
            print(f"is the head of {name} too large or small? head-size {job} --sheet")
        self.next(f"motion-export {args.job}{flag} --format all --out DIR")
        return DONE


# commands that wait for work on the server
WAITING = frozenset(("upload", "film-rate", "shots", "track", "refine", "correct", "answer", "cast", "cast-answer",
                     "quality", "camera", "film", "build", "scene", "point", "point-answer", "point-confirm",
                     "point-check", "point-checked", "blender3d"))
LOOKS = frozenset(("scene", "cast", "quality", "camera", "point", "blender3d"))     # patient from their first read
COMMANDS = frozenset(("declare", "run-again", "upload", "film-rate", "candidates", "shots", "build", "scene", "scenes", "cast", "cast-answer",
                      "queue", "answer", "camera", "quality", "quality-review", "film", "motion-export", "status",
                      "worklist", "remove", "list", "member", "head-size", "point", "point-answer", "point-confirm",
                      "point-check", "point-checked", "point-uncut", "track", "blender3d"))
