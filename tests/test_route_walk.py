"""Walks of an agent through scenes in random states: it runs what NEXT prints and answers what is asked, against
the real server and the real rigctl. Only the models are stand-ins, and they keep the server's own rules.

The agent is not always polite: between its turns it also takes what another member holds, touches a person's mark
and answers what a person has answered already; and a person answers, fails, waits and runs again meanwhile.

Every walk must end with the agent's part done (by the server's own lists, not the route's), offer nothing the server
refuses, never give two members one body, and never lose what a person said: after every turn each answer of a person
is applied, still waiting, or shown to them as failed. WALK_SEEDS=a:b walks other seeds; a seed that once failed goes
into FAILED."""

import contextlib
import functools
import io
import json
import os
import random
import re
import shutil
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError
from urllib.parse import urlsplit

import cv2
import numpy as np

import server
from clip2rig.web import (
    webapp, job_records, job_line, request_book, run_files, check_runs, job_runs, frames_api,
)
from clip2rig import agent_queue, card, review
from clip2rig.job_cache import AGENT, PERSON, JobCache, trust
from clip2rig.tracking import cast_scan, claims, pending, reid
from clip2rig.tracking.main_choice import NobodyLeft
from tests.test_cast import fake_scan, fake_shots
from tests.test_ownership import BONES, body
from tools import rig_route, rig_route_state, rigctl, rigctl_server

HOST = {"Host": "127.0.0.1"}
SEEDS = range(*map(int, os.environ.get("WALK_SEEDS", "0:30").split(":")))
FAILED = [30, 37, 41, 53, 54, 63, 65, 73, 77, 80, 88, 103, 104, 107, 108, 115, 117, 119, 136, 148, 201, 217, 249, 271, 419, 465, 466]
STEPS = 30
MEDDLED = 10        # after this many turns nobody meddles any more, so that a walk can end
# what a set of walks must have met, or it says nothing of these
MET = {"skeleton missing", "tie", "still missing", "taken"}
PARSER = functools.cache(rigctl.parser)     # building it was a tenth of a walk
BODIES = ([20, 20, 80, 180], [130, 20, 190, 180], [230, 20, 290, 180])
COLOURS = ((30, 30, 200), (200, 80, 20), (30, 180, 30))
MEDIA = {"width": 320, "height": 200, "fps": 10., "frameCount": 60}


def centre(box):
    return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]


def body_at(point):
    return next((n for n, box in enumerate(BODIES) if box[0] <= point[0] <= box[2]), None)


def job_rows(client, name):
    """The stopped requests of a video, as the page is told of them."""
    return [r for r in client.get(f"/api/videos/{name}", headers=HOST).get_json().get("stopped", [])
            if not r.get("outdated")]


class Walk:
    """One scene: built from the seed, then walked."""

    def __init__(self, seed, root, video):
        self.random = random.Random(seed)
        self.side = random.Random(-seed - 1)    # the second scene and the damage: pinned seeds walk on as they did
        self.jobs, self.scenes, self.out = root / "jobs", root / "scenes", root / "agent"
        self.memory, self.refusals, self.log = {}, [], []
        self.busy_card, self.held = 0, 0
        self.given = []         # what a person said: {"job", "shot", "frame", "point"}
        self.question_ids = {}
        self.gaps, self.met = {}, set()         # {(job, shot): frames its rig has nobody on}
        self.cuts = self.random.choice([(0, 30, 60), (0, 20, 40, 60)])
        # in some shots fewer people are seen than marks name, so that every one seen can be somebody's
        seen = {shot: list(zip(BODIES, COLOURS))[:self.random.choice((3, 3, 3, 2, 1))]
                for shot in range(len(self.cuts) - 1)}
        self.scan = fake_scan(seen, self.cuts)
        self.video = video
        self.client = webapp.app.test_client()

    # ---- the stand-ins for the models -------------------------------------

    def shot_of(self, frame):
        return next(n for n, (a, b) in enumerate(zip(self.cuts, self.cuts[1:])) if a <= frame < b)

    def track(self, marks, held, closed, search=True):
        """({frame: box}, automatic anchors): the body under each mark; a shot without one gets the first body
        nobody holds, unless it is closed."""
        boxes, automatic = {}, []
        for start, end in zip(self.cuts, self.cuts[1:]):
            here = sorted(f for f in marks if start <= f < end)
            chosen = body_at(marks[here[0]]) if here else None
            if not here and search and (start, end) not in set(map(tuple, closed)):
                taken = {body_at(centre(box)) for f in range(start, end) for box in held.get(f, ())}
                chosen = next((n for n in range(len(BODIES)) if n not in taken), None)
                if chosen is not None:
                    automatic.append({"frame": start, "points": [centre(BODIES[chosen])], "auto": True,
                                      "box": BODIES[chosen]})
            if chosen is not None:
                boxes.update({t: BODIES[chosen] for t in range(start, end)})
        return boxes, automatic

    def follow(self, video, media, marks, report, reviewed_boxes=None, search_unmarked=True, held=None, closed=(),
               **options):
        if self.busy_card:
            self.busy_card -= 1
            self.held += 1
            raise card.CardBusy(card.FULL)
        boxes, automatic = self.track(marks, held or {}, closed, search_unmarked)
        cache = JobCache(video)
        cache.save_cuts(self.cuts)
        cache.save_track(marks, boxes)
        if not boxes:
            raise NobodyLeft("nobody")
        return boxes, None, list(self.cuts[1:-1]), automatic, None, None

    def write_rig(self, folder, media, poses, model=None, sections=None, cuts=None, *unused, ready=None, absent=None):
        boxes = poses if isinstance(poses, dict) else {}
        boxes = {t: box for t, box in boxes.items() if t not in self.gaps.get((folder.name, self.shot_of(t)), ())}
        frames = []
        for t in range(MEDIA["frameCount"]):
            x = centre(boxes[t])[0] if t in boxes else 0
            joints = {name: {**joint, "status": joint["status"] if t in boxes else "missing"}
                      for name, joint in body(x, 100).items()}
            frames.append({"frame": t, "time_seconds": t / 10, "joints": joints, "section": self.shot_of(t),
                           "available": t in boxes,
                           "subjectPresence": "tracked" if t in boxes else "unconfirmed"})
        if ready:
            ready()
        (folder / "rig.json").write_text(json.dumps({"method": "m", "fps": 10., "width": 320, "height": 200,
                                                     "bones": BONES, "cuts": list(self.cuts[1:-1]),
                                                     "frames": frames}))
        (folder / "skeleton.moho").write_bytes(b"x")

    def patches(self):
        people = [{"index": n, "box": box, "centre": centre(box), "score": .9} for n, box in enumerate(BODIES)]
        return (*(mock.patch.object(module, name, value) for module, name, value in (
                    (webapp, "JOBS", self.jobs), (webapp, "SCENES", self.scenes), (job_records, "jobs", self.memory), (job_line, "cast_scans", {}),
                    (frames_api, "shot_searches", {}), (job_line, "asked_runs", {}), (job_line, "queued_runs", {}), (run_files, "warm_motion", mock.Mock()),
                    (check_runs, "check_outputs", mock.Mock()), (check_runs, "check_scene", mock.Mock()), (job_runs, "subject_pose", self.follow),
                    (job_runs, "export_rig", self.write_rig))),
                mock.patch.object(job_line.executor, "submit", lambda run, *a: run(*a)),
                mock.patch.object(reid, "wanted", lambda: False), mock.patch("gc.collect"),
                mock.patch.object(cast_scan, "scan", side_effect=fake_shots(lambda: self.scan)),
                mock.patch.object(agent_queue, "request_detector", lambda *a: nullcontext(object())),
                mock.patch.object(agent_queue, "person_boxes", lambda *a: people),
                mock.patch.object(agent_queue.picture, "area", lambda *a: None),
                mock.patch.object(review, "request_detector", lambda *a: nullcontext(object())),
                mock.patch.object(review, "person_boxes", lambda *a, **k: people),
                mock.patch("os.fsync"), mock.patch.object(rigctl, "parser", PARSER),
                mock.patch.object(agent_queue, "cleaned_motion", lambda raw, _smooth: raw),
                mock.patch.object(rigctl_server, "urlopen", self.urlopen), mock.patch.object(rigctl_server, "OUT", self.out),
                mock.patch.object(rigctl_server, "POLL_SECONDS", 0), mock.patch.object(rig_route, "POLL_SECONDS", 0),
                mock.patch.object(rig_route_state, "POLL_SECONDS", 0))

    # ---- the server as rigctl reaches it ----------------------------------

    def urlopen(self, request, timeout=None):
        parts = urlsplit(request.full_url)
        path, method = parts.path + (f"?{parts.query}" if parts.query else ""), request.get_method()
        stood_in = None
        if method == "GET":
            if parts.path.endswith("/camera"):
                stood_in = {"status": "complete", "camera": {"shots": []}}
            elif parts.path.endswith("/motion/quality"):
                stood_in = {"verdict": "PASS", "findings": [], "job": {"state": "idle"}}
            elif parts.path.endswith("/motion/film"):
                stood_in = {"ready": True}
            elif parts.path.endswith("/coverage"):
                stood_in = {"members": []}
        if stood_in is not None:
            found = io.BytesIO(json.dumps(stood_in).encode())
            found.headers = {}
            return found
        answer = self.client.open(path, method=method, headers={**HOST, **{
            k: v for k, v in request.header_items() if k.lower() == "content-type"}}, data=request.data)
        if answer.status_code >= 400:
            said = (answer.get_json(silent=True) or {}).get("error")
            self.log.append(f"  {method} {path} -> {answer.status_code} {said}")
            if method != "GET":
                self.refusals.append((method, parts.path, said))
            raise HTTPError(request.full_url, answer.status_code, "no", {}, io.BytesIO(answer.data))
        if method == "POST":
            found = answer.get_json(silent=True) or {}
            for result in [found, *found.get("results", [])]:
                if result.get("refused") or result.get("error"):
                    self.refusals.append((method, parts.path, result.get("refused") or result.get("error")))
        if method == "GET" and parts.path.endswith("/cast"):
            self.seen(answer.get_json(silent=True) or {})
        found = io.BytesIO(answer.data)
        found.headers = answer.headers
        return found

    def seen(self, listed):
        if any("gone" in question for question in listed.get("questions", [])):
            self.met.add("skeleton missing")
        self.met.update(name for name, key in (("still missing", "stillMissing"), ("taken", "taken"))
                        if listed.get(key))

    def cli(self, *argv):
        out = io.StringIO()
        code = 0
        with mock.patch("sys.argv", ["rigctl", *argv]), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(out):
            try:
                rigctl.main()
            except SystemExit as error:
                code = error.code
                if isinstance(code, str):
                    print(code)
                    code = 1
        self.log.append(f"$ rigctl {' '.join(argv)}  [{code}]\n" + out.getvalue().rstrip())
        return out.getvalue(), code or 0

    # ---- the state the walk starts from -----------------------------------

    def post(self, path, payload):
        return self.client.post(f"/api/{path}", headers=HOST, json=payload)

    def build(self):
        chance = self.random.random
        names = ["alpha", "beta", "gamma"][:self.random.choice((2, 2, 3))]
        self.scene = "a" * 32
        self.scenes.mkdir(parents=True)
        mine = self.random.sample(range(len(BODIES)), len(names))       # who is who, by a person's knowledge
        marks = {name: [] for name in names}
        for shot, (start, end) in enumerate(zip(self.cuts, self.cuts[1:])):
            persons = set()
            for index, name in enumerate(names):
                kind = self.random.choice((None, None, "auto", "agent", "person", "person"))
                if shot == 0 and kind is None:
                    kind = "person"
                if kind is None:
                    continue
                number = mine[index] if chance() < .7 else self.random.randrange(len(BODIES))
                if kind == "person":
                    if number in persons:
                        continue        # a person does not give two members one body
                    persons.add(number)
                mark = {"frame": start + self.random.choice((0, 5, 10)), "points": [centre(BODIES[number])],
                        **({"box": BODIES[number]} if chance() < .5 else {}),
                        **({"auto": True} if kind == "auto" else {}), **({"confirmed": "agent"} if kind == "agent" else {})}
                marks[name].append(mark)
                if chance() < .15 and kind != "person":
                    other = self.random.randrange(len(BODIES))
                    marks[name].append({"frame": mark["frame"] + 7, "points": [centre(BODIES[other])], "auto": True})
        for shot, (start, end) in enumerate(zip(self.cuts, self.cuts[1:])):
            if chance() < .2:       # the app guessed one body for two members: nobody's for sure
                number = self.random.randrange(len(BODIES))
                for name in self.random.sample(names, 2):
                    marks[name] = [a for a in marks[name] if not start <= a["frame"] < end or trust(a) >= AGENT]
                    if not any(start <= a["frame"] < end for a in marks[name]):
                        marks[name].append({"frame": start, "points": [centre(BODIES[number])],
                                            "box": BODIES[number], "auto": True})
            for name in names:
                if chance() < .2:   # the pose step gives nothing on this body for a second or more
                    first = self.random.randrange(start, end - 11)
                    self.gaps[name, shot] = set(range(first, self.random.randrange(first + 10, end) + 1))
        for name in names:
            folder = self.jobs / name
            folder.mkdir(parents=True)
            shutil.copy(self.video, folder / "preview.mp4")
            self.memory[name] = {"id": name, "name": name, "status": "ready", "media": dict(MEDIA), "createdAt": 1,
                                 "mode": "subject", "subjectAnchors": marks[name]}
            job_records.save_meta(self.memory[name])
        (self.scenes / f"{self.scene}.json").write_text(json.dumps({"id": self.scene, "name": "n", "members": [
            {"id": f"P{n + 1}", "job": name, "label": name} for n, name in enumerate(names)]}))
        self.other = None
        if self.side.random() < .5:     # a second scene of the same video, sharing two jobs
            self.other = "b" * 32
            (self.scenes / f"{self.other}.json").write_text(json.dumps({"id": self.other, "name": "m", "members": [
                {"id": f"P{n + 1}", "job": name, "label": name}
                for n, name in enumerate(self.side.sample(names, 2))]}))
        for name in names:
            if marks[name] and chance() < .85:
                job = self.memory[name]
                boxes, _ = self.track({a["frame"]: a["points"][0] for a in marks[name]}, {}, (), False)
                cache = JobCache(self.jobs / name / "preview.mp4")
                cache.save_cuts(self.cuts)
                cache.save_track({a["frame"]: a["points"][0] for a in marks[name]}, boxes)
                self.write_rig(self.jobs / name, MEDIA, boxes)
                job.update(status="complete", method="RTMPose-m")
                job_records.save_meta(job)
        for name in names:
            if self.memory[name]["status"] == "complete":
                job_runs.mark_overruled(name)
        self.names = names
        if claims.guessed_twice({name: self.jobs / name for name in names}):
            self.met.add("tie")
        self.disturb()
        self.log.append(f"cuts {self.cuts}; marks " + "; ".join(
            f"{name}[{job_records.find_job(name)['status']}]: " + ", ".join(
                f"{a['frame']}@{body_at(a['points'][0])}:"
                + ("person" if trust(a) >= PERSON else "agent" if trust(a) >= AGENT else "auto")
                + ("(overruled)" if a.get("overruled") else "")
                for a in job_records.find_job(name).get("subjectAnchors") or []) for name in names))

    def disturb(self):
        """Failed and stopped runs, "not here" answers and open point questions."""
        chance, folder = self.random.random, self.scenes / f"{self.scene}.cast"
        url = f"scenes/{self.scene}/cast"
        for _ in range(self.random.choice((0, 0, 1, 2))):
            self.client.get(f"/api/{url}?for=agent", headers=HOST)
            found = self.client.get(f"/api/{url}?for=agent", headers=HOST).get_json()
            if not found.get("questions"):
                break
            question = self.random.choice(found["questions"])
            by = self.random.choice(("agent", "agent", "user"))
            if not question["candidates"] or chance() < .2:
                self.post(url, {"id": question["id"], "answer": "not_here", "by": by})
                continue
            answer = {"id": question["id"], "answer": self.random.choice(question["candidates"])["n"], "by": by}
            if chance() < .5:       # the run fails for good
                with mock.patch.object(job_runs, "subject_pose", side_effect=RuntimeError("boom")):
                    self.post(url, answer)
            else:                   # it finds the card held, and waits in its request; or it runs
                self.busy_card = int(chance() < .6)
                self.post(url, answer)
            self.busy_card = 0
            if chance() < .4:       # a person gives the same body to another member meanwhile
                other = self.random.choice([n for n in self.names if n != question["job"]])
                candidate = next(c for c in question["candidates"] if c["n"] == answer["answer"])
                job = job_records.find_job(other)
                if job["status"] in ("ready", "complete"):
                    anchors = [a for a in job.get("subjectAnchors") or []
                               if not question["start"] <= a["frame"] < question["end"]]
                    anchors.append({"frame": question["start"] + 3, "points": [centre(candidate["box"])]})
                    self.post(f"videos/{other}/track", {"mode": "subject", "by": "user", "anchors": anchors,
                                                        "anchorsVersion": request_book.version_of(job)})
        if chance() < .2:
            name, shot = self.random.choice(self.names), self.random.randrange(len(self.cuts) - 1)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "point.json").write_text(json.dumps({"cuts": list(self.cuts), "follow": False, "next": 2,
                                                           "entries": [{
                "id": 1, "job": name, "span": [self.cuts[shot], self.cuts[shot + 1]], "by": "agent", "rows": [],
                "sure": False, "screen": False, "state": "open", "why": "unsure"}]}))
        self.busy_card = int(chance() < .15)        # one of the walk's own runs finds the card held

    # ---- the person, and the agent that does not follow NEXT --------------

    def scenes_of(self):
        return [self.scene, *([self.other] if self.other else [])]

    def either(self):
        """The scene an answer is given in."""
        return self.other if self.other and self.side.random() < .4 else self.scene

    def listed(self, scene=None):
        found = self.client.get(f"/api/scenes/{scene or self.scene}/cast?for=agent", headers=HOST).get_json() or {}
        for question in found.get("questions") or []:
            self.question_ids[question["id"]] = question
        return found

    def said(self, job, frame, point):
        """A person's answer was accepted. It replaces what a person said before of this member in this shot, and
        of anybody else about this body in this shot."""
        shot, body = self.shot_of(frame), body_at(point)
        self.given = [g for g in self.given if g["shot"] != shot or g["job"] != job and body_at(g["point"]) != body]
        self.given.append({"job": job, "shot": shot, "frame": frame, "point": list(point)})

    def free_for_a_person(self, name, shot):
        """The bodies of the shot a person has not said are somebody else."""
        taken = {body_at(g["point"]) for g in self.given if g["shot"] == shot and g["job"] != name}
        taken |= {body_at(a["points"][0]) for other in self.names if other != name
                  for a in job_records.find_job(other).get("subjectAnchors") or []
                  if trust(a) >= PERSON and self.shot_of(a["frame"]) == shot}
        return [n for n in range(len(BODIES)) if n not in taken]

    def trouble(self):
        """The run of the next request: it works, finds the card held, or fails for good."""
        kind = self.random.choice(("ok", "busy", "busy", "boom"))
        self.busy_card = int(kind == "busy")
        return mock.patch.object(job_runs, "subject_pose", side_effect=RuntimeError("boom")) if kind == "boom" \
            else nullcontext(), kind

    def person(self):
        way = self.random.choice(("track", "pick", "pick", "again", "again"))
        name = self.random.choice(self.names)
        job = job_records.find_job(name)
        stood, kind = self.trouble()
        if way == "again":
            rows = [r for r in job_rows(self.client, name) if r.get("by") == "user"]
            if rows:
                row = request_book.book().get(self.random.choice(rows)["id"])
                with stood:
                    answer = self.post(f"requests/{row['id']}", {"by": "user"})
                # a plain run that fails for good is answered by that, as below; a pick stays listed
                if answer.status_code == 202 and kind == "boom" and not row["body"].get("answer"):
                    failed = [(a["frame"], a["points"][0]) for a in row["body"]["payload"].get("anchors") or ()]
                    self.given = [g for g in self.given
                                  if g["job"] != name or (g["frame"], g["point"]) not in failed]
                self.log.append(f"# person runs again [{kind}] -> {answer.status_code} {answer.get_json()}")
        elif way == "pick" and (questions := self.listed(scene := self.either()).get("questions")):
            question = self.random.choice(questions)
            free = self.free_for_a_person(question["job"], self.shot_of(question["start"]))
            fits = [c for c in question["candidates"] if body_at(centre(c["box"])) in free]
            if fits:
                chosen = self.random.choice(fits)
                with stood:
                    answer = self.post(f"scenes/{scene}/cast",
                                       {"id": question["id"], "answer": chosen["n"], "by": "user"})
                self.log.append(f"# person picks {question['job']} {chosen['frame']} body {body_at(centre(chosen['box']))} "
                                f"[{kind}] -> {answer.status_code}")
                if answer.status_code == 202:
                    self.said(question["job"], chosen["frame"], centre(chosen["box"]))
        elif kind != "boom" and job["status"] in ("ready", "complete"):
            # a plain run that fails for good is answered by that: the person sees it, nothing waits
            shot = self.random.randrange(len(self.cuts) - 1)
            if free := self.free_for_a_person(name, shot):
                body = self.random.choice(free)
                frame = self.cuts[shot] + self.random.choice((0, 5, 10))
                anchors = [a for a in job.get("subjectAnchors") or [] if a["frame"] != frame]
                anchors.append({"frame": frame, "points": [centre(BODIES[body])]})
                answer = self.post(f"videos/{name}/track", {"mode": "subject", "by": "user", "anchors": anchors,
                                                            "anchorsVersion": request_book.version_of(job)})
                self.log.append(f"# person marks {name} {frame} body {body} [{kind}] -> {answer.status_code}")
                # a mark sent where the job has one already is a page sending its list again: nothing new
                stored = [(a["frame"], a["points"][0]) for a in job.get("subjectAnchors") or []]
                if answer.status_code == 202 and (frame, list(centre(BODIES[body]))) not in stored:
                    self.said(name, frame, centre(BODIES[body]))
        self.busy_card = 0

    def rude(self):
        """An answer nobody printed. The server may refuse it, but never fails on it."""
        way = self.random.choice(("cast", "cast", "old", "track", "hand", "again"))
        name = self.random.choice(self.names)
        answer = None
        if way in ("cast", "old"):
            listed = self.listed().get("questions") or []
            questions = listed if way == "cast" else list(self.question_ids.values())
            if questions:
                question = self.random.choice(questions)
                choice = self.random.choice([c["n"] for c in question["candidates"]] + ["not_here"])
                answer = self.post(f"scenes/{self.scene}/cast", {"id": question["id"], "answer": choice, "by": "agent"})
        elif way == "hand":
            entry = self.random.choice(self.given) if self.given else None
            name, frame = (entry["job"], entry["frame"]) if entry and self.random.random() < .7 \
                else (name, self.random.randrange(MEDIA["frameCount"]))
            answer = self.post(f"scenes/{self.scene}/cast", {"id": name, "answer": "at", "frame": frame, "by": "agent",
                                                             "point": centre(self.random.choice(BODIES))})
        elif way == "track":
            job = job_records.find_job(name)
            persons = [a["frame"] for a in job.get("subjectAnchors") or [] if trust(a) >= PERSON]
            entry = self.random.choice(self.given) if self.given else None
            frame = self.random.choice([self.random.randrange(MEDIA["frameCount"]),
                                        *persons[:1], *([entry["frame"] + 1] if entry else [])])
            frame = min(frame, MEDIA["frameCount"] - 1)
            anchors = [a for a in job.get("subjectAnchors") or [] if a["frame"] != frame]
            anchors.append({"frame": frame, "points": [centre(self.random.choice(BODIES))]})
            answer = self.post(f"videos/{name}/track", {"mode": "subject", "by": "agent", "anchors": anchors,
                                                        "anchorsVersion": request_book.version_of(job)})
        elif rows := job_rows(self.client, name):
            answer = self.post(f"requests/{self.random.choice(rows)['id']}", {"by": "agent"})
        if answer is not None:
            self.log.append(f"# rude {way} {name} -> {answer.status_code} {answer.get_json()}")
            if answer.status_code >= 500:
                raise AssertionError(f"rude {way}: {answer.status_code}")

    # ---- what must hold ----------------------------------------------------

    def lost(self):
        """The answers of a person that are neither applied, waiting nor shown to them as failed."""
        failed = [(p["job"], p["frame"]) for p in self.listed().get("failedPicks", [])
                  if "ask" in p and p["by"] == "user"]
        found = []
        for said in self.given:
            job = job_records.find_job(said["job"])
            applied = any(a["frame"] == said["frame"] and a["points"][0] == said["point"] and trust(a) >= PERSON
                          for a in job.get("subjectAnchors") or [])
            shown = {r["id"] for r in job_rows(self.client, said["job"]) if "ask" in r}
            waiting = any(row["id"] in shown and any(
                a.get("frame") == said["frame"] and a.get("points") == [said["point"]]
                for a in row["body"]["payload"].get("anchors") or ()) for row in request_book.book().stopped(said["job"]))
            # a person's stopped request is replaced by a later one of theirs that was run, never by an agent's
            replaced = any(row["owner"] == said["job"] and any(
                a.get("frame") == said["frame"] and a.get("points") == [said["point"]]
                for a in row["body"]["payload"].get("anchors") or ()) and any(
                later["state"] == "done" and later["body"].get("sender") == "user"
                for later in request_book.book().later(row)) for row in request_book.book().stopped(said["job"]))
            if not (applied or waiting or replaced or (said["job"], said["frame"]) in failed):
                found.append((said["job"], said["frame"], body_at(said["point"])))
        return found

    def agents_marks(self):
        return {(name, a["frame"], tuple(a["points"][0])) for name in self.names
                for a in job_records.find_job(name).get("subjectAnchors") or []
                if trust(a) == AGENT and not a.get("overruled")}

    def against_a_person(self, marks):
        """The agent's marks among these that give away a body a person has said is somebody else's. Not a mark
        that no track follows, frames away from what the person said: that the two are one body cannot be told
        before a run, so it was taken with that warning, and no rig is on it."""
        def followed(name, frame, point):
            boxes = JobCache(self.jobs / name / "preview.mp4").tracked_boxes(any_version=True)
            return frame in boxes and body_at(centre(boxes[frame])) == body_at(point)

        return [(name, frame) for name, frame, point in marks for g in self.given
                if g["job"] != name and g["shot"] == self.shot_of(frame) and body_at(g["point"]) == body_at(point)
                and (abs(frame - g["frame"]) <= 1 or followed(name, frame, point))]

    def left_open(self, code):
        """What the server still has for an agent, or for a person too, when the route says it is over."""
        listed = self.listed()
        if listed.get("questions") or listed.get("taken"):
            return f"who-is-who questions {len(listed.get('questions') or [])}, taken {listed.get('taken')}"
        if repeats := [p for p in listed.get("failedPicks", []) if "repeat" in p]:
            return f"an agent's failed pick {repeats}"
        for member in listed.get("notRigged") or []:
            name = self.names[int(member[1:]) - 1]
            marked = any(not a.get("auto") for a in job_records.find_job(name).get("subjectAnchors") or [])
            if listed["markFrames"][member] is not None and not marked:
                return f"{name} has no rig and an agent may mark it"
        theirs = [p for p in listed.get("failedPicks", []) if "ask" in p] + list(listed.get("asked", []))
        for name in self.names:
            rows = job_rows(self.client, name)
            # those of a "who is who" pick are told as failed picks, or were answered another way since
            picks = {r["id"] for r in request_book.book().stopped(name) if r["body"].get("answer")}
            if any("repeat" in r and r["id"] not in picks for r in rows):
                return f"an agent's stopped run of {name}"
            theirs += [r for r in rows if "ask" in r]
            queue = self.client.get(f"/api/videos/{name}/agent", headers=HOST)
            if queue.status_code == 200 and not (found := queue.get_json()).get("stop") \
                    and (found["tasks"] or found["checks"]):
                return f"queue tiles of {name}: {[t['id'] for t in found['tasks'] + found['checks']]}"
        if code == rig_route.DONE and theirs:
            return f"something of a person's is open: {theirs}"
        return None

    # ---- what must hold ----------------------------------------------------

    def persons_marks(self):
        return {(name, a["frame"], tuple(a["points"][0])) for name in self.names
                for a in job_records.find_job(name).get("subjectAnchors") or [] if trust(a) >= PERSON}

    def shared(self):
        """{(shot, body, members)}: two members whose rigs follow one body in a shot, both on a mark an agent or a
        person gave that nobody has overruled."""
        held = {}
        for name in self.names:
            if job_records.find_job(name)["status"] != "complete":
                continue        # no result, no rig: who holds what is decided when its run ends
            boxes = JobCache(self.jobs / name / "preview.mp4").tracked_boxes(any_version=True)
            for anchor in job_records.find_job(name).get("subjectAnchors") or []:
                if trust(anchor) >= AGENT and not anchor.get("overruled") and anchor["frame"] in boxes \
                        and claims.marks_body(anchor, boxes[anchor["frame"]]):
                    held.setdefault((self.shot_of(anchor["frame"]), body_at(centre(boxes[anchor["frame"]]))),
                                    set()).add(name)
        return {(*place, tuple(sorted(who))) for place, who in held.items() if len(who) > 1}

    def left_for_a_person(self, code):
        """What an agent is not asked, a person still sees; and a skeleton still missing is not "done"."""
        url = f"/api/scenes/{self.scene}/cast"
        for _ in range(2):      # the first look may only start the scan
            mine = self.client.get(f"{url}?for=agent", headers=HOST).get_json()
            all_ = self.client.get(url, headers=HOST).get_json()
        self.seen(mine)
        if code == rig_route.DONE and mine.get("stillMissing"):
            return f"said done with a skeleton still missing: {mine['stillMissing']}"
        unseen = {t["id"] for t in mine.get("taken", [])} - {q["id"] for q in all_.get("questions", [])}
        return f"taken from the agent and listed for nobody: {unseen}" if unseen else None

    # ---- the agent ---------------------------------------------------------

    def next_commands(self, said):
        """[argv] of the NEXT line and its alternatives that are rigctl commands."""
        return [line.split("rigctl.py ", 1)[1] for line in said.splitlines()
                if line.startswith(("NEXT: rigctl.py", "  or: rigctl.py"))]

    def correct(self, said):
        """A shot listed as unasked names the ways out of it; an agent takes one. The output."""
        if "not asked " not in said:
            return said
        ways = []
        for way in re.findall(r"`rigctl\.py ([^`]+)`", said.split("not asked ", 1)[1]):
            if at := re.search(r"(\d+):X,Y", way):     # as the agent sees in the picture: a body nobody else holds
                shot = self.shot_of(int(at[1]))
                marked = {body_at(a["points"][0]) for name in self.names
                          for a in job_records.find_job(name).get("subjectAnchors") or []
                          if trust(a) >= AGENT and self.shot_of(a["frame"]) == shot}
                for n in range(len(BODIES)):
                    if n not in marked:
                        x, y = centre(BODIES[n])
                        ways.append(way.replace("X,Y", f"{x:g},{y:g}"))
            else:
                ways.append(way)
        return self.cli(*self.random.choice(ways).split())[0] if ways else said

    def act(self, command, tried):
        """Do what one NEXT command says; the output."""
        words = command.split()
        name = words[0]
        if name == "cast":
            said, _ = self.cli("cast", words[1])
            follow = self.next_commands(said)
            if follow and follow[0].split()[0] != "cast":
                return self.act(follow[0], tried)
            return self.correct(said)
        if name == "cast-answer":
            scene, ident = words[1], words[2]
            if "N|not_here" in command:
                listed = self.client.get(f"/api/scenes/{scene}/cast?for=agent", headers=HOST).get_json()
                question = next(q for q in listed["questions"] if q["id"] == ident)
                choice = self.random.choice([*[str(c["n"]) for c in question["candidates"]
                                               if "heldBy" not in c], "not_here"])
                return self.cli("cast-answer", scene, ident, choice)[0]
            return self.cli(*words[:3], *words[3:5 if words[3:4] == ["at"] else 4],
                            *([words[5]] if words[3:4] == ["at"] else []))[0]
        if name == "queue":
            said, _ = self.cli("queue", words[1])
            brief = next((json.loads(line) for line in said.splitlines() if line.startswith("{")), None)
            if not brief or not brief["tiles"]:
                return said
            answers = {}
            for tile in brief["tiles"]:
                choices = [*tile["boxes"]]
                choices += ["ok", "ok", *([] if "only" in tile else ["wrong"])] if tile["kind"] == "check" else ["skip"]
                answers[tile["id"]] = self.random.choice(choices)
            return self.cli("answer", words[1], json.dumps(answers))[0]
        if name == "candidates":
            job = words[1]
            said, _ = self.cli("candidates", job, words[2])
            marked = {body_at(a["points"][0]) for other in self.names
                      for a in job_records.find_job(other).get("subjectAnchors") or []
                      if trust(a) >= AGENT and self.shot_of(a["frame"]) == self.shot_of(int(words[2]))}
            free = [n for n in range(len(BODIES)) if n not in marked]
            if not free:
                return said
            x, y = centre(BODIES[free[0]])
            return self.cli("track", job, "--add", f"{words[2]}:{x:g},{y:g}")[0]
        if name == "point":
            said, _ = self.cli("point", words[1])
            return said
        if name in ("track", "run-again", "scene", "status"):
            return self.cli(*words[:3 if name == "run-again" else 2])[0]
        return None

    def damaged(self):
        """A record of answers that cannot be read: its scene is refused, nothing is written over it."""
        scene = self.side.choice(self.scenes_of())
        path = self.scenes / f"{scene}.cast" / "answers.json"
        if not path.is_file():
            return None
        kept = path.read_bytes()
        path.write_bytes(b"{")
        try:
            url = f"/api/scenes/{scene}/cast"
            if (status := self.client.get(f"{url}?for=agent", headers=HOST).status_code) != 503:
                return f"a damaged record of answers is read as {status}"
            members = [m["job"] for m in json.loads((self.scenes / f"{scene}.json").read_text())["members"]]
            name = self.side.choice(members)
            job = job_records.find_job(name)
            self.post(f"scenes/{scene}/cast", {"id": name, "answer": "at", "frame": 5, "by": "agent",
                                               "point": centre(self.side.choice(BODIES))})
            self.post(f"videos/{name}/track", {"mode": "subject", "by": "agent", "anchorsVersion": request_book.version_of(job),
                                               "anchors": [{"frame": 7, "points": [centre(self.side.choice(BODIES))]}]})
            if path.read_bytes() != b"{":
                return "a damaged record of answers was written over"
            said, code = self.cli("scene", scene, "--no-wait")
            if code != rig_route.FAILED or "answers.json" not in said:
                return f"scene with a damaged record: exit {code}"
            return None
        finally:
            path.write_bytes(kept)

    def blocked_as_listed(self):
        """Where a person's unfinished answer blocks and where it is listed: the same frames, or the difference."""
        for scene in self.scenes_of():
            if found := self.blocked_in(scene):
                return f"scene {scene[0]}: {found}"
        return None

    def blocked_in(self, scene):
        failed = [p for p in self.listed(scene).get("failedPicks", []) if "ask" in p and p["by"] == "user"]
        for name in [m["job"] for m in json.loads((self.scenes / f"{scene}.json").read_text())["members"]]:
            job = job_records.find_job(name)
            if job["status"] == "running":
                continue
            frames = [p["frame"] for p in failed if p["job"] == name]
            frames += [frame for row in [*request_book.book().stopped(name), *request_book.book().open()]
                       if row["owner"] == name and row["kind"] == "run" and row["body"].get("sender") == "user"
                       and not request_book.overtaken(row, job) for frame in row["body"].get("gave") or ()]
            listed = {f for start, end in job_records.shot_spans(job, frames) for f in range(start, end)}
            blocked = {f for start, end in pending.spans(webapp.SCENES, webapp.JOBS, job) for f in range(start, end)}
            if listed != blocked:
                return f"{name} blocks {len(blocked - listed)} frames unlisted, lists {len(listed - blocked)} unblocked"
        return None

    def check(self, together, agents):
        """The problem seen after a turn, else None."""
        if new := self.shared() - together:
            return f"two members on one body: {new}"
        if differ := self.blocked_as_listed():
            return differ
        if gone := self.lost():
            return f"an answer of a person is gone: {gone}"
        if against := self.against_a_person(self.agents_marks() - agents):
            return f"an agent gave away a body a person gave to somebody else: {against}"
        return None

    def meddle(self, together):
        """Between two turns of the agent: a person, or an agent that does not ask."""
        for _ in range(self.random.choice((0, 0, 1, 2))):
            before, agents = self.persons_marks(), self.agents_marks()
            who = self.random.choice((self.person, self.rude, self.rude))
            who()
            self.done.append(who.__name__)
            if who is self.rude and not before <= self.persons_marks():
                return f"an agent changed a person's mark: {before - self.persons_marks()}"
            if problem := self.check(together, agents):
                return f"{problem} (after {who.__name__})"
        if self.side.random() < .15 and (problem := self.damaged()):
            return problem
        return None

    def walk(self):
        """The problem the walk found, else None."""
        together, reasons = self.shared(), []
        held = self.held
        self.done = []
        for step in range(STEPS):
            if step < MEDDLED:
                before_meddling = len(self.done)
                if problem := self.meddle(together):
                    return problem
                if len(self.done) > before_meddling:
                    reasons, held = [], self.held
            said, code = self.cli("scene", self.scene)
            if code in (rig_route.DONE, rig_route.FOR_PERSON):
                if left := self.left_open(code):
                    return f"exit {code} with something open: {left}"
                return self.left_for_a_person(code)
            commands = self.next_commands(said)
            if not commands:
                return f"exit {code} with nothing to do"
            if code == rig_route.FAILED:
                reason = next((line for line in said.splitlines() if line.startswith("  (because:")), commands[0])
                if reason in reasons and held == self.held:     # a card that was held just now is not a loop
                    return f"the same failure again: {reason}"
                reasons.append(reason)
            name = commands[0].split()[0]
            if name in ("motion-export", "film", "quality", "camera", "build"):
                return f"exit {code}, yet the next step is {name}"
            refused, held = len(self.refusals), self.held
            before, agents = self.persons_marks(), self.agents_marks()
            done = self.act(commands[0], step)
            if done is None:
                return f"a command the walk does not know: {commands[0]}"
            if len(self.refusals) > refused:
                return f"offered and refused: {self.refusals[refused:]}"
            if not before <= (now := self.persons_marks()):
                return f"a person's mark changed: {before - now}"
            if problem := self.check(together, agents):
                return problem
        return f"not done in {STEPS} steps"


class RouteWalkTest(unittest.TestCase):
    def test_every_walk_ends_with_the_agents_part_done(self):
        fast = "/dev/shm" if os.path.isdir("/dev/shm") else None      # many small files, gone with the walk
        with tempfile.TemporaryDirectory(dir=fast) as temp:
            video = Path(temp) / "video.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 200))
            for _ in range(MEDIA["frameCount"]):
                writer.write(np.full((200, 320, 3), 90, np.uint8))
            writer.release()
            found, met = {}, set()
            for seed in [*FAILED, *SEEDS]:
                root = Path(temp) / str(seed)
                walk = Walk(seed, root, video)
                with contextlib.ExitStack() as stack:
                    for patch in walk.patches():
                        stack.enter_context(patch)
                    with self.assertNoLogs("server", "CRITICAL"):
                        walk.build()
                        problem = walk.walk()
                met |= walk.met
                if problem:
                    found[seed] = problem
                    if os.environ.get("WALK_LOG"):
                        print(f"==== seed {seed}: {problem}\n" + "\n".join(walk.log))
                shutil.rmtree(root)
            self.assertEqual(found, {}, f"{len(found)} of {len(FAILED) + len(SEEDS)} walks failed")
            self.assertEqual(MET - met, set(), "no walk met these")


if __name__ == "__main__":
    unittest.main()
