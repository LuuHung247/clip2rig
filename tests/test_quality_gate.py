"""The quality gate in the app: a report belongs to one motion.json, an export
is never silent about it, and a reviewed fault stays a fault."""

import json
import os
import shutil
import threading
import time
import unittest
import zipfile
from io import BytesIO
from pathlib import Path
from unittest import mock
from urllib.parse import unquote

import server
from clip2rig.web import job_line, run_files, motion_docs, check_runs, quality_api, products_api
from clip2rig.outputs.summary import Summaries
from clip2rig.interchange import quality, schema, quality_store, quality_run, quality_film, quality_review
from tests.test_interchange_api import SCENE, Base, HOST
from tools import rig_qa_verdict

GATE = {"jumps": (("root_jump",), "No body jumps."), "swap": (("swap",), "No left/right swaps.")}


def finding(check="swap", severity="medium", start=2, end=4, person="P1"):
    return {"check": check, "person": person, "start": start, "end": end, "severity": severity}


def unnamed(doc):
    """An export as it is checked: without the names of where it came from."""
    return {**{k: v for k, v in doc.items() if k != "video"}, "source": None}


class Gate(Base):
    """The child process is replaced by one that writes a report."""

    def setUp(self):
        super().setUp()
        for job in ("alpha", "beta"):
            (self.jobs / job / "preview.mp4").write_bytes(b"video")
        self.found, self.not_run, self.commands = [], {}, []
        inline = mock.Mock(submit=lambda run, *args: run(*args))
        for patch in (mock.patch.object(quality_run, "run_child", self.child), mock.patch.object(job_line, "executor", inline), mock.patch.object(check_runs, "check_thread", inline),
                      mock.patch.object(check_runs, "checks", quality_run.Jobs()), mock.patch.object(check_runs, "films", quality_run.Jobs()),
                      # No background reader: under load it was still writing when the folder was removed.
                      mock.patch.object(products_api.products, "summaries", Summaries(products_api.HOST, start=False))):
            patch.start()
            self.addCleanup(patch.stop)

    def child(self, module, args, progress, seconds, low=False, stop=None):
        self.commands.append((module, [str(a) for a in args]))
        if module == "tools.scene_film":
            Path(args[2]).write_bytes(b"film")
            quality_film.write_mark(args[2])
            return 0
        out = Path(args[args.index("--out") + 1])
        out.mkdir(parents=True)
        found = [dict(item) for item in self.found]
        _verdict, checks = rig_qa_verdict.gate(GATE, found, {"decides": False}, {}, self.not_run, (.9, .25))
        (out / "report.json").write_text(json.dumps({
            "motion_sha256": rig_qa_verdict.digest(args[0]), "fps": 24., "findings": found, "checks": checks,
            "sheets": ["sheet_01.jpg"], "strips": [], **self.shape(args, checks["camera"] if "camera" in checks else {}),
            **self.stamp(args)}))
        (out / "sheet_01.jpg").write_bytes(b"jpeg")
        return 1

    def shape(self, args, camera_only):
        """The fields a report of tools/rig_qa always has: who was looked for, and how the camera check
        came out judged without them."""
        return {"characters": {"P1": "Person"} if "--raw" in args and args[args.index("--raw") + 1:][:1] != ["--no-detector"]
                else {}, "camera_only": camera_only}

    def stamp(self, args):
        """What the checker writes about itself, as tools/rig_qa does."""
        cast = args[args.index("--cast") + 1] if "--cast" in args else None
        return rig_qa_verdict.stamp(cast)

    def url(self, tail="", options=""):
        return f"/api/scenes/{SCENE}/motion/quality{tail}{options}"

    def check(self, options="", **body):
        response = self.client.post(self.url(options=options), headers=HOST, json=body or None)
        self.assertEqual(response.status_code, 202, response.data)
        return self.client.get(self.url(options=options), headers=HOST).json

    def motion(self):
        return self.client.get(self.url(), headers=HOST).json["motionSha256"]

    def review(self, *decisions):
        return self.client.post(self.url("/review"), headers=HOST,
                                json={"decisions": list(decisions), "motionSha256": self.motion()})

    def export(self, query="format=json"):
        response = self.get(f"scenes/{SCENE}/motion/export?{query}")
        self.assertEqual(response.status_code, 200, response.data[:300])
        return response

    def verdict_of(self, response):
        return response.headers["X-Quality-Verdict"], unquote(response.headers["Content-Disposition"])


class ChangedFactTests(Gate):
    """A confirmed fault whose measured fact changes is one question again, not two."""

    def setUp(self):
        super().setUp()
        self.found = [{**finding("swap"), "fact": ["wrist_l"]}]
        self.assertEqual(self.check()["verdict"], "LOOK")
        [row] = self.client.get(self.url(), headers=HOST).json["findings"]
        self.answer(row["id"], "confirmed", by="person")
        self.found = [{**finding("swap"), "fact": ["ankle_l"]}]
        self.view = self.check()

    def answer(self, key, decision, by):
        return self.client.post(self.url("/review"), headers=HOST, json={
            "decisions": [{"id": key, "decision": decision, "reason": "seen every frame of it"}],
            "motionSha256": self.motion(), "by": by})

    def test_the_new_question_stands_alone_with_the_old_answer_as_a_hint(self):
        [row] = self.view["findings"]
        self.assertEqual((row["decision"], row["earlier"]["decision"], self.view["verdict"]), (None, "confirmed", "FAIL"))

    def test_dismissing_it_clears_the_clip(self):
        [row] = self.view["findings"]
        view = self.answer(row["id"], "dismissed", by="person").json
        self.assertEqual((view["verdict"], len(view["findings"])), ("PASS", 1))
        self.assertEqual(self.check()["verdict"], "PASS")

    def test_an_agent_cannot_take_away_what_a_person_confirmed(self):
        [row] = self.view["findings"]
        self.assertEqual(self.answer(row["id"], "dismissed", by="agent").status_code, 409)


class ChosenPeopleTests(Gate):
    """The members stand in for a cast: the verdict says so, and only a person waves others away."""

    def setUp(self):
        super().setUp()
        self.found = [{**finding("swap", person="?"), "check": "swap", "person_only": True}]
        self.assertEqual(self.check()["verdict"], "LOOK")

    def test_the_verdict_says_how_many_people_were_chosen(self):
        view = self.client.get(self.url(), headers=HOST).json
        self.assertEqual(view["chosenText"], "Checked 2 people you chose")

    def test_only_a_person_dismisses_a_question_about_who_is_rigged(self):
        def answer(by):
            return self.client.post(self.url("/review"), headers=HOST, json={
                "decisions": [{"id": "swap:?:2-4", "decision": "dismissed", "reason": "seen every frame of it"}],
                "motionSha256": self.motion(), "by": by})

        refused = answer("agent")
        self.assertEqual(refused.status_code, 409)
        self.assertIn("a person", refused.json["error"])
        self.assertEqual(answer("person").json["verdict"], "PASS")

    def test_an_answer_an_agent_gave_before_does_not_count(self):
        folder = self.scenes / f"{SCENE}.quality" / "all" / self.motion()
        (folder / "review.json").write_text(json.dumps({"motion_sha256": folder.name, "items": [
            {"id": "swap:?:2-4", "check": "swap", "person": "?", "start": 2, "end": 4, "decision": "dismissed",
             "reason": "seen every frame of it", "by": "agent", "at": 1, "format": rig_qa_verdict.FORMAT}]}))
        self.assertEqual(self.client.get(self.url(), headers=HOST).json["verdict"], "LOOK")


class ReportTests(Gate):
    def test_a_report_of_older_data_is_not_shown_as_current(self):
        self.assertEqual(self.check()["verdict"], "PASS")
        path = self.jobs / "alpha" / "rig.json"
        data = json.loads(path.read_text())
        for joint in data["frames"][3]["joints"].values():
            joint["x"] += 9
        path.write_text(json.dumps(data))
        self.touch(path)
        view = self.client.get(self.url(), headers=HOST).json
        self.assertEqual((view["verdict"], view["stale"]), ("UNCHECKED", True))
        self.assertNotIn("findings", view)
        self.assertEqual(self.verdict_of(self.export())[0], "UNCHECKED")
        self.assertEqual(self.review({"id": "swap:P1:2-4", "decision": "dismissed", "reason": "x" * 20}).status_code, 409)

    def test_a_film_drawn_by_older_code_is_not_served(self):
        film = f"/api/scenes/{SCENE}/motion/film"
        self.client.post(film, headers=HOST)
        with mock.patch.object(quality.service, "file_digest", lambda _path: "newer"):
            self.assertFalse(self.client.get(film, headers=HOST).json["ready"])
            self.assertEqual(self.get(f"scenes/{SCENE}/motion/film/video").status_code, 404)

    def test_a_film_made_outside_is_taken_only_with_the_mark_of_this_code(self):
        from tools import motion as cli
        made, film = self.root / "made.json", self.root / "made.mp4"
        made.write_bytes(self.export().data)
        film.write_bytes(b"film")
        target, version = cli.quality_target(SCENE), run_files.MOTION_VERSION
        self.assertEqual(quality_film.adopt(target, made, film=film, version=version), [])
        quality_film.mark_of(film).write_text("older")
        self.assertEqual(quality_film.adopt(target, made, film=film, version=version), [])
        self.assertIsNone(quality_film.film_of(target, version=version))
        quality_film.write_mark(film)
        self.assertEqual(quality_film.adopt(target, made, film=film, version=version), ["film"])
        self.assertIsNotNone(quality_film.film_of(target, version=version))

    def test_renaming_a_scene_keeps_its_report(self):
        self.check()
        path = self.scenes / f"{SCENE}.json"
        scene = json.loads(path.read_text())
        path.write_text(json.dumps({**scene, "name": "New name"}))
        self.assertEqual(self.verdict_of(self.export())[0], "PASS")

    def test_a_report_made_outside_is_taken_only_for_the_same_motion(self):
        from tools import motion as cli
        made = self.root / "made.json"
        made.write_bytes(self.export().data)
        qa = self.root / "qa"
        self.child("tools.rig_qa", [made, "video", "--out", qa], None, 0)
        target = cli.quality_target(SCENE)
        version = run_files.MOTION_VERSION
        self.assertEqual(quality_film.adopt(target, made, qa, version=version), ["qa"])
        self.assertEqual(self.verdict_of(self.export())[0], "PASS")
        self.assertEqual(cli.server_version(), version)
        doc = json.loads(made.read_text())
        doc["characters"][0]["label"] = "Someone else"
        made.write_text(json.dumps(doc))
        self.assertEqual(quality_film.adopt(target, made, qa, version=version), [])
        with self.assertRaises(SystemExit):
            cli.main(["adopt", SCENE, "--motion", str(made), "--qa", str(qa)])

    def test_other_export_options_are_another_document(self):
        self.check()
        self.assertEqual(self.verdict_of(self.export("format=json&smooth=0"))[0], "UNCHECKED")
        self.assertEqual(self.verdict_of(self.export("format=json&camera=0"))[0], "PASS")
        self.assertEqual(self.verdict_of(self.export("format=json&member=P2"))[0], "UNCHECKED")

    def test_the_check_runs_on_the_exported_motion_with_every_raw_rig(self):
        self.check()
        module, args = self.commands[0]
        self.assertEqual(module, "tools.rig_qa")
        exported = json.loads(self.export().data)
        self.assertEqual(json.loads(Path(args[0]).read_text()), {**unnamed(exported), "format": schema.FORMER})
        raws = args[args.index("--raw") + 1:]
        self.assertEqual([Path(r).name for r in raws], ["rig.json", "rig.json", "--cast", "cast.json"])

    def test_a_cast_is_checked_and_kept_for_later_runs(self):
        self.assertEqual(self.client.post(self.url(), headers=HOST, json={"cast": {"rig": []}}).status_code, 400)
        self.check(cast={"version": 1, "rig": [{"id": "P1"}]})
        self.assertIn("--cast", self.commands[-1][1])
        self.check()
        self.assertIn("--cast", self.commands[-1][1])


    def test_the_members_of_a_scene_are_who_must_be_rigged(self):
        self.assertEqual(self.check()["verdict"], "PASS")
        cast = json.loads((self.scenes / f"{SCENE}.quality" / "all" / "cast.json").read_text())
        self.assertEqual((cast["derived"], [p["id"] for p in cast["rig"]]), (True, ["P1", "P2"]))
        self.assertIn("--cast", self.commands[-1][1])

    def test_a_cast_somebody_sent_is_not_replaced_by_the_members(self):
        self.check(cast={"version": 1, "rig": [{"id": "P1"}]})
        self.check()
        cast = json.loads((self.scenes / f"{SCENE}.quality" / "all" / "cast.json").read_text())
        self.assertEqual([p["id"] for p in cast["rig"]], ["P1"])

    def test_a_blocker_says_the_fault_not_what_would_pass(self):
        self.not_run = {"swap": "cannot measure"}
        self.found = [finding("root_jump", "high", 0, 30)]
        blockers = {b["name"]: b["fault"] for b in self.check()["blockers"]}
        self.assertEqual(blockers, {"jumps": "A skeleton's body jumps suddenly.", "swap": "Not checked: left/right swaps."})

    def test_a_report_of_another_cast_is_not_current(self):
        self.assertEqual(self.check()["verdict"], "PASS")
        quality_review.save_cast(self.scenes / f"{SCENE}.quality" / "all", {"version": 1, "rig": [{"id": "P3"}]})
        view = self.client.get(self.url(), headers=HOST).json
        self.assertEqual((view["verdict"], view["stale"]), ("UNCHECKED", True))
        self.assertEqual(self.verdict_of(self.export())[0], "UNCHECKED")

    def test_a_report_of_older_rules_is_not_current(self):
        self.assertEqual(self.check()["verdict"], "PASS")
        with mock.patch.object(rig_qa_verdict, "QA_VERSION", "newer rules"):
            view = self.client.get(self.url(), headers=HOST).json
        self.assertEqual((view["verdict"], view["stale"], view["previous"]), ("UNCHECKED", True, "Passed"))


class CrashTests(Gate):
    def test_a_half_written_motion_file_is_never_checked(self):
        real = Path.write_text

        def torn(path, text, *args, **kwargs):
            if path.name.startswith("motion.json"):
                real(path, text[:100], *args, **kwargs)
                raise OSError("disk full")
            return real(path, text, *args, **kwargs)

        with mock.patch.object(Path, "write_text", torn):
            self.client.post(self.url(), headers=HOST)
        self.assertEqual(self.check()["verdict"], "PASS")
        self.assertEqual(json.loads(Path(self.commands[-1][1][0]).read_text()),
                         {**unnamed(json.loads(self.export().data)), "format": schema.FORMER})


    def test_a_check_never_shares_a_folder_with_one_a_restart_left_behind(self):
        """The child of a killed server lives on and goes on writing."""
        self.check()
        self.check()
        first, second = (args[args.index("--out") + 1] for _module, args in self.commands)
        self.assertNotEqual(first, second)
        left = Path(second).parent / "qa.build.left"
        left.mkdir()
        self.check()
        self.assertFalse(left.exists())
        self.assertEqual(list(Path(second).parent.glob("qa?*")), [])


class TogetherTests(Gate):
    def test_two_answers_given_at_once_are_both_kept(self):
        self.found = [finding(), finding(start=8, end=9)]
        folder = self.scenes / f"{SCENE}.quality" / "all" / self.check()["motionSha256"]
        real, first, reads = rig_qa_verdict.load_review, threading.Event(), []

        def slow(path, sha):
            read = real(path, sha)
            if threading.current_thread().name == "first":
                reads.append(path)
            if threading.current_thread().name == "first" and len(reads) == 2:   # the read it writes back
                first.set()
                time.sleep(.3)          # the second answer arrives meanwhile
            return read

        def answer(span):
            quality_review.decide(folder, [{"id": f"swap:P1:{span}", "decision": "dismissed", "reason": "x" * 20}])

        with mock.patch.object(rig_qa_verdict, "load_review", slow):
            one = threading.Thread(target=answer, args=("2-4",), name="first")
            one.start()
            first.wait(5)
            answer("8-9")
            one.join()
        self.assertEqual(self.client.get(self.url(), headers=HOST).json["open"], 0)

    def test_a_passing_export_is_never_unchecked_while_it_is_checked_again(self):
        self.check()
        target = motion_docs.scene_motion(SCENE)
        seen, askers, real = [], [], shutil.rmtree

        def ask():
            seen.append(quality.state(target, version=run_files.MOTION_VERSION)["verdict"])

        def watched(path, *args, **kwargs):
            real(path, *args, **kwargs)
            if Path(path).name in ("qa", "qa.old"):         # between the old report and the new
                askers.append(threading.Thread(target=ask))
                askers[-1].start()
                askers[-1].join(.5)

        with mock.patch.object(quality.shutil, "rmtree", watched):
            self.check()
        for thread in askers:
            thread.join(5)
        self.assertEqual(set(seen), {"PASS"})


def listed_after_reading(test):
    """GET /api/scenes once its verdicts are read: they are worked out on a thread of their own,
    stepped by hand here, and kept beside the list's other words."""
    summaries = Summaries(products_api.HOST, start=False)
    for patch in (mock.patch.object(products_api.products, "summaries", summaries),
                  mock.patch.object(Summaries, "_draw_pictures")):
        patch.start()
        test.addCleanup(patch.stop)
    test.client.get("/api/scenes", headers=HOST)
    while summaries.thread.step():
        pass
    return test.client.get("/api/scenes", headers=HOST).json["scenes"]


class RestartTests(Gate):
    def listed(self):
        return {s["id"]: s for s in self.get("scenes").json["scenes"]}[SCENE]

    def test_the_scene_list_builds_no_document_after_a_restart(self):
        self.check()
        listed_after_reading(self)
        quality._hashes.clear()             # what a new process remembers
        products_api.products.summaries.kept.clear()
        with mock.patch.object(quality.service, "export_document", side_effect=AssertionError("built")) as built:
            self.assertEqual(self.listed()["verdict"], "PASS")
        built.assert_not_called()

    def test_changed_data_is_not_taken_from_what_was_kept(self):
        self.check()
        self.assertEqual({s["id"]: s for s in listed_after_reading(self)}[SCENE]["verdict"], "PASS")
        quality._hashes.clear()
        path = self.jobs / "alpha" / "rig.json"
        data = json.loads(path.read_text())
        data["frames"][3]["joints"]["neck"]["x"] += 9
        path.write_text(json.dumps(data))
        self.touch(path)
        self.assertEqual({s["id"]: s for s in listed_after_reading(self)}[SCENE]["verdict"], "UNCHECKED")

    def test_scenes_only_checked_by_older_rules_cost_nothing(self):
        self.check()
        quality._hashes.clear()
        with mock.patch.object(rig_qa_verdict, "QA_VERSION", "newer rules"), \
                mock.patch.object(quality.service, "export_document", side_effect=AssertionError("built")) as built:
            self.assertEqual(self.listed()["verdict"], "UNCHECKED")
        built.assert_not_called()


class WhoDecidedTests(Gate):
    def test_only_a_person_changes_what_a_person_decided(self):
        self.found = [finding()]
        self.check()

        def answer(decision, token=None, **extra):
            entry = {"id": "swap:P1:2-4", "decision": decision, "reason": "x" * 20}
            return self.client.post(self.url("/review"), headers=HOST, json={
                "decisions": [{**entry, **({"answer": token} if token else {})}],
                "motionSha256": self.motion(), **extra})

        blind = self.client.post(self.url("/review"), headers=HOST, json={
            "decisions": [{"id": "swap:P1:2-4", "decision": "dismissed", "reason": "x" * 20}], "by": "agent"})
        self.assertEqual(blind.status_code, 400)        # an agent says which data it looked at
        self.assertIn("motionSha256", blind.json["error"])

        self.assertEqual(answer("confirmed", by="person").json["verdict"], "FAIL")
        for unnamed in ({}, {"by": "agent"}, {"by": "Person"}):
            refused = answer("dismissed", **unnamed)
            self.assertEqual(refused.status_code, 409, unnamed)
            self.assertIn("a person has decided", refused.json["error"])
        self.assertEqual(answer("dismissed", by="person").json["verdict"], "PASS")
        self.assertEqual(answer("undo").status_code, 409)                   # an agent cannot
        old = self.motion()
        token = self.client.get(self.url(), headers=HOST).json["findings"][0]["answer"]
        stale = answer("undo", token, by="person", motionSha256="0" * 64)
        self.assertEqual(stale.status_code, 409)
        self.assertIn("changed", stale.json["error"])
        self.assertEqual(answer("undo", token, by="person", motionSha256=old).json["verdict"], "FAIL")


class PruneTests(Gate):
    def reviewed(self, options=""):
        self.found = [finding()]
        sha = self.check(options)["motionSha256"]
        response = self.client.post(self.url("/review", options), headers=HOST, json={"decisions": [
            {"id": "swap:P1:2-4", "decision": "dismissed", "reason": "x" * 20}], "motionSha256": sha})
        self.assertEqual(response.status_code, 200, response.data)
        return self.scenes / f"{SCENE}.quality" / "all" / sha

    def change_data(self, by=9):
        path = self.jobs / "alpha" / "rig.json"
        data = json.loads(path.read_text())
        for joint in data["frames"][3]["joints"].values():
            joint["x"] += by
        path.write_text(json.dumps(data))
        self.touch(path)

    def draw(self):
        self.assertEqual(self.client.post(f"/api/scenes/{SCENE}/motion/film", headers=HOST).status_code, 202)

    def made(self, store=None):
        """{folder: what is in it} for the reports and films of a store."""
        store = store or self.scenes / f"{SCENE}.quality" / "all"
        return {folder.name: (folder / "qa" / "report.json", folder / "film.mp4")
                for folder in store.iterdir() if folder.is_dir()}

    def there(self, pairs):
        return [path for pair in pairs for path in pair if path.is_file()]

    def test_each_export_keeps_what_it_has_and_what_it_had_before(self):
        seen = []
        for by in (0, 9, 9):
            self.change_data(by)
            self.check()
            self.draw()
            seen.append(self.motion())
        store = self.scenes / f"{SCENE}.quality" / "all"
        self.assertFalse((store / seen[0]).exists())
        self.assertEqual(len(self.there(self.made().values())), 4)

    def test_reasons_somebody_typed_are_never_thrown_away(self):
        folder = self.reviewed()
        for by in (9, 9):
            self.change_data(by)
            self.check()
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["review.json"])

    def test_the_earlier_film_is_shown_until_the_new_one_is_finished(self):
        folder = self.reviewed()
        self.draw()
        for by in (9, 9):
            self.change_data(by)
            self.check()
        self.assertEqual((folder / "film.mp4").read_bytes(), b"film")
        self.draw()
        self.assertTrue((folder / "film.mp4").is_file())      # the one before
        self.change_data()
        self.draw()
        self.assertFalse((folder / "film.mp4").exists())

    def test_new_code_or_a_torn_index_takes_nothing_of_another_export_option(self):
        self.check("?smooth=0")
        store = self.scenes / f"{SCENE}.quality" / "all"
        other = self.made()
        (store / "index.json").write_text("{torn")
        with mock.patch.object(quality, "_motion_code", lambda: "newer"), mock.patch.dict(quality._hashes, clear=True):
            self.check()
            self.draw()
        self.assertEqual(len(self.there(other.values())), 1)
        self.assertEqual(self.client.get(self.url(options="?smooth=0"), headers=HOST).json["verdict"], "PASS")

    def test_a_queued_run_with_an_old_member_list_takes_nothing_of_the_scene(self):
        from tools import motion as cli
        self.check()
        self.draw()
        mine = self.made()
        target = cli.quality_target(SCENE)
        old = {**target, "members": target["members"][:1]}
        for by in (0, 9, 9):
            self.change_data(by)
            quality_run.run_check(old, version=run_files.MOTION_VERSION)
            quality_film.run_film(old, version=run_files.MOTION_VERSION)
        self.assertEqual(len(self.there(mine.values())), 2)

    def test_a_check_of_the_camera_alone_leaves_the_report_of_the_video(self):
        from tools import motion as cli
        self.solve()
        target = cli.quality_target(SCENE)
        quality_run.run_check(target, version=run_files.MOTION_VERSION)
        full = self.made()
        quality_run.run_check({**target, "members": []}, version=run_files.MOTION_VERSION)
        self.assertEqual(len(self.there(full.values())), 1)

    def test_data_that_goes_back_to_an_earlier_state_is_made_again_once(self):
        self.check()
        first, path = self.motion(), self.jobs / "alpha" / "rig.json"
        before = path.read_text()
        for by in (9, 9):
            self.change_data(by)
            self.check()
        path.write_text(before)
        self.touch(path)
        self.touch(path)
        self.assertEqual(self.motion(), first)
        self.assertEqual(self.check()["verdict"], "PASS")
        ran = len(self.commands)
        for _again in range(3):
            self.assertEqual(self.client.get(self.url(), headers=HOST).json["verdict"], "PASS")
        self.assertEqual(len(self.commands), ran)

    def test_a_folder_being_drawn_or_checked_is_held_until_the_child_ends(self):
        store, seen, child = self.scenes / f"{SCENE}.quality" / "all", [], self.child

        def watched(module, args, *rest, **more):
            folder = Path(args[0]).parent
            done = store / ("f" * 64)
            done.mkdir(exist_ok=True)
            quality_store.sweep(done, json.loads((folder / "made.json").read_text())[0], "film")
            seen.append(((folder / "motion.json").is_file(), len(quality_store.held())))
            return child(module, args, *rest, **more)

        with mock.patch.object(quality_run, "run_child", watched):
            self.check()
            self.draw()
        self.assertEqual(seen, [(True, 1), (True, 1)])
        self.assertEqual(quality_store.held(), ())

    def test_a_list_that_still_names_a_removed_film_serves_the_one_there_is(self):
        self.check()
        self.draw()
        [film] = (self.scenes / f"{SCENE}.quality" / "all").glob("*/film.mp4")
        summaries = Summaries(products_api.HOST, start=False)
        entry = {"kind": "scene", "id": SCENE}
        with mock.patch.object(summaries, "_stored", lambda _entry: {"film": {"sha": "f" * 64}, "sha": None}):
            self.assertEqual(summaries.film(entry), film)


class LabelTests(Gate):
    def test_unchecked_is_labelled(self):
        verdict, name = self.verdict_of(self.export())
        self.assertEqual(verdict, "UNCHECKED")
        self.assertIn("-motion-unchecked.json", name)

    def test_fail_stays_possible_but_labelled(self):
        self.found = [finding("root_jump", "high")]
        self.assertEqual(self.check()["verdict"], "FAIL")
        response = self.export("format=moho")
        self.assertEqual(response.headers["X-Quality-Label"], "not-passed")
        self.assertIn("-motion-not-passed.moho", unquote(response.headers["Content-Disposition"]))

    def test_only_a_pass_keeps_the_plain_name(self):
        self.check()
        verdict, name = self.verdict_of(self.export())
        self.assertEqual(verdict, "PASS")
        self.assertNotIn("chua", name)

    def test_a_zip_carries_quality_json(self):
        archive = self.root / "a.zip"
        with zipfile.ZipFile(archive, "w") as packed:
            packed.writestr("a.txt", "a")
        found = {"verdict": "FAIL", "label": "not passed", "motionSha256": "f" * 64}
        with zipfile.ZipFile(quality.with_summary(archive, found)) as packed:
            self.assertEqual(json.loads(packed.read("quality.json"))["label"], "not passed")
            self.assertEqual(packed.read("a.txt"), b"a")
        with zipfile.ZipFile(BytesIO(archive.read_bytes())) as original:
            self.assertEqual(original.namelist(), ["a.txt"])

    def test_the_old_moho_download_says_it_too(self):
        (self.jobs / "alpha" / "skeleton.moho").write_bytes(b"measured")
        response = self.get("videos/alpha/moho?bones=measured")
        self.assertEqual(response.status_code, 200, response.data[:200])
        self.assertEqual(response.headers["X-Quality-Verdict"], "UNCHECKED")
        self.assertIn("unchecked.moho", response.headers["Content-Disposition"])


class ReviewTests(Gate):
    def setUp(self):
        super().setUp()
        self.found = [finding(), finding(start=8, end=9)]
        self.assertEqual(self.check()["verdict"], "LOOK")

    def answer(self, key, decision):
        return self.review({"id": key, "decision": decision, "reason": "seen every frame of it"})

    def test_false_alarms_dismissed_one_by_one_give_a_pass(self):
        self.assertEqual(self.answer("swap:P1:2-4", "dismissed").json["verdict"], "LOOK")
        view = self.answer("swap:P1:8-9", "dismissed").json
        self.assertEqual((view["verdict"], view["open"]), ("PASS", 0))
        self.assertEqual(self.verdict_of(self.export())[0], "PASS")

    def test_a_confirmed_fault_stays_a_fault(self):
        self.answer("swap:P1:2-4", "confirmed")
        view = self.answer("swap:P1:8-9", "dismissed").json
        self.assertEqual((view["verdict"], view["confirmed"], view["sendable"]), ("FAIL", 1, False))
        self.assertEqual(self.verdict_of(self.export())[0], "FAIL")
        self.check()
        self.assertEqual(self.client.get(self.url(), headers=HOST).json["verdict"], "FAIL")

    def test_two_findings_on_the_same_frames_are_answered_one_by_one(self):
        self.found = [{**finding(), "note": "arm"}, {**finding(), "note": "leg"}]
        view = self.check()
        self.assertEqual([(f["id"], f["note"]) for f in view["findings"]],
                         [("swap:P1:2-4:arm", "arm"), ("swap:P1:2-4:leg", "leg")])
        view = self.answer("swap:P1:2-4:arm", "dismissed").json
        self.assertEqual((view["verdict"], view["open"]), ("LOOK", 1))
        self.assertEqual([f["decision"] for f in view["findings"]], ["dismissed", None])
        view = self.answer("swap:P1:2-4:leg", "confirmed").json
        self.assertEqual([f["decision"] for f in view["findings"]], ["dismissed", "confirmed"])
        self.assertEqual((view["verdict"], view["confirmed"]), ("FAIL", 1))

    def test_an_old_review_file_leaves_an_ambiguous_pair_open(self):
        self.found = [{**finding(), "note": "arm"}, {**finding(), "note": "leg"}]
        sha = self.check()["motionSha256"]
        old = {"check": "swap", "person": "P1", "start": 2, "end": 4, "decision": "dismissed", "reason": "x" * 20}
        path = self.scenes / f"{SCENE}.quality" / "all" / sha / "review.json"
        path.write_text(json.dumps({"motion_sha256": sha, "items": [old]}))
        view = self.client.get(self.url(), headers=HOST).json
        self.assertEqual((view["verdict"], view["open"]), ("LOOK", 2))
        self.assertEqual(self.answer("swap:P1:2-4:arm", "dismissed").json["open"], 1)

    def test_reasons_and_known_items_are_required(self):
        for entry in ({"id": "swap:P1:2-4", "decision": "dismissed", "reason": "ok"},
                      {"id": "swap:P1:2-4", "decision": "maybe", "reason": "x" * 20}, "swap"):
            self.assertEqual(self.review(entry).status_code, 400, entry)
        unknown = {"id": "swap:P9:2-4", "decision": "dismissed", "reason": "x" * 20}
        self.assertEqual(self.review(unknown).status_code, 409)

    def test_high_faults_and_checks_that_did_not_run_cannot_be_dismissed(self):
        self.found, self.not_run = [finding("root_jump", "high")], {"swap": "Did not run."}
        view = self.check()
        self.assertEqual([b["name"] for b in view["blockers"]], ["jumps", "swap"])
        self.assertEqual(self.answer("root_jump:P1:2-4", "dismissed").status_code, 400)
        self.assertEqual(view["findings"][0]["meaning"], "No body jumps.")


class McpTests(Gate):
    def test_the_agent_gets_the_open_items_with_pictures_and_stores_its_decision(self):
        from tools import rig_mcp_server, rig_mcp_results

        def call(path, method="GET", body=None, headers=None, raw=False):
            response = self.client.open(path, method=method, data=body, headers={**HOST, **(headers or {})})
            return response.data if raw else response.json

        self.found = [finding()]
        with mock.patch.object(rig_mcp_server, "call", call):
            first = rig_mcp_results.rig_quality(scene=SCENE)
            said = json.loads(first[0]["text"])
            self.assertEqual((said["verdict"], said["next"]), ("LOOK", "rig_quality_review"))
            self.assertEqual([c["type"] for c in first[1:]], ["image"])
            after = rig_mcp_results.rig_quality_review([{"id": said["items"][0]["id"], "decision": "confirmed",
                                                 "reason": "left and right arms traded places"}], said["motionSha256"],
                                               scene=SCENE)
        self.assertEqual(json.loads(after[0]["text"])["verdict"], "FAIL")


class RouteTests(Gate):
    def draw(self):
        self.assertEqual(self.client.post(f"/api/scenes/{SCENE}/motion/film", headers=HOST).status_code, 202)
        return self.client.get(f"/api/scenes/{SCENE}/motion/film", headers=HOST).json["motionSha256"]

    def test_an_open_page_gets_the_film_it_asked_for_or_is_told_there_is_a_newer_one(self):
        video = f"scenes/{SCENE}/motion/film/video"
        first = self.draw()
        self.solve()
        asked = self.get(f"{video}?v={first}")              # still kept: the one asked for
        self.assertEqual((asked.status_code, asked.data), (200, b"film"))
        (self.scenes / f"{SCENE}.quality" / "all" / first / quality.FILM).unlink()
        second = self.draw()
        gone = self.get(f"{video}?v={first}")
        self.assertEqual((gone.status_code, gone.json["error"]), (409, quality_api.NEWER_FILM))
        self.assertEqual(self.get(f"{video}?v={second}").status_code, 200)
        for bad in ("../..", "zz", "0" * 64):
            self.assertEqual(self.get(f"{video}?v={bad}").status_code, 409, bad)

    def test_a_check_of_the_camera_alone_leaves_the_cast_and_is_not_stale_by_it(self):
        self.check()
        store = self.scenes / f"{SCENE}.quality" / "all"
        cast = (store / "cast.json").read_bytes()
        target = {**motion_docs.scene_motion(SCENE), "members": []}
        self.solve()
        quality_run.run_check(target, version=run_files.MOTION_VERSION)
        self.assertEqual((store / "cast.json").read_bytes(), cast)
        self.assertNotIn("--cast", self.commands[-1][1])

    def test_pictures_are_served_by_name_only(self):
        self.check()
        self.assertEqual(self.get(f"scenes/{SCENE}/motion/quality/sheet_01.jpg").data, b"jpeg")
        for name in ("report.json", "sheet_1.jpg", "..%2Freport.json", "strip_01.jpg"):
            self.assertEqual(self.get(f"scenes/{SCENE}/motion/quality/{name}").status_code, 404, name)
        self.assertEqual(self.get(f"scenes/{'b' * 32}/motion/quality").status_code, 404)

    def test_the_film_belongs_to_the_data_it_was_made_from(self):
        film = f"/api/scenes/{SCENE}/motion/film"
        self.assertFalse(self.client.get(film, headers=HOST).json["ready"])
        self.assertEqual(self.client.post(film, headers=HOST).status_code, 202)
        self.assertTrue(self.client.get(film, headers=HOST).json["ready"])
        self.assertEqual(self.get(f"scenes/{SCENE}/motion/film/video").data, b"film")
        self.solve()
        self.assertFalse(self.client.get(film, headers=HOST).json["ready"])
        self.assertEqual(self.get(f"scenes/{SCENE}/motion/film/video").status_code, 404)

    def test_the_scene_list_carries_the_verdict_and_marks_older_copies(self):
        newer = json.loads((self.scenes / f"{SCENE}.json").read_text())
        newer.update(id="c" * 32, createdAt=10)
        (self.scenes / f"{'c' * 32}.json").write_text(json.dumps(newer))
        self.check()
        listed = listed_after_reading(self)
        self.assertEqual([(s["id"][0], s["older"], s["verdict"]) for s in listed],
                         [("c", False, "UNCHECKED"), ("a", True, "PASS")])


if __name__ == "__main__":
    unittest.main()
