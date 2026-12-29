"""The list of products: one entry a clip, its picture and state, the bin, names,
and the addresses a browsing AI follows (clip2rig/outputs)."""

import json
import re
import time
import unittest
from html.parser import HTMLParser
from unittest import mock

import cv2
import numpy as np

import server
from clip2rig.web import (
    webapp, job_records, job_line, run_files, motion_docs, check_runs, quality_api, products_api,
)
from clip2rig import scenes as scene_store
from clip2rig.interchange import quality, service, quality_film
from clip2rig.outputs import page, pictures, summary, words
from clip2rig.outputs.catalog import Catalog
from clip2rig.outputs.summary import Summaries
from tests import code_reached
from tests.test_interchange_api import HOST, MEDIA, SCENE
from tests.test_quality_scope import Scoped, finding

OLD = "b" * 32
# The fixture scene has two members and no cast somebody sent.
CHOSEN = " · checked 2 people you chose"


class Links(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.hrefs, self.tags, self.sources = [], [], []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.tags.append(tag)
        if tag == "a":
            self.hrefs.append(attrs["href"])
        if "src" in attrs:
            self.sources.append(attrs["src"])


class Outputs(Scoped):
    def setUp(self):
        super().setUp()
        for job_id in ("alpha", "beta"):
            self.video(job_id)
            (self.jobs / job_id / "skeleton.moho").write_text("x")
            job_records.jobs[job_id]["createdAt"] = 100.
        summaries, catalog = Summaries(products_api.HOST, start=False), Catalog(products_api.HOST)
        for patch in (mock.patch.object(products_api.products, "summaries", summaries),
                      mock.patch.object(products_api.products, "catalog", catalog)):
            patch.start()
            self.addCleanup(patch.stop)
        self.summaries = summaries

    def video(self, job_id, seed=0):
        """A clip of its own for every seed; the same seed is the same upload."""
        folder = self.jobs / job_id
        folder.mkdir(exist_ok=True)
        writer = cv2.VideoWriter(str(folder / "clip.avi"), cv2.VideoWriter_fourcc(*"MJPG"), MEDIA["fps"],
                                 (MEDIA["width"], MEDIA["height"]))
        noise = np.random.default_rng(seed).integers(0, 255, (MEDIA["height"] // 40, MEDIA["width"] // 40, 3), np.uint8)
        picture = cv2.resize(noise, (MEDIA["width"], MEDIA["height"]), interpolation=cv2.INTER_NEAREST)
        for _ in range(MEDIA["frameCount"]):
            writer.write(picture)
        writer.release()
        (folder / "clip.avi").rename(folder / "preview.mp4")

    def stored(self, job_id, seed=9, tracked=True, **fields):
        """A job on disk only, as after a restart."""
        self.video(job_id, seed)
        folder = self.jobs / job_id
        if tracked:
            (folder / "rig.json").write_text((self.jobs / "alpha" / "rig.json").read_text())
            (folder / "skeleton.moho").write_text("x")
        (folder / "meta.json").write_text(json.dumps({"id": job_id, "name": f"{job_id}.mp4", "media": MEDIA,
                                                      "createdAt": 50., **fields}))

    def scene(self, scene_id, name, created, jobs):
        (self.scenes / f"{scene_id}.json").write_text(json.dumps({
            "id": scene_id, "name": name, "createdAt": created,
            "members": [{"id": f"P{n}", "job": job, "label": job} for n, job in enumerate(jobs, 1)]}))

    def settle(self):
        while self.summaries.thread.step():
            pass

    def listed(self, view="list"):
        found = self.get(f"outputs?view={view}")
        self.assertEqual(found.status_code, 200, found.data[:300])
        return found.json["products"]

    def send(self, method, path, by="user", **body):
        return self.client.open("/api/outputs/" + path, method=method, headers=HOST,
                                json={**({"by": by} if by else {}), **body})


class Listing(Outputs):
    def test_a_clip_is_one_product_with_its_people_inside_and_older_versions_behind(self):
        self.scene(OLD, "Söder", 10, ["alpha"])
        self.scene(SCENE, "Zoë & Björn", 20, ["alpha", "beta"])
        self.stored("solo", seed=5)
        self.video("copy", seed=0)      # the same upload, never run, in no scene
        (self.jobs / "copy" / "meta.json").write_text(json.dumps({"name": "copy", "media": MEDIA, "createdAt": 300.}))
        found = self.listed()
        self.assertEqual([(p["kind"], p["name"]) for p in found], [("video", "solo.mp4"), ("scene", "Zoë & Björn")])
        scene = found[1]
        self.assertEqual([p["url"] for p in scene["people"]], ["/?video=alpha", "/?video=beta"])
        self.assertEqual(scene["url"], f"/?scene={SCENE}")
        self.assertEqual([v["name"] for v in scene["versions"]], ["Söder", "copy"])

    def test_states_are_told_in_words(self):
        entry = lambda **job: {"kind": "scene", "members": [  # noqa: E731
            {"id": "P1", "job": {"status": "complete", "progress": 1, "error": None}},
            {"id": "P2", "job": {"status": "complete", "progress": 1, "error": None, **job}}]}
        self.assertEqual(words.state(entry())["text"], "Done")
        self.assertEqual(words.state(entry(status="running", progress=.4))["text"], "Processing 40 %")
        self.assertEqual(words.state(entry(status="running", progress=0, place=3))["text"], "Waiting · place 3")
        self.assertEqual(words.state(entry(status="ready", error="Out of memory."))["text"], "Failed: P2: Out of memory.")
        self.assertEqual(words.state(entry(status="ready"))["code"], "ready")
        self.assertEqual(words.state(entry(), {"progress": .25})["text"], "Solving the camera 25 %")

    def test_a_running_job_shows_its_progress_and_keeps_the_last_result(self):
        self.listed()
        self.settle()
        before = self.listed()[0]
        job_records.jobs["beta"].update(status="running", progress=.4)
        self.listed()
        self.settle()
        now = self.listed()[0]
        self.assertEqual(now["state"]["text"], "Processing 40 %")
        self.assertEqual(now["pictures"], before["pictures"])

    def test_quality_counts_the_places_and_says_when_a_result_is_old(self):
        self.found = [finding("limb_jump"), finding("flicker_on"), finding("cast", "low")]
        self.check()
        self.listed()
        self.settle()
        self.assertEqual(self.listed()[0]["quality"]["text"], "Needs a look, 2 places" + CHOSEN)
        rig = self.jobs / "alpha" / "rig.json"
        data = json.loads(rig.read_text())
        for joint in data["frames"][3]["joints"].values():
            joint["x"] += 9
        rig.write_text(json.dumps(data))
        self.touch(rig)
        waiting = self.listed()[0]
        self.assertTrue(waiting["updating"], "what is known is of older data")
        self.assertEqual((waiting["quality"]["verdict"], waiting["quality"]["text"]), ("UNCHECKED", "Reading again"))
        self.settle()
        told = self.listed()[0]
        self.assertFalse(told["updating"])
        self.assertEqual((told["quality"]["verdict"], told["quality"]["stale"]), ("UNCHECKED", "LOOK"))
        self.assertEqual((told["quality"]["state"], told["quality"]["mark"]), ("outdated", "Not checked again"))
        self.assertEqual(told["quality"]["text"], "Not checked again · earlier result: Needs a look (out of date)")

    def test_a_check_is_only_called_waiting_when_it_is_queued(self):
        self.assertEqual(self.listed()[0]["quality"]["text"], "Reading again", "nobody has read it yet")
        self.settle()
        queued = {"state": "running", "progress": 0, "waiting": True, "error": None}
        with mock.patch.object(check_runs.checks, "status", return_value=queued):
            self.assertEqual(self.listed()[0]["quality"]["text"], "Waiting to be checked")
        self.assertEqual(self.listed()[0]["quality"]["text"], "Not checked")

    def test_a_verdict_over_chosen_people_says_so(self):
        found = {"verdict": "PASS", "unchecked": None, "findings": [], "blockers": [], "chosen": 2}
        told = words.quality(found, 24.)
        self.assertEqual((told["mark"], told["text"]), ("Passed", "Passed · checked 2 people you chose"))
        self.assertEqual(words.quality({**found, "chosen": None}, 24.)["text"], "Passed")

    def test_every_state_of_a_check_has_one_wording(self):
        def job(state="idle", waiting=False, error=None):
            return {"state": state, "waiting": waiting, "progress": .4, "error": error}

        old = " · earlier result: Passed (out of date)"
        for given, state, mark, text in (
                (("PASS", 0, None, job()), "checked", "Passed", "Passed"),
                (("LOOK", 2, None, job("running", True)), "checked", "Needs a look, 2 places", "Needs a look, 2 places"),
                (("PASS", 0, None, job("running")), "checking", "Checking 40 %", "Checking 40 %"),
                (("UNCHECKED", 0, None, job("running", True)), "waiting", "Waiting to be checked", "Waiting to be checked"),
                (("UNCHECKED", 0, "Passed", job("running", True)), "waiting", "Waiting to be checked again",
                 "Waiting to be checked again" + old),
                (("UNCHECKED", 0, "Passed", job("running")), "checking", "Checking again 40 %", "Checking again 40 %" + old),
                (("UNCHECKED", 0, "Passed", job()), "outdated", "Not checked again", "Not checked again" + old),
                (("UNCHECKED", 0, None, job()), "unchecked", "Not checked", "Not checked"),
                (("UNCHECKED", 0, None, job("error", error="Out of space.")), "failed", "Could not check",
                 "Could not check: Out of space.")):
            with self.subTest(given=given):
                self.assertEqual(words.status(*given), {"state": state, "mark": mark, "text": text})

    def test_a_failed_condition_is_told_as_its_fault(self):
        found = {"verdict": "FAIL", "unchecked": None, "findings": [], "blockers": [
            {"status": "FAIL", "rule": "Everyone is in the picture.", "fault": "Someone is missing.", "detail": "1 place"}]}
        self.assertEqual(words.quality(found, 24.)["blockers"], ["Someone is missing. 1 place"])

    def test_frames_named_in_a_note_are_left_out_with_their_word(self):
        item = {"decision": None, "severity": "medium", "meaning": "Off.", "person": "P1", "start": 2, "end": 4,
                "note": "2 other people remain. Seen at film frames 3-5, 9-10"}
        [told] = words.places({"findings": [item]}, 10)
        self.assertEqual(told["note"], "2 other people remain.")

    def test_a_place_a_person_confirmed_before_is_serious_and_sorted_first(self):
        def part(start, **more):
            return {"start": start, "end": start, "person": "P1", "decision": None, **more}

        def said(by, decision="confirmed"):
            return {"earlier": {"decision": decision, "by": by}}

        item = {"severity": "medium", "meaning": "Off.", **part(1), "ranges": [
            part(1), part(3, **said("agent")), part(5, **said("person", "dismissed")), part(7, **said("person"))]}
        told = words.places({"findings": [item]}, 10)
        self.assertEqual([(p["from"], p["serious"], p["confirmed"]) for p in told],
                         [(8, True, True), (2, False, False), (4, False, False), (6, False, False)])

    def test_a_dismissed_place_is_not_counted_and_a_serious_one_fails(self):
        found = {"verdict": "FAIL", "unchecked": None, "findings": [
            {"start": 0, "end": 23, "person": "P1", "severity": "high", "fault": "Sai.", "meaning": "", "decision": None},
            {"start": 5, "end": 6, "person": "?", "severity": "medium", "fault": "Doubt.", "meaning": "", "decision": None,
             "ranges": [{"start": 5, "end": 5, "person": "P2", "decision": "dismissed"},
                        {"start": 6, "end": 6, "person": "P2", "decision": None}]}]}
        told = words.quality(found, 24.)
        self.assertEqual((told["text"], len(told["places"])), ("Not passed, 1 place", 2))
        self.assertEqual((told["places"][0]["from"], told["places"][0]["to"], told["places"][0]["toTime"]), (1, 24, "0:00.9"))

    def test_without_a_camera_the_rig_is_judged_by_itself(self):
        self.check()
        self.listed()
        self.settle()
        found = self.listed()[0]
        self.assertEqual((found["camera"], found["quality"]["text"]), (False, "Passed" + CHOSEN))

    def test_an_answered_list_reads_no_rig_and_no_report(self):
        self.check()
        self.listed()
        self.settle()
        with mock.patch.object(quality, "state", side_effect=AssertionError), \
                mock.patch.object(pictures, "make", side_effect=AssertionError):
            found = self.listed()[0]
            self.settle()
        self.assertFalse(found["updating"])

    def test_a_restarted_server_knows_what_was_read_before(self):
        self.listed()
        self.settle()
        again = Summaries(products_api.HOST, start=False)
        with mock.patch.object(products_api.products, "summaries", again):
            self.assertIsNotNone(self.listed()[0]["pictures"])

    def test_a_result_that_cannot_be_read_does_not_break_the_list_or_loop(self):
        self.listed()
        with mock.patch.object(quality, "state", side_effect=RuntimeError("damaged")), self.assertLogs(summary.log):
            self.settle()
        found = self.listed()[0]
        self.assertFalse(found["updating"])
        self.assertEqual(found["quality"]["text"], "Could not read the result")

    def test_an_old_pass_does_not_outlive_data_that_cannot_be_read(self):
        self.check()
        self.listed()
        self.settle()
        self.assertEqual(self.listed()[0]["quality"]["verdict"], "PASS")
        self.touch(self.jobs / "alpha" / "rig.json")
        self.listed()
        with mock.patch.object(quality, "state", side_effect=RuntimeError("damaged")), self.assertLogs(summary.log):
            self.settle()
        self.assertEqual(self.listed()[0]["quality"]["verdict"], "UNCHECKED")

    def test_a_new_check_hides_the_old_pass_until_it_is_read(self):
        self.check()
        self.listed()
        self.settle()
        self.assertEqual(self.listed()[0]["quality"]["text"], "Passed" + CHOSEN)
        self.found = [finding("limb_jump")]
        self.check()
        told = self.listed()[0]
        self.assertEqual((told["updating"], told["quality"]["verdict"], told["quality"]["text"]),
                         (True, "UNCHECKED", "Reading again"))
        self.settle()
        self.assertEqual(self.listed()[0]["quality"]["text"], "Needs a look, 1 place" + CHOSEN)

    def test_only_code_that_can_change_a_summary_has_it_read_again(self):
        self.listed()
        self.settle()
        exporter = mock.patch.object(service.camera_service, "exporter_version", return_value="another")
        document = mock.patch.object(service, "document_version", return_value="another")
        for code, again in ((exporter, False), (document, True)):
            with code, mock.patch.object(products_api.products, "summaries", Summaries(products_api.HOST, start=False)):
                self.assertEqual(self.listed()[0]["updating"], again)

    def test_the_code_that_makes_and_hashes_the_document_is_all_in_its_version(self):
        reached = code_reached.files(quality.current, service.export_document)
        for name in ("clip2rig/interchange/quality.py", "demo/export_moho.py", "clip2rig/tracking/mask_pose.py"):
            self.assertIn(name, reached)
        self.assertEqual(self.outside(reached, service.DOCUMENT_CODE + quality.MOTION_CODE), [])

    def test_the_code_that_makes_the_verdict_is_all_in_the_signature(self):
        reached = code_reached.files(quality.state, quality.view, words.quality)
        covered = service.DOCUMENT_CODE + quality.MOTION_CODE + summary.WORDS_CODE
        self.assertIn("tools/rig_qa_verdict.py", reached)
        self.assertEqual(self.outside(reached, covered), [])

    @staticmethod
    def outside(files, covered):
        return sorted(file for file in files if not any(file == name or file.startswith(name + "/") for name in covered))

    def test_an_edited_verdict_is_read_again(self):
        self.listed()
        self.settle()
        with mock.patch.object(summary, "words_version", return_value="another"), \
                mock.patch.object(service, "export_document", side_effect=AssertionError("the document is the same")):
            self.assertTrue(self.listed()[0]["updating"])
            self.settle()
            self.assertFalse(self.listed()[0]["updating"])

    def test_a_disk_that_is_full_does_not_have_it_read_for_ever(self):
        self.listed()
        with mock.patch.object(summary.atomic, "write_text", side_effect=OSError("full")), self.assertLogs(summary.log):
            self.summaries.thread.step()
        self.assertFalse(self.listed()[0]["updating"])

    def test_the_same_document_from_other_code_keeps_the_pictures(self):
        self.listed()
        self.settle()
        before = self.listed()[0]
        with mock.patch.object(service, "document_version", return_value="another"), \
                mock.patch.object(pictures, "make", side_effect=AssertionError):
            during = self.listed()[0]
            self.settle()
            after = self.listed()[0]
        self.assertEqual((during["updating"], during["pictures"]), (True, before["pictures"]))
        self.assertEqual(after, before)

    def test_the_words_of_every_product_come_before_the_first_picture(self):
        self.stored("solo", seed=5)
        self.listed()
        seen = []
        with mock.patch.object(Summaries, "_draw_pictures",
                               side_effect=lambda *_: seen.append([p["updating"] for p in self.listed()])):
            self.settle()
        self.assertEqual(seen, [[False, False]] * 2)

    def test_the_newest_product_is_read_first(self):
        for number in (1, 3, 2):
            self.stored(f"clip{number}", seed=number, createdAt=1000. + number)
        read = []
        with mock.patch.object(Summaries, "_read", side_effect=lambda entry: (
                read.append(entry["id"]), summary.NOTHING)[1]):
            self.listed()
            self.settle()
        self.assertEqual(read[:3], ["clip3", "clip2", "clip1"])

    def test_a_hundred_products_are_listed_fast(self):
        for number in range(100):
            folder = self.jobs / f"job{number}"
            folder.mkdir()
            (folder / "preview.mp4").write_bytes(b"x" * (number + 1))
            (folder / "rig.json").write_text("{}")
            (folder / "skeleton.moho").write_text("x")
            (folder / "meta.json").write_text(json.dumps({"name": f"clip {number}", "media": MEDIA, "createdAt": number}))
        self.listed()
        started = time.perf_counter()
        self.assertEqual(len(self.listed()), 101)
        self.assertLess(time.perf_counter() - started, 1.)


class Pictures(Outputs):
    def test_the_poster_is_drawn_once_and_shows_the_rig(self):
        self.listed()
        self.settle()
        found = self.listed()[0]["pictures"]
        response = self.client.get(found["posterUrl"], headers=HOST)
        self.assertEqual((response.status_code, response.mimetype), (200, "image/jpeg"))
        self.assertIn("max-age=31536000", response.headers["Cache-Control"])
        shown = cv2.imdecode(np.frombuffer(response.data, np.uint8), 1)
        capture = cv2.VideoCapture(str(self.jobs / "alpha" / "preview.mp4"))
        _ok, frame = capture.read()
        plain = cv2.resize(frame, shown.shape[1::-1], interpolation=cv2.INTER_AREA)
        self.assertGreater((np.abs(shown.astype(int) - plain).max(2) > 80).sum(), 500, "the rig is drawn over the frame")
        response.close()
        stale = self.client.get(found["posterUrl"].split("?")[0], headers=HOST)
        self.assertIn("no-cache", stale.headers["Cache-Control"])
        stale.close()

    def test_the_frame_with_the_people_in_it_is_chosen(self):
        shown = np.zeros(100, bool)
        shown[60:80] = True
        person = mock.Mock(parents=[-1, 0], shown=shown, guessed=np.zeros((100, 2), bool),
                           screen=np.tile([[0., .5], [0., -.5]], (100, 1, 1)))
        scene = mock.Mock(doc={"width": 100, "height": 100, "cuts": []}, count=100, fps=10., people=[person])
        person.screen[:, :, 1] += np.linspace(0, .01, 100)[:, None]
        person.parents = [1, 0]
        best = pictures.candidates(pictures.scores(scene), 10.)
        self.assertTrue(best and all(60 <= t < 80 for t in best))

    def test_a_video_without_a_rig_still_has_a_picture(self):
        self.stored("raw", tracked=False)
        self.listed()
        self.settle()
        raw = next(p for p in self.listed() if p["id"] == "raw")
        self.assertEqual((raw["state"]["text"], raw["people"], raw["quality"]), ("No skeleton yet", [], None))
        self.assertIsNotNone(raw["pictures"])

    def test_only_the_newest_drawing_is_kept(self):
        self.listed()
        self.settle()
        with mock.patch.object(pictures, "VERSION", "other"):
            self.listed()
            self.settle()
        folder = self.jobs.parent / "outputs" / f"scene-{SCENE}"
        self.assertEqual(len([path for path in folder.iterdir() if path.is_dir()]), 1)


class Bin(Outputs):
    def test_a_removed_scene_keeps_its_files_hides_its_people_and_comes_back(self):
        before = sorted(str(path) for path in self.root.rglob("*") if path.is_file())
        self.assertEqual(self.send("DELETE", f"scene/{SCENE}").status_code, 200)
        self.assertEqual(self.listed(), [])
        self.assertEqual(self.get("scenes").json["scenes"], [])
        self.assertTrue(set(before) <= {str(path) for path in self.root.rglob("*")}, "nothing is erased")
        self.assertEqual([p["name"] for p in self.listed("removed")], ["Zoë & Björn"])
        self.assertEqual(self.send("POST", f"scene/{SCENE}/restore").status_code, 200)
        self.assertEqual([p["name"] for p in self.listed()], ["Zoë & Björn"])
        self.assertEqual(self.listed("removed"), [])

    def test_a_job_that_a_scene_uses_is_never_removed(self):
        refused = self.send("DELETE", "video/alpha")
        self.assertEqual(refused.status_code, 409)
        self.assertIn("in a scene", refused.json["error"])

    def test_a_person_shared_with_another_scene_stays_there(self):
        self.scene(OLD, "Åland", 5, ["alpha"])
        self.send("DELETE", f"scene/{SCENE}")
        found = self.listed()
        self.assertEqual([p["name"] for p in found], ["Åland"])
        self.assertEqual([p["url"] for p in found[0]["people"]], ["/?video=alpha"])
        self.assertEqual(self.get("videos/alpha").status_code, 200)

    def test_the_older_versions_of_a_clip_go_and_return_with_it_when_asked(self):
        self.scene(OLD, "Söder", 0, ["beta"])
        self.assertEqual(self.send("DELETE", f"scene/{SCENE}", clip=True).json, {"removed": 2})
        self.assertEqual(self.listed(), [])
        [gone] = self.listed("removed")
        self.assertEqual((gone["name"], [old["name"] for old in gone["versions"]]), ("Zoë & Björn", ["Söder"]))
        self.assertEqual(self.send("POST", f"scene/{SCENE}/restore", clip=True).json, {"restored": 2})
        self.assertEqual([len(p["versions"]) for p in self.listed()], [1])

    def test_a_removed_video_leaves_every_list_and_returns(self):
        self.stored("solo")
        self.assertEqual(self.send("DELETE", "video/solo").status_code, 200)
        self.assertNotIn("solo", [p["id"] for p in self.listed()])
        self.assertNotIn("solo", [p["id"] for p in self.get("products").json["products"]])
        self.send("POST", "video/solo/restore")
        self.assertIn("solo", [p["id"] for p in self.listed()])

    def test_a_copy_a_build_gave_up_is_in_the_bin_only_when_it_has_a_result(self):
        self.stored("solo")
        job_line.scene_builds.host.discard("solo")
        self.assertIn("solo", [p["id"] for p in self.listed("removed")])
        (webapp.JOBS / "solo" / "rig.json").unlink()
        self.assertNotIn("solo", [p["id"] for p in self.listed("removed")])
        self.assertNotIn("solo", [p["id"] for p in self.listed()])

    def test_only_a_person_removes_and_not_while_it_runs(self):
        for by in (None, "agent"):
            self.assertEqual(self.send("DELETE", f"scene/{SCENE}", by=by).status_code, 403)
            self.assertEqual(self.send("POST", f"scene/{SCENE}/restore", by=by).status_code, 403)
        job_records.jobs["beta"]["status"] = "running"
        self.assertEqual(self.send("DELETE", f"scene/{SCENE}").status_code, 409)
        self.assertEqual(self.send("DELETE", f"scene/{'c' * 32}").status_code, 404)

    def test_a_removed_scene_holds_nobodys_place_any_more(self):
        self.send("DELETE", f"scene/{SCENE}")
        self.assertEqual(scene_store.list_scenes(self.scenes), [])
        self.assertEqual(scene_store.broken_files(self.scenes), [])


class Names(Outputs):
    def test_a_new_name_keeps_the_check(self):
        self.stored("solo")
        target = motion_docs.job_motion("solo")
        self.assertEqual(self.send("PATCH", "video/solo", name="  Zoë walks  ").json, {"name": "Zoë walks"})
        self.assertEqual(self.send("PATCH", f"scene/{SCENE}", name="Björn 1").status_code, 200)
        self.assertEqual({p["name"] for p in self.listed()}, {"Zoë walks", "Björn 1"})
        renamed = motion_docs.job_motion("solo")
        self.assertEqual(renamed["members"], target["members"], "the label is part of what was checked")
        self.assertEqual(renamed["name"], "Zoë walks", "a download has the new name")

    def test_an_empty_or_endless_name_is_refused(self):
        for name in ("", "   ", "x" * 121, 5, None):
            self.assertEqual(self.send("PATCH", f"scene/{SCENE}", name=name).status_code, 400)


class Pages(Outputs):
    def follow(self):
        """Every page and file reached from /outputs by links alone: {address: response}."""
        seen, waiting = {}, ["/outputs"]
        while waiting:
            url = waiting.pop()
            if url in seen or url.startswith("#") or url.startswith("/?") or url == "/":
                continue
            with self.client.get(url, headers=HOST) as response:
                seen[url] = response.status_code, response.mimetype, response.data
            if response.mimetype == "text/html":
                found = Links(seen[url][2].decode())
                waiting += found.hrefs + found.sources
        return seen

    def test_a_page_answers_at_once_and_loads_itself_again_while_results_are_read(self):
        for url in ("/outputs", f"/outputs/scene/{SCENE}"):
            self.assertIn(f"url={url}?tried=1", self.client.get(url, headers=HOST).text)
            self.assertNotIn('http-equiv="refresh"', self.client.get(f"{url}?tried={page.RELOADS}", headers=HOST).text)
        self.assertIn("/outputs", Links(self.client.get("/outputs", headers=HOST).text).hrefs)
        self.settle()
        for url in ("/outputs", f"/outputs/scene/{SCENE}"):
            self.assertNotIn('http-equiv="refresh"', self.client.get(url, headers=HOST).text)

    def test_links_alone_lead_to_every_file_and_none_changes_anything(self):
        self.solve()
        self.found = [finding("limb_jump")]
        self.check()
        folder = quality.current(motion_docs.scene_motion(SCENE), version=run_files.MOTION_VERSION)[0]
        film = self.scenes / f"{SCENE}.quality" / "all" / folder / quality.FILM
        film.write_bytes(b"film")
        self.stored("solo", seed=5)
        self.listed()
        self.settle()
        with mock.patch.object(check_runs.films, "queue", side_effect=AssertionError), \
                mock.patch.object(job_line.executor, "submit", side_effect=AssertionError):
            seen = self.follow()
        broken = {url: status for url, (status, *_rest) in seen.items() if status != 200}
        self.assertEqual({url for url in broken if "camera/export" not in url and "format=json" not in url}, set(), broken)
        kinds = [mime for _status, mime, _data in seen.values()]
        self.assertIn("video/mp4", kinds)
        self.assertTrue(any(f"/api/scenes/{SCENE}/motion/export?format=moho" == url for url in seen))
        self.assertTrue(any(url.endswith("&member=P2") for url in seen))
        self.assertIn(f"/outputs/scene/{SCENE}", seen)

    def test_the_page_says_in_words_what_was_found_and_where(self):
        self.found = [finding("limb_jump")]
        self.check()
        self.listed()
        self.settle()
        page = self.client.get("/outputs", headers=HOST).data.decode()
        text = re.sub(r"<[^>]+>", " ", page)
        self.assertIn("Needs a look, 1 place", text)
        self.assertIn("P1, frames 3 to 5, 0:00.0 to 0:00.1. An arm or leg jumps suddenly.", text)
        self.assertNotIn("<script", page)

    def test_frames_in_a_note_do_not_contradict_those_of_the_entry(self):
        item = {"decision": None, "severity": "medium", "meaning": "Off.", "person": "P1", "start": 2, "end": 4,
                "note": "39% of passes could not be followed, frame 2-4, 8-9"}
        [told] = words.places({"findings": [item]}, 10)
        self.assertEqual((told["from"], told["to"], told["note"]), (3, 5, "39% of passes could not be followed"))
        [told] = words.places({"findings": [{**item, "note": "1 stretch, longest first: 2-4"}]}, 10)
        self.assertEqual(told["note"], "1 stretch, longest first")

    def test_the_headings_of_a_page_step_down_one_by_one(self):
        self.listed()
        self.settle()
        page = self.client.get(f"/outputs/scene/{SCENE}", headers=HOST).data.decode()
        self.assertEqual(sorted(set(re.findall(r"<(h\d)", page))), ["h1", "h2"])

    def test_an_older_address_of_a_film_is_not_answered_with_another(self):
        self.check()
        folder = quality.current(motion_docs.scene_motion(SCENE), version=run_files.MOTION_VERSION)[0]
        (self.scenes / f"{SCENE}.quality" / "all" / folder / quality.FILM).write_bytes(b"film")
        self.listed()
        self.settle()
        url = f"/api/outputs/scene/{SCENE}/film.mp4"
        self.assertEqual(self.client.get(f"{url}?v={folder[:12]}", headers=HOST).data, b"film")
        gone = self.client.get(f"{url}?v={'0' * 12}", headers=HOST)
        self.assertEqual((gone.status_code, gone.json["error"]), (409, quality_api.NEWER_FILM))

    def test_a_name_cannot_put_markup_on_the_page(self):
        self.send("PATCH", f"scene/{SCENE}", name="<img src=x onerror=1>")
        page = self.client.get(f"/outputs/scene/{SCENE}", headers=HOST).data.decode()
        self.assertNotIn("<img src=x", page)
        self.assertIn("&lt;img src=x", page)

    def test_an_unknown_product_is_not_found(self):
        for url in ("/outputs/video/nobody", "/api/outputs/scene/nobody", "/api/outputs/video/alpha/film.mp4"):
            self.assertEqual(self.client.get(url, headers=HOST).status_code, 404)


class Films(Outputs):
    def test_a_product_without_a_film_gets_one_when_idle_and_only_then(self):
        with mock.patch.object(check_runs.films, "queue") as queue:
            self.listed()
            self.settle()
            queue.assert_not_called()
            with mock.patch.object(check_runs.auto_checks, "enabled", True):
                self.summaries.kept.clear()
                self.listed()
                self.settle()
        self.assertEqual(queue.call_args.args[0], str(self.scenes / f"{SCENE}.quality" / "all"))

    def test_a_film_nobody_asked_for_gives_way_to_a_job(self):
        with mock.patch.object(check_runs.films, "queue") as queue, mock.patch.object(check_runs.auto_checks, "enabled", True):
            self.listed()
            self.settle()
        with mock.patch.object(quality_film, "run_film") as run:
            queue.call_args.args[1](lambda ratio, detail: None)
        stop = run.call_args.kwargs["stop"]
        self.assertFalse(stop.is_set())
        job_records.jobs["beta"].update(status="running", progress=0)
        self.assertTrue(stop.is_set())

    def test_a_film_is_not_called_current_while_the_data_is_read_again(self):
        self.check()
        self.listed()
        self.settle()
        store = self.scenes / f"{SCENE}.quality" / "all"
        report = next(store.glob("*/qa/report.json")).parents[1]
        (report / quality.FILM).write_bytes(b"film")
        with mock.patch.object(quality_film, "film_current", return_value=True):
            self.listed()
            self.settle()
            self.assertEqual(self.listed()[0]["film"]["state"], "current")
            self.touch(self.jobs / "alpha" / "rig.json")
            told = self.listed()[0]
        self.assertEqual((told["updating"], told["film"]["state"]), (True, "redraw"))

    def test_an_older_film_is_offered_and_named_as_old(self):
        older = self.scenes / f"{SCENE}.quality" / "all" / ("f" * 64) / quality.FILM
        older.parent.mkdir(parents=True)
        older.write_bytes(b"film")
        self.listed()
        self.settle()
        found = self.listed()[0]["film"]
        self.assertEqual(found["state"], "old")
        with self.client.get(found["url"], headers=HOST) as response:
            self.assertEqual(response.data, b"film")


del Scoped
if __name__ == "__main__":
    unittest.main()
