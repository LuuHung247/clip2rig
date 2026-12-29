"""Faults a review found in the route's first-use fixes (036f618)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from clip2rig import agent_queue, focus, review
from clip2rig.interchange import place
from tests.test_agent_route import JOB, MEDIA, SCENE, Case, Response
from tests.test_camera_export import read_project
from tests.test_interchange_api import SCENE as REAL_SCENE, Base as RealScene
from tests.test_interchange_moho import COUNT, bone_layers, motion
from tests.test_route_first_use import ASKS_PERSON, QUALITY, finding, judged, routes
from tools import rig_mcp_results, rig_route_state, rigctl_server

BLOCKED = [{"name": "stability", "rule": "bones do not jitter", "detail": "3 frames", "status": "FAIL", "fault": "bones jitter"}]


class NothingBlockingBeforeThePersonsEnd(Case):
    def verdict(self, **more):
        found = judged(ASKS_PERSON, verdict="FAIL", **more)
        self.serve({**routes(verdict="FAIL", opened=1), ("GET", QUALITY): found})

    def test_a_fault_the_agent_can_fix_keeps_the_scene_open(self):
        for name, more in (("blocked", {"blockers": BLOCKED}), ("confirmed fault", {"confirmed": 1})):
            with self.subTest(name):
                self.verdict(**more)
                said, code = self.run_cli("scene", SCENE)
                self.assertNotIn("agent's part done", said)
                self.assertIn("--recheck", said)
                self.assertEqual(code, 3, said)

    def test_quality_says_to_fix_the_data_and_check_again(self):
        self.verdict(blockers=BLOCKED)
        said, code = self.run_cli("quality", SCENE, "--scene")
        self.assertNotIn("agent's part done", said)
        self.assertIn(f"quality {SCENE} --scene --recheck", said)
        self.assertEqual(code, 3, said)

    def test_the_mcp_tool_says_the_same(self):
        self.verdict(blockers=BLOCKED)
        said = json.loads(rig_mcp_results.rig_quality(scene=SCENE)[0]["text"])
        self.assertNotIn("agent's part done", said.get("note", ""))
        self.assertEqual(said["next"], "rig_quality")


class SameCodeWithoutAPerson(Case):
    def test_a_fail_nobody_else_is_asked_about_is_not_the_end_either(self):
        found = judged(verdict="FAIL", blockers=BLOCKED, open=0)
        self.serve({**routes(verdict="FAIL", opened=0), ("GET", QUALITY): found})
        said, code = self.run_cli("scene", SCENE)
        self.assertEqual(code, 3, said)
        self.assertIn(f"quality {SCENE} --scene --recheck", said)
        said, code = self.run_cli("quality", SCENE, "--scene")
        self.assertEqual(code, 3, said)
        said = json.loads(rig_mcp_results.rig_quality(scene=SCENE)[0]["text"])
        self.assertEqual(said["next"], "rig_quality")


class OneUnit(Case):
    def test_a_grouped_finding_partly_a_persons_keeps_the_agents_places(self):
        places = [{"id": f"swap:P1:{a}", "start": a, "end": a + 1, "person": "P1", "decision": None,
                   **({"earlier": {"by": "person", "decision": "confirmed"}} if a < 20 else {})}
                  for a in (0, 10, 20)]
        found = judged(finding("swap:P1", ranges=places), verdict="LOOK", open=1)
        self.serve({**routes(verdict="LOOK", opened=1), ("GET", QUALITY): found})
        said, code = self.run_cli("scene", SCENE)
        self.assertNotIn("agent's part done", said)
        self.assertIn("1 quality item you (agent) can answer", said)
        self.assertEqual(code, 3, said)

    def test_one_question_is_not_said_in_the_plural(self):
        self.assertEqual(rig_route_state.for_person(1), "agent's part done, 1 question left for a person")
        self.assertEqual(rig_route_state.for_person(2), "agent's part done, 2 questions left for a person")


class Tiles(unittest.TestCase):
    """A mark drawn on a video frame, found in the tile and answered, lands on the same video pixel."""

    def round_trip(self, width, height, mark, boxes):
        image = np.zeros((height, width, 3), np.uint8)
        cv2.circle(image, mark, 6, (0, 0, 255), -1)
        picture, window, size = focus.tile(image, boxes, "t1 · frame 3")
        part = picture[:, :size[0]].astype(int)
        ys, xs = np.nonzero((part[:, :, 2] > 180) & (part[:, :, 1] < 80) & (part[:, :, 0] < 80))
        self.assertTrue(len(xs), "the mark is in the large picture")
        queue = {"tasks": [{"id": "t1", "kind": "look", "frame": 3, "candidates": [], "start": 0, "end": 9,
                            "window": window, "size": size}], "checks": []}
        answer = {"t1": {"point": [float(xs.mean()), float(ys.mean())], "size": size}}
        (anchor,), _skips, _confirmed = agent_queue.resolve(queue, answer, width, height)
        for read, true in zip(anchor["points"][0], mark):
            self.assertLess(abs(read - true), window[2] + 1.5)

    def test_landscape(self):
        self.round_trip(1920, 1080, (1210, 640), [[1100, 500, 1300, 800]])

    def test_portrait(self):
        self.round_trip(720, 1280, (400, 900), [[300, 700, 500, 1100]])

    def test_a_crop_against_the_edge_of_the_frame(self):
        self.round_trip(1920, 1080, (1895, 1050), [[1820, 900, 1920, 1080]])

    def test_a_point_that_does_not_name_its_picture_is_refused(self):
        queue = {"tasks": [{"id": "t1", "kind": "look", "frame": 3, "candidates": [], "start": 0, "end": 9,
                            "window": [0., 0., 2.25], "size": [853, 480]}], "checks": []}
        for answer in ([240, 135], {"point": [240, 135], "size": [480, 270]}, {"point": [240, 135]}):
            with self.subTest(str(answer)), self.assertRaisesRegex(ValueError, "853"):
                agent_queue.resolve(queue, {"t1": answer}, 1920, 1080)


class Sheets(unittest.TestCase):
    def test_no_sheet_needs_shrinking_and_each_tile_is_on_one(self):
        tiles = [np.zeros((480, w, 3), np.uint8) for w in (600, 1520, 1093, 510, 510, 510) * 6]
        sheets, places = focus.sheets(tiles)
        self.assertGreater(len(sheets), 1)
        for picture in sheets:
            self.assertLessEqual(max(picture.shape[:2]), 1568)
            self.assertLessEqual(picture.shape[0] * picture.shape[1], 1_150_000)
        for tile, (n, x, y) in zip(tiles, places):
            self.assertLessEqual(x + tile.shape[1], sheets[n].shape[1])
            self.assertLessEqual(y + tile.shape[0], sheets[n].shape[0])
        self.assertEqual(len(places), len(tiles))


class Labels(unittest.TestCase):
    def test_a_label_wider_than_a_narrow_picture_goes_on_to_the_next_line(self):
        text = "t1 · frame 342 (11.4 s), 4.3 s missing, rig on the right person?"
        lines = focus.wrapped(text, 18, 270)
        self.assertGreater(len(lines), 1)
        self.assertEqual(" ".join(lines), text)
        self.assertTrue(all(focus.text_width(line, 18) <= 270 for line in lines))


class EverySheet(Case):
    """A review of several sheets: every caller saves all of them, each once."""

    def sheets(self, path):
        def asked(request, *_a, **_k):
            number = int(parse_qs(urlsplit(request.full_url).query).get("sheet", ["1"])[0])
            if "review.jpg" in request.full_url:
                found = Response(f"sheet {number}".encode())
                found.headers = {"X-Sheets": "3", "X-Sheet-Size": "1500x700"}
                return found
            return Response(json.dumps(path).encode())
        self.asked = mock.patch.object(rigctl_server, "urlopen", asked)
        self.asked.start()
        self.addCleanup(self.asked.stop)

    def saved(self, said):
        paths = [Path(line.split("picture: ")[1].split(" (")[0]) for line in said.splitlines() if line.startswith("picture: ")]
        self.assertEqual([p.read_bytes().decode() for p in paths], ["sheet 1", "sheet 2", "sheet 3"], said)
        return paths

    def test_review(self):
        self.sheets({"media": MEDIA, "status": "complete"})
        said, code = self.run_cli("review", JOB, "1,2,3")
        self.assertEqual(code, 0, said)
        self.saved(said)

    def test_triage(self):
        task = {"start": 0, "end": 9, "reason": "r", "action": "a", "sample_frames": [1, 2, 3]}
        report = {"fps": 24, "review_queue": {"tasks": [task], "identity_checks": [], "total": 1}}
        self.sheets(report)
        said, code = self.run_cli("triage", JOB)
        self.assertEqual(code, 0, said)
        paths = self.saved(said)
        said, code = self.run_cli("triage", JOB, "--json")
        self.assertEqual(json.loads(said[said.index("{"):said.rindex("}") + 1])["evidence_images"],
                         [str(p) for p in paths])


class OnlyTheSheetAsked(unittest.TestCase):
    def test_a_sheet_reads_only_its_own_frames(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "rig.json").write_text(json.dumps(motion(fixed=False)))
            read = []

            def frame(_capture, index):
                read.append(index)
                return np.zeros((1080, 1920, 3), np.uint8)

            frames = list(range(COUNT))
            with mock.patch.object(review, "read_frame", frame):
                _first, count = review.review_sheet(folder, frames)
                on_first = list(read)
                seen = []
                for number in range(1, count + 1):
                    read.clear()
                    picture, _count = review.review_sheet(folder, frames, number=number)
                    self.assertLessEqual(picture.shape[0] * picture.shape[1], 1_150_000)
                    seen += read
            with self.assertRaises(ValueError):
                review.review_sheet(folder, [], number=1)
        self.assertGreater(count, 1)
        self.assertLess(len(on_first), len(frames))
        self.assertEqual(seen, frames)


class Readable(unittest.TestCase):
    def test_a_number_and_its_unit_stay_on_one_line(self):
        text = "t1 · frame 342 (11.4 s), 4.3 s missing"
        for width in range(90, 420, 10):
            lines = focus.wrapped(text, 18, width)
            self.assertEqual(" ".join(lines), text)
            self.assertFalse([line for line in lines if line.startswith("s")], lines)

    def test_a_box_number_is_not_under_the_label(self):
        image = np.zeros((1280, 720, 3), np.uint8)
        boxes = [{"index": 1, "box": [200, 30, 520, 1250]}]
        label = "c1 · frame 342 (11.4 s), 4.3 s missing, rig on the right person?"
        picture, _window, size = focus.tile(image, [boxes[0]["box"]], label, draw=agent_queue.draw_boxes(boxes))
        plain, _window, _size = focus.tile(image, [boxes[0]["box"]], label)
        bottom = focus.label_bottom(label, size[0])
        numbered = np.nonzero((picture[:, :size[0]] != plain[:, :size[0]]).any(axis=2))
        green = picture[numbered][:, 1] > 200
        inside = (numbered[1] > numbered[1].min() + 6) & (numbered[1] < numbered[1].min() + 40) & green
        self.assertTrue((numbered[0][inside] > bottom).any())
        self.assertGreater(bottom, 40)


class QueuePictures(unittest.TestCase):
    """Several sheets and the queue are kept together: an older one's sheets go, a missing one spoils it."""

    def build(self, folder, tiles):
        tasks = [{"id": f"t{n}", "kind": "pick"} for n in range(1, tiles + 1)]
        found = ({"format": agent_queue.QUEUE_FORMAT, "tasks": tasks, "checks": []},
                 [np.zeros((480, 1520, 3), np.uint8)] * tiles)
        with mock.patch.object(agent_queue, "_found", return_value=found):
            return agent_queue.build(folder, [], detector=object())

    def test_every_sheet_belongs_to_the_queue_that_is_kept(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "rig.json").write_text("{}")
            queue = self.build(folder, 3)
            self.assertEqual([(t["sheet"], t["origin"]) for t in queue["tasks"]], [(n, [0, 0]) for n in (1, 2, 3)])
            self.assertEqual(sorted(p.name for p in folder.glob("*.jpg")), ["agent-2.jpg", "agent-3.jpg", "agent.jpg"])
            self.assertEqual(agent_queue.cached(folder), queue)
            (folder / "agent-3.jpg").unlink()
            self.assertIsNone(agent_queue.cached(folder))
            self.build(folder, 1)
            self.assertEqual([p.name for p in folder.glob("*.jpg")], ["agent.jpg"])
            self.assertIsNone(agent_queue.read_sheet(folder, 2))
            self.assertTrue(agent_queue.read_sheet(folder, 1).startswith(b"\xff\xd8"))


class Resume(Case):
    def test_the_hint_after_a_timeout_keeps_what_was_not_sent(self):
        busy = judged(finding("swap:P1:0-5"), job={"state": "running", "progress": .5, "detail": "d",
                                                   "error": None, "waiting": False, "automatic": False})
        self.serve({("GET", QUALITY): busy})
        said, code = self.run_cli("quality", SCENE, "--scene", "--recheck", "--wait", "0")
        self.assertEqual(code, 4, said)
        self.assertIn(f"quality {SCENE} --scene --recheck", said)


class CoverageAsExported(RealScene):
    """The coverage figure against the frames a real Moho export of the same scene draws."""

    def test_the_figure_is_what_the_export_draws(self):
        for job_id, size, x in (("alpha", 1., 600), ("beta", .7, 1200)):
            rig = motion(size, x, fixed=False)
            for t, frame in enumerate(rig["frames"]):
                if job_id == "beta" and t < 7:
                    frame.update(available=False, **{place.HELD: True})
                if job_id == "beta" and 9 <= t < 23 or job_id == "alpha" and 2 <= t < 5:
                    frame["available"] = False
            (self.jobs / job_id / "rig.json").write_text(json.dumps(rig))
        figures = self.get(f"scenes/{REAL_SCENE}/coverage").get_json()["members"]
        project = read_project(self.saved(self.get(f"scenes/{REAL_SCENE}/motion/export?format=moho")))
        drawn = []
        for layer in bone_layers(project):
            keys = layer["layer_effects"]["visibility"]
            shown = [keys["val"][max(i for i, when in enumerate(keys["when"]) if when <= t + 1)]
                     for t in range(COUNT)]
            drawn.append(sum(shown))
        self.assertEqual([round(f["visible_ratio"] * f["frames"]) for f in figures], drawn)
        self.assertLess(drawn[1], COUNT)


if __name__ == "__main__":
    unittest.main()
