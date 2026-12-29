"""Posing a stretch: the sheet to look at, a trial without saving, and the advice about jumps."""

import io
import json
import math
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

import server
from clip2rig.web import webapp, job_records, job_line
from clip2rig import focus, jumps, posing, shown
from clip2rig.pipeline import EDGES, export_rig
from tools import rig_mcp, rigctl, rigctl_server, rig_mcp_server, rig_mcp_posing

from tests.test_corrections import COUNT, HOST, INFO, STAND, WIDTH, HEIGHT, pose, reading


def clip(count=12, **at):
    """A still figure; at: {"f5": {joint: (x, y)}} moves joints of one frame."""
    frames = [{"joints": pose(**at.get(f"f{i}", {}))} for i in range(count)]
    return {"fps": 24., "width": WIDTH, "height": HEIGHT, "bones": EDGES, "frames": frames}


def answered(data, *frames, source="review_hint"):
    for index in frames:
        for joint in data["frames"][index]["joints"].values():
            joint["source"] = source
        data["frames"][index]["reviewed"] = sorted(data["frames"][index]["joints"])
    return data


class TrunkTests(unittest.TestCase):
    def test_sizes_are_pixels_and_the_neck_is_measured_along_the_trunk(self):
        found = posing.trunk(pose(neck=(160, 61.3)))
        self.assertAlmostEqual(found["torso"], 64, delta=1)
        self.assertAlmostEqual(found["shoulders"], 40, delta=.1)
        self.assertAlmostEqual(found["hips"], 28, delta=.1)
        self.assertAlmostEqual(found["neck_above_shoulders"], (72 - 61.3) / 64, delta=.01)

    def test_the_far_side_is_said_only_when_the_body_is_turned(self):
        self.assertEqual(shown.far_side({"facing": 90}), "left")
        self.assertEqual(shown.far_side({"facing": -80}), "right")
        for frame in ({}, {"facing": 0}, {"facing": 175}):
            self.assertEqual(shown.far_side(frame), "?")


class JumpTests(unittest.TestCase):
    def test_edges_are_always_listed_with_the_untouched_step_beside(self):
        untouched = clip()
        data = answered(clip(f4={"left_front_paw": (260, 128)}, f5={"left_front_paw": (260, 128)}), 4, 5)
        found = jumps.report(data, data, untouched, [4])
        self.assertEqual(found["stretches"], [[4, 5]])
        self.assertEqual([edge["pair"] for edge in found["edges"]], [[3, 4], [5, 6]])
        worst = found["edges"][0]["joints"][0]
        self.assertEqual(worst["joint"], "left_wrist")
        self.assertGreater(worst["step"], .5)
        self.assertEqual(worst["untouched"], 0)

    def test_edges_are_listed_even_when_nothing_moves_and_the_note_says_it_is_no_pass(self):
        data = answered(clip(), 4)
        found = jumps.report(data, data, clip(), [4])
        self.assertEqual(len(found["edges"]), 2)
        self.assertEqual(found["inside"], [])
        self.assertIn("not yet a pass", jumps.text(found))

    def test_a_cut_is_not_an_edge(self):
        data = answered(clip(), 4, 5)
        data["cuts"] = [4]
        self.assertEqual([e["pair"] for e in jumps.report(data, data, clip(), [4])["edges"]], [[5, 6]])

    def test_a_jump_inside_and_a_hidden_limb_and_crossed_sides_are_named(self):
        moves = {"f5": {"right_front_paw": (60, 60)},
                 "f7": {"left_knee": (144, 172), "right_knee": (176, 172)}}
        data = answered(clip(**moves), *range(3, 9))
        data["frames"][5]["joints"]["right_front_paw"]["source"] = "review_hidden"
        found = jumps.report(data, data, clip(), list(range(3, 9)))
        self.assertIn([4, 5], [row["pair"] for row in found["inside"]])
        self.assertEqual({row["joint"] for row in found["hidden_or_guessed"] if row["step"] > 0}, {"right_wrist"})
        self.assertIn(("knees", [6, 7]), [(row["limb"], row["pair"]) for row in found["crossed"]])

    def test_only_the_ten_worst_pairs_inside(self):
        moves = {f"f{i}": {"left_front_paw": (100 + i * i, 128)} for i in range(30)}
        data = answered(clip(30, **moves), *range(1, 29))
        found = jumps.report(data, data, clip(30), [1])
        self.assertEqual(len(found["inside"]), 10)
        self.assertEqual(found["inside"][0]["pair"], [27, 28])

    def test_frames_outside_any_correction_give_no_stretch(self):
        found = jumps.report(clip(), clip(), clip(), [3])
        self.assertEqual((found["stretches"], found["edges"]), ([], []))


class UnseenAndTrunkTests(unittest.TestCase):
    def test_a_guess_and_a_path_between_guesses_count_as_corrected_and_unseen(self):
        data = clip()
        data["frames"][4]["joints"]["left_front_paw"].update(source="review_guess", status="missing")
        data["frames"][5]["joints"]["left_front_paw"]["guess"] = [200, 128]
        self.assertTrue(all(jumps.corrected(data["frames"][i]) for i in (4, 5)))
        self.assertTrue(jumps.unsighted(data, data, 5, "left_wrist"))
        self.assertFalse(jumps.unsighted(data, data, 6, "left_wrist"))

    def test_a_stretch_s_trunk_is_set_against_the_untouched_frames_beside_it(self):
        wide = {"left_hip": (181, 136), "right_hip": (139, 136), "left_shoulder": (184, 72),
                "right_shoulder": (136, 72)}
        data = answered(clip(f4=wide, f5=wide, f6=wide), 4, 5, 6)
        found = jumps.report(data, data, clip(), [5])
        row = found["trunk_against_neighbours"][0]
        self.assertEqual((row["stretch"], [side["frames"] for side in row["sides"]]), ([4, 6], [[2, 3], [7, 8]]))
        for side in row["sides"]:
            self.assertEqual(side["against"], {"torso": 0.0, "shoulders": 0.2, "hips": 0.5})
        self.assertIn("hips +50%", jumps.text(found))

    def test_a_guessed_bone_is_drawn_dashed_not_left_out(self):
        def drawn(marked):
            data = clip(1)
            if marked:
                data["frames"][0]["joints"]["left_front_paw"]["status"] = "missing"
                data["frames"][0]["drawAsGuess"] = ["left_front_paw"]
            part = np.zeros((2 * HEIGHT, 2 * WIDTH, 3), np.uint8)
            shown.skeleton(part, (0, 0, .5), data, data, 0)       # twice the size: room for dashes
            return int((part[216:236, 372:408].sum(axis=2) > 100).sum())    # lit pixels: the middle of the left forearm
        solid, dashed = drawn(False), drawn(True)
        self.assertGreater(dashed, 0)
        self.assertLess(dashed, solid)


class Served(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.job = Path(self.folder.name) / "abc"
        self.job.mkdir()
        writer = cv2.VideoWriter(str(self.job / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 24, (WIDTH, HEIGHT))
        for index in range(COUNT):
            image = np.full((HEIGHT, WIDTH, 3), 40, np.uint8)
            cv2.circle(image, (60 + 8 * (index // 2), 120), 40, (220, 220, 220), -1)   # drawn on twos
            writer.write(image)
        writer.release()
        export_rig(self.job, INFO, [frame["joints"] for frame in reading()["frames"]], "RTMPose-m", [0] * COUNT)
        job = {"id": "abc", "name": "test", "status": "complete", "method": "RTMPose-m", "media": INFO}
        for patch in (mock.patch.object(webapp, "JOBS", Path(self.folder.name)),
                      mock.patch.dict(job_records.jobs, {"abc": job}),
                      mock.patch.object(job_line.executor, "submit", lambda run, *args: run(*args))):
            patch.start()
            self.addCleanup(patch.stop)
        self.client = webapp.app.test_client()
        self.url = "/api/videos/abc/corrections"

    def get(self, path):
        return self.client.get(self.url + path, headers=HOST)

    def post(self, path, payload):
        return self.client.post(self.url + path, json=payload, headers=HOST)

    def version(self):
        return self.get("").get_json()["version"]

    def files(self):
        return {p.name: p.read_bytes() for p in self.job.iterdir() if p.is_file() and p.suffix != ".jpg"
                and not p.name.startswith("drawings")}

    def wrist(self, frame=8):
        return [{"frame": frame, "joints": {"left_wrist": [260, 128]}}]


class ShiftTests(Served):
    """Positions turned wrongly from a picture's pixels into video pixels put a whole drawing elsewhere."""

    def answers(self, moves, **extra):
        data = shown.read(self.job / "rig.json")[1]
        joints = {name: [data["frames"][8]["joints"][name]["x"] + dx, data["frames"][8]["joints"][name]["y"] + dy]
                  for name, (dx, dy) in moves.items()}
        return {"version": self.version(), "drawings": [{"frame": 8, "joints": joints, **extra}]}

    ARMS = ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_front_paw")

    def test_a_drawing_moved_as_a_whole_is_neither_checked_nor_saved(self):
        payload = self.answers({name: (40 + 4 * i, 30) for i, name in enumerate(self.ARMS)})
        before = self.files()
        for path in ("/check", ""):
            found = self.post(path, payload)
            self.assertEqual(found.status_code, 400)
            for word in ("frame 8", "left_front_paw 64 px", "right_elbow", '"moved": "meant"'):
                self.assertIn(word, found.get_json()["error"])
        self.assertEqual(self.files(), before)

    def test_a_move_said_to_be_meant_is_checked_with_how_far_each_joint_goes(self):
        found = self.post("/check", self.answers({name: (40, 30) for name in self.ARMS}, moved="meant"))
        self.assertEqual(found.status_code, 200, found.get_json())
        self.assertIn("left_front_paw 50 px", found.get_json()["text"])

    TRUNK = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")

    def status(self, moves, ok=()):
        payload = self.answers(moves)
        payload["drawings"][0]["joints"].update(dict.fromkeys(ok, "ok"))
        found = self.post("/check", payload)
        return found.status_code

    def test_two_limbs_of_a_trunk_that_stays_are_a_pose(self):
        up, stays = (0, -30), (0, 0)
        arms = dict.fromkeys(("left_elbow", "left_front_paw", "right_elbow", "right_front_paw"), up)
        legs = dict.fromkeys(("left_knee", "left_hind_paw", "right_knee", "right_hind_paw"), up)
        for limbs in (arms, legs):
            self.assertEqual(self.status(limbs), 200, limbs)
            self.assertEqual(self.status(limbs, ok=self.TRUNK), 200, limbs)
            self.assertEqual(self.status({**limbs, **dict.fromkeys(self.TRUNK, stays)}), 200, limbs)
            self.assertEqual(self.status({**limbs, **dict.fromkeys(self.TRUNK, up)}), 400, limbs)

    def test_without_the_trunk_three_limbs_the_same_way_are_a_shift(self):
        three = ("left_elbow", "left_front_paw", "right_elbow", "right_front_paw", "left_knee", "left_hind_paw")
        self.assertEqual(self.status(dict.fromkeys(three, (60, 0))), 400)

    def test_limbs_moved_apart_or_a_few_joints_are_a_pose(self):
        apart = {name: ((-40 if "left" in name else 40), 0) for name in self.ARMS}
        for moves in (apart, {name: (40, 30) for name in self.ARMS[:3]}, {name: (6, 5) for name in self.ARMS}):
            self.assertEqual(self.post("/check", self.answers(moves)).status_code, 200, moves)


class SheetTests(Served):
    def test_two_untouched_drawings_on_each_side_with_their_trunk(self):
        found = self.get("/sheet?start=8&end=12").get_json()
        roles = [(d["frame"], d["role"]) for d in found["drawings"]]
        self.assertEqual(roles, [(4, "untouched"), (6, "untouched"), (8, "to answer"), (10, "to answer"),
                                 (12, "untouched"), (14, "untouched")])
        self.assertEqual(found["drawings"][0]["held"], [4, 5])
        self.assertEqual(set(found["drawings"][0]["trunk"]),
                         {"torso", "shoulders", "hips", "neck_above_shoulders", "shoulders_of_torso",
                          "hips_of_torso", "contradicts"})
        self.assertEqual(found["drawings"][0]["far_side"], "?")
        self.assertEqual(found["version"], self.version())
        for url in [*[p["url"] for p in found["overview"]], *[d["picture"] for d in found["drawings"]]]:
            picture = self.client.get(url, headers=HOST)
            self.assertEqual((picture.status_code, picture.mimetype), (200, "image/jpeg"), url)

    def test_an_answered_drawing_is_never_an_untouched_neighbour(self):
        self.assertEqual(self.post("", {"version": self.version(), "drawings": self.wrist(6)}).status_code, 202)
        found = self.get("/sheet?start=8&end=10").get_json()
        self.assertEqual([d["frame"] for d in found["drawings"] if d["role"] == "untouched"], [2, 4, 10, 12])
        again = self.get("/sheet?start=6&end=10").get_json()
        self.assertEqual({d["frame"]: d["role"] for d in again["drawings"]}[6], "answered")

    def test_every_picture_is_within_the_limit_and_says_its_true_size(self):
        found = self.get(f"/sheet?start=0&end={COUNT}").get_json()
        self.assertGreater(len(found["overview"]), 1)
        for item in [*found["overview"], *found["drawings"]]:
            url = item.get("url") or item["picture"]
            image = cv2.imdecode(np.frombuffer(self.client.get(url, headers=HOST).data, np.uint8), 1)
            self.assertEqual(item["size"], [image.shape[1], image.shape[0]], url)
            self.assertLessEqual(max(image.shape[:2]), 1568, url)
            self.assertGreater(max(image.shape[:2]), 700, url)

    def test_a_neighbour_without_a_rig_is_passed_over_and_each_drawing_says_its_shot(self):
        data = json.loads((self.job / "rig.json").read_text())
        for index in (6, 7):
            data["frames"][index]["available"] = False
        data["cuts"] = [14]
        (self.job / "rig.json").write_text(json.dumps(data))
        found = self.get("/sheet?start=8&end=12").get_json()
        self.assertEqual([d["frame"] for d in found["drawings"] if d["role"] == "untouched"], [2, 4, 12])
        self.assertEqual({tuple(d["shot"]) for d in found["drawings"]}, {(0, 13)})

    def test_each_drawing_s_picture_shows_the_drawing_before_and_after_it(self):
        data = json.loads((self.job / "rig.json").read_text())
        data["cuts"] = [14]
        (self.job / "rig.json").write_text(json.dumps(data))
        self.assertEqual(posing.neighbours_of(self.job, 8), [6, 10])
        self.assertEqual(posing.neighbours_of(self.job, 12), [10, None])
        picture = posing.detail(self.job, 8, "to answer")
        (_width, main), _window = posing.layout(*shown.read(self.job / "rig.json"), 8, posing.DETAIL)
        self.assertGreater(picture.shape[0], main + 200)

    def test_a_wrong_range_is_refused(self):
        for query in ("", "?start=8", "?start=12&end=8", f"?start=0&end={COUNT + 200}"):
            answer = self.get("/sheet" + query)
            self.assertIn(answer.status_code, (200, 400), query)
        self.assertEqual(self.get("/sheet?start=12&end=8").status_code, 400)
        self.assertEqual(self.get("/sheet").status_code, 400)
        many = self.get(f"/sheet?start=0&end={COUNT}")
        self.assertEqual(many.status_code, 200)     # 12 drawings, under the limit
        with mock.patch.object(posing, "MOST", 4):
            parts = self.get(f"/sheet?start=0&end={COUNT}").get_json()["split"]
            self.assertEqual((parts[0][0], parts[-1][1], len(parts) > 1), (0, COUNT, True))
            self.assertEqual([a for a, _b in parts[1:]], [b for _a, b in parts[:-1]], "no frame left out or twice")
            for start, end in parts:
                self.assertIn("drawings", self.get(f"/sheet?start={start}&end={end}").get_json())


class PortraitTests(Served):
    """A portrait clip with a tall narrow figure: pictures within the limit, labels not cut."""

    def setUp(self):
        super().setUp()
        writer = cv2.VideoWriter(str(self.job / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 24, (144, 256))
        for _ in range(COUNT):
            writer.write(np.full((256, 144, 3), 40, np.uint8))
        writer.release()
        narrow = [{name: {**j, "x": j["x"] - 88} for name, j in pose().items()} for _ in range(COUNT)]
        export_rig(self.job, {**INFO, "width": 144, "height": 256}, narrow, "RTMPose-m", [0] * COUNT)

    def test_pictures_and_labels_fit(self):
        found = self.get("/sheet?start=0&end=3").get_json()
        for item in [*found["overview"], *found["drawings"]]:
            self.assertLessEqual(max(item["size"]), 1568)
        row = found["drawings"][0]
        (width, height), _window = posing.layout(*shown.read(self.job / "rig.json"), row["frame"], posing.DETAIL)
        self.assertGreater(height, width)
        for line in posing.title(row["frame"], "untouched", "?"):
            self.assertLessEqual(posing.text_width(line), width, line)


class CheckTests(Served):
    def test_a_check_reports_and_saves_nothing(self):
        before, version = self.files(), self.version()
        answer = self.post("/check", {"version": version, "drawings": self.wrist()})
        self.assertEqual(answer.status_code, 200, answer.get_json())
        found = answer.get_json()
        self.assertEqual(found["saved"], False)
        self.assertEqual(found["stretches"], [[8, 9]])
        self.assertEqual([e["pair"] for e in found["edges"]], [[7, 8], [9, 10]])
        self.assertIn("nothing saved", found["text"])
        self.assertEqual((self.files(), self.version()), (before, version))

    def test_a_check_refuses_what_a_correction_would(self):
        stale = self.post("/check", {"version": "x", "drawings": self.wrist()})
        self.assertEqual(stale.status_code, 409)
        bad = self.post("/check", {"version": self.version(), "drawings": [{"frame": 1, "joints": {"tail": "ok"}}]})
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(self.post("/check", {"version": self.version(), "undo": True}).status_code, 400)

    def test_a_guess_is_tried_and_saved_and_shows_in_the_advice(self):
        payload = {"version": self.version(),
                   "drawings": [{"frame": 8, "joints": {"left_wrist": {"guess": [260, 128]}}}]}
        tried = self.post("/check", payload)
        self.assertEqual(tried.status_code, 200, tried.get_json())
        self.assertIn("left_wrist", {row["joint"] for row in tried.get_json()["hidden_or_guessed"]})
        self.assertEqual(self.post("", payload).status_code, 202)
        self.assertEqual(self.get("/jumps?frames=8").get_json()["hidden_or_guessed"],
                         tried.get_json()["hidden_or_guessed"])
        self.assertEqual(self.get("/sheet?start=8&end=10").get_json()["drawings"][2]["role"], "answered")

    def test_a_check_refuses_an_agent_over_a_person_s_point(self):
        mine = {"version": self.version(), "by": "user", "drawings": self.wrist()}
        self.assertEqual(self.post("", mine).status_code, 202)
        theirs = {"version": self.version(), "by": "agent",
                  "drawings": [{"frame": 8, "joints": {"left_wrist": [200, 128]}}]}
        self.assertEqual(self.post("/check", theirs).status_code, 409)
        self.assertEqual(self.post("", theirs).status_code, 409)
        self.assertEqual(self.post("/check", {**theirs, "by": "user"}).status_code, 200)

    def test_after_saving_the_report_matches_the_check(self):
        payload = {"version": self.version(), "drawings": self.wrist()}
        tried = self.post("/check", payload).get_json()
        self.post("", payload)
        done = self.get("/jumps?frames=8").get_json()
        for key in ("stretches", "edges", "inside", "crossed", "hidden_or_guessed"):
            self.assertEqual(done[key], tried[key], key)
        self.assertEqual(self.get("/jumps?start=0&end=24").get_json()["stretches"], [[8, 9]])
        self.assertEqual(self.get("/jumps?frames=a").status_code, 400)


class CommandTests(Served):
    """rigctl and the MCP server against the app, without a socket."""

    def request(self, path, method="GET", body=None, headers=None, raw=False):
        answer = self.client.open(path, method=method, data=body, headers={**HOST, **(headers or {})})
        self.assertLess(answer.status_code, 300, answer.data[:300])
        return answer.data if raw else answer.get_json()

    def run_rigctl(self, *argv):
        out = io.StringIO()
        with mock.patch.object(rigctl_server, "call", self.request), mock.patch.object(rigctl_server, "OUT", self.job / "agent"), \
                mock.patch.object(rigctl.sys, "argv", ["rigctl.py", *argv]), redirect_stdout(out):
            rigctl.main()
        return out.getvalue()

    def answers(self):
        path = self.job / "answers.json"
        path.write_text(json.dumps({"version": self.version(), "drawings": self.wrist()}))
        return str(path)

    def test_the_sheet_writes_pictures_and_prints_trunks(self):
        said = self.run_rigctl("worklist", "abc", "--start", "8", "--end", "12", "--sheet")
        self.assertIn("UNTOUCHED", said)
        self.assertIn("shoulders", said)
        written = [line.split(": ", 1)[1] for line in said.splitlines() if line.startswith("picture")]
        self.assertTrue(written and all(Path(path).is_file() for path in written))

    def test_a_drawing_the_film_keeps_a_skeleton_on_is_not_said_to_have_none(self):
        data = json.loads((self.job / "rig.json").read_text())
        for index in range(6, 8):
            data["frames"][index]["available"] = False
        (self.job / "rig.json").write_text(json.dumps(data))
        said = self.run_rigctl("worklist", "abc", "--start", "6", "--end", "8", "--sheet")
        self.assertIn("the film keeps the skeleton of the frames around", said)
        self.assertNotIn("no skeleton", said)

    def test_a_long_stretch_makes_several_sheets(self):
        with mock.patch.object(posing, "MOST", 1):
            said = self.run_rigctl("worklist", "abc", "--start", "8", "--end", "12", "--sheet")
        self.assertEqual(said.count('"range": [8, 10]') + said.count('"range": [10, 12]'), 2)
        self.assertEqual(len({line for line in said.splitlines() if line.startswith("picture") and "sheet-" in line}), 4)     # a page and a drawing each

    def test_check_then_correct_prints_the_advice(self):
        version = self.version()
        said = self.run_rigctl("correct", "abc", self.answers(), "--check")
        self.assertIn("nothing saved", said)
        self.assertEqual(self.version(), version)
        said = self.run_rigctl("correct", "abc", self.answers())
        self.assertIn("edge 7-8", said)
        self.assertIn("not yet a pass", said)
        self.assertIn("edge 7-8", self.run_rigctl("jumps", "abc", "--start", "8", "--end", "10"))

    def test_the_help_says_when_to_give_a_point(self):
        wanted = "only for what you can see; where you can only infer it use guess"
        self.assertIn(wanted, " ".join(rigctl.parser().commands["correct"].format_help().split()))
        self.assertIn(wanted, rig_mcp.TOOLS["rig_correct"][1])

    def test_the_mcp_tools_do_the_same(self):
        with mock.patch.object(rig_mcp_server, "call", self.request):
            sheet = rig_mcp_posing.rig_worklist("abc", start=8, end=12, sheet=True)
            self.assertIn("untouched", sheet[0]["text"])
            self.assertTrue(any(part["type"] == "image" for part in sheet))
            tried = rig_mcp_posing.rig_correct("abc", self.version(), self.wrist(), check=True)
            self.assertIn("nothing saved", tried[0]["text"])
            done = rig_mcp_posing.rig_correct("abc", self.version(), self.wrist())
            self.assertIn("edge 7-8", "".join(part["text"] for part in done))


if __name__ == "__main__":
    unittest.main()
