"""What is asked for decides what is checked: rig only, camera only, or both.
One check covers all three; a missing camera is never a PASS for who asked."""

import json
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import unquote

import server
from clip2rig.web import job_records, run_files, camera_jobs, products_api
from clip2rig.interchange import quality, quality_review
from tests.test_interchange_api import SCENE, HOST
from tests.test_quality_gate import Gate, listed_after_reading
from tools import rig_qa, rig_qa_verdict, rig_qa_motion


def finding(check, severity="medium", person="P1", owner="rig", **more):
    return {"check": check, "person": person, "start": 2, "end": 4, "severity": severity, "owner": owner, **more}


class Scoped(Gate):
    """The child judges with the real rules of tools/rig_qa."""

    def child(self, module, args, progress, seconds, low=False, stop=None):
        self.commands.append((module, [str(a) for a in args]))
        out = Path(args[args.index("--out") + 1])
        out.mkdir(parents=True)
        doc = json.loads(Path(args[0]).read_text())
        found = [dict(item) for item in self.found]
        solved = doc["camera"] is not None
        not_run = {} if solved else dict.fromkeys(("camera", "world", "drift"), "The document has no camera.")
        camera = {"present": solved, "no_camera_share": 0.}
        limits = rig_qa.MIN_COVERAGE, rig_qa.MAX_NO_CAMERA
        coverage = {"decides": False, "sampled_people": 4, "with_rig": 4, "share": 1.}
        _verdict, checks = rig_qa_verdict.gate(rig_qa.GATE, found, coverage, camera, not_run, limits)
        _verdict, alone = rig_qa_verdict.gate({"camera": rig_qa.GATE["camera"]}, found, {}, camera, not_run, limits)
        (out / "report.json").write_text(json.dumps({
            "motion_sha256": rig_qa_verdict.digest(args[0]), "fps": 24., "findings": found, "checks": checks,
            "camera": camera, "sheets": [], "strips": [], **self.shape(args, alone["camera"]), **self.stamp(args)}))
        return 0

    def view(self, scope=None, base=f"scenes/{SCENE}"):
        return self.get(f"{base}/motion/quality" + (f"?scope={scope}" if scope else "")).json

    def verdicts(self, **kwargs):
        scopes = self.view(**kwargs)["scopes"]
        return {name: (scopes[name]["verdict"], scopes[name]["reason"]) for name in quality.SCOPES}


class WithoutCamera(Scoped):
    def test_a_check_made_before_somebody_was_added_is_not_current(self):
        self.check()
        self.assertEqual(self.view("characters")["verdict"], "PASS")
        store = self.scenes / f"{SCENE}.quality" / "all"
        quality_review.save_cast(store, {"version": 1, "rig": [{"id": name} for name in ("P1", "P2", "P3")]})
        view = self.view()
        self.assertEqual((view["verdict"], view["stale"]), ("UNCHECKED", True))

    def test_the_rig_alone_passes_and_whoever_asked_for_a_camera_does_not(self):
        self.check()
        self.assertEqual(self.verdicts(), {"all": ("FAIL", "Camera not solved"), "characters": ("PASS", None),
                                           "camera": ("FAIL", "Camera not solved")})
        self.assertEqual(self.view()["verdict"], "FAIL", "asking for nothing in particular asks for both")
        rig = self.view("characters")
        self.assertEqual((rig["verdict"], rig["blockers"]), ("PASS", []))
        self.assertEqual([b["name"] for b in self.view("camera")["blockers"]], ["drift", "camera"])
        self.assertEqual(self.get(f"scenes/{SCENE}/motion/quality?scope=rig").status_code, 400)

    def test_a_fault_of_a_person_is_not_hidden_behind_the_missing_camera(self):
        self.found = [finding("wrong_person", "high")]
        self.check()
        self.assertEqual(self.verdicts()["characters"], ("FAIL", None))
        self.assertEqual(self.verdicts()["all"], ("FAIL", None))

    def test_a_download_is_judged_by_what_it_holds(self):
        self.check()
        held = self.export("format=people")          # no format of this kind can hold a camera
        self.assertEqual((held.headers["X-Quality-Scope"], held.headers["X-Quality-Verdict"]), ("characters", "PASS"))
        self.assertNotIn("chua", unquote(held.headers["Content-Disposition"]))
        self.assertEqual(self.export("format=moho").headers["X-Quality-Scope"], "characters")
        rig = self.get("videos/alpha/moho")
        self.assertEqual(rig.headers.get("X-Quality-Scope", "characters"), "characters")
        asked = self.get(f"scenes/{SCENE}/motion/quality?format=people").json
        self.assertEqual((asked["scope"], asked["verdict"]), ("characters", "PASS"))

    def test_an_unchecked_scene_says_why_the_camera_cannot_be(self):
        view = self.view()
        self.assertEqual((view["verdict"], view["reason"], view["cameraSolved"]),
                         ("UNCHECKED", "Camera not solved", False))
        self.assertEqual(view["scopes"]["characters"]["reason"], None)


class WithCamera(Scoped):
    def setUp(self):
        super().setUp()
        self.solve()

    def test_a_camera_fault_leaves_the_rig_alone_and_the_other_way_round(self):
        self.found = [finding("camera_drift", "high", "camera", "camera")]
        self.check()
        self.assertEqual([v for v, _r in self.verdicts().values()], ["FAIL", "PASS", "FAIL"])

    def test_a_shared_check_counts_the_side_its_finding_names(self):
        self.found = [finding("cut_mismatch", "medium", "camera", "camera")]
        self.check()
        self.assertEqual([v for v, _r in self.verdicts().values()], ["LOOK", "PASS", "LOOK"])
        self.found = [finding("cut_mismatch", "medium", "rig", "rig")]
        path = self.jobs / "alpha" / "rig.json"
        data = json.loads(path.read_text())
        data["frames"][3]["joints"]["neck"]["x"] += 9
        path.write_text(json.dumps(data))
        self.touch(path)
        self.check()
        self.assertEqual([v for v, _r in self.verdicts().values()], ["LOOK", "LOOK", "PASS"])

    def test_one_check_serves_every_scope_and_is_not_rewritten(self):
        self.found = [finding("camera_jump", "medium", "camera", "camera")]
        self.check()
        [report] = self.scenes.glob("*.quality/all/*/qa/report.json")
        written = report.read_bytes()
        self.assertEqual(self.view("characters")["verdict"], "PASS")
        self.assertEqual(self.view("all")["verdict"], "LOOK")
        response = self.review({"id": "camera_jump:camera:2-4", "decision": "confirmed", "reason": "x" * 20})
        self.assertEqual(response.status_code, 200, response.data)
        self.assertEqual([v for v, _r in self.verdicts().values()], ["FAIL", "PASS", "FAIL"])
        self.assertEqual((len(self.commands), report.read_bytes()), (1, written))
        self.assertEqual(self.export("format=people").headers["X-Quality-Verdict"], "PASS")
        self.assertEqual(self.export("format=moho").headers["X-Quality-Verdict"], "FAIL")

    def test_the_scene_list_tells_the_rig_from_the_whole(self):
        self.found = [finding("camera_drift", "high", "camera", "camera")]
        self.check()
        [scene] = listed_after_reading(self)
        self.assertEqual((scene["verdict"], scene["rigVerdict"], scene["cameraSolved"]), ("FAIL", "PASS", True))

    def test_a_note_about_the_whole_clip_is_listed_after_the_faults(self):
        self.found = [finding("flow_unmeasured", "medium", "rig", "rig", whole=True),
                      finding("limb_jump", "medium", "rig", "rig")]
        self.check()
        listed = self.view("characters")["findings"]
        self.assertEqual([(f["check"], f.get("whole", False)) for f in listed],
                         [("limb_jump", False), ("flow_unmeasured", True)])

    def test_the_scene_list_and_the_download_say_what_was_not_checked(self):
        self.found = [finding("flow_unmeasured", "medium", "rig", "rig")]
        self.check()
        said = "Needs a look; not checked: arms and legs against the picture"
        [scene] = listed_after_reading(self)
        self.assertEqual((scene["verdict"], scene["unchecked"], scene["rigUnchecked"]), ("LOOK", said, said))
        self.assertEqual(self.view("characters")["unchecked"], said)
        self.assertIsNone(self.view("camera")["unchecked"])


class CameraOnly(Scoped):
    """A video nobody is rigged in: the camera is checked by itself."""

    def setUp(self):
        super().setUp()
        job_records.jobs["alpha"]["status"] = "ready"
        (self.jobs / "alpha" / "rig.json").unlink()
        for video in (
                mock.patch.object(job_records, "video_info", lambda _path: job_records.jobs["alpha"]["media"]),
                mock.patch.object(camera_jobs, "video_info", lambda _path: job_records.jobs["alpha"]["media"]),
                mock.patch.object(products_api, "video_info", lambda _path: job_records.jobs["alpha"]["media"])):
            video.start()
            self.addCleanup(video.stop)

    def download(self):
        response = self.get("videos/alpha/camera/export?format=csv")
        self.assertEqual(response.status_code, 200, response.data[:200])
        return response

    def test_no_rig_and_no_cast_are_asked_for(self):
        self.solve()
        first = self.download()
        self.assertEqual((first.headers["X-Quality-Scope"], first.headers["X-Quality-Verdict"]),
                         ("camera", "UNCHECKED"))
        self.assertIn("-unchecked.csv", first.headers["Content-Disposition"])
        url = "/api/videos/alpha/motion/quality?scope=camera"
        response = self.client.post(url, headers=HOST)
        self.assertEqual(response.status_code, 202, response.data)
        _module, args = self.commands[-1]
        self.assertIn("--no-detector", args)
        self.assertEqual(args[args.index("--raw") + 1:args.index("--no-detector")], [])
        self.assertEqual(self.client.get(url, headers=HOST).json["verdict"], "PASS")
        passed = self.download()
        self.assertEqual(passed.headers["X-Quality-Verdict"], "PASS")
        self.assertNotIn("chua", passed.headers["Content-Disposition"])

    def test_without_a_camera_there_is_nothing_to_pass(self):
        view = self.get("videos/alpha/motion/quality?scope=camera").json
        self.assertEqual((view["verdict"], view["reason"]), ("UNCHECKED", "Camera not solved"))
        self.assertEqual(self.get("videos/alpha/motion/quality").status_code, 409)

    def test_a_tracked_video_answers_for_its_camera_from_the_full_check(self):
        job_records.jobs["alpha"]["status"] = "complete"
        (self.jobs / "alpha" / "rig.json").write_text((self.jobs / "beta" / "rig.json").read_text())
        self.solve()
        self.assertEqual(self.client.post("/api/videos/alpha/motion/quality", headers=HOST).status_code, 202)
        self.assertEqual(self.download().headers["X-Quality-Verdict"], "PASS")
        self.assertEqual(len(self.commands), 1)


class CameraShare(unittest.TestCase):
    def test_without_rigs_every_frame_with_a_picture_has_a_camera_to_measure(self):
        from tests.test_interchange_moho import camera
        doc = camera()
        count = doc["frameCount"]
        for shot in doc["shots"]:
            for frame in shot["frames"]:
                frame["valid"] = False
        summary, _found = rig_qa_motion.check_camera(doc, count, rig_qa.np.zeros(count, bool))
        self.assertEqual((summary["no_camera_share"], summary["no_camera_share_all"]), (0., 1.))


del Gate        # its own tests run in test_quality_gate

if __name__ == "__main__":
    unittest.main()
