"""The planted faults of tools/rig_qa_faults.py change what they say they change."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.test_rig_qa import FRAMES, document, raw_of, walk
from tools import rig_qa_faults


def clip_of(folder, *poses):
    raws = []
    for i, pose in enumerate(poses):
        path = Path(folder) / f"rig{i}.json"
        raw = raw_of(pose)
        path.write_text(json.dumps({**raw, "fps": 24.}), encoding="utf-8")
        raws.append(str(path))
    motion = Path(folder) / "motion.json"
    motion.write_text(json.dumps(document(*poses)), encoding="utf-8")
    info = ((640, 360), FRAMES, 24.)
    original, rig_qa_faults.rig_qa.video_info = rig_qa_faults.rig_qa.video_info, lambda _path: info
    try:
        return rig_qa_faults.Clip({"name": "test", "motion": str(motion), "video": "none", "raw": raws})
    finally:
        rig_qa_faults.rig_qa.video_info = original


class PlantTest(unittest.TestCase):
    def test_a_fault_reaches_the_document_and_the_measured_joints_alike(self):
        with tempfile.TemporaryDirectory() as folder:
            clip = clip_of(folder, walk(100))
            mutant = rig_qa_faults.plant(clip, "jump", rig_qa_faults.jump, .35, 0)
            doc, characters, paired, _raw_of, raws, changed = rig_qa_faults.altered(clip, mutant)
            t = mutant["start"]
            self.assertEqual(changed, [0])
            moved = characters[0].xy[t] - clip.characters[0].xy[t]
            self.assertGreater(np.abs(moved).max(), 50)
            np.testing.assert_allclose(paired[0][t], characters[0].xy[t], atol=.05)
            np.testing.assert_allclose(characters[0].xy[t - 1], clip.characters[0].xy[t - 1])
            self.assertIsNot(raws[0], clip.raws[0])

    def test_swapped_arms_trade_places_for_the_whole_shot_only_on_the_arms(self):
        with tempfile.TemporaryDirectory() as folder:
            clip = clip_of(folder, walk(100))
            mutant = rig_qa_faults.plant(clip, "swap_arms", rig_qa_faults.swap_arms, "shot", 0)
            person, before = mutant["people"][0], clip.people[0]
            for a, b in (("wrist_L", "wrist_R"), ("elbow_R", "elbow_L")):
                np.testing.assert_allclose(person.served[:, person.column(a)], before.served[:, before.column(b)])
            np.testing.assert_allclose(person.served[:, person.column("hip_L")], before.served[:, before.column("hip_L")])

    def test_a_missing_person_is_hidden_and_not_measured(self):
        with tempfile.TemporaryDirectory() as folder:
            clip = clip_of(folder, walk(100))
            mutant = rig_qa_faults.plant(clip, "person_missing", rig_qa_faults.person_missing, .6, 0)
            _doc, characters, paired, *_rest = rig_qa_faults.altered(clip, mutant)
            span = slice(mutant["start"], mutant["end"] + 1)
            self.assertFalse(characters[0].shown[span].any())
            self.assertFalse(np.isfinite(paired[0][span]).any())

    def test_only_findings_the_untouched_clip_lacks_count(self):
        def item(start, severity, check="limb_jump"):
            return {"check": check, "person": "P1", "start": start, "end": start, "severity": severity}

        clean = [item(5, "medium")]
        found = [item(5, "low"), item(6, "medium", "swap"), item(40, "high"), item(5, "medium")]
        new = rig_qa_faults._new_findings(found, clean, 4, 8, "P1")
        self.assertEqual(new, [found[1]])


if __name__ == "__main__":
    unittest.main()
