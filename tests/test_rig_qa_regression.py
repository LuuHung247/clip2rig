"""rig_qa on cases cut from real clips: seen faults stay reported, seen false
alarms stay quiet. With RIG_QA_REPORTS=DIR (holding <clip>/qa/report.json) the
whole lists are also checked against full runs."""

import json
import os
import unittest
from pathlib import Path

import numpy as np

from tools import rig_qa, rig_qa_cast, rig_qa_motion

CASES = json.loads((Path(__file__).parent / "test_data" / "rig_qa_regression.json").read_text(encoding="utf-8"))


def character(data, index):
    made = object.__new__(rig_qa.Character)
    made.id, made.index, made.names = data["id"], index, data["names"]
    made.xy, made.size = np.array(data["xy"], float), np.array(data["size"], float)
    made.shown = np.array(data["shown"], bool)
    made.rebuilt = np.zeros(len(made.shown), bool)      # these windows were cut before figures were rebuilt
    made.seen = np.ones((len(made.shown), len(made.names)), bool)
    return made


def replay(case):
    """Frames (in clip numbers) the case's check reports."""
    if "sample" in case:
        sample = case["sample"]
        rigs = [(name, np.array(points)) for name, points in sample["rigs"]]
        lonely, _empty, _needed = rig_qa.match_people(np.array(sample["boxes"]), np.array(sample["scores"]), rigs,
                                                      sample["height"])
        return {sample["frame"]} if lonely else set()
    window = case["window"]
    people = [character(data, i) for i, data in enumerate(window["people"])]
    raws = {i: np.array(data["raw"], float) for i, data in enumerate(window["people"])}
    shots = np.array(window["shots"])
    check = case["check"]
    if check == "duplicate":
        found = rig_qa_motion.check_duplicates(people, shots, raws)
    elif check == "swap":
        found = [item for person in people for item in rig_qa_motion.check_swaps(person, shots)]
    else:
        found = [item for i, person in enumerate(people)
                 for item in rig_qa_motion.check_off_body(person, raws[i], shots, window["fps"]) if item["check"] == check]
    return {window["first"] + t for item in found for t in range(item["start"], item["end"] + 1)}


def hits(case, frames):
    first, last = case["frames"]
    if "sample" in case:
        return any(first - 3 <= t <= last + 3 for t in frames)
    return any(first <= t <= last for t in frames)


class FixtureTests(unittest.TestCase):
    def test_seen_faults_are_still_reported(self):
        for case in CASES["confirmed"]:
            if "window" in case or "sample" in case:
                with self.subTest(clip=case["clip"], check=case["check"], frames=case["frames"]):
                    self.assertTrue(hits(case, replay(case)), case["note"])

    def test_seen_false_alarms_stay_quiet(self):
        for case in CASES["false_alarms"]:
            with self.subTest(clip=case["clip"], check=case["check"], frames=case["frames"]):
                self.assertFalse(hits(case, replay(case)), case["note"])


class CastPresenceTests(unittest.TestCase):
    def test_a_person_is_expected_only_while_in_the_picture(self):
        cast = rig_qa_cast.validate({"version": 1, "rig": [{"id": "P1"}, {"id": "P2", "frames": [10, 20]}]})
        self.assertEqual(rig_qa_cast.required(cast), ["P1", "P2"])
        self.assertEqual(rig_qa_cast.required(cast, 5), ["P1"])
        self.assertEqual(rig_qa_cast.required(cast, 20), ["P1", "P2"])
        with self.assertRaises(rig_qa_cast.CastError):
            rig_qa_cast.validate({"version": 1, "rig": [{"id": "P1", "frames": [9, 2]}]})

    def test_a_remark_after_the_people_is_not_one_more_person(self):
        drafted = rig_qa_cast.draft({"people": 1, "people_notes": ["dancer", "costumes are identical"]})
        self.assertEqual(rig_qa_cast.required(drafted), ["P1"])


@unittest.skipUnless(os.environ.get("RIG_QA_REPORTS"), "full reports not given")
class ReportTests(unittest.TestCase):
    def test_full_runs_agree_with_both_lists(self):
        folder = Path(os.environ["RIG_QA_REPORTS"])
        for name, wanted in (("confirmed", True), ("false_alarms", False)):
            for case in CASES[name]:
                report = json.loads((folder / case["clip"] / "qa" / "report.json").read_text(encoding="utf-8"))
                first, last = case["frames"]
                found = any(i["check"] == case["check"] and i["start"] <= last and i["end"] >= first
                            for i in report["findings"])
                with self.subTest(list=name, clip=case["clip"], check=case["check"], frames=case["frames"]):
                    self.assertEqual(found, wanted, case["note"])


if __name__ == "__main__":
    unittest.main()
