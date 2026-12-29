"""The quality report that leaves with an export names joints as the export does;
the stored report and review keep the tracker's names."""

import json
import re
import zipfile
from io import BytesIO
from unittest import mock

from clip2rig.interchange import service
from clip2rig.interchange.export import registry
from tests.test_interchange_api import HOST, SCENE
from tests.test_quality_gate import Gate, finding
from tools import rig_qa_common, rig_mcp_server, rig_mcp_results

TRACKER = re.compile(r"front_paw|hind_paw|(?:left|right)_(?:shoulder|elbow|hip|knee)|pelvis|nose")
FACT = ["left_front_paw", "right_hind_paw", "nose", "pelvis", "mask"]
NAMED = ["wrist_L", "ankle_R", "head", "hips", "mask"]


def facts(value):
    """Every "fact" anywhere in a report."""
    if isinstance(value, dict):
        return ([value["fact"]] if "fact" in value else []) + [f for v in value.values() for f in facts(v)]
    return [f for v in value for f in facts(v)] if isinstance(value, list) else []


class ReportNames(Gate):
    def setUp(self):
        super().setUp()
        real = mock.patch.object(service, "registry", registry)     # the gate's tests use stand-in formats
        real.start()
        self.addCleanup(real.stop)
        places = [{**finding(start=a, end=a + 1), "fact": FACT} for a in (6, 9)]
        self.found = [{**finding(), "fact": FACT}, rig_qa_common.grouped("swap", "P1", places, "medium", "2 stretches")]
        self.check()

    def assert_named(self, report, where):
        text = json.dumps(report, ensure_ascii=False)
        self.assertEqual(TRACKER.findall(text), [], where)
        self.assertTrue(facts(report) and all(f == NAMED for f in facts(report)), (where, facts(report)))

    def test_every_format_gets_the_report_in_the_names_of_the_export(self):
        joints = {j["name"] for p in json.loads(self.export().data)["characters"] for j in p["joints"]}
        self.assertLessEqual(set(NAMED) - {"mask"}, joints)
        packed = []
        for key in registry():
            with self.subTest(key):
                response = self.export(f"format={key}")
                self.assert_named(self.client.get(self.url(options=f"?format={key}"), headers=HOST).json, key)
                if zipfile.is_zipfile(BytesIO(response.data)):
                    with zipfile.ZipFile(BytesIO(response.data)) as archive:
                        if "quality.json" in archive.namelist():
                            packed.append(key)
                            self.assert_named(json.loads(archive.read("quality.json")), f"{key} zip")
        self.assertIn("bvh", packed)

    def test_the_file_beside_a_saved_export_and_the_answer_to_a_review_too(self):
        def call(path, method="GET", body=None, headers=None, raw=False):
            response = self.client.open(path, method=method, data=body, headers={**HOST, **(headers or {})})
            return response.data if raw else response.json

        saved = self.root / "a.json"
        saved.write_bytes(b"{}")
        with mock.patch.object(rig_mcp_server, "call", call):
            rig_mcp_results.beside(saved, f"/api/scenes/{SCENE}", {"format": "json"})
        self.assert_named(json.loads((self.root / "a.json.quality.json").read_text()), "mcp")
        item = next(f for f in self.client.get(self.url(), headers=HOST).json["findings"] if "ranges" not in f)
        answer = self.review({"id": item["id"], "decision": "confirmed", "reason": "left and right arms traded places"})
        self.assertEqual(answer.status_code, 200, answer.data)
        self.assert_named(answer.json, "review")
        store = self.scenes / f"{SCENE}.quality" / "all" / answer.json["motionSha256"]
        for path in (store / "qa" / "report.json", store / "review.json"):
            kept = json.loads(path.read_text())
            self.assertEqual(facts(kept)[0], FACT, path.name)
