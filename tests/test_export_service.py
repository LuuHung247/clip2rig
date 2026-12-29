"""What a person gets when they download: a file read back first, or a refusal."""

import unittest
from unittest import mock

from clip2rig.interchange import service
from clip2rig.interchange.export import registry
from tests import export_samples as samples
from tests.export_case import Case


class ExportTest(Case):
    """What a person gets when they download."""

    def test_a_good_export_reports_its_error(self):
        reports = []
        made = service.convert(samples.document(), "bvh", self.root / "walk.bvh", on_report=reports.append)
        self.assertEqual(made, self.root / "walk.zip")
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["walk.zip"])
        self.assertLess(reports[0].largest, 1)
        self.assertIn("px", reports[0].text())

    def test_a_broken_export_is_refused_and_nothing_is_left(self):
        adapter = registry()["csv"]
        good = adapter.export

        def broken(doc, output):
            path = good(doc, output)
            path.write_text("\n".join(path.read_text(encoding="utf-8").splitlines()[:-1]), encoding="utf-8")
            return path

        (self.root / "walk.csv").write_text("an earlier good file", encoding="utf-8")
        with mock.patch.object(adapter, "export", broken):
            with self.assertRaisesRegex(ValueError, "shows it is wrong.*P2"):
                service.convert(samples.document(), "csv", self.root / "walk.csv")
        self.assertEqual([p.name for p in self.root.iterdir()], ["walk.csv"])
        self.assertEqual((self.root / "walk.csv").read_text(encoding="utf-8"), "an earlier good file")


if __name__ == "__main__":
    unittest.main()
