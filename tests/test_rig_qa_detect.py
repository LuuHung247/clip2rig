import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tests import test_rig_qa
from tools import rig_qa, rig_qa_detect


class ThreadsTest(unittest.TestCase):
    def test_the_detectors_of_one_check_take_at_most_half_of_the_cores_and_four_each(self):
        for cores, workers, threads in ((8, 1, 4), (8, 2, 2), (16, 2, 4), (64, 1, 4), (2, 2, 1), (1, 1, 1)):
            with self.subTest(cores=cores, workers=workers):
                self.assertEqual(rig_qa_detect.detector_threads(workers, cores), threads)

    def test_a_quota_of_the_container_counts_not_only_the_processors_seen(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(rig_qa_detect.os, "sched_getaffinity", return_value=set(range(16))):
            quota = Path(folder) / "cpu.max"
            for text, cores in (("800000 100000\n", 8), ("max 100000\n", 16), ("50000 100000\n", 1), ("", 16)):
                quota.write_text(text)
                with self.subTest(text=text):
                    self.assertEqual(rig_qa_detect.usable_cores(quota), cores)
            self.assertEqual(rig_qa_detect.usable_cores(Path(folder) / "none"), 16)


class CacheTest(unittest.TestCase):
    def test_saved_detections_serve_only_the_samples_they_hold(self):
        saved = [(t, np.zeros((0, 4)), np.zeros(0)) for t in (0, 15, 30)]
        self.assertEqual([t for t, _b, _s in rig_qa_detect.of_samples(saved, range(0, 45, 15))], [0, 15, 30])
        self.assertEqual([t for t, _b, _s in rig_qa_detect.of_samples(saved, range(0, 20, 15))], [0, 15])
        self.assertIsNone(rig_qa_detect.of_samples(saved, range(0, 60, 15)))
        self.assertIsNone(rig_qa_detect.of_samples(None, range(0, 60, 15)))

    def test_a_check_makes_detections_with_too_few_samples_again_once(self):
        def detect(_pool, _models, samples, _floor, _workers):
            return [(t, np.zeros((0, 4)), np.zeros(0)) for t, *_ in samples], "cpu", None

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            test_rig_qa.RunTest.make(None, folder)
            store = folder / "detections.json"
            rig_qa_detect.save_cache(store, [(0, np.zeros((0, 4)), np.zeros(0))])
            with mock.patch.object(rig_qa_detect, "cache_path", return_value=store), \
                    mock.patch.object(rig_qa_detect, "run_detector", side_effect=detect) as detector:
                for name in ("first", "second"):
                    rig_qa.run(folder / "motion.json", folder / "v.mp4", folder / name, model_dir=folder, workers=1)
            self.assertEqual(detector.call_count, 1)
            self.assertGreater(len(rig_qa_detect.load_cache(store)), 1)


if __name__ == "__main__":
    unittest.main()
