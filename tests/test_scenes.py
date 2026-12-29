"""Scenes group subject jobs of one video, one ID per person."""

import tempfile
import unittest
from pathlib import Path

from clip2rig.scenes import SceneError, create_scene, list_scenes, load_scene, scene_view

MEDIA = {"frameCount": 100, "width": 640, "height": 360}
JOBS = {
    "a": {"id": "a", "name": "fighter A", "status": "complete", "media": MEDIA},
    "b": {"id": "b", "name": "fighter B", "status": "complete", "media": MEDIA},
    "other": {"id": "other", "name": "other video", "status": "complete", "media": {**MEDIA, "frameCount": 99}},
    "busy": {"id": "busy", "name": "running", "status": "running", "media": MEDIA},
}


def info(job):
    base = "/api/videos/" + job["id"]
    return {"videoUrl": base + "/video", "rigUrl": base + "/rig", "mohoUrl": base + "/moho"}


class SceneTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())

    def test_members_get_ids_in_order_and_share_the_video(self):
        scene = create_scene(self.folder, "fight", [{"job": "a", "label": "woman"}, {"job": "b"}], JOBS.get)
        self.assertEqual([(m["id"], m["label"]) for m in scene["members"]], [("P1", "woman"), ("P2", "fighter B")])
        view = scene_view(load_scene(self.folder, scene["id"]), info, JOBS.get)
        self.assertEqual(view["videoUrl"], "/api/videos/a/video")
        self.assertEqual([m["rigUrl"] for m in view["members"]],
                         [f"/api/scenes/{scene['id']}/members/{p}/rig" for p in ("P1", "P2")])
        self.assertEqual([s["id"] for s in list_scenes(self.folder)], [scene["id"]])

    def test_rejects_mixed_videos_unfinished_jobs_and_repeats(self):
        for members in ([{"job": "a"}, {"job": "other"}], [{"job": "busy"}], [{"job": "a"}, {"job": "a"}],
                        [{"job": "missing"}], [], [{"job": "a", "label": "x" * 41}]):
            with self.assertRaises(SceneError):
                create_scene(self.folder, "fight", members, JOBS.get)
        with self.assertRaises(SceneError):
            create_scene(self.folder, " ", [{"job": "a"}], JOBS.get)

    def test_unknown_or_unsafe_ids_are_not_found(self):
        self.assertIsNone(load_scene(self.folder, "../etc/passwd"))
        self.assertIsNone(load_scene(self.folder, "0" * 32))


if __name__ == "__main__":
    unittest.main()
