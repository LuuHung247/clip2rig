import json
import unittest
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from clip2rig.motion.motion_export import video_framing
from clip2rig.pipeline import write_motion_project
from tests.test_motion_quality import rig, standing


class AspectRatioTests(unittest.TestCase):
    def test_moho_canvas_and_video_coordinates(self):
        for width, height in [(640, 480), (720, 1280)]:
            with self.subTest(width=width, height=height), TemporaryDirectory() as folder:
                data = rig([standing((width * .7, height * .6))], width=width, height=height)
                poses, _ = video_framing(data)
                pelvis = data['frames'][0]['joints']['pelvis']
                self.assertAlmostEqual(poses[0]['pelvis'][0], (pelvis['x'] - width / 2) / (height / 2))
                self.assertAlmostEqual(poses[0]['pelvis'][1], -(pelvis['y'] - height / 2) / (height / 2))
                for fixed in (False, True):
                    path = f'{folder}/{fixed}.moho'
                    write_motion_project(data, path, fixed=fixed)
                    with ZipFile(path) as archive:
                        project = json.loads(archive.read('Project.mohoproj'))
                    self.assertEqual((project['project_data']['width'], project['project_data']['height']), (width, height))


if __name__ == '__main__':
    unittest.main()
