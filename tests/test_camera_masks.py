import threading
import time
import unittest
from unittest import mock

import numpy as np

from clip2rig import stop
from clip2rig.camera import masks as masking
from clip2rig.camera.masks import Masks, build_masks


class BackgroundTest(unittest.TestCase):
    def test_boxes_are_removed_between_samples(self):
        boxes = [np.array([[0, 0, 100, 200]]), np.array([[300, 0, 400, 200]])]
        masks = Masks(640, 360, None, [0, 10], boxes)
        mask = masks.background(5, (320, 180))
        self.assertEqual(mask.shape, (180, 320))
        self.assertEqual((mask[50, 20], mask[50, 170], mask[50, 100]), (0, 0, 255))

    def test_full_cover_keeps_the_border_strips(self):
        masks = Masks(640, 360, None, [0], [np.array([[0, 0, 640, 360]])])
        mask = masks.background(0, (640, 360))
        self.assertEqual((mask[5, 5], mask[180, 320]), (255, 0))

    def test_rig_joints_hide_a_character_the_detector_does_not_know(self):
        joints = {"nose": {"x": 300, "y": 100, "status": "observed"},
                  "left_hind_paw": {"x": 340, "y": 300, "status": "observed"},
                  "lost": {"x": 0, "y": 0, "status": "missing"}}
        rig = {"frames": [{"frame": 0, "joints": joints}]}
        info = {"width": 640, "height": 360, "fps": 30., "frameCount": 1}
        with mock.patch.object(masking.overlays, "find_parts", return_value=(None, [])):
            with mock.patch.object(masking, "read_frames", return_value=[]):
                masks = build_masks("unused.mp4", info, 0, 1, rigs=[rig], detector=lambda image: np.zeros((0, 4)))
        mask = masks.background(0, (640, 360))
        self.assertEqual((mask[200, 320], mask[95, 300], mask[10, 10], mask[200, 100]), (0, 0, 255, 255))

    def test_people_without_a_rig_are_hidden_next_to_the_rigged_one(self):
        info = {"width": 960, "height": 540, "fps": 30., "frameCount": 31}
        def joints(x):
            return {"head": {"x": x, "y": 150, "status": "observed"}, "foot": {"x": x + 40, "y": 350, "status": "observed"}}
        rig = {"frames": [{"frame": k, "joints": joints(100 + 10 * k)} for k in range(31)]}
        images = [(k, np.full((540, 960, 3), k, np.uint8)) for k in (0, 15, 30)]

        def detector(image):                                    # the rigged one, and somebody who stands by
            x = 100 + 10 * int(image[0, 0, 0])
            return np.array([[x - 40, 120, x + 80, 370], [700, 100, 780, 400]], float)

        with mock.patch.object(masking.overlays, "find_parts", return_value=(None, [])):
            with mock.patch.object(masking, "read_frames", return_value=images):
                masks = build_masks("clip.mp4", info, 0, 31, rigs=[rig], detector=detector)
        self.assertTrue(all(len(masks.people(k)) in (2, 3) for k in range(31)))
        mask = masks.background(7, (960, 540))
        self.assertEqual((mask[250, 740], mask[250, 190], mask[250, 60], mask[250, 400]), (0, 0, 255, 255))

    def test_a_partner_in_the_arms_of_the_rigged_one_is_somebody_else(self):
        found = np.array([[100, 100, 200, 400], [130, 100, 240, 400]], float)
        left = masking.bystanders(found, np.array([[95, 95, 205, 410]], float))
        self.assertEqual(left.tolist(), [[130, 100, 240, 400]])

    def test_the_overlay_of_the_shot_goes_into_the_mask(self):
        info = {"width": 640, "height": 360, "fps": 30., "frameCount": 4}
        painted = np.zeros((360, 640), bool)
        painted[:40] = True
        with mock.patch.object(masking.overlays, "find_parts", return_value=(painted, [])) as found:
            with mock.patch.object(masking, "read_frames", return_value=[]):
                masks = build_masks("clip.mp4", info, 1, 4, detector=lambda image: np.zeros((0, 4)))
        found.assert_called_once_with("clip.mp4", info, 1, 4)
        mask = masks.background(2, (640, 360))
        self.assertEqual((mask[20, 320], mask[200, 320]), (0, 255))

    def test_a_caption_hides_the_picture_only_while_it_shows(self):
        info = {"width": 1920, "height": 1080, "fps": 30., "frameCount": 100}
        caption = (10, 20, (96, 400, 480, 60))                  # at the work size, 960 wide
        with mock.patch.object(masking.overlays, "find_parts", return_value=(None, [caption])):
            with mock.patch.object(masking, "read_frames", return_value=[]):
                masks = build_masks("clip.mp4", info, 0, 100, detector=lambda image: np.zeros((0, 4)))
        seen = [masks.background(frame, (960, 540))[430, 300] for frame in (9, 10, 19, 20)]
        self.assertEqual(seen, [255, 0, 0, 255])
        self.assertEqual(masks.background(15, (960, 540))[200, 300], 255)


class TogetherTest(unittest.TestCase):
    """Looking for graphics and looking for people read the same frames and owe each other nothing."""

    def test_graphics_and_people_are_looked_for_at_once_for_the_same_run(self):
        info = {"width": 640, "height": 360, "fps": 30., "frameCount": 4}
        meet, tickets = threading.Barrier(2, timeout=5), []

        def graphics(*_args):
            tickets.append(stop.current())
            meet.wait()
            return None, []

        def detector(_image):
            tickets.append(stop.current())
            meet.wait()
            return np.zeros((0, 4))

        ticket = stop.Ticket()
        with mock.patch.object(masking.overlays, "find_parts", side_effect=graphics), \
                mock.patch.object(masking, "read_frames", return_value=[(0, np.zeros((360, 640, 3), np.uint8))]), \
                stop.watching(ticket):
            build_masks("clip.mp4", info, 0, 1, detector=detector)
        self.assertEqual(tickets, [ticket, ticket])

    def test_a_failed_search_for_graphics_is_still_a_failure(self):
        info = {"width": 640, "height": 360, "fps": 30., "frameCount": 4}
        with mock.patch.object(masking.overlays, "find_parts", side_effect=ValueError("no frames")), \
                mock.patch.object(masking, "read_frames", return_value=[]), self.assertRaises(ValueError):
            build_masks("clip.mp4", info, 0, 1, detector=lambda image: np.zeros((0, 4)))

    def test_the_graphics_thread_has_ended_when_the_masks_return_or_raise(self):
        info = {"width": 640, "height": 360, "fps": 30., "frameCount": 4}
        frame = [(0, np.zeros((360, 640, 3), np.uint8))]

        def failing(_image):
            raise RuntimeError("detector")

        for detector, raised in ((lambda image: np.zeros((0, 4)), None), (failing, RuntimeError)):
            with self.subTest(raised=raised):
                ended = threading.Event()

                def graphics(*_args):
                    time.sleep(.5)      # still reading when the detector is done
                    ended.set()
                    return None, []

                with mock.patch.object(masking.overlays, "find_parts", side_effect=graphics), \
                        mock.patch.object(masking, "read_frames", return_value=frame):
                    if raised:
                        with self.assertRaises(raised):
                            build_masks("clip.mp4", info, 0, 1, detector=detector)
                    else:
                        build_masks("clip.mp4", info, 0, 1, detector=detector)
                    self.assertTrue(ended.is_set())


if __name__ == "__main__":
    unittest.main()
