"""The who-is-who view of a long film: each file is worked through once, and the answers are
those of the plain way of working them out."""

import random
import unittest
from unittest import mock

import numpy as np

from clip2rig.tracking import cast
from clip2rig.tracking.sam_tracking import SAME_BOX, overlap
from tests.test_cast import BLUE, LEFT, RED, RIGHT, Base, fake_scan


def plainly(anchor, tracklets, tracked, stride):
    """anchor_tracklet as one pass over each tracklet's own frames."""
    frame, point = anchor["frame"], anchor["points"][0]
    near = []
    for i, track in enumerate(tracklets):
        k = min(range(len(track["frames"])), key=lambda n: abs(track["frames"][n] - frame))
        if abs(track["frames"][k] - frame) <= stride:
            near.append((abs(track["frames"][k] - frame), i, track["boxes"][k]))
    for body in (anchor.get("box"), tracked.get(frame)):
        if body is not None:
            found = [(gap, -overlap(np.asarray(body, float), np.asarray(box, float)), i) for gap, i, box in near]
            found = [item for item in found if -item[1] >= SAME_BOX]
            if found:
                return min(found)[2]
    holding = [(gap, (b[2] - b[0]) * (b[3] - b[1]), i) for gap, i, b in near
               if b[0] <= point[0] <= b[2] and b[1] <= point[1] <= b[3]]
    return min(holding)[2] if holding else None


class AnchorTest(unittest.TestCase):
    def test_the_tracklet_an_anchor_points_at_is_the_plain_one(self):
        chance, found = random.Random(1), 0
        for _ in range(400):
            tracklets = []
            for _ in range(chance.randrange(0, 9)):
                frames = [chance.randrange(0, 40) for _ in range(chance.randrange(1, 7))]
                boxes = [[x, 0, x + chance.choice((20, 40)), 100] for x in (chance.randrange(0, 60) for _ in frames)]
                tracklets.append({"frames": frames, "boxes": boxes})
            frame = chance.randrange(0, 40)
            anchor = {"frame": frame, "points": [[chance.randrange(0, 90), 50]],
                      **({"box": [20, 0, 50, 100]} if chance.random() < .3 else {})}
            tracked = {frame: [30, 0, 60, 100]} if chance.random() < .5 else {}
            expected = plainly(anchor, tracklets, tracked, 3)
            found += expected is not None
            self.assertEqual(cast.anchor_tracklet(anchor, tracklets, tracked, 3), expected)
            self.assertEqual(cast.anchor_tracklet(anchor, tracklets, tracked, 3, cast.frame_row(tracklets)), expected)
        self.assertGreater(found, 50)


class ReadTest(Base):
    def reads_of_the_rig(self, people):
        """How often one ranking parses the first member's rig.json, with this many people a shot."""
        (self.scenes / f"{'b' * 32}.cast" / cast.SHOWN_FILE).unlink(missing_ok=True)
        scan = fake_scan({shot: [(box, colour) for _ in range(people) for box, colour in ((LEFT, RED), (RIGHT, BLUE))]
                          for shot in (0, 1)})
        with mock.patch.object(cast, "_read", wraps=cast._read) as read:
            deck = self.cast()
            self.assertTrue(deck.rank(scan))
            deck.settled(scan)
        return sum(call.args[0] == self.jobs / "alpha" / "rig.json" for call in read.call_args_list)

    def test_the_rig_is_parsed_a_fixed_number_of_times_however_many_people_are_seen(self):
        self.assertTrue((self.jobs / "alpha" / "rig.json").is_file())
        few, many = self.reads_of_the_rig(1), self.reads_of_the_rig(30)
        self.assertEqual(few, many)
        self.assertLessEqual(many, 2)       # once for the cuts, once for who is shown

    def test_an_edited_rig_is_noticed_at_once(self):
        deck = self.cast()
        self.assertEqual(deck.cuts(), [0, 30, 60])
        for cuts in ((0, 40, 60), (0, 20, 60)):     # the second is as long as the first
            self.write_cuts("alpha", cuts)
            self.assertEqual(deck.cuts(), list(cuts))
        (self.jobs / "alpha" / "rig.json").unlink()
        self.assertEqual(deck.cuts(), [0, 60])      # as for any deck without a result


if __name__ == "__main__":
    unittest.main()
