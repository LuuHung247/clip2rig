"""Two persons read on one body: one of them owns it for the whole stretch."""

import unittest
from unittest import mock

import numpy as np

from clip2rig import shown
from tests import motion3d_fake as fake
from tools import motion3d

FLAG = "the same body as the other person"


def person(places, job="one"):
    raw = fake.raw(places, job=job)
    count = len(places)
    raw["why"] = np.array([""] * count, dtype="<U80")
    return raw


def on_one_body(one, two, frames):
    """`one` is served and read on `two`'s body; per frame the reading of one of the two is turned down."""
    for t in frames:
        for key in ("served", "kp2d", "points", "cam_t"):
            one[key][t] = two[key][t]
        loser = (one, two)[t % 3 == 0]
        loser["why"][t], loser["doubt"][t] = FLAG, True


def build(raws, shots=None):
    count = len(next(iter(raws.values()))["status"])
    record = {}
    with mock.patch.object(motion3d, "solved_camera", lambda raws: fake.camera(*(shots or [(0, count)]))):
        bodies = motion3d.build(raws, camera="still", pinned=False, record=record)[0]
    return bodies, record["shared"]


class Shared(unittest.TestCase):
    def test_two_copies_have_one_steady_owner_and_that_it_is_a_guess_is_said(self):
        one, two = person([(0, 4)] * 30), person([(0, 4)] * 30, "two")
        on_one_body(one, two, range(30))
        bodies, shared = build({"P1": one, "P2": two})
        self.assertEqual([(s["range"], s["told"]) for s in shared], [([0, 29], None)])
        owner, other = shared[0]["owner"], shared[0]["other"]
        self.assertEqual(set(bodies[owner]["kind"]), {"read"})
        self.assertNotIn(other, bodies)

    def test_a_guess_is_the_same_one_in_every_shot(self):
        one, two = person([(0, 4)] * 40), person([(0, 4)] * 40, "two")
        on_one_body(one, two, range(40))
        two["masks"][20:, 0:20, 60:100] = True      # a mask in the second shot, but on none of the joints
        _, shared = build({"P1": one, "P2": two}, [(0, 20), (20, 40)])
        self.assertEqual([(s["owner"], s["told"]) for s in shared], [("P1", None)] * 2)

    def test_the_one_who_was_there_before_owns_it_and_the_other_needs_a_pose(self):
        one, two = person([(-1, 4)] * 30), person([(1, 4)] * 30, "two")
        on_one_body(one, two, range(10, 20))
        bodies, shared = build({"P1": one, "P2": two})
        self.assertEqual(shared, [{"range": [10, 19], "owner": "P2", "other": "P1", "told": "continuity"}])
        self.assertEqual(set(bodies["P2"]["kind"]), {"read"})
        self.assertEqual(list(bodies["P1"]["kind"][10:20]), ["needsPose"] * 10)
        self.assertEqual(set(bodies["P1"]["kind"][:10]) | set(bodies["P1"]["kind"][20:]), {"read"})

    def test_people_who_are_close_but_apart_are_left_alone(self):
        one, two = person([(-.1, 4)] * 20), person([(.1, 4)] * 20, "two")
        bodies, shared = build({"P1": one, "P2": two})
        self.assertEqual(shared, [])
        self.assertTrue(all(set(b["kind"]) == {"read"} for b in bodies.values()))

    def test_a_turned_down_reading_whose_joints_are_elsewhere_is_still_fitted(self):
        one, two = person([(-1, 4)] * 30), person([(1, 4)] * 30, "two")
        one["why"][10:14], one["doubt"][10:14] = FLAG, True      # joints stay on its own body
        bodies, shared = build({"P1": one, "P2": two})
        self.assertEqual(shared, [])
        self.assertEqual(list(bodies["P1"]["kind"][10:14]), ["fitted"] * 4)

    def test_a_reading_turned_down_for_more_than_that_stays_turned_down(self):
        one, two = person([(0, 4)] * 30), person([(0, 4)] * 30, "two")
        on_one_body(one, two, range(30))
        for raw in (one, two):
            raw["why"][5] = "off its own mask, " + FLAG
            raw["doubt"][5] = True
        bodies, shared = build({"P1": one, "P2": two})
        self.assertNotEqual(bodies[shared[0]["owner"]]["kind"][5], "read")


if __name__ == "__main__":
    unittest.main()
