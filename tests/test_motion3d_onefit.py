"""One fit of a shot's camera, floor and people, on made-up scenes whose answer is known."""

import unittest
from unittest import mock

import numpy as np

from clip2rig.motion3d import maths, onefit, skeleton

J = len(skeleton.NAMES)
index = skeleton.NAMES.index
TORSO, HIPS = 50., 90.
LEVEL = ("camera", np.array([0, 1., 0]), 15., onefit.AT_TIMES, 0)
DOUBTED = (onefit.SELDOM, .2)
# a stick figure: joint heights over the hips, half width
STICK = {"Spine": (15, 0), "Spine1": (28, 0), "Spine2": (40, 0), "Neck": (52, 0), "Head": (62, 0), "Shoulder": (48, 6),
         "Arm": (47, 18), "ForeArm": (20, 22), "Hand": (-5, 24), "UpLeg": (-3, 9), "Leg": (-45, 9)}


def feet(count, fps, stride, way):
    """((T, 2, 3) both ankles on the floor and between two steps, (T,) how far the body has come)."""
    step, t = .6, np.arange(count) / fps
    places = np.zeros((count, 2, 3))
    for side in (0, 1):
        phase = t / (2 * step) + side / 2
        done, swing = np.floor(phase), np.clip(2 * (phase % 1) - 1, 0, 1)
        gone = (done + .5 - .5 * np.cos(np.pi * swing) - side / 2) * 2 * stride
        places[:, side] = gone[:, None] * way + np.outer(np.sin(np.pi * swing), [0, 12, 0])
    return places, stride * t / step


def person(count, fps, start, stride=60., way=(0, 0, 1), size=1.):
    """World places (T, J, 3), cm, of somebody who walks over the floor y = 0."""
    way = maths.unit(np.array(way, float))
    side = np.cross([0, 1., 0], way)
    ankles, gone = feet(count, fps, stride / size, way)
    at = np.zeros((count, J, 3))
    at[:, 0] = gone[:, None] * way + [0, HIPS, 0]
    at[:, 0, 1] += 2 * np.sin(np.arange(count) / fps * 2 * np.pi / .6)
    for name, (high, wide) in STICK.items():
        for k, sign in (("Left", 1), ("Right", -1)) if wide else (("", 0),):
            at[:, index(k + name)] = at[:, 0] + [0, high, 0] + sign * wide * side
    for k, name in enumerate(("Left", "Right")):
        at[:, index(name + "Foot")] = ankles[:, k] + (9 - 18 * k) * side
        at[:, index(name + "ToeBase")] = at[:, index(name + "Foot")] + 15 * way
    return np.array(start, float) + size * at


def seen(places, fps, rotation, eye, lens=1., size=1., noise=.01, random=None, flat=.8):
    """What a reading made with a focal length `lens` times too short says of a person of `size` times the usual. flat: what is left of the body's depth."""
    random = random or np.random.default_rng(0)
    count = len(places)
    local = np.einsum("tji,tnj->tni", rotation, places - eye[:, None])
    root, rel = local[:, 0], local - local[:, :1]
    ray = root[:, :2] / -root[:, 2:] * lens
    turned = np.einsum("tji,tnj->tni", onefit.aimed(ray, lens), rel) / size * [1, 1, flat]
    told = -root[:, 2] / lens / size
    moved = np.linalg.norm(np.gradient(places, axis=0), axis=2) * fps / TORSO / size
    return {"rel": turned, "ray": ray, "read": np.ones(count, bool),
            "depth": told * np.exp(noise * random.normal(size=count)),
            "depth2d": told * np.exp(1.5 * noise * random.normal(size=count)),
            "speed": np.stack([moved[:, [index(k + "Foot"), index(k + "ToeBase")]] for k in ("Left", "Right")], 1)}


def shot(people, seconds=4., fps=30, lens=1., high=150., down=8., pan=0., slide=(0, 0, 0), unit=None, seed=0, flat=.8):
    """(given for onefit.fit, truth). people: arguments of person() and size; the camera looks along -z."""
    count, random = int(seconds * fps), np.random.default_rng(seed)
    share = np.linspace(0, 1, count)
    turns = np.array([maths.about("y", np.array([d]))[0] for d in pan * share])     # to the axes at the start
    first = maths.about("x", np.array([-down]))[0]
    rotation = first @ turns
    eye = np.array([0, high, 0]) + share[:, None] * slide
    places = [person(count, fps, **one) for one in people]
    persons = [seen(at, fps, rotation, eye, lens, one.get("size", 1.), random=random, flat=flat)
               for at, one in zip(places, people)]
    up = first.T @ [0, 1., 0]
    given = {"fps": fps, "turns": turns, "zoom": np.ones(count), "path": None, "persons": persons,
             "view": [(np.log(lens) + .05, .17)], "middle": np.log(lens) - .1,
             "ups": [("picture", maths.unit(up + [.02, 0, .01]), 2.5, onefit.HARDLY, 0), LEVEL]}
    if unit:
        given.update(path=(eye - eye[0]) @ first / unit)
    depth = np.array([-np.einsum("tji,tj->ti", rotation, at[:, 0] - eye)[:, 2] for at in places])
    return given, {"up": up, "floor": high, "depth": depth, "unit": unit, "lens": lens}


WALK = {"start": (-40, 0, -600), "way": (.3, 0, 1.)}
PAIR = [{"start": (-60, 0, -500), "way": (0, 0, 1.)}, {"start": (90, 0, -650), "way": (-.5, 0, .5)}]


def apart(one, two):
    return float(np.degrees(np.arccos(np.clip(np.dot(one, two), -1, 1))))


def drift(found, truth):
    """Cm a person's distance goes wrong during the shot, its mean aside."""
    off = found["depth"] - truth["depth"]
    return np.sqrt(((off - off.mean(1, keepdims=True)) ** 2).mean(1))


def off(way, degrees, random, tail=3):
    """A direction read `degrees` off, now and then (tail) far more."""
    move = random.normal(size=2) * np.radians(degrees) / np.sqrt(random.chisquare(tail) / tail)
    return maths.unit(way + onefit.tangent(way) @ move)


def any_shot(random):
    """(given, truth) of a shot of up to three people, some on something, whose evidence errs as it is said to."""
    count, lens = random.integers(1, 4), np.exp(.17 * random.normal())
    sizes = np.exp(onefit.SIZE * random.normal(size=count))
    far = random.uniform(250, 1000, count)
    people = [{"start": (random.uniform(-.3, .3) * z, random.choice([0, 0, 0, 50, 100]) if k else 0, -z),
               "way": (random.uniform(-1, 1), 0, random.uniform(-1, 1)), "stride": random.uniform(3, 70), "size": size}
              for k, (z, size) in enumerate(zip(far, sizes))]
    travels, seconds = random.random() < .5, random.uniform(.7, 2.)
    given, truth = shot(people, seconds=seconds, fps=24, lens=lens, high=150 * np.exp(.5 * random.normal()),
                        down=15 * random.normal(), pan=random.uniform(-30, 30), flat=1 / random.normal(1.25, .15),
                        slide=random.uniform(-150, 150, 3) * [1, .1, 1] if travels else (0, 0, 0),
                        unit=150. if travels else None, seed=random.integers(1 << 30))
    given.update(middle=0., view=[(np.log(lens) + .17 * random.standard_t(3), .17)],
                 ups=[("picture", off(truth["up"], 1., random), 1., onefit.SELDOM, 0),
                      LEVEL,
                      *((f"body {k}", off(truth["up"], 7., random), 7., onefit.AT_TIMES, 0) for k in range(count))])
    return given, {**truth, "sizes": sizes}


class Slopes(unittest.TestCase):
    """The hand-written derivatives against differences of the cost."""

    def setUp(self):
        self.given, _ = shot(PAIR, seconds=1., fps=15, slide=(80, 0, 0), unit=120., pan=10)
        self.given["plane"] = 1.3
        self.given["persons"][1]["read"][4:6] = False
        self.given["tied"] = .1

    def check(self, *parts, share=5e-3):
        fitted = onefit.Shot(self.given)
        up = maths.unit(np.array([.05, 1, .1]))
        x, fitted.stands = fitted.stand(fitted.start(), up, np.arange(2)[:, None] + np.zeros((2, 15), int))
        fitted.ups = [(way, sigma, onefit.SELDOM) for _, way, sigma, *_ in self.given["ups"]]
        x = x + .02 * np.random.default_rng(3).normal(size=fitted.count)
        x[onefit.UP] = 0

        def rows(move):
            turned, there = maths.unit(up + onefit.tangent(up) @ move[onefit.UP]), x + move
            there[onefit.UP] = 0
            found = onefit.Rows(fitted.count)
            for part in parts:
                part(fitted, found, there, turned)
            return found
        slope = rows(np.zeros(fitted.count)).close().gradient
        step = 1e-6 * np.eye(fitted.count)
        by_hand = np.array([(rows(d).cost - rows(-d).cost) / 2e-6 for d in step])
        np.testing.assert_allclose(slope, by_hand, atol=share * np.abs(by_hand).max())

    def test_priors_and_the_camera(self):
        self.check(lambda s, r, x, up: s._shared(r, x, up))

    def test_depth_and_smoothness(self):
        self.check(lambda s, r, x, up: s._depth(r, x, 0), lambda s, r, x, up: s._smooth(r, x, 1))

    def test_feet_on_the_ground(self):
        self.check(lambda s, r, x, up: s._heights(r, x, 1, up))

    def test_feet_that_stay(self):
        # how steeply the ray meets the floor is not followed as the floor tilts
        self.check(lambda s, r, x, up: s._still(r, x, 1, up), share=.01)


class Floor(unittest.TestCase):
    def test_a_point_under_the_floor_costs_more_than_one_over_it(self):
        given, _ = shot([WALK], seconds=1.)
        given["persons"][0]["speed"][:] = np.inf        # no foot is seen at rest
        fitted, up = onefit.Shot(given), np.array([0, 1., 0])
        x, _ = fitted.stand(fitted.start(), up, fitted.stands)

        def cost(lower):
            there, rows = x.copy(), onefit.Rows(fitted.count)
            there[onefit.FLOOR] -= lower / 100
            fitted._heights(rows, there, 0, up)
            return rows.cost
        self.assertGreater(cost(30.), 1.5 * cost(-30.))

    def test_stretches_are_told_from_noise_and_slow_drift(self):
        noise = np.random.default_rng(0).normal(size=300) * 3
        steps = np.repeat([0., 60., 0.], 100)
        self.assertEqual(onefit.stretches(noise + np.linspace(0, 15, 300), 30), [(0, 300)])
        found = onefit.stretches(steps + noise, 30)
        self.assertEqual([(round(a, -1), round(b, -1)) for a, b in found], [(0, 100), (100, 200), (200, 300)])


class Known(unittest.TestCase):
    def assertFits(self, found, truth, up=1.5, floor=8., share=.05, off=4.):
        self.assertLess(apart(found["up"], truth["up"]), up)
        self.assertLess(abs(found["floor"] - truth["floor"]), floor)
        self.assertLess(abs(np.log(found["lens"] / truth["lens"])), .08)
        self.assertLess(drift(found, truth).max(), off)
        if truth["unit"]:
            self.assertLess(abs(np.log(found["unit"] / truth["unit"])), share)

    def test_a_walk_before_a_still_camera(self):
        self.assertFits(*self.fit([WALK]))

    def test_a_lens_the_readings_were_not_made_with(self):
        self.assertFits(*self.fit([WALK], lens=1.6), off=6.)

    def test_any_frame_rate(self):
        for fps in (24, 60):
            with self.subTest(fps=fps):
                self.assertFits(*self.fit([WALK], fps=fps))

    def test_a_camera_that_turns_and_travels(self):
        self.assertFits(*self.fit([WALK], slide=(150, 10, -60), unit=180., pan=15))

    def test_two_people_read_at_the_wrong_size(self):
        found, truth = self.fit([{**PAIR[0], "size": 1.06}, {**PAIR[1], "size": .95}])
        self.assertFits(found, truth, floor=12., off=5.)
        self.assertAlmostEqual(np.log(found["sizes"][0] / found["sizes"][1]), np.log(1.06 / .95), delta=.04)

    def fit(self, *args, **kwargs):
        given, truth = shot(*args, **kwargs)
        return onefit.fit(given), truth

    def test_wrong_evidence_is_outvoted(self):
        given, truth = shot([WALK], slide=(150, 0, 0), unit=180.)
        one = given["persons"][0]
        one["depth"][20:26] *= 1.4                      # a reading that jumps
        one["speed"][50:80, 0] = 0.                     # a foot the film shows still while it steps
        given["ups"].append(("trunk", maths.unit(np.array([.4, 1, 0])), 8., onefit.AT_TIMES, 0))
        given["plane"] = truth["floor"] / truth["unit"]
        self.assertFits(onefit.fit(given), truth, up=2.5, share=.08, off=8.)

    def test_the_lens_of_a_checked_solve_stays(self):
        given, _ = shot([WALK])
        given.update(view=[(np.log(.5), .17)], middle=np.log(.4), tied=.02)
        self.assertLess(abs(np.log(onefit.fit(given)["lens"])), .06)

    def test_a_size_known_from_other_shots_is_kept(self):
        given, _ = shot([WALK])
        self.assertAlmostEqual(onefit.fit({**given, "sizes": [(np.log(1.1), .03)]})["sizes"][0], 1.1, places=3)

    def test_who_stands_on_a_stage_is_no_giant(self):
        for high in (60, 100):
            for up_there in (0, 1):
                with self.subTest(high=high, up_there=up_there):
                    people = [{**one, "start": (one["start"][0], high * (k == up_there), one["start"][2])}
                              for k, one in enumerate(PAIR)]
                    found, truth = self.fit(people, high=240.)
                    self.assertFits(found, truth, floor=20., off=6.)
                    np.testing.assert_allclose(np.log(found["sizes"]), 0, atol=.08)

    def test_a_camera_under_the_floor(self):
        self.assertFits(*self.fit([WALK], high=-40., down=-10.))

    def test_a_doubted_up_far_off_is_outvoted_or_not_sure(self):
        given, truth = shot([WALK])
        name, way, sigma, *_ = given["ups"][0]
        for axis in "xz":
            for wrong in (40., -40.):
                with self.subTest(axis=axis, wrong=wrong):
                    turned = maths.about(axis, np.array([wrong]))[0] @ way
                    ups = [(name, turned, sigma, *DOUBTED), ("body", truth["up"], 8., onefit.AT_TIMES, 0), LEVEL]
                    found = onefit.fit({**given, "ups": ups})
                    self.assertLess(apart(found["up"], truth["up"]), max(5., 1.5 * found["sure"]["up"]))

    def test_somebody_still_while_the_picture_grows_leaves_the_lens_alone(self):
        for grown in (.8, 1.1, 1.2):
            with self.subTest(grown=grown):
                given, truth = shot([{**WALK, "stride": 1e-3}])
                one, zoom = given["persons"][0], np.exp(np.linspace(0, np.log(grown), len(given["zoom"])))
                one.update(ray=one["ray"] * zoom[:, None], depth=one["depth"] / zoom, depth2d=one["depth2d"] / zoom)
                self.assertLess(abs(np.log(onefit.fit(given)["lens"])), .15)


class Levels(unittest.TestCase):
    def heights(self, people, **kwargs):
        given, truth = shot(people, **kwargs)
        found = onefit.fit(given)
        self.assertLess(abs(found["floor"] - truth["floor"]), 15.)
        return found["levels"]

    def test_people_on_one_floor_share_it_exactly(self):
        for seed in range(4):
            with self.subTest(seed=seed):
                self.assertEqual(len(self.heights(PAIR, seed=seed)), 0)

    def test_the_lowest_level_is_the_floor(self):
        for high in ((80, 0), (0, 80)):
            with self.subTest(high=high):
                people = [{**one, "start": (one["start"][0], h, one["start"][2])} for one, h in zip(PAIR, high)]
                np.testing.assert_allclose(self.heights(people, high=240.), [80.], atol=8.)

    def test_a_level_found_under_the_floor_becomes_the_floor(self):
        x = np.r_[np.zeros(onefit.FLOOR), 1.5, 0., 0., -.6, .4]
        x, stands = onefit.ranked(x, np.array([[0, 1, 2]]), 6)
        self.assertAlmostEqual(x[onefit.FLOOR], 2.1)
        np.testing.assert_allclose(x[6:], [.6, 1.])
        np.testing.assert_array_equal(stands, [[1, 0, 2]])

    def test_a_box_stepped_on_again_and_again_is_one_level(self):
        given, _ = shot([{**WALK, "stride": 1e-3}], seconds=8.)
        fitted, up = onefit.Shot(given), np.array([0, 1., 0])
        lift = 40. * (np.arange(fitted.frames) // 60 % 2)
        given["persons"][0]["rel"] = given["persons"][0]["rel"] + lift[:, None, None] * [0, 1, 0]
        stands = onefit.layouts(onefit.Shot(given), up)[-1][0]
        self.assertEqual(sorted(set(stands[0])), [0, 1])


class Sure(unittest.TestCase):
    def test_a_child_or_a_stage_is_not_known(self):
        for people in ([PAIR[0], {**PAIR[1], "size": .65}], [PAIR[0], {**PAIR[1], "start": (90, 40, -650)}]):
            found, _ = Known.fit(self, people)
            self.assertTrue(found["either"])
            self.assertGreater(found["sure"]["sizes"].max(), 1.5 * onefit.SIZE)
        self.assertFalse(Known.fit(self, PAIR)[0]["either"])

    def test_a_doubted_up_is_not_sure(self):
        given, truth = shot([WALK])
        off = maths.about("x", np.array([20.]))[0] @ truth["up"]
        sure = [onefit.fit({**given, "ups": [("picture", way, 1., *trust), ("body", truth["up"], 6., onefit.AT_TIMES, 0), LEVEL]})["sure"]
                for way, trust in ((truth["up"], (onefit.HARDLY, 0)), (off, DOUBTED))]
        self.assertGreater(sure[1]["up"], 3 * sure[0]["up"])

    def test_one_floor_or_several_is_doubt_where_only_a_level_camera_says_up(self):
        for seed in (22, 27, 108):
            with self.subTest(seed=seed):
                random = np.random.default_rng(seed)
                given, truth = shot([{"start": (random.uniform(-.3, .3) * far, high, -far),
                                      "way": (random.uniform(-1, 1), 0, random.uniform(-1, 1)),
                                      "stride": random.uniform(3, 70)}
                                     for far, high in zip(random.uniform(250, 1000, 3), (0, 30, 100))],
                                    seconds=1., fps=24, high=110., down=-24., seed=seed)
                found = onefit.fit({**given, "ups": [LEVEL]})
                self.assertGreater(found["sure"]["floor"], 45)

    def test_a_size_kept_leaves_its_doubt_in_the_rest(self):
        given, _ = shot([WALK])
        sure = [onefit.fit({**given, "sizes": [(0., sigma)]})["sure"] for sigma in (.001, .1)]
        self.assertAlmostEqual(sure[1]["sizes"][0], .1, places=3)
        self.assertGreater(sure[1]["floor"], sure[0]["floor"] + 5)

    def test_a_search_that_does_not_end_is_sure_of_nothing(self):
        given, _ = shot([WALK], seconds=1.)
        self.assertTrue(onefit.fit(given)["settled"])
        with mock.patch.object(onefit, "STEPS", 1):
            found = onefit.fit(given)
        self.assertFalse(found["settled"])
        self.assertTrue(np.isinf(found["sure"]["floor"]) and np.isinf(found["sure"]["sizes"]).all())

    def test_truth_is_within_what_is_said(self):
        off = []
        for seed in range(6):
            given, truth = shot([WALK], slide=(100, 0, 0), unit=150., seed=seed, flat=.65 + .06 * seed)
            found = onefit.fit(given)
            sure = found["sure"]
            off.append([(found["floor"] - truth["floor"]) / sure["floor"], np.log(found["unit"] / 150) / sure["unit"],
                        np.log(found["lens"]) / sure["lens"], apart(found["up"], truth["up"]) / sure["up"]])
        self.assertLess(np.abs(off).max(), 3.)

    def test_two_of_three_truths_are_within_one_stated_error_and_nineteen_of_twenty_within_two(self):
        random, wrong = np.random.default_rng(7), []
        for _ in range(40):
            given, truth = any_shot(random)
            found = onefit.fit(given)
            sure = found["sure"]
            tilt = np.degrees(onefit.tangent(truth["up"]).T @ found["up"])
            wrong += [(found["floor"] - truth["floor"]) / sure["floor"], np.log(found["lens"] / truth["lens"]) / sure["lens"],
                      *tilt / sure["up"], *np.log(found["sizes"] / truth["sizes"]) / sure["sizes"]]
            if truth["unit"]:
                wrong.append(np.log(found["unit"] / truth["unit"]) / sure["unit"])
        within = [np.mean(np.abs(wrong) < sigmas) for sigmas in (1, 2)]
        self.assertGreater(within[0], .62)
        self.assertLess(within[0], .85)
        self.assertGreater(within[1], .91)

    def test_a_path_nothing_speaks_of_has_no_length(self):
        given, _ = shot([WALK], slide=(100, 0, 0), unit=150.)
        self.assertLess(onefit.fit(given)["sure"]["unit"], .15)
        one = given["persons"][0]
        given["persons"] = [{**one, "speed": np.full_like(one["speed"], np.inf), "rel": one["rel"] + 0.,
                             "read": np.arange(len(one["read"])) < 3}]
        self.assertGreater(onefit.fit(given)["sure"]["unit"], np.log(2))

    def test_nobody_in_the_shot(self):
        found = onefit.fit(shot([])[0])
        self.assertEqual(found["depth"].shape[0], 0)
        self.assertGreater(found["sure"]["floor"], 100)


if __name__ == "__main__":
    unittest.main()
