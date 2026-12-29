"""A 2D shot linked into the shared world stands its figures on its own plane.

Its cameras are moved by the link (camera.json "world"), so the plane its
characters stand on is moved with them: it is no longer the world's z = 0."""

import unittest

import numpy as np

from clip2rig.camera import geometry, schema as camera_schema
from clip2rig.camera.export import common as camera_common
from clip2rig.interchange import place, readback, schema
from tests import export_samples
from tests.export_case import Case
from tools import rig_qa_world, scene_film_world

FORMATS = ("json", "moho", "gltf", "blender", "bvh", "spine", "aftereffects", "csv")
TURN_Y = [2 ** -.5, 0, 2 ** -.5, 0]                 # 90 degrees about y
STILL = [1, 0, 0, 0]


def link(scale, rotation, position):
    return {"scale": scale, "rotation": rotation, "position": position, "method": "scene", "confidence": "low"}


def by_hand(kind, world):
    """One person, hips on the image centre, every other joint at (.5, .25), seen by one camera."""
    doc = export_samples.document()
    count = doc["frameCount"]
    person = doc["characters"][0]
    positions = {name: [[0, 0] if name == "hips" else [.5, .25]] * count for name in person["positions"]}
    person = {**person, "positions": positions, "scale": [1.] * count, "present": [True] * count}
    frames = [camera_schema.frame_entry(t, (0, 0, 1), STILL, 90) for t in range(count)]
    shot = camera_schema.shot_entry(0, 0, count, kind, frames, confidence="high")
    camera = {**doc["camera"], "shots": [{**shot, **({"world": world} if world else {})}]}
    return schema.validate({**doc, "cuts": [], "camera": camera, "characters": [person]})


def in_world(doc):
    keys, _clips = camera_common.timeline(doc["camera"])
    person = doc["characters"][0]
    world = place.world_points(doc, person, [k.position for k in keys], [k.rotation for k in keys],
                               [k.fov_y for k in keys], linked=True)
    names = [j["name"] for j in person["joints"]]
    return world[0, names.index("hips")], world[0, names.index("neck")]




def linked(mode="foreshortened"):
    """The sample document, its planar shot placed tilted, far and large in the world."""
    doc = export_samples.document(mode=mode)
    link = {"scale": 7.3, "position": [-34., -10., -1.7], "method": "scene", "confidence": "low",
            "rotation": geometry.quat_from_matrix(geometry.matrix_from_euler(.27, -.22, .02)).tolist()}
    flat, other = doc["camera"]["shots"]
    # A close head: a circle large enough that a tilted plane shows in its size.
    people = [{**c, "headRadius": [3 * r for r in c["headRadius"]]} for c in doc["characters"]]
    return schema.validate({**doc, "characters": people,
                            "camera": {**doc["camera"], "shots": [{**flat, "world": link}, other]}})


class Placement(unittest.TestCase):
    def test_every_joint_of_a_flat_shot_is_on_one_plane_facing_its_camera(self):
        doc = linked()
        keys, clips = camera_common.timeline(doc["camera"])
        person = doc["characters"][0]
        world = place.world_points(doc, person, [k.position for k in keys], [k.rotation for k in keys],
                                   [k.fov_y for k in keys], linked=True)
        for t in range(clips[0].start, clips[0].end):
            axis = geometry.matrix_from_quat(keys[t].rotation)[:, 2]
            depth = -(world[t] - keys[t].position) @ axis
            self.assertLess(np.ptp(depth) / depth.mean(), 1e-6, f"frame {t}")


class PlacementByHand(unittest.TestCase):
    """Written out by hand: lens 90 degrees, so the plane one unit ahead is two units
    tall, and the camera at (0, 0, 1) in its shot's space."""

    def check(self, doc, hips, neck):
        got = in_world(doc)
        np.testing.assert_allclose(got[0], hips, atol=1e-5)
        np.testing.assert_allclose(got[1], neck, atol=1e-5)

    def test_a_flat_shot_stands_on_its_linked_plane(self):
        # The plane x = 10, the camera at (12, 0, 0) looking towards -x.
        self.check(by_hand("planar", link(2., TURN_Y, [10, 0, 0])), [10, 0, 0], [10, .5, -1])
        # The plane z = 5, the camera at (-4, 3, 7).
        self.check(by_hand("planar", link(2., STILL, [-4, 3, 5])), [-4, 3, 5], [-3, 3.5, 5])


class OwnSpace(unittest.TestCase):
    """The comparison film and the quality check place people with each shot's own cameras."""

    def test_their_people_stand_on_the_shot_s_own_plane(self):
        doc = linked()
        positions, rotations, fov, _known = rig_qa_world.camera_arrays(doc["camera"], doc["frameCount"])
        flat = slice(0, doc["camera"]["shots"][0]["end"])
        for person in (place.world_points(doc, doc["characters"][0], positions, rotations, fov),
                       scene_film_world.Scene(doc).people[0].world):
            self.assertLess(np.abs(person[flat][..., 2]).max(), 1e-6)


class Exports(Case):
    def test_every_format_reads_back(self):
        for mode in export_samples.MODES:
            doc = linked(mode)
            for key in FORMATS:
                with self.subTest(mode=mode, format=key):
                    readback.verify(self.expect(key, doc), key, self.write(key, doc))


if __name__ == "__main__":
    unittest.main()
