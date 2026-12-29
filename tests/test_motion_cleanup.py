import math
import unittest

from clip2rig.motion.motion_cleanup import cleanup_human
from clip2rig.motion.readings import label_edge_blips
from clip2rig.motion.fixed_bones import fixed_rig


def sample():
    frames = []
    for i in range(32):
        x = i * 4
        status = "inferred" if 12 <= i < 21 else "tracked"
        joints = {name: {"x": x + dx, "y": y, "status": status} for name, dx, y in (
            ("pelvis", 100, 180), ("neck", 100, 110), ("nose", 106, 80),
        )}
        if i == 7:
            joints["nose"]["x"] += 190
        if i == 26:
            joints["pelvis"]["x"] = 1800
        frames.append({"frame": i, "joints": joints})
    return {
        "method": "MediaPipe Full", "fps": 30, "width": 1280, "height": 720,
        "bones": [["pelvis", "neck"], ["neck", "nose"]], "frames": frames,
    }


def short_tracks():
    """One body walking through 16 frames that the tracker holds in pieces of 4,
    each shorter than what a single appearance must last (.2 s = 6 frames)."""
    data = sample()
    frames = [{"frame": i, "section": i // 4, "joints": {
        name: {"x": 100 + dx + i * 4, "y": y, "status": "tracked"}
        for name, dx, y in (("pelvis", 0, 180), ("neck", 0, 110), ("nose", 6, 80))}} for i in range(16)]
    return {**data, "frames": frames}


class MotionCleanupTests(unittest.TestCase):
    def test_a_body_seen_all_through_a_shot_is_shown_however_often_its_track_changed(self):
        data = short_tracks()
        frames = cleanup_human(data)["frames"]
        self.assertTrue(all(frame["available"] for frame in frames))
        self.assertTrue(all(frame["joints"]["neck"]["status"] == "tracked" for frame in frames))

    def test_a_short_track_that_is_somewhere_else_is_still_a_flash(self):
        data = short_tracks()
        for frame in data["frames"][8:12]:
            for joint in frame["joints"].values():
                joint["x"] += 700
        shown = [frame["available"] for frame in cleanup_human(data)["frames"]]
        self.assertEqual(shown[8:12], [False] * 4)

    def test_a_cut_ends_what_is_seen_all_through(self):
        frames = cleanup_human({**short_tracks(), "cuts": [4]})["frames"]
        self.assertEqual([frame["available"] for frame in frames], [False] * 4 + [True] * 12)

    def test_subject_cleanup_does_not_bridge_tracks(self):
        data = sample()
        for i, frame in enumerate(data["frames"]):
            frame["section"] = 0 if i < 8 else 1
        for name in ("pelvis", "neck"):
            data["frames"][8]["joints"][name]["status"] = "missing"
        frames = cleanup_human(data)["frames"]
        self.assertTrue(frames[7]["available"])
        self.assertFalse(frames[8]["available"])
        # Frames 9-11 are a 3-frame island before a long loss and stay hidden.
        self.assertFalse(frames[9]["available"])
        self.assertTrue(frames[22]["available"])

    def test_drops_isolated_spike_and_keeps_only_short_gaps_visible(self):
        data = cleanup_human(sample())
        frames = data["frames"]
        self.assertLess(frames[7]["joints"]["nose"]["x"], 150)
        self.assertFalse(frames[16]["available"])
        # Hidden frames ease from the last pose to the next instead of snapping.
        path = [frames[i]["joints"]["pelvis"]["x"] for i in range(11, 22)]
        self.assertTrue(all(b >= a - 1e-9 for a, b in zip(path, path[1:])))
        self.assertLess(max(abs(b - a) for a, b in zip(path, path[1:])), 12)
        self.assertEqual(frames[16]["joints"]["pelvis"]["status"], "missing")
        self.assertTrue(frames[26]["available"])
        self.assertLess(frames[26]["joints"]["pelvis"]["x"], 300)

    def test_fixed_preview_keeps_bone_length_through_missing_frames(self):
        data = fixed_rig(cleanup_human(sample()))
        for start, end in data["bones"]:
            lengths = []
            for frame in data["frames"]:
                a, b = frame["joints"][start], frame["joints"][end]
                lengths.append(math.hypot(a["x"] - b["x"], a["y"] - b["y"]))
            self.assertAlmostEqual(min(lengths), max(lengths), places=8)

    def test_out_of_view_gap_holds_the_pose_until_the_subject_returns(self):
        data = sample()
        for frame in data["frames"][12:21]:
            frame["subjectPresence"] = "out_of_view"
        clean = cleanup_human(data)
        for rig in (clean, fixed_rig(clean)):
            frames = rig["frames"]
            self.assertFalse(frames[20]["available"])
            self.assertTrue(frames[21]["available"])
            self.assertEqual(frames[11]["joints"]["pelvis"]["x"], frames[20]["joints"]["pelvis"]["x"])

    def test_a_blip_into_the_picture_between_readings_outside_it_is_not_measured(self):
        def rig(heights):
            return {"fps": 30, "width": 100, "height": 100, "frames": [
                {"joints": {"left_front_paw": {"x": 50.0, "y": float(y), "status": "tracked"}}} for y in heights]}

        # In the picture: at the start, for two frames between two exits, then for good.
        raw = rig([50, -9, 50, 50, -9, *[50] * 8])

        labelled = label_edge_blips(raw, raw)

        states = [f["joints"]["left_front_paw"]["status"] for f in labelled["frames"]]
        self.assertEqual(states, ["tracked"] * 2 + ["inferred"] * 2 + ["tracked"] * 9)
        self.assertEqual(labelled["frames"][2]["joints"]["left_front_paw"]["y"], 50.0)
        self.assertEqual(raw["frames"][2]["joints"]["left_front_paw"]["status"], "tracked")


if __name__ == "__main__":
    unittest.main()
