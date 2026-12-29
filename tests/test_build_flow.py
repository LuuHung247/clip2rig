"""Taking a video in, calling a run off and a full card: none of them waits behind the line of runs."""

from functools import partial
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

import server
from clip2rig.web import (
    job_records, job_line, request_book, video_api, camera_jobs, check_runs, quality_api, cast_scanning,
    job_runs, run_queue, builds_api, restarting,
)
from clip2rig import ledger, stop
from clip2rig.tracking import frame_stream
from clip2rig.tracking.memory import JobExecutor
from tests.test_interchange_api import HOST, MEDIA
from tests.test_scene_build import Fixture


def until(ready, seconds=10):
    end = time.monotonic() + seconds
    while not ready():
        if time.monotonic() > end:
            raise AssertionError("not in time")
        time.sleep(.02)


def clip(folder, seconds=4):
    """A real small video for a real ffmpeg to decode."""
    path = Path(folder) / "clip.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", f"testsrc=s=64x36:r=25:d={seconds}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


class Stopping(unittest.TestCase):
    """clip2rig.stop with real child processes."""

    def test_setting_the_ticket_kills_the_child_and_the_run_stops_at_once(self):
        ticket, child = stop.Ticket(), subprocess.Popen(["sleep", "30"], stdout=subprocess.PIPE)
        self.addCleanup(child.kill)
        threading.Timer(.3, ticket.set).start()
        started = time.monotonic()
        with self.assertRaises(stop.Stopped), stop.watching(ticket), stop.child(child):
            child.stdout.read()         # blocked on the child, as a decode is
            stop.check()
        self.assertLess(time.monotonic() - started, 5)
        self.assertIsNotNone(child.wait(2))
        child.stdout.close()

    def test_a_decode_stops_between_two_frames_and_its_ffmpeg_is_gone(self):
        ticket, seen, children = stop.Ticket(), [], []
        real = subprocess.Popen

        def kept(*args, **kwargs):
            children.append(real(*args, **kwargs))
            return children[-1]

        with tempfile.TemporaryDirectory() as folder:
            video = clip(folder)
            with mock.patch.object(frame_stream.subprocess, "Popen", kept), \
                    self.assertRaises(stop.Stopped), stop.watching(ticket):
                for index, _frame in frame_stream.frames(video, 64, 36, [(0, 100)]):
                    seen.append(index)
                    if index == 3:
                        ticket.set()
        self.assertEqual(seen, [0, 1, 2, 3])
        self.assertIsNotNone(children[0].poll())

    def test_nothing_stops_without_a_ticket_or_once_the_run_is_finishing(self):
        stop.check()
        ticket = stop.Ticket()
        ticket.set()
        with stop.watching(ticket):
            stop.finishing()
            stop.check()


class Intake(Fixture):
    """With the real line of runs, held by one that does not end."""

    def setUp(self):
        self.release = threading.Event()
        line = job_line.executor.submit(self.release.wait, 30)
        super().setUp()         # from here submit is a stand-in that only notes what was asked
        self.addCleanup(line.result, 10)
        self.addCleanup(self.release.set)

    def upload(self, data, name="note.mp4"):
        return self.client.post("/api/videos", headers={**HOST, "X-Video-Name": name}, data=data)

    def test_a_wrong_file_gets_its_reason_while_a_run_holds_the_line(self):
        answer = self.upload(b"just one line of text\n")
        self.assertEqual(answer.status_code, 202)
        job = job_records.jobs[answer.get_json()["id"]]
        until(lambda: job["status"] == "error")
        self.assertIn("video", job["error"])
        self.assertEqual(self.queue, [])

    def test_a_video_is_ready_while_a_run_holds_the_line(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"CLIP2RIG_ENCODER": "x264"}):
            answer = self.upload(clip(folder, 1).read_bytes())
            job = job_records.jobs[answer.get_json()["id"]]
            until(lambda: job["status"] in ("ready", "error"), 30)
        self.assertEqual((job["status"], job["media"]["frameCount"]), ("ready", 25))

    def test_runs_in_the_line_never_refuse_an_upload(self):
        for number in range(5):
            job_records.jobs[f"busy{number}"] = {"id": f"busy{number}", "name": "b", "status": "running", "createdAt": 1.}
        self.assertEqual(self.upload(b"x").status_code, 202)

    def test_the_page_is_told_the_place_of_each_person_in_the_line(self):
        made = self.start(1, 2).get_json()
        self.assertEqual([p["place"] for p in made["people"]], [1, 2])
        self.assertEqual(self.get(f"videos/{made['people'][1]['job']}").get_json()["queuePlace"], 2)
        self.drain(1)
        people = self.build(made["id"])["people"]
        self.assertEqual([p["place"] for p in people], [None, 1])


class Cancel(Fixture):
    def test_a_waiting_run_leaves_the_line_at_once(self):
        made = self.start(1, 2).get_json()
        second = made["people"][1]["job"]
        self.client.delete(f"/api/scene-builds/{made['id']}/people/{second}", headers=HOST, json={"by": "user"})
        self.assertEqual(job_records.jobs[second]["status"], "ready")

    def test_the_real_line_drops_the_future(self):
        release = threading.Event()
        real = partial(JobExecutor.submit, job_line.executor)     # the fixture's stand-in notes only
        line = real(release.wait, 30)
        self.addCleanup(line.result, 10)
        self.addCleanup(release.set)
        ran = []
        ticket = stop.Ticket()
        job = {"id": "vid", "status": "running"}
        ticket.future = real(ran.append, 1)
        ticket.on_stop = lambda: run_queue.leave_line(ticket, job)
        ticket.set()
        self.assertTrue(ticket.future.cancelled())
        self.assertEqual(job["status"], "ready")
        self.assertEqual(ran, [])


class Running(Fixture):
    """A real run on a real thread, decoding with a real ffmpeg, called off in the middle."""

    def test_cancelling_the_build_stops_the_run_and_leaves_no_result(self):
        real_run = self.run_job
        video = clip(self.jobs / "vid")
        shutil.copy(video, self.jobs / "vid" / "preview.mp4")
        reading, threads = threading.Event(), []

        def slow_pose(path, info, marks, report, *args, **kwargs):
            for index, _frame in frame_stream.frames(path, 64, 36, [(0, 100)]):
                report("pose", index / 100)
                reading.set()
                time.sleep(.05)
            raise AssertionError("the run was not stopped")

        def on_a_thread(run, *args):
            threads.append(threading.Thread(target=run, args=args, daemon=True))
            threads[-1].start()

        with mock.patch.object(job_runs, "run_job", real_run), mock.patch.object(job_runs, "subject_pose", slow_pose), \
                mock.patch.object(job_line.executor, "submit", on_a_thread):
            made = self.start(1).get_json()
            self.assertTrue(reading.wait(10))
            started = time.monotonic()
            self.client.delete(f"/api/scene-builds/{made['id']}", headers=HOST, json={"by": "user"})
            threads[0].join(10)
        self.assertFalse(threads[0].is_alive())
        self.assertLess(time.monotonic() - started, 3)
        job = job_records.jobs["vid"]
        self.assertEqual((job["status"], job["error"]), ("ready", None))
        self.assertFalse((self.jobs / "vid" / "rig.json").exists())
        self.assertFalse(job_line.scene_builds.busy())

    def setUp(self):
        self.run_job = job_runs.run_job
        super().setUp()


class FullCard(Fixture):
    class OutOfMemoryError(RuntimeError):
        pass

    def setUp(self):
        self.run_job = job_runs.run_job
        super().setUp()
        self.job = job_records.jobs["vid"]
        self.job["status"] = "running"

    def run_rig(self, raised, free=(None,), ticket=None):
        """free: what the card meter reads, the last value from then on."""
        marks = {1: [[5, 5]]}
        readings = list(free)
        with mock.patch.object(job_runs, "run_job", self.run_job), \
                mock.patch.object(job_runs, "subject_pose", side_effect=raised) as pose, \
                mock.patch.object(job_line.card, "free", lambda: readings.pop(0) if len(readings) > 1 else readings[0]), \
                mock.patch.object(job_line.card, "POLL", .01), mock.patch.object(job_line.card, "PAUSES", (0., .01, .01)), \
                mock.patch.object(cast_scanning.memory, "release_card"), \
                stop.watching(ticket or stop.Ticket()):
            self.run_job(self.job, "subject", marks, job_runs.stages_of(self.job, "subject", False))
        return pose.call_count

    def test_it_waits_with_a_word_and_runs_once_more(self):
        said, real = [], job_records.state

        def noted(job, **fields):
            if fields.get("note"):
                said.append((fields["note"], check_runs.processing()))
            real(job, **fields)

        with mock.patch.object(job_records, "state", noted):
            calls = self.run_rig([self.OutOfMemoryError("x"), ValueError("Run finished.")], (0, 0, 4 * job_line.card.GB))
        self.assertEqual(calls, 2)
        self.assertTrue(said)
        for text, busy in said:
            self.assertRegex(text, r"^The graphics card is busy: about [\d.]+ GB needed, 0\.0 GB free, waiting$")
            self.assertFalse(busy)      # nothing that needs no card is held back while it waits
        self.assertNotIn("note", self.job)

    def test_a_card_that_never_frees_says_what_to_close(self):
        with mock.patch.object(job_line.card, "LIMIT", .05), \
                mock.patch.object(job_line.card, "programs", lambda: [(1, 3 * 1024 ** 3)]):
            calls = self.run_rig([self.OutOfMemoryError("x")] * 2, (0,))
        self.assertEqual((calls, self.job["status"]), (1, "ready"))
        self.assertTrue(self.job["error"].startswith(job_runs.CARD_FULL), self.job["error"])
        self.assertIn("Close Moho, Blender, games", self.job["error"])
        self.assertNotIn("note", self.job)

    def test_a_second_failure_on_a_card_of_unknown_holder_offers_to_run_again(self):
        calls = self.run_rig([self.OutOfMemoryError("x")] * 9)
        self.assertEqual((calls, self.job["status"]), (4, "ready"))
        self.assertIn("The graphics card ran out of memory. It is not clear", self.job["error"])

    def test_the_wait_is_cancelled_with_the_run(self):
        ticket = stop.Ticket()
        threading.Timer(.5, ticket.set).start()
        started = time.monotonic()
        with self.assertRaises(stop.Stopped):
            self.run_rig([self.OutOfMemoryError("x")] * 2, (0,), ticket)
        self.assertLess(time.monotonic() - started, 5)
        self.assertNotIn("note", self.job)

    def test_the_server_waits_minutes_not_seconds(self):
        self.assertGreaterEqual(job_line.card.LIMIT, 300)


class TooBig(FullCard):
    """The card has nobody else on it, and the video still does not fit."""

    def run_alone(self, alone):
        with mock.patch.object(job_runs, "card_free", side_effect=alone * 3):
            return self.run_rig([self.OutOfMemoryError("x")] * 9)

    def test_two_failures_at_one_step_on_a_free_card_end_it(self):
        self.assertEqual((self.run_alone([True, True]), self.job["error"]), (2, job_runs.TOO_BIG))

    def test_while_somebody_else_holds_the_card_it_is_not_the_video(self):
        self.assertEqual(self.run_alone([False, False]), 4)
        self.assertTrue(self.job["error"].startswith(job_runs.CARD_FULL), self.job["error"])


class SingleRun(Fixture):
    """A run started on the studio page, with no build behind it."""

    def setUp(self):
        super().setUp()
        for patch in (
                mock.patch.object(cast_scanning, "serving_process", lambda: True),
                mock.patch.object(builds_api, "serving_process", lambda: True),
                mock.patch.object(restarting, "serving_process", lambda: True),
                mock.patch.object(server, "serving_process", lambda: True)):
            patch.start()
            self.addCleanup(patch.stop)

    def track(self):
        return self.client.post("/api/videos/vid/track", headers=HOST,
                                json={"mode": "subject", "by": "user", "anchors": [{"frame": 1, "points": [[5, 5]]}]})

    def restart(self):
        self.queue.clear()
        job_line.queued_runs.clear()
        job_records.jobs.clear()
        job_line.scene_builds.tickets.clear()
        restarting.take_up_what_was_left()

    def cut_twice(self):
        row = request_book.book().open()[0]
        request_book.book().start(row["id"])
        request_book.book().start(row["id"])
        self.restart()

    def test_a_run_cut_short_is_taken_up_again_and_forgotten_once_it_ends(self):
        self.assertEqual(self.track().status_code, 202)
        self.restart()
        self.assertEqual(len(self.queue), 1)
        self.drain()
        self.assertEqual(job_records.jobs["vid"]["status"], "complete")
        self.restart()
        self.assertEqual(self.queue, [])

    def test_after_its_last_try_the_page_says_it_was_cut_short(self):
        self.track()
        self.cut_twice()
        self.assertEqual(self.queue, [])
        job = self.get("videos/vid").get_json()
        self.assertEqual((job["status"], job["stopped"][0]["reason"]), ("ready", ledger.CUT_SHORT))
        self.assertEqual(self.track().status_code, 202)
        self.assertNotIn("stopped", self.get("videos/vid").get_json())

    def test_a_person_of_a_build_is_taken_up_once(self):
        self.start(1)
        self.restart()
        self.assertEqual(len(self.queue), 1)

    def test_an_answer_to_who_is_who_is_still_one_after_a_restart(self):
        job_line.answer_reruns.add("vid")
        self.track()
        job_line.answer_reruns.clear()
        self.restart()
        with mock.patch.object(job_runs, "run_job", side_effect=lambda *args: self.assertEqual(
                job_line.answer_reruns, {"vid"})) as run:
            self.drain()
        run.assert_called_once()
        job_line.answer_reruns.clear()

    def test_calling_a_run_off_forgets_it(self):
        self.track()
        job_line.queued_runs["vid"].set()
        self.restart()
        self.assertEqual(self.queue, [])

    def test_a_film_that_was_stopped_says_so(self):
        store = self.jobs / "vid" / "quality"
        row = request_book.book().add("film", "vid", {"path": "/api/videos/vid/motion/film", "payload": None}, str(store))
        self.assertEqual(quality_api.asked_status(check_runs.films, store)["state"], "idle")
        request_book.book().stop(row, ledger.CUT_SHORT)
        status = quality_api.asked_status(check_runs.films, store)
        self.assertEqual((status["state"], status["error"]), ("error", ledger.CUT_SHORT))
        self.assertEqual(quality_api.asked_status(check_runs.checks, store)["state"], "idle")


class Again(Fixture):
    """Cancelled with one person done, then asked for again."""

    def cancelled_after_the_first(self):
        made = self.start(1, 2).get_json()
        self.drain(1)
        self.client.delete(f"/api/scene-builds/{made['id']}", headers=HOST, json={"by": "user"})
        self.queue.clear()
        return [p["job"] for p in made["people"]]

    def listed(self):
        return {p["id"] for p in self.get("products").get_json()["products"]}

    def test_the_person_already_done_is_used_and_nothing_is_left_beside_it(self):
        first, second = self.cancelled_after_the_first()
        again = self.start(1, 2).get_json()
        self.assertEqual(again["people"][0]["job"], first)
        self.assertEqual(len(self.queue), 1)        # only the second runs
        self.drain()
        build = self.build(again["id"])
        self.assertTrue(build["finished"])
        self.assertEqual(self.members(build["scene"]), [("P1", "N1"), ("P2", "N2")])
        self.assertEqual(self.listed(), {first, build["people"][1]["job"]})

    def test_a_copy_that_was_done_comes_back_from_the_bin(self):
        made = self.start(1, 2).get_json()
        self.drain()
        second = made["people"][1]["job"]
        build = job_line.scene_builds.load(made["id"])
        for person in build["people"]:          # cancelled before the scene was made
            person.pop("joined", None)
        job_line.scene_builds._save(build)
        for path in self.scenes.glob("*.json"):
            path.unlink()
        self.client.delete(f"/api/scene-builds/{made['id']}", headers=HOST, json={"by": "user"})
        self.assertNotIn(second, self.listed())
        again = self.start(1, 2).get_json()
        self.assertEqual([p["job"] for p in again["people"]], [p["job"] for p in made["people"]])
        self.assertEqual(self.queue, [])
        self.assertTrue(self.build(again["id"])["finished"])
        self.assertIn(second, self.listed())

    def test_another_click_is_another_run(self):
        first, _second = self.cancelled_after_the_first()
        again = self.start(3, 2).get_json()
        self.assertNotIn(first, [p["job"] for p in again["people"]])
        self.assertEqual(len(self.queue), 2)


class Kept(Fixture):
    """What the encoder could not finish is not thrown away."""

    def prepare(self, error):
        folder = self.jobs / "new"
        folder.mkdir()
        (folder / "original").write_bytes(b"film")
        request_id = request_book.book().add("prepare", "new", {"name": "a.mp4", "createdAt": 1.})
        job = {"id": "new", "name": "a.mp4", "status": "preparing", "createdAt": 1.}
        with mock.patch.object(video_api, "prepare_shared", side_effect=error):
            video_api.prepare(job, video_api.Stages(job, job_records.lock, video_api.PREPARE), request_id)
        return (folder / "original").exists(), request_book.book().get(request_id)["state"]

    def test_an_encoder_that_died_keeps_the_upload(self):
        self.assertEqual(self.prepare(subprocess.CalledProcessError(-9, ["ffmpeg"])), (True, "stopped"))

    def test_a_file_judged_bad_is_removed(self):
        self.assertEqual(self.prepare(subprocess.CalledProcessError(1, ["ffprobe"])), (False, "done"))

    def test_a_wait_for_the_card_holds_back_nothing_but_the_run_that_waits(self):
        job_line.card_waiting.set()
        self.addCleanup(job_line.card_waiting.clear)
        job_records.jobs["vid"]["status"] = "running"
        self.assertFalse(check_runs.processing())
        job_records.jobs["vid"]["status"] = "preparing"
        self.assertTrue(check_runs.processing())
        job_records.jobs["vid"]["status"] = "ready"
        with mock.patch.dict(camera_jobs.cameras.running, {"x": {}}):
            self.assertTrue(check_runs.processing())


class Progress(Fixture):
    def test_the_counted_step_has_its_name_count_and_time_left(self):
        job = job_records.jobs["vid"]
        stages = video_api.Stages(job, job_records.lock, job_runs.PLANS["subject"])
        with mock.patch("clip2rig.stages.time.time", side_effect=[100., 110., 130.]):
            stages.report("pose", .01, "1/75 new frames")
            stages.report("pose", .06, "26/75 new frames")
            stages.report("pose", .1, "49/75 new frames")
        running = job_line.running_step(job)
        # 48 frames in 30 s: 26 more take about 16 s
        self.assertEqual((running["stage"], running["count"], running["left"]), ("Read joints", "49/75", 16))

    def test_a_new_pass_over_the_frames_is_timed_afresh(self):
        job = job_records.jobs["vid"]
        stages = video_api.Stages(job, job_records.lock, job_runs.PLANS["subject"])
        with mock.patch("clip2rig.stages.time.time", side_effect=[100., 200., 500., 512.]):
            stages.report("pose", .1, "10/75 new frames")
            stages.report("pose", .15, "75/75 new frames")
            stages.report("pose", .16, "FAB reading 1/75 frame")
            self.assertIsNone(job_line.running_step(job)["left"])
            stages.report("pose", .2, "FAB reading 4/75 frame")
        self.assertEqual(job_line.running_step(job)["left"], 284)

    def test_the_weights_follow_what_the_steps_take(self):
        weights = dict(job_runs.PLANS["subject"])
        self.assertAlmostEqual(sum(weights.values()), 1.)
        self.assertGreater(weights["pose"], 2 * weights["follow"])

    def test_the_build_says_the_step_of_each_person(self):
        made = self.start(1).get_json()
        job = job_records.jobs[made["people"][0]["job"]]
        video_api.Stages(job, job_records.lock, job_runs.PLANS["subject"]).report("follow", .5, "Mark 1/1, 30/60 frame")
        person = self.build(made["id"])["people"][0]
        self.assertEqual((person["state"], person["stage"], person["count"]), ("running", "Follow person", "30/60"))


if __name__ == "__main__":
    unittest.main()
