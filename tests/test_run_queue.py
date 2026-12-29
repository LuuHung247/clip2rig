"""The line a run waits in: what calling off, ending the process and the end of a run do."""

import unittest
from unittest import mock

import server
from clip2rig import stop
from clip2rig.web import job_line, job_records, job_runs, point_api, request_book, restarting, run_queue

JOB = {"id": "a" * 32, "status": "running"}


class RunQueueTest(unittest.TestCase):
    def patch(self, *args, **kwargs):
        patcher = mock.patch.object(*args, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_a_run_called_off_while_it_waits_leaves_the_line_at_once(self):
        stopped, noted = self.patch(run_queue, "stopped"), self.patch(job_runs, "note_run")
        self.patch(job_line, "answer_reruns", {JOB["id"]})
        run_queue.leave_line(stop.Ticket(), JOB)
        stopped.assert_called_once_with(JOB)
        noted.assert_called_once_with(JOB, run_queue.CALLED_OFF)
        self.assertEqual(job_line.answer_reruns, set())

    def test_the_follows_of_a_scene_are_compared_after_each_run(self):
        self.assertIs(run_queue.follow_run, point_api.check_followed)
        self.patch(run_queue, "do_run")
        self.patch(job_records, "jobs", {})
        compared = self.patch(run_queue, "follow_run")
        run_queue.run_request(stop.Ticket(), {**JOB, "name": "clip"}, "request")
        compared.assert_called_once_with(JOB["id"])

    def test_a_run_stopped_by_a_restart_does_not_count_as_a_try(self):
        ticket = stop.Ticket()
        ticket.started, ticket.request = True, "request"
        book = self.patch(request_book, "book")
        self.patch(job_line, "leaving")
        self.patch(job_line, "executor")
        self.patch(job_line, "intake")
        self.patch(job_line, "queued_runs", {JOB["id"]: ticket})
        self.patch(job_records, "rate_changes", {})
        restarting.stop_runs_for_exit()
        book.return_value.wait.assert_called_once_with("request")


if __name__ == "__main__":
    unittest.main()
