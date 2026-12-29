"""A request that only reads never fails for good because another program holds the card."""

import json
import unittest
from io import BytesIO
from unittest import mock
from urllib.error import HTTPError

import server
from clip2rig.web import webapp, job_line, job_runs, frames_api
from clip2rig import agent_queue, card
from clip2rig.tracking import detectors
from tests.test_interchange_api import HOST, Base
from tools import rig_mcp, rig_route_state, rigctl, rigctl_server, rig_mcp_server

FULL = RuntimeError("CUBLAS failure 3: the resource allocation failed ; expr=cublasCreate(cublas_handle);")
QUEUE = {"tasks": [], "checks": [], "visible_ratio": 1.}


class Words(unittest.TestCase):
    def test_what_onnx_runtime_says_of_a_full_card_counts(self):
        for text in ("[ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : cudaCall CUBLAS failure 3: the resource "
                     "allocation failed ; expr=cublasCreate(&handle);",
                     "CUDNN_STATUS_ALLOC_FAILED", "cudnnCreate failed: CUDNN_STATUS_OUT_OF_MEMORY",
                     "cudaCall CUDA failure 2: out of memory ; expr=cudaStreamCreate(&stream);"):
            self.assertTrue(card.out_of_memory(RuntimeError(text)), text)


class Fallback(unittest.TestCase):
    def test_a_session_may_not_go_on_on_the_cpu_by_itself(self):
        session = mock.Mock(get_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
        detectors.on_card(mock.Mock(session=session), "cuda")
        session.disable_fallback.assert_called_once_with()


class Reads(Base):
    def ask(self, *built, path="videos/alpha/agent"):
        with mock.patch.object(agent_queue, "cached", return_value=None), \
                mock.patch.object(agent_queue, "build", side_effect=built) as build, \
                mock.patch.object(frames_api, "CARD_READ_WAIT", .05), mock.patch.object(frames_api, "CARD_READ_PAUSE", .01):
            return self.get(path), build.call_count

    def test_a_card_that_stays_full_is_said_and_asked_again(self):
        response, calls = self.ask(*[FULL] * 100)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json["error"], frames_api.CARD_READING)
        self.assertIn("is busy", response.json["error"])
        self.assertGreater(int(response.headers["Retry-After"]), 0)
        self.assertNotIn("tasks", response.json)        # never taken for "nothing to ask"
        self.assertGreater(calls, 1)

    def test_a_card_freed_in_time_answers(self):
        response, calls = self.ask(FULL, QUEUE)
        self.assertEqual((response.status_code, calls, response.json["tasks"]), (200, 2, []))

    def test_any_other_failure_is_still_a_failure(self):
        with mock.patch.dict(webapp.app.config, PROPAGATE_EXCEPTIONS=False):
            response, calls = self.ask(RuntimeError("boom"))
        self.assertEqual((response.status_code, calls), (500, 1))


class StoredAtTheEnd(Base):
    def test_the_queue_is_made_with_the_card_of_the_worker(self):
        detector = object()
        with mock.patch.object(agent_queue, "cached", return_value=None), \
                mock.patch.object(agent_queue, "build") as build, \
                mock.patch.object(detectors, "models", return_value=(detector, None)):
            job_runs.store_agent_queue("alpha")
        self.assertIs(build.call_args.kwargs["detector"], detector)

    def test_one_that_cannot_be_made_is_left_for_the_request(self):
        with mock.patch.object(agent_queue, "cached", return_value=None), \
                mock.patch.object(detectors, "models", side_effect=FULL), \
                self.assertLogs(webapp.app.logger, level="WARNING"):
            job_runs.store_agent_queue("alpha")

    def test_it_follows_a_run_only_in_the_running_app(self):
        with mock.patch.object(job_line, "executor") as executor:
            job_runs.queue_after_run("alpha")
            executor.submit.assert_not_called()
            with mock.patch.object(job_runs, "queue_after_tracking", True):
                job_runs.queue_after_run("alpha")
            executor.submit.assert_called_once_with(job_runs.store_agent_queue, "alpha")


def busy(retry="0"):
    headers = {"Retry-After": retry} if retry is not None else {}
    return HTTPError("u", 503, "busy", headers, BytesIO(json.dumps({"error": "The graphics card is busy."}).encode()))


class Answer(BytesIO):
    headers = {}


class Clients(unittest.TestCase):
    def setUp(self):
        for module in (rigctl_server, rig_mcp_server):       # what the last command left says nothing of this one
            for patch in (mock.patch.object(module, "PATIENCE", None), mock.patch.object(module, "WAITS", False)):
                patch.start()
                self.addCleanup(patch.stop)

    def forever(self, module, seconds):
        asked, clock = [], [1000.]

        def answer(*_args, **_kwargs):
            asked.append(clock[0])
            raise busy("15")

        def sleep(pause):
            clock[0] += pause

        with mock.patch.object(module, "urlopen", answer), mock.patch.object(rig_route_state.time, "sleep", sleep), \
                mock.patch.object(rig_route_state.time, "monotonic", lambda: clock[0]):
            module.PATIENCE = None if seconds is None else 1000. + seconds
            with self.assertRaises((SystemExit, rig_mcp_server.ToolError)) as said:
                module.call("/api/x")
        self.assertIn("is busy", str(said.exception))
        return len(asked), clock[0] - 1000.

    def test_a_busy_card_is_asked_again_under_one_deadline_only(self):
        for module in (rigctl_server, rig_mcp_server):
            for seconds, expected in ((None, (3, 30.)), (10, (2, 10.))):
                with self.subTest(module=module.__name__, seconds=seconds):
                    module.WAITS = False
                    self.assertEqual(self.forever(module, seconds), expected)

    def test_rigctl_asks_again(self):
        with mock.patch.object(rigctl_server, "urlopen", side_effect=[busy(), Answer(b'{"tasks": []}')]):
            self.assertEqual(rigctl_server.call("/api/x"), {"tasks": []})

    def test_the_agent_tool_asks_again(self):
        with mock.patch.object(rig_mcp_server, "urlopen", side_effect=[busy(), Answer(b'{"tasks": []}')]):
            self.assertEqual(rig_mcp_server.call("/api/x"), {"tasks": []})

    def test_a_card_busy_for_good_is_an_error_not_an_empty_answer(self):
        with mock.patch.object(rig_route_state, "BUSY_SECONDS", -1), \
                mock.patch.object(rigctl_server, "urlopen", side_effect=lambda *a, **k: (_ for _ in ()).throw(busy())), \
                self.assertRaisesRegex(SystemExit, "is busy"):
            rigctl_server.call("/api/x")
        rigctl_server.WAITS = rig_mcp_server.WAITS = False
        with mock.patch.object(rig_route_state, "BUSY_SECONDS", -1), \
                mock.patch.object(rig_mcp_server, "urlopen", side_effect=lambda *a, **k: (_ for _ in ()).throw(busy())), \
                self.assertRaisesRegex(rig_mcp_server.ToolError, "is busy"):
            rig_mcp_server.call("/api/x")

    def test_a_refusal_without_retry_after_is_not_asked_again(self):
        with mock.patch.object(rigctl_server, "urlopen", side_effect=[busy(None)]), self.assertRaises(SystemExit):
            rigctl_server.call("/api/x", "POST", b"{}")


if __name__ == "__main__":
    unittest.main()
