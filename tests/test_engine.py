"""Offline checks for the local runner. No executable, model, or socket needed."""

import io
import json
import subprocess
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from duolayer import engine
from duolayer.gguf import ModelInfo
from duolayer.planner import GPU, make_plan


EXE = Path("mock runtime/llama-server.exe")
MODEL = ModelInfo(Path("local model.gguf"), 4096, 1, "llama", 32, 512)
GPUS = [GPU("Vulkan1", "GeForce RTX 5060", 8192, 7800),
        GPU("Vulkan0", "MTT S180", 98304, 90000)]
RESULT = {"model": "duolayer", "tokens_predicted": 2, "content": " Paris."}
BUFFERS = {"Vulkan1": 256.25, "Vulkan0": 3800.0}
HEALTH = (200, {"status": "ok"})
MODELS = (200, {"data": [{"id": "duolayer"}]})


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.plan = make_plan(GPUS, MODEL, 2048, "split")
        self.logs = []
        self.mock(engine, "binary", return_value=EXE)
        self.mock(engine, "check_port")
        self.http = self.mock(engine.http.client, "HTTPConnection")
        self.popen = self.mock(engine.subprocess, "Popen")
        self.command = self.mock(engine.subprocess, "run")
        self.session = engine.Session(EXE, self.plan, log=self.logs.append)
        self.session.process = self.popen.return_value
        self.session.process.poll.return_value = None
        self.session.process.stdout = io.BytesIO()

    def mock(self, target, name, **kwargs):
        patcher = patch.object(target, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_scan_uses_only_device_listing_and_drops_inherited_options(self):
        self.mock(engine.os, "environ", new={
            "LLAMA_API_KEY": "inherited", "llama_arg_host": "example.invalid", "PATH": "local",
        })
        self.command.return_value = subprocess.CompletedProcess(
            [], 0, b"Available devices:\n  Vulkan1: GeForce RTX 5060 (8192 MiB, 7800 MiB free)\n"
        )
        self.assertEqual(engine.scan(EXE, self.logs.append), GPUS[:1])
        args, kwargs = self.command.call_args
        self.assertEqual(args[0], [str(EXE), "--list-devices"])
        self.assertEqual(kwargs["env"], {"PATH": "local"})
        self.assertEqual(kwargs["cwd"], EXE.parent)

    def test_scan_cannot_use_partial_output_after_failure_or_no_devices(self):
        for code, stdout in [(2, b"Vulkan0: MTT S180 (98304 MiB, 90000 MiB free)"),
                             (0, b"Available devices:\n  (none)")]:
            self.command.return_value = subprocess.CompletedProcess([], code, stdout)
            with self.subTest(code=code), self.assertRaises(RuntimeError):
                engine.scan(EXE, self.logs.append)

    def test_weight_buffers_only_and_no_key_in_error_tail(self):
        self.session.process.stdout = io.BytesIO(
            b"load_tensors:  Vulkan1 model buffer size = 256.25 MiB\n"
            b"llama_context: Vulkan1 compute buffer size = 12.34 MiB\n"
            b"load_tensors:  Vulkan0 model buffer size = 3800.00 MiB\n"
            b"llama_kv_cache: Vulkan0 KV buffer size = 123.00 MiB\n"
            + f"redact {self.session.key}\n".encode()
        )
        self.session._consume()
        self.assertEqual(self.session.buffers, BUFFERS)
        self.assertNotIn(self.session.key, "\n".join(self.session.tail))
        self.assertIn("双卡", engine.verify(self.plan, self.session.buffers, RESULT))

    def test_valid_text_cannot_replace_evidence_from_both_devices(self):
        for buffers in [{}, {"Vulkan0": 4100}, {"Vulkan0": 0, "Vulkan1": 4100},
                        {"Vulkan1": 100, "CUDA0": 4000}]:
            with self.subTest(buffers=buffers), self.assertRaisesRegex(RuntimeError, "Vulkan"):
                engine.verify(self.plan, buffers, RESULT)

    def test_reject_unverifiable_results_even_with_both_buffers(self):
        for change in [{"tokens_predicted": 0}, {"tokens_predicted": True},
                       {"tokens_predicted": "8"}, {"content": " "}, {"model": "other"}]:
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                engine.verify(self.plan, BUFFERS, {**RESULT, **change})

    def test_loopback_requests_send_key_only_for_authenticated_routes(self):
        connection = self.http.return_value
        response = connection.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps(RESULT).encode()
        self.session._request("/health", auth=False)
        self.assertNotIn("Authorization", connection.request.call_args.args[3])
        self.assertEqual(self.session._request("/completion", {"prompt": "x"}), (200, RESULT))
        self.assertEqual(self.http.call_args.args, ("127.0.0.1", self.session.port))
        method, route, body, headers = connection.request.call_args.args
        self.assertEqual((method, route, json.loads(body)), ("POST", "/completion", {"prompt": "x"}))
        self.assertEqual(headers["Authorization"], "Bearer " + self.session.key)
        self.assertEqual(connection.close.call_count, 2)

    def test_refuse_unprotected_or_wrong_server_before_inference(self):
        stop = Mock()
        stop.wait.return_value = stop.is_set.return_value = False
        for replies in [[HEALTH, MODELS], [HEALTH, (401, {}), (200, {"data": [{"id": "other"}]})]]:
            request = Mock(side_effect=replies)
            self.session._request = request
            with self.subTest(replies=replies), self.assertRaises(RuntimeError):
                self.session._wait_ready(stop, 5)
            self.assertNotIn("/completion", [call.args[0] for call in request.call_args_list])

    def test_authenticated_probe_requires_correct_order_and_real_result(self):
        stop = Mock()
        stop.wait.return_value = stop.is_set.return_value = False
        self.session.buffers = BUFFERS.copy()
        request = self.session._request = Mock(side_effect=[
            ConnectionRefusedError(), (503, {}), HEALTH, (401, {}), MODELS, (200, RESULT)
        ])
        self.session._wait_ready(stop, 5)
        calls = request.call_args_list
        self.assertEqual([(c.args[0], c.kwargs.get("auth", True)) for c in calls[-3:]],
                         [("/v1/models", False), ("/v1/models", True), ("/completion", True)])
        self.assertGreater(calls[-1].args[1]["n_predict"], 0)
        self.assertIn("双卡", self.logs[-1])

    def test_failed_probe_never_announces_ready_and_reaps_child(self):
        process = self.popen.return_value
        process.wait.side_effect = [subprocess.TimeoutExpired("mock", 6), 0]
        self.session._wait_ready = Mock(side_effect=RuntimeError("测试失败"))
        ready = Mock()
        with self.assertRaisesRegex(RuntimeError, "测试失败"):
            self.session.run(threading.Event(), serve=True, ready=ready)
        ready.assert_not_called()
        args, kwargs = self.popen.call_args
        self.assertEqual(args[0], [str(EXE), *self.plan.args(self.session.port)])
        self.assertNotIn(self.session.key, str(args[0]))
        self.assertEqual(kwargs["env"]["LLAMA_API_KEY"], self.session.key)
        process.terminate.assert_called_once()
        process.kill.assert_called_once()
        self.assertEqual(process.wait.call_count, 2)

    def test_cancelled_session_does_not_start_server(self):
        stop = threading.Event()
        stop.set()
        self.session.run(stop)
        self.popen.assert_not_called()
