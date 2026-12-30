"""Synthetic llama-server output. These cases make no hardware compatibility claims."""

import math
import unittest
from dataclasses import replace
from pathlib import Path

from duolayer.gguf import ModelInfo
from duolayer.planner import GPU, make_plan, parse_devices


DEVICES = """
ggml_vulkan: Found 2 Vulkan devices:
ggml_vulkan: 0 = MTT S180
Available devices:
  Vulkan0: Moore Threads MTT S180 (98304 MiB, 98304 MiB free)
  Vulkan1: NVIDIA GeForce RTX 5060 (8192 MiB, 8192 MiB free)
"""
MTT = GPU("Vulkan0", "Moore Threads MTT S180", 98304, 98304)
RTX = GPU("Vulkan1", "NVIDIA GeForce RTX 5060", 8192, 8192)
MODEL = ModelInfo(Path("模型 01.gguf"), 4096, 1, "llama", 80, 512)


class DeviceTests(unittest.TestCase):
    def test_read_inventory_and_ignore_diagnostics(self):
        output = DEVICES + """
  CPU: processor (65536 MiB, 64000 MiB free)
  Vulkan2: Intel(R) Graphics (2048 MiB, 2050 MiB free)
  Vulkan1: NVIDIA GeForce RTX 5060 (8192 MiB, 8192 MiB free)
"""
        self.assertEqual(parse_devices(output), [
            MTT, RTX, GPU("Vulkan2", "Intel(R) Graphics", 2048, 2048),
        ])
        self.assertEqual(parse_devices("Available devices:\n  (none)"), [])

    def test_conflicting_reports_for_one_device_fail(self):
        with self.assertRaisesRegex(ValueError, "Vulkan0"):
            parse_devices(DEVICES + "  Vulkan0: GeForce RTX 5060 (8192 MiB, 7000 MiB free)")
        with self.assertRaises(ValueError):
            parse_devices(DEVICES + "  vulkan0: GeForce RTX 5060 (8192 MiB, 7000 MiB free)")

    def test_identify_vendor_by_name_and_exclude_unrelated_cards(self):
        for name, expected in [
            ("摩尔线程 庐山", "mtt"), ("MTT S180", "mtt"), ("MThreads GPU", "mtt"),
            ("GeForce RTX 5060", "nvidia"), ("NVIDIA GPU", "nvidia"),
            ("Intel Arc", "other"), ("AMD Radeon", "other"),
        ]:
            with self.subTest(name=name):
                self.assertEqual(replace(RTX, name=name).vendor, expected)
        with self.assertRaises(ValueError):
            make_plan([RTX, replace(MTT, name="AMD Radeon")], MODEL, 4096, "split")

    def test_never_pair_two_backends_of_the_same_card(self):
        cuda = replace(RTX, id="CUDA0")
        musa = replace(MTT, id="MUSA0")
        for devices in ([RTX, cuda], [MTT, musa], [cuda, musa], [MTT, cuda]):
            with self.subTest(devices=devices), self.assertRaisesRegex(ValueError, "Vulkan"):
                make_plan(devices, MODEL, 4096, "split")
        plan = make_plan([cuda, RTX, musa, MTT], MODEL, 4096, "split")
        self.assertEqual(plan.devices, (RTX, MTT))


class PlacementTests(unittest.TestCase):
    def test_auto_prefers_mtt_even_when_both_cards_fit(self):
        plan = make_plan([RTX, MTT], MODEL, 4096)
        self.assertEqual(plan.devices, (MTT,))
        self.assertEqual(plan.weights, ())
        self.assertEqual(plan.need, 4608)

    def test_auto_uses_nvidia_when_mtt_missing_or_busy(self):
        for devices in ([RTX], [replace(MTT, free=2000), RTX]):
            with self.subTest(devices=devices):
                self.assertEqual(make_plan(devices, MODEL, 4096).devices, (RTX,))

    def test_forced_single_device_never_falls_back(self):
        cuda = replace(RTX, id="CUDA0")
        self.assertEqual(make_plan([MTT, cuda], MODEL, 4096, "nvidia").devices, (cuda,))
        with self.assertRaises(ValueError):
            make_plan([RTX], MODEL, 4096, "mtt")
        with self.assertRaises(ValueError):
            make_plan([MTT, RTX], replace(MODEL, size_mib=10000), 4096, "nvidia")

    def test_auto_split_fits_whole_layers_in_each_budget(self):
        model = replace(MODEL, size_mib=99_488)
        plan = make_plan([MTT, RTX], model, 4096)
        self.assertEqual(plan.devices, (RTX, MTT))
        # llama.cpp gives the first device a rounded-up number of layers.
        total = model.layers + 1
        small = math.ceil(total * plan.weights[0] / sum(plan.weights))
        for gpu, count in zip(plan.devices, (small, total - small)):
            self.assertGreater(count, 0)
            self.assertLessEqual(plan.need * count, (gpu.free - plan.reserve) * total)
        args = plan.args(8080)
        self.assertEqual(args[args.index("--device") + 1], "Vulkan1,Vulkan0")
        self.assertEqual(args[args.index("--split-mode") + 1], "layer")
        self.assertEqual(args[args.index("--tensor-split") + 1], ",".join(map(str, plan.weights)))

    def test_forced_split_orders_by_available_memory_not_nominal_size(self):
        busy = replace(MTT, free=4096)
        plan = make_plan([RTX, busy], MODEL, 4096, "split")
        self.assertEqual(plan.devices, (busy, RTX))
        self.assertEqual(len(plan.weights), 2)

    def test_unknown_cache_includes_allowance_and_explains_estimate(self):
        model = replace(MODEL, layers=None, kv_mib=None)
        plan = make_plan([MTT, RTX], model, 4096, "split")
        self.assertEqual(plan.need, model.size_mib + 2048)
        self.assertIn("未知", plan.describe())
        left, right = plan.weights
        self.assertEqual(left * (MTT.free - plan.reserve), right * (RTX.free - plan.reserve))

    def test_deduct_reserve_on_both_gpus_and_reject_empty_device(self):
        too_big = replace(MODEL, size_mib=104_000)
        with self.assertRaises(ValueError):
            make_plan([RTX, MTT], too_big, 4096, reserve=1536)
        with self.assertRaises(ValueError):
            make_plan([replace(RTX, free=1536), MTT], MODEL, 4096, "split", reserve=1536)

    def test_total_free_space_is_not_enough_if_no_whole_layer_fits(self):
        # 4 × 1,000 MiB layers cannot fit into 1,500 + 2,500 MiB.
        model = replace(MODEL, size_mib=3900, kv_mib=100, layers=3)
        devices = [replace(RTX, free=1500), replace(MTT, free=2500)]
        with self.assertRaisesRegex(ValueError, "整层"):
            make_plan(devices, model, 4096, "split", reserve=0)

    def test_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            make_plan([], MODEL, 4096)
        for ctx, mode, reserve in [(255, "auto", 0), (4096, "bad", 0), (4096, "auto", -1)]:
            with self.subTest(ctx=ctx, mode=mode, reserve=reserve), self.assertRaises(ValueError):
                make_plan([MTT], MODEL, ctx, mode, reserve)

    def test_single_gpu_args_preserve_path_and_bind_to_loopback(self):
        plan = make_plan([MTT], MODEL, 4096)
        args = plan.args(18080)
        self.assertEqual(args[args.index("-m") + 1], str(MODEL.path))
        self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
        self.assertEqual(args[args.index("--port") + 1], "18080")
        self.assertEqual(args[args.index("--split-mode") + 1], "none")
        self.assertNotIn("--tensor-split", args)
        for port in (0, 65536):
            with self.assertRaises(ValueError):
                plan.args(port)
