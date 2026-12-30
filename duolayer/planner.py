"""Plan layer placement from the devices exposed by one llama-server binary."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .gguf import ModelInfo

MODES = {"auto": "自动 · 摩尔线程优先", "split": "双卡分层", "mtt": "仅摩尔线程", "nvidia": "仅 NVIDIA"}
DEVICE = re.compile(
    r"^\s*((?:Vulkan|CUDA|MUSA)\d+):\s*(.+?)\s*"
    r"\((\d+) MiB,\s*(\d+) MiB free\)\s*$", re.I
)


@dataclass(frozen=True)
class GPU:
    id: str
    name: str
    total: int
    free: int

    @property
    def vendor(self) -> str:
        if re.search(r"moore\s*threads|mthreads|摩尔线程|\bmtt\b|\bs\s*180\b|庐山|lushan", self.name, re.I):
            return "mtt"
        if re.search(r"nvidia|geforce|\brtx\b|\bquadro\b", self.name, re.I):
            return "nvidia"
        return "other"

    @property
    def vulkan(self) -> bool:
        return self.id.lower().startswith("vulkan")

    def __str__(self) -> str:
        return f"{self.id}   {self.name}   可用 {self.free:,} / {self.total:,} MiB"


def parse_devices(output: str) -> list[GPU]:
    """Ignore diagnostic messages. A CUDA entry is never a second Vulkan GPU."""
    found: dict[str, GPU] = {}
    for line in output.splitlines():
        match = DEVICE.fullmatch(line)
        if not match:
            continue
        key, name, total, free = match.groups()
        gpu = GPU(key, name, int(total), min(int(free), int(total)))
        if key.casefold() in found and gpu != found[key.casefold()]:
            raise ValueError(f"设备编号 {key} 重复且信息冲突，请检查运行库。")
        found[key.casefold()] = gpu
    return list(found.values())


@dataclass(frozen=True)
class Plan:
    model: ModelInfo
    ctx: int
    devices: tuple[GPU, ...]
    weights: tuple[int, ...]
    need: int
    reason: str
    reserve: int

    def describe(self) -> str:
        kv = self.model.kv_mib
        cache = f"{kv:,} MiB" if kv is not None else "未知，暂按 2,048 MiB 估算"
        selected = " + ".join(g.id for g in self.devices)
        if self.weights:
            selected += f"   分层比例约 {self.weights[0]} ∶ {self.weights[1]}"
        return (
            f"{self.model.arch} · {self.model.parts} 个文件 · {self.model.size_mib:,} MiB · "
            f"上下文 {self.ctx:,}\nKV 缓存 {cache} · 每卡预留 {self.reserve:,} MiB\n"
            f"{self.reason}\n{selected}"
        )

    def args(self, port: int) -> list[str]:
        if not 1 <= port <= 65535:
            raise ValueError("端口必须在 1 至 65535 之间。")
        placement = (["--split-mode", "layer", "--tensor-split", ",".join(map(str, self.weights))]
                     if self.weights else ["--split-mode", "none", "--main-gpu", "0"])
        return [
            "-m", str(self.model.path), "--device", ",".join(g.id for g in self.devices),
            *placement, "--n-gpu-layers", "all", "--fit", "off", "--ctx-size", str(self.ctx),
            "--parallel", "1", "--host", "127.0.0.1", "--port", str(port),
            "--alias", "duolayer", "--offline", "--no-agent", "--no-mmproj",
            "--verbosity", "4", "--log-colors", "off",
        ]


def make_plan(devices: list[GPU], model: ModelInfo, ctx: int, mode: str = "auto",
              reserve: int = 1536) -> Plan:
    if mode not in MODES or not 256 <= ctx <= 1_048_576 or not 0 <= reserve <= 1_048_576:
        raise ValueError("模式、上下文长度或预留显存无效。")
    if not devices:
        raise ValueError("运行库没有列出 GPU。请先检查驱动和 Vulkan 版 llama-server。")
    need = model.size_mib + (model.kv_mib if model.kv_mib is not None else 2048)

    def best(vendor: str, vk: bool = False) -> GPU | None:
        candidates = (g for g in devices if g.vendor == vendor and (not vk or g.vulkan))
        return max(candidates, key=lambda g: (g.free, g.vulkan), default=None)

    def capacity(g: GPU) -> int:
        return max(0, g.free - reserve)

    def single(g: GPU, reason: str) -> Plan:
        if need > capacity(g):
            raise ValueError(f"预计需要 {need:,} MiB，{g.id} 扣除预留后只有 {capacity(g):,} MiB。"
                             "请缩短上下文或换用更小的量化模型。")
        return Plan(model, ctx, (g,), (), need, reason, reserve)

    if mode in ("nvidia", "mtt"):
        gpu = best(mode)
        if not gpu:
            raise ValueError(f"当前运行库找不到指定显卡（{MODES[mode]}）。")
        return single(gpu, "按指定的单卡运行。")

    mtt, nv = best("mtt"), best("nvidia")
    if mode == "auto":
        if mtt and capacity(mtt) >= need:
            return single(mtt, "预计摩尔线程单卡可容纳，保留 NVIDIA 给其他程序。")
        if nv and capacity(nv) >= need:
            return single(nv, "摩尔线程未识别或可用显存不足，选用 NVIDIA 单卡。")

    # The only multi-GPU combination we select is one Vulkan entry per vendor.
    # Mixing CUDA and Vulkan entries can count the same physical GPU twice.
    a, b = best("nvidia", True), best("mtt", True)
    if not a or not b:
        raise ValueError("双卡需要同一运行库列出 NVIDIA 与摩尔线程两张 Vulkan 卡。"
                         "请检查两套驱动与运行库，或选择能容纳模型的单卡。")
    a, b = sorted((a, b), key=capacity)
    budget = capacity(a) + capacity(b)
    if capacity(a) == 0 or budget < need:
        raise ValueError(f"双卡扣除预留后合计 {budget:,} MiB，模型和缓存预估 {need:,} MiB。"
                         "请释放显存、缩短上下文或换用更小的模型。")

    # llama.cpp rounds layer boundaries up. Make the smaller device first and
    # target a whole number of layers, with a half-layer buffer for float error.
    weights = (capacity(a), capacity(b))
    if model.layers:
        n = model.layers + 1  # include the output layer
        lo = max(1, n - capacity(b) * n // need)
        hi = min(n - 1, capacity(a) * n // need)
        if lo > hi:
            raise ValueError("按整层分配后显存余量不足，请降低上下文长度或换更小的模型。")
        k = min(hi, max(lo, round(n * capacity(a) / budget)))
        weights = (2 * k - 1, 2 * (n - k) + 1)
    gcd = math.gcd(*weights)
    ratio = (weights[0] // gcd, weights[1] // gcd)
    why = "单卡预算不足，尝试双卡分层。" if mode == "auto" else "按指定的双卡模式分层。"
    return Plan(model, ctx, (a, b), ratio, need, why, reserve)
