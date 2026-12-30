"""Run a local llama-server, check GPU weight placement and request real tokens."""

from __future__ import annotations

import http.client
import json
import os
import re
import secrets
import socket
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

from .gguf import inspect_model
from .planner import GPU, Plan, make_plan, parse_devices

HOST = "127.0.0.1"
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
BUFFER = re.compile(r"\b((?:Vulkan|CUDA|MUSA)\d+)\s+model buffer size\s*=\s*([\d.]+)\s+MiB\b")


def environment() -> dict[str, str]:
    # Discard inherited llama-server flags (remote endpoints, extra keys, tools).
    return {k: v for k, v in os.environ.items() if not k.upper().startswith("LLAMA_")}


def binary(path: Path) -> Path:
    path = Path(path).resolve(strict=True)
    if not path.is_file() or (os.name == "nt" and path.suffix.lower() != ".exe"):
        raise ValueError("请选择可信的 llama-server 可执行文件。")
    return path


def scan(path: Path, log=print) -> list[GPU]:
    exe = binary(path)
    p = subprocess.run([str(exe), "--list-devices"], stdin=subprocess.DEVNULL,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60,
                       env=environment(), cwd=exe.parent, creationflags=FLAGS)
    output = p.stdout.decode("utf-8", "replace")
    if p.returncode:
        raise RuntimeError(f"运行库枚举显卡失败 ({p.returncode})。请检查版本及 DLL。\n{output[-450:]}")
    devices = parse_devices(output)
    if not devices:
        raise RuntimeError("运行库没有识别到可用显卡，请检查驱动，并选择 Vulkan 版 llama-server。")
    for gpu in devices:
        log(str(gpu))
    return devices


def prepare(server, path, ctx, mode, reserve, log=print) -> Plan:
    model = inspect_model(Path(path), ctx)
    plan = make_plan(scan(server, log), model, ctx, mode, reserve)
    log(plan.describe())
    return plan


def check_port(port: int):
    with socket.socket() as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind((HOST, port))
        except OSError as exc:
            raise RuntimeError(f"本机端口 {port} 不可用，请更换端口。") from exc


def verify(plan: Plan, buffers: dict[str, float], result: dict) -> str:
    missing = [d.id for d in plan.devices if not buffers.get(d.id, 0) > 0]
    if missing:
        raise RuntimeError("无法确认以下显卡加载了模型权重：" + "、".join(missing)
                           + "。请检查运行库日志格式或改用单卡。")
    count = result.get("tokens_predicted", 0)
    text = result.get("content")
    if (result.get("model") != "duolayer" or type(count) is not int or count <= 0
            or not isinstance(text, str) or not text.strip()):
        raise RuntimeError("推理未返回可验证的文本，请检查模型和驱动。")
    sizes = "  ·  ".join(f"{d.id} {buffers[d.id]:,.2f} MiB" for d in plan.devices)
    kind = "双卡" if plan.weights else "单卡"
    return f"{kind}验证通过，已生成 {count} 个 token。\n模型缓冲区   {sizes}"


class Session:
    def __init__(self, server: Path, plan: Plan, port: int = 18080, log=print):
        self.server, self.plan, self.port, self.log = binary(server), plan, port, log
        self.url = f"http://{HOST}:{port}"
        self.key = secrets.token_urlsafe(24)
        self.buffers: dict[str, float] = {}
        self.tail = deque(maxlen=8)
        self.process = None

    def _consume(self):
        with self.process.stdout as out:
            for raw in out:
                line = raw.decode("utf-8", "replace").strip()
                m = BUFFER.search(line)
                if m:
                    try:
                        self.buffers[m[1]] = float(m[2])
                    except ValueError:
                        continue
                if line and self.key not in line:
                    self.tail.append(line[:300])

    def _request(self, route, body=None, timeout=2, auth=True):
        # Direct loopback socket. No proxy, redirects or cookies.
        conn = http.client.HTTPConnection(HOST, self.port, timeout=timeout)
        headers = {"Content-Type": "application/json"}
        if auth:
            headers["Authorization"] = "Bearer " + self.key
        try:
            conn.request("POST" if body else "GET", route,
                         json.dumps(body) if body else None, headers)
            response = conn.getresponse()
            status = response.status
            raw = response.read(2_000_000)
            return status, json.loads(raw) if status == 200 else {}
        finally:
            conn.close()

    def _alive(self):
        code = self.process.poll()
        if code is not None:
            self.reader.join(1)
            raise RuntimeError(f"llama-server 已退出 ({code})。请检查显存、驱动和模型。\n"
                               + "\n".join(self.tail))

    def _wait_ready(self, stop, timeout):
        deadline = time.monotonic() + timeout
        while not stop.wait(0.25):
            self._alive()
            if time.monotonic() > deadline:
                raise RuntimeError("加载超时，请确认显存、驱动和文件完整性。")
            try:
                status, data = self._request("/health", auth=False)
            except (OSError, http.client.HTTPException):
                continue
            if status == 200 and data.get("status") == "ok":
                break
        if stop.is_set():
            return
        self._alive()
        status, _ = self._request("/v1/models", auth=False)
        if status not in (401, 403):
            raise RuntimeError("无法确认本地 API 已启用密钥保护，停止运行。")
        status, data = self._request("/v1/models")
        if status != 200 or not any(m.get("id") == "duolayer" for m in data.get("data", [])):
            raise RuntimeError("本地模型身份验证失败，请检查运行库版本。")
        self.log("已加载，正在进行短文本推理…")
        status, result = self._request("/completion", {
            "prompt": "The capital of France is", "n_predict": 8,
            "temperature": 0, "stream": False, "cache_prompt": False,
        }, timeout=180)
        if status != 200:
            raise RuntimeError(f"推理请求失败 (HTTP {status})。")
        self._alive()
        self.log(verify(self.plan, self.buffers, result))

    def run(self, stop: threading.Event, serve=False, ready=None, timeout=900):
        args = self.plan.args(self.port)
        check_port(self.port)
        if stop.is_set():
            return
        self.log("正在加载模型，首次编译 Vulkan 着色器可能需要几分钟…")
        self.process = subprocess.Popen(
            [str(self.server), *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, cwd=self.server.parent, creationflags=FLAGS,
            env={**environment(), "LLAMA_API_KEY": self.key},
        )
        self.reader = threading.Thread(target=self._consume, daemon=True)
        self.reader.start()
        # Stop also interrupts a slow /completion, e.g. while compiling shaders.
        done = threading.Event()

        def interrupt():
            while not done.wait(.15):
                if stop.is_set():
                    self.process.terminate()
                    return

        watcher = threading.Thread(target=interrupt, daemon=True)
        watcher.start()
        try:
            self._wait_ready(stop, timeout)
            if serve and not stop.is_set():
                if ready:
                    ready(self)
                while not stop.wait(.5):
                    self._alive()
        except (OSError, RuntimeError, http.client.HTTPException, ValueError):
            if not stop.is_set():
                raise
        finally:
            done.set()
            watcher.join(1)
            self.process.terminate()
            try:
                self.process.wait(6)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.reader.join(2)
