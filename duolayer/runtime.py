"""Opt-in installer for the pinned official llama.cpp Windows Vulkan build."""

from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import sys
import tempfile
import time
import zipfile
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen


_URL = ("https://github.com/ggml-org/llama.cpp/releases/download/b13810/"
        "llama-b13810-bin-win-vulkan-x64.zip")
ARCHIVE = _URL.rsplit("/", 1)[1]
_SIZE = 31_227_762
_SHA256 = "7850b6925a12084c97f459ef95c710d979319f3fa1975d5f10f797418b9eb87a"
# Hash the extracted files as well. A locally modified manifest cannot bless a DLL.
_TREE = "9f626a63dfb1a1b799460cb1299236629c86b9cc2a13249e344630f398c83855"


def default_server() -> Path:
    root = os.environ.get("LOCALAPPDATA") or Path.home() / ".cache"
    return Path(root) / "DuoLayer" / "b13810-vulkan-x64" / "llama-server.exe"


def _verified(directory: Path) -> bool:
    """SHA-256 of sorted (ASCII name, NUL, binary file SHA-256) records."""
    if directory.is_symlink() or not directory.is_dir():
        return False
    digest = hashlib.sha256()
    try:
        for path in sorted(directory.iterdir(), key=lambda p: p.name):
            if path.is_symlink() or not path.is_file():
                return False
            entry = hashlib.sha256()
            with path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    entry.update(chunk)
            digest.update(path.name.encode("ascii") + b"\0" + entry.digest())
    except (OSError, UnicodeError):
        return False
    return digest.hexdigest() == _TREE


def available_server() -> Path | None:
    server = default_server()
    return server if _verified(server.parent) else None


def _download(log) -> bytearray:
    data = bytearray()
    for attempt in range(5):
        if attempt:
            log(f"已接收 {len(data):,} 字节，正在重试下载（{attempt}/4）")
            time.sleep(attempt)
        headers = {"User-Agent": "DuoLayer"}
        if data:
            headers["Range"] = f"bytes={len(data)}-"
        try:
            with urlopen(Request(_URL, headers=headers), timeout=40) as response:
                if response.status == 206:
                    expected = f"bytes {len(data)}-"
                    if not response.headers.get("Content-Range", "").startswith(expected):
                        raise ValueError("下载分段位置错误")
                elif response.status == 200:
                    data.clear()  # Server ignored Range and restarted at byte zero.
                else:
                    raise OSError("服务器响应异常")
                while chunk := response.read(256 * 1024):
                    if len(data) + len(chunk) > _SIZE:
                        raise ValueError("运行库文件超出预期大小")
                    data.extend(chunk)
        except (OSError, HTTPException) as exc:
            if attempt == 4:
                raise RuntimeError("下载失败，请检查 GitHub 网络连接") from exc
            continue
        if len(data) == _SIZE:
            if hashlib.sha256(data).hexdigest() != _SHA256:
                raise ValueError("运行库 SHA-256 校验失败")
            return data
    raise RuntimeError("运行库下载不完整，请稍后重试")


def _unpack(data: bytearray, stage: Path) -> None:
    names = set()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for member in archive.infolist():
            name = member.orig_filename
            if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name)
                    or name.endswith(".") or re.match(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\.|$)", name)
                    or name.lower() in names):
                raise ValueError("运行库压缩包包含异常文件名")
            names.add(name.lower())
            with archive.open(member) as source, (stage / name).open("xb") as output:
                shutil.copyfileobj(source, output)


def install_runtime(log=print, archive: Path | None = None) -> Path:
    server = default_server()
    target = server.parent
    if os.path.lexists(target):
        if not _verified(target):
            raise FileExistsError(f"运行库目录已存在且校验未通过，请先检查或移走该目录：{target}")
        log("现有运行库校验通过")
        return server
    if archive is None and getattr(sys, "frozen", False):
        nearby = Path(sys.executable).with_name(ARCHIVE)
        if nearby.is_file():
            archive = nearby
    if archive is not None:
        log("正在校验离线 Vulkan 运行库压缩包…")
        with archive.open("rb") as stream:
            data = stream.read(_SIZE + 1)
        if len(data) != _SIZE or hashlib.sha256(data).hexdigest() != _SHA256:
            raise ValueError(f"离线包校验失败，请使用完整的 {ARCHIVE}。")
    else:
        log("正在从 GitHub 下载官方 llama.cpp b13810 Vulkan 运行库（约 30 MiB）")
        try:
            data = _download(log)
        except RuntimeError as exc:
            raise RuntimeError(f"{exc}。也可把官方 {ARCHIVE} 放到 DuoLayer.exe 旁再安装。") from exc
    log("压缩包校验通过，正在解压并核验运行库")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "runtime"
        stage.mkdir()
        _unpack(data, stage)
        if not _verified(stage):
            raise ValueError("运行库文件缺失或损坏")
        if os.path.lexists(target):
            raise FileExistsError(f"安装期间出现同名目录，已停止安装：{target}")
        stage.rename(target)
    log("运行库已安装")
    return server
