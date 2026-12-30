"""Read GGUF metadata and shard headers without loading weights into memory."""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO


@dataclass(frozen=True)
class ModelInfo:
    path: Path
    size_mib: int
    parts: int
    arch: str
    layers: int | None
    kv_mib: int | None


_PART = re.compile(r"(.+)-(\d{5})-of-(\d{5})(\.gguf)", re.I)
_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
            10: "Q", 11: "q", 12: "d"}


def _mib(size: int) -> int:
    return (size + 1048575) // 1048576


class _Reader:
    def __init__(self, file: BinaryIO):
        self.file = file
        self.size = os.fstat(file.fileno()).st_size
        if file.read(4) != b"GGUF":
            raise ValueError("文件头缺少 GGUF 标识")
        version = file.read(4)
        if version not in (b"\x02\0\0\0", b"\x03\0\0\0", b"\0\0\0\x03"):
            raise ValueError("GGUF 版本无效，仅支持版本 2 和 3")
        self.order = ">" if version[-1] == 3 else "<"

    def number(self, fmt: str):
        size = struct.calcsize(fmt)
        data = self.file.read(size)
        if len(data) != size:
            raise ValueError("GGUF 文件头或元数据不完整")
        return struct.unpack(self.order + fmt, data)[0]

    def skip(self, length: int) -> None:
        if length > self.size - self.file.tell():
            raise ValueError("GGUF 字段长度超出文件范围")
        self.file.seek(length, os.SEEK_CUR)

    def text(self, limit: int) -> str:
        length = self.number("Q")
        if not 0 < length <= limit:
            raise ValueError("GGUF 字符串长度无效")
        data = self.file.read(length)
        if len(data) != length:
            raise ValueError("GGUF 字符串不完整")
        return data.decode("utf-8")

    def value(self, key: str):
        kind = self.number("I")
        if kind in _SCALARS:
            return self.number(_SCALARS[kind])
        if kind == 8 and key == "general.architecture":
            return self.text(128)
        count = 1
        if kind == 9:
            kind, count = self.number("I"), self.number("Q")
        if kind in _SCALARS:
            self.skip(count * struct.calcsize(_SCALARS[kind]))
        elif kind == 8:
            if count > min(4_000_000, self.size // 8):
                raise ValueError("GGUF 字符串数组长度异常")
            for _ in range(count):
                self.skip(self.number("Q"))
        else:
            raise ValueError(f"不支持的 GGUF 元数据类型 {kind}")
        return None

    def metadata(self) -> tuple[dict, int]:
        tensors, count = self.number("Q"), self.number("Q")
        if count > 65_536 or tensors > (self.size - self.file.tell()) // 32:
            raise ValueError("GGUF 元数据或张量数量异常")
        meta = {}
        for _ in range(count):
            key = self.text(1024)
            if key in meta:
                raise ValueError("GGUF 元数据包含重复键")
            meta[key] = self.value(key)
        if tensors * 32 > self.size - self.file.tell():
            raise ValueError("GGUF 张量目录不完整")
        return meta, tensors


def _positive(value) -> int | None:
    return value if type(value) is int and value > 0 else None


def _kv(meta: dict, arch: str, layers: int | None, ctx: int) -> int | None:
    # Conservative allowlist. MLA, recurrent and sliding-window caches differ.
    if not layers or arch not in {"llama", "qwen2", "qwen2moe", "qwen3", "qwen3moe",
                                  "mistral", "phi3", "gemma", "gptneox", "falcon"}:
        return None
    attn = arch + ".attention."
    if any(attn + key in meta for key in ("sliding_window", "kv_lora_rank", "recurrent_layers")):
        return None
    heads = _positive(meta.get(attn + "head_count"))
    kv = _positive(meta.get(attn + "head_count_kv", heads))
    width = _positive(meta.get(arch + ".embedding_length"))
    dim = width // heads if width and heads and width % heads == 0 else None
    key = _positive(meta.get(attn + "key_length", dim))
    val = _positive(meta.get(attn + "value_length", dim))
    if not kv or not key or not val or (heads and heads % kv):
        return None
    return _mib(ctx * layers * kv * (key + val) * 2)


def inspect_model(path: Path, ctx: int) -> ModelInfo:
    """Inspect a local GGUF set. Weight payloads remain unchecked until load."""
    if not _positive(ctx):
        raise ValueError("上下文长度必须是正整数")
    path = Path(path).absolute()
    match = _PART.fullmatch(path.name)
    parts = int(match[3]) if match else 1
    if match and not (1 <= int(match[2]) <= parts <= 65_535):
        raise ValueError("GGUF 分片编号无效")
    total = tensors = 0
    for i in range(parts):
        part = path.with_name(f"{match[1]}-{i+1:05d}-of-{parts:05d}{match[4]}") if match else path
        try:
            with part.open("rb") as file:
                reader = _Reader(file)
                meta, n = reader.metadata()
                total += reader.size
                tensors += n
        except OSError as exc:
            raise OSError(f"缺少或无法读取 GGUF 文件 {part.name}") from exc
        except UnicodeError as exc:
            raise ValueError(f"{part.name} 的 GGUF 元数据编码无效") from exc
        except ValueError as exc:
            raise ValueError(f"{part.name} 的{exc}") from exc
        index = meta.get("split.no", 0 if parts == 1 else None)
        if type(index) is not int or index != i or _positive(meta.get("split.count", 1)) != parts:
            raise ValueError(f"{part.name} 的分片信息与文件名不符，请保留原始分片名称")
        if i == 0:
            first, primary = part, meta
        elif any(k in meta and meta[k] != primary.get(k)
                 for k in ("split.tensors.count", "general.architecture")):
            raise ValueError(f"{part.name} 与首分片的模型信息不一致")
    if not tensors or primary.get("split.tensors.count", tensors) != tensors:
        raise ValueError("GGUF 模型没有张量或张量总数不匹配")
    arch = primary.get("general.architecture")
    if not isinstance(arch, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]+", arch):
        raise ValueError("GGUF 模型架构缺失或无效")
    layers = _positive(primary.get(arch + ".block_count"))
    return ModelInfo(first, _mib(total), parts, arch, layers, _kv(primary, arch, layers, ctx))
