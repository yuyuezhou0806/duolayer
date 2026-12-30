import struct
import tempfile
import unittest
from pathlib import Path

from duolayer.gguf import inspect_model


def _sample(fields, version=3, order="<", n=1):
    def pack(fmt, *args):
        return struct.pack(order + fmt, *args)

    def string(s):
        raw = s.encode()
        return pack("Q", len(raw)) + raw

    data = b"GGUF" + pack("IQQ", version, n, len(fields))
    for key, value in fields.items():
        data += string(key)
        if isinstance(value, str):
            data += pack("I", 8) + string(value)
        elif isinstance(value, bytes):
            data += value  # raw type followed by data, including malformed fields
        elif key in ("split.no", "split.count"):
            data += pack("IH", 2, value)
        else:
            data += pack("II", 4, value)
    for i in range(n):
        data += string(f"w{i}") + pack("IQIQ", 1, 8, 0, 32 * i)
    return data + bytes(-len(data) % 32 + 32 * n)


class GGUFTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name) / "模型.gguf"
        self.base = {
            "general.architecture": "llama", "llama.block_count": 32,
            "llama.attention.head_count": 32, "llama.embedding_length": 4096,
        }

    def test_version_and_fp16_cache(self):
        for version, endian in [(2, "<"), (3, "<"), (3, ">")]:
            with self.subTest(version=version, endian=endian):
                self.model.write_bytes(_sample(self.base, version, endian))
                info = inspect_model(self.model, 4096)
                self.assertEqual((info.arch, info.layers, info.kv_mib), ("llama", 32, 2048))
                self.assertEqual((info.size_mib, info.parts), (1, 1))

    def test_gqa_with_tokenizer_arrays_and_explicit_head_sizes(self):
        fields = {
            "tokenizer.ggml.tokens": struct.pack("<IIQQ3sQ", 9, 8, 2, 3, b"abc", 0),
            "tokenizer.ggml.scores": struct.pack("<IIQff", 9, 6, 2, 0.7, 0.3),
            **self.base, "llama.attention.head_count_kv": 8,
            "llama.attention.key_length": 64, "llama.attention.value_length": 128,
        }
        self.model.write_bytes(_sample(fields))
        self.assertEqual(inspect_model(self.model, 4096).kv_mib, 384)

    def test_uncertain_cache_is_unknown(self):
        for fields in [
            {"general.architecture": "other"},
            {**self.base, "llama.attention.sliding_window": 1024},
            {**self.base, "llama.attention.kv_lora_rank": 128},
            {**self.base, "llama.attention.head_count_kv": struct.pack("<IIQI", 9, 4, 1, 8)},
        ]:
            self.model.write_bytes(_sample(fields))
            self.assertIsNone(inspect_model(self.model, 4096).kv_mib)

    def test_shards_resolve_to_first_and_round_only_after_sum(self):
        first = self.model.with_name("model-00001-of-00002.gguf")
        last = self.model.with_name("model-00002-of-00002.gguf")
        split = {"split.count": 2, "split.tensors.count": 2}
        first.write_bytes(_sample({**self.base, **split, "split.no": 0}))
        with self.assertRaisesRegex(OSError, last.name):
            inspect_model(first, 4096)
        last.write_bytes(_sample({**split, "split.no": 0}))
        with self.assertRaisesRegex(ValueError, "分片"):
            inspect_model(first, 4096)
        last.write_bytes(_sample({**split, "split.no": 1}))
        info = inspect_model(last, 4096)
        self.assertEqual((info.path, info.size_mib, info.parts), (first.absolute(), 1, 2))
        with last.open("r+b") as file:
            file.truncate(1 << 20)
        self.assertEqual(inspect_model(first, 4096).size_mib, 2)

    def test_corrupt_header_and_absurd_lengths(self):
        huge = 2**64 - 1
        for data in [
            b"not-a-model", b"GGUF", _sample(self.base, version=1),
            _sample(self.base)[:40], _sample(self.base, n=0),
            b"GGUF" + struct.pack("<IQQ", 3, huge, 1),
            b"GGUF" + struct.pack("<IQQQ", 3, 1, 1, huge),
            _sample({**self.base, "bad": struct.pack("<IQ", 8, huge)}),
            _sample({**self.base, "bad": struct.pack("<IIQ", 9, 8, huge)}),
            _sample({**self.base, "bad": struct.pack("<IIQ", 9, 12, huge)}),
            _sample({**self.base, "split.no": 0, "split.count": 2}),
            _sample({**self.base, "split.tensors.count": 9}),
        ]:
            self.model.write_bytes(data)
            with self.subTest(header=data[:24]), self.assertRaises(ValueError):
                inspect_model(self.model, 4096)

    def test_invalid_context(self):
        with self.assertRaisesRegex(ValueError, "正整数"):
            inspect_model(self.model, 0)
