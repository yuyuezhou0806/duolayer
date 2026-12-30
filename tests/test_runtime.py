"""Offline tests. The real network and installation directory are never used."""

import hashlib
import io
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from duolayer import runtime


def archive(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as package:
        for name, content in files.items():
            package.writestr(name, content)
    return out.getvalue()


def response(data, start=None):
    stream = io.BytesIO(data)
    stream.status = 200 if start is None else 206
    if start is not None:
        end = start + len(data)
        stream.headers = {"Content-Range": f"bytes {start}-{end-1}/{end}"}
    return stream


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enable(patch.dict(os.environ, LOCALAPPDATA=str(self.root)))
        self.request = self.enable(patch.object(runtime, "urlopen"))
        self.enable(patch.object(runtime.time, "sleep"))
        self.files = {"llama-server.exe": b"server", "ggml-vulkan.dll": b"driver"}
        self.blob = archive(self.files)
        records = (name.encode() + b"\0" + hashlib.sha256(content).digest()
                   for name, content in sorted(self.files.items()))
        self.enable(patch.multiple(runtime, _SIZE=len(self.blob),
                                   _SHA256=hashlib.sha256(self.blob).hexdigest(),
                                   _TREE=hashlib.sha256(b"".join(records)).hexdigest()))
        self.server = runtime.default_server()
        self.logs = []

    def enable(self, patcher):
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def install(self):
        return runtime.install_runtime(self.logs.append)

    def test_default_paths(self):
        self.assertEqual(self.server, self.root / "DuoLayer/b13810-vulkan-x64/llama-server.exe")
        with patch.dict(os.environ, LOCALAPPDATA=""), patch.object(Path, "home", return_value=self.root):
            self.assertEqual(runtime.default_server(), self.root / ".cache" / self.server.relative_to(self.root))

    def test_retry_resume_and_reuse(self):
        self.request.side_effect = [TimeoutError(), response(self.blob[:23]), response(self.blob[23:], 23)]
        self.assertIsNone(runtime.available_server())
        self.assertEqual(self.install(), self.server)
        self.assertEqual(self.request.call_args.args[0].get_header("Range"), "bytes=23-")
        self.assertEqual(runtime.available_server(), self.server)
        self.assertEqual(self.install().read_bytes(), b"server")
        self.assertEqual(self.request.call_count, 3)

    def test_range_ignored(self):
        self.request.side_effect = [response(self.blob[:23]), response(self.blob)]
        self.assertEqual(self.install(), self.server)

    def test_offline_archive_never_contacts_network(self):
        archive_path = self.root / runtime.ARCHIVE
        archive_path.write_bytes(self.blob)
        server = runtime.install_runtime(self.logs.append, archive_path)
        self.assertEqual(server, self.server)
        self.request.assert_not_called()

    def test_portable_archive_must_be_exact(self):
        archive_path = self.root / runtime.ARCHIVE
        with patch.object(runtime.sys, "frozen", True, create=True), \
                patch.object(runtime.sys, "executable", str(self.root / "DuoLayer.exe")):
            for data in [b"truncated", b"x" + self.blob[1:]]:
                archive_path.write_bytes(data)
                with self.assertRaises(ValueError):
                    self.install()
                self.assertFalse(self.server.parent.exists())
            archive_path.write_bytes(self.blob)
            self.assertEqual(self.install(), self.server)
            self.request.assert_not_called()

    def test_corrupt_install_is_preserved(self):
        self.request.return_value = response(self.blob)
        self.install()
        driver = self.server.with_name("ggml-vulkan.dll")
        driver.write_bytes(b"broken")
        self.assertIsNone(runtime.available_server())
        with self.assertRaises(FileExistsError):
            self.install()
        self.assertEqual(driver.read_bytes(), b"broken")
        driver.unlink()
        with self.assertRaises(FileExistsError):
            self.install()
        self.assertEqual(self.request.call_count, 1)

    def test_reject_bad_downloads_before_writing(self):
        for blob in [self.blob + b"!", b"x" + self.blob[1:], self.blob[:-1]]:
            with self.subTest(size=len(blob)):
                self.request.side_effect = lambda *_a, **_kw: response(blob)
                with self.assertRaises((ValueError, RuntimeError)):
                    self.install()
                self.assertFalse(self.server.parent.exists())

    def test_staging_cleanup(self):
        for name in ["../escape", "x\\escape", "C:bad", "NUL.txt", "server.exe:stream",
                     "LLAMA-SERVER.EXE", "unexpected.dll"]:
            with self.subTest(name=name):
                blob = archive({**self.files, name: b"x"})
                with patch.object(runtime, "_download", return_value=blob):
                    with self.assertRaises(ValueError):
                        self.install()
                self.assertEqual(list(self.server.parent.parent.iterdir()), [])

    def test_another_directory_appears_during_download(self):
        def concurrent_download(log):
            self.server.parent.mkdir(parents=True)
            return self.blob
        with patch.object(runtime, "_download", concurrent_download):
            with self.assertRaises(FileExistsError):
                self.install()
        self.assertEqual(list(self.server.parent.iterdir()), [])
