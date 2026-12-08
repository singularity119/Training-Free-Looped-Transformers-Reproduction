import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from package04.stage_checkpoint import copy_checkpoint, mount_info


class StageFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / "source"
        self.dst = self.root / "copy"
        self.src.mkdir()
        payload = self.src / "model.safetensors"
        payload.write_bytes(b"fixture")
        manifest = {"repository": "google/gemma-4-12B-it", "total_bytes": 7,
                    "files": [{"name": payload.name, "size": 7}]}
        (self.src/"FREEZE_MANIFEST.json").write_text(json.dumps(manifest))

    def copy(self):
        copy_checkpoint(self.src, self.dst, time.time()+30)

    def test_copy(self):
        self.copy()
        for f in self.src.iterdir():
            self.assertEqual((self.dst/f.name).read_bytes(), f.read_bytes())

    def test_unexpected_file(self):
        (self.src/"extra").touch()
        with self.assertRaises(ValueError):
            self.copy()

    def test_short_file(self):
        (self.src/"model.safetensors").write_bytes(b"short")
        with self.assertRaises(ValueError):
            self.copy()

    def test_insufficient_space(self):
        with patch("package04.stage_checkpoint.shutil.disk_usage") as usage:
            usage.return_value.free = 0
            with self.assertRaises(OSError):
                self.copy()
            self.assertFalse(self.dst.exists())

    def test_expired(self):
        with self.assertRaises(TimeoutError):
            copy_checkpoint(self.src, self.dst, time.time()-1)

    def test_nested_mount(self):
        mounts = ["1 0 0:1 / / rw - overlay overlay rw",
                  "2 1 0:2 / /jindofs_temp rw - fuse.jindo jindo rw"]
        self.assertEqual(mount_info(Path("/jindofs_temp/foo"), mounts)[1], "fuse.jindo")
        self.assertEqual(mount_info(Path("/tmp/foo"), mounts)[1], "overlay")
