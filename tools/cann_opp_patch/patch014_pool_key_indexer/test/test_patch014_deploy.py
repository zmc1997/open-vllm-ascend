# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

INSTALLER = Path(__file__).resolve().parents[1] / "init_command.sh"
DRIVER = INSTALLER.read_text(encoding="utf-8").split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]


class StagedInstallTest(unittest.TestCase):
    def test_bad_second_file_does_not_publish_either_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "patch"
            target = Path(folder) / "opp"
            changes = root / "changes"
            changes.mkdir(parents=True)
            target.mkdir()
            shutil.copyfile(INSTALLER, root / INSTALLER.name)
            originals = {"indexer.o": b"stock-binary", "indexer.json": b"stock-metadata"}
            replacements = {"indexer.o": b"patched-binary", "indexer.json": b"patched-metadata"}
            for name in originals:
                (target / name).write_bytes(originals[name])
                (changes / name).write_bytes(replacements[name])
            manifest = {
                name: {
                    "before": hashlib.sha256(originals[name]).hexdigest(),
                    "after": hashlib.sha256(replacements[name]).hexdigest(),
                }
                for name in originals
            }
            (root / "manifest.json").write_text(json.dumps({"files": manifest}), encoding="utf-8")

            fault = """import shutil
from pathlib import Path
real_copy = shutil.copy2
def corrupt_second(src, dst, *args, **kwargs):
    result = real_copy(src, dst, *args, **kwargs)
    if Path(src).name == "indexer.json" and Path(dst).parent.name == "opp":
        Path(dst).write_bytes(b"bad-copy")
    return result
shutil.copy2 = corrupt_second
"""
            env = {**os.environ, "PATCH_TARGET": str(target)}

            def run(command, *, corrupt=False):
                return subprocess.run(
                    [sys.executable, "-B", "-c", (fault if corrupt else "") + DRIVER, str(root), command],
                    env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
                )

            for command, before, after in (
                ("apply", originals, replacements),
                ("rollback", replacements, originals),
            ):
                result = run(command, corrupt=True)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("Staged copy checksum mismatch", result.stderr)
                self.assertEqual({x.name: x.read_bytes() for x in target.iterdir()}, before)
                result = run(command)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual({x.name: x.read_bytes() for x in target.iterdir()}, after)


if __name__ == "__main__":
    unittest.main()
