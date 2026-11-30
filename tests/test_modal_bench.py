"""Unit tests for the reusable Modal CPU build and benchmark runner (Issue #153)."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from tools.modal_bench import (
    build_remote_command,
    materialize_receipts,
    should_ignore_path,
)


class ModalBenchTests(unittest.TestCase):
    def test_should_ignore_path_excludes_heavy_and_local_dirs(self) -> None:
        ignored = [
            Path(".git/objects/ab/1234"),
            Path(".venv/Lib/site-packages/foo.py"),
            Path("crates/uniqtoken_core/target/release/libuniqtoken_core.so"),
            Path("artifacts/data/phase-a.json"),
            Path("build/lib/foo.py"),
            Path("dist/pkg.whl"),
            Path("uniqtoken_core/uniqtoken_core.pyd"),
            Path(".zcode/state.json"),
            Path("uniqtoken/__pycache__/tokenizer.cpython-310.pyc"),
        ]
        for path in ignored:
            self.assertTrue(should_ignore_path(path), msg=f"expected {path} to be ignored")

        kept = [
            Path("pyproject.toml"),
            Path("crates/uniqtoken_core/Cargo.toml"),
            Path("crates/uniqtoken_core/src/lib.rs"),
            Path("uniqtoken/tokenizer.py"),
            Path("benchmarks/canonical_benchmark.py"),
            Path("tests/test_canonical_benchmark.py"),
        ]
        for path in kept:
            self.assertFalse(should_ignore_path(path), msg=f"expected {path} to be included")

    def test_materialize_receipts_writes_exact_bytes(self) -> None:
        payload = {
            "results.json": b'{"ok": true}\n',
            "REPORT.md": b"# Report\n",
            "manifest.json": b'{"schema_version": "1.0"}\n',
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "canonical" / "issue153"
            written = materialize_receipts(out_dir, payload)
            self.assertEqual(len(written), 3)
            for name, raw in payload.items():
                dest = out_dir / name
                self.assertTrue(dest.is_file())
                self.assertEqual(dest.read_bytes(), raw)
                self.assertEqual(
                    hashlib.sha256(dest.read_bytes()).hexdigest(),
                    hashlib.sha256(raw).hexdigest(),
                )

    def test_build_remote_command_modes(self) -> None:
        self.assertEqual(
            build_remote_command("canonical", remote_output="/tmp/out"),
            ["python", "-m", "benchmarks.canonical_benchmark", "--output", "/tmp/out"],
        )
        self.assertEqual(
            build_remote_command("pytest", extra_args=["-q", "tests/test_canonical_benchmark.py"]),
            ["python", "-m", "pytest", "-q", "tests/test_canonical_benchmark.py"],
        )
        self.assertEqual(
            build_remote_command("cargo-test"),
            ["cargo", "test", "--manifest-path", "crates/uniqtoken_core/Cargo.toml", "--all-targets"],
        )
        with self.assertRaises(ValueError):
            build_remote_command("unknown-mode")


if __name__ == "__main__":
    unittest.main()
