"""Unit tests for the reusable Modal CPU build and benchmark runner (Issue #153)."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from tools.modal_bench import (
    MODAL_IGNORE_PATTERNS,
    _collect_canonical_receipts,
    build_remote_command,
    materialize_receipts,
    should_ignore_path,
)

try:
    from modal.file_pattern_matcher import FilePatternMatcher
except ImportError:  # pragma: no cover - local offline environments without modal
    FilePatternMatcher = None  # type: ignore[assignment,misc]


class ModalBenchTests(unittest.TestCase):
    def test_should_ignore_path_excludes_heavy_and_local_dirs(self) -> None:
        ignored = [
            Path(".git/objects/ab/1234"),
            Path(".venv/Lib/site-packages/foo.py"),
            Path("sub/.venv/lib.py"),
            Path("crates/uniqtoken_core/target/release/libuniqtoken_core.so"),
            Path("artifacts/data/phase-a.json"),
            Path("benchmarks/canonical/issue153/artifacts/corpus.txt"),
            Path("build/lib/foo.py"),
            Path("sub/build/foo.txt"),
            Path("sub/.pytest_cache/v"),
            Path("dist/pkg.whl"),
            Path("uniqtoken_core/uniqtoken_core.pyd"),
            Path(".zcode/state.json"),
            Path("uniqtoken/__pycache__/tokenizer.cpython-310.pyc"),
            Path("docs/playground/pkg/uniqtoken_core.js"),
        ]
        for path in ignored:
            self.assertTrue(should_ignore_path(path), msg=f"expected {path} to be ignored")

        kept = [
            Path("pyproject.toml"),
            Path("crates/uniqtoken_core/Cargo.toml"),
            Path("crates/uniqtoken_core/src/lib.rs"),
            Path("uniqtoken/tokenizer.py"),
            Path("benchmarks/canonical_benchmark.py"),
            Path("benchmarks/canonical/issue153/results.json"),
            Path("tests/test_canonical_benchmark.py"),
        ]
        for path in kept:
            self.assertFalse(should_ignore_path(path), msg=f"expected {path} to be included")

    @unittest.skipIf(FilePatternMatcher is None, "modal package unavailable")
    def test_modal_ignore_patterns_match_should_ignore_path(self) -> None:
        matcher = FilePatternMatcher(*MODAL_IGNORE_PATTERNS)
        samples = [
            Path(".git/objects/ab/1234"),
            Path(".venv/Lib/site-packages/foo.py"),
            Path("sub/.venv/lib.py"),
            Path("crates/uniqtoken_core/target/release/libuniqtoken_core.so"),
            Path("artifacts/data/phase-a.json"),
            Path("benchmarks/canonical/issue153/artifacts/corpus.txt"),
            Path("sub/build/foo.txt"),
            Path("sub/.pytest_cache/v"),
            Path("docs/playground/pkg/uniqtoken_core.js"),
            Path("uniqtoken_core/uniqtoken_core.pyd"),
            Path("benchmarks/canonical/issue153/results.json"),
            Path("crates/uniqtoken_core/src/lib.rs"),
            Path("tools/modal_bench.py"),
        ]
        for path in samples:
            expected = should_ignore_path(path)
            self.assertEqual(matcher(path), expected, msg=f"FilePatternMatcher mismatch on {path}")

    def test_materialize_receipts_writes_exact_bytes_and_rejects_traversal(self) -> None:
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
            for unsafe_name in ("../evil", "nested/file.json"):
                with self.assertRaises(ValueError):
                    materialize_receipts(out_dir, {unsafe_name: b"bad"})

    def test_collect_canonical_receipts_requires_all_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            (out_dir / "results.json").write_bytes(b"{}")
            (out_dir / "REPORT.md").write_bytes(b"#")
            with self.assertRaisesRegex(RuntimeError, "manifest.json"):
                _collect_canonical_receipts(out_dir)

            (out_dir / "manifest.json").write_bytes(b"{}")
            collected = _collect_canonical_receipts(out_dir)
            self.assertEqual(set(collected), {"results.json", "REPORT.md", "manifest.json"})

    def test_build_remote_command_modes(self) -> None:
        self.assertEqual(
            build_remote_command("canonical", remote_output="/tmp/out", extra_args=["--allow-python-fallback"]),
            ["python", "-m", "benchmarks.canonical_benchmark", "--output", "/tmp/out", "--allow-python-fallback"],
        )
        for bad_flag in (["--output", "/tmp/other"], ["--output=/tmp/other"], ["-o", "/tmp/other"]):
            with self.assertRaises(ValueError):
                build_remote_command("canonical", remote_output="/tmp/out", extra_args=bad_flag)
        self.assertEqual(
            build_remote_command("pytest", extra_args=["-q", "tests/test_canonical_benchmark.py"]),
            ["python", "-m", "pytest", "-q", "tests/test_canonical_benchmark.py"],
        )
        self.assertEqual(
            build_remote_command("cargo-test", extra_args=["--", "--nocapture"]),
            [
                "cargo",
                "test",
                "--manifest-path",
                "crates/uniqtoken_core/Cargo.toml",
                "--all-targets",
                "--",
                "--nocapture",
            ],
        )
        with self.assertRaises(ValueError):
            build_remote_command("unknown-mode")


if __name__ == "__main__":
    unittest.main()
