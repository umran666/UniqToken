"""Unit tests for the reusable Modal CPU build and benchmark runner (Issue #153)."""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools.modal_bench import (
    MODAL_IGNORE_PATTERNS,
    _collect_canonical_receipts,
    _parse_git_status_dirty,
    build_remote_command,
    materialize_receipts,
    should_ignore_path,
)

try:
    from modal.file_pattern_matcher import FilePatternMatcher
except ImportError:  # pragma: no cover - local offline environments without modal
    FilePatternMatcher = None  # type: ignore[assignment,misc]

ROOT = Path(__file__).resolve().parents[1]


class ModalBenchTests(unittest.TestCase):
    def test_should_ignore_path_excludes_heavy_secrets_and_local_dirs(self) -> None:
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
            Path("FOO.PYD"),
            Path("sub/FOO.PYD"),
            Path(".zcode/state.json"),
            Path("uniqtoken/__pycache__/tokenizer.cpython-310.pyc"),
            Path("docs/playground/pkg/uniqtoken_core.js"),
            Path(".env"),
            Path("sub/.env"),
            Path(".env.local"),
            Path("sub/.env.prod"),
            Path("credentials.json"),
            Path("sub/credentials-dev.json"),
            Path("secrets.json"),
            Path("sub/secrets_prod.json"),
            Path("token.json"),
            Path("access-token.json"),
            Path("refresh-token.json"),
            Path("key.pem"),
            Path("CERT.PEM"),
            Path("sub/a.Pem"),
            Path("cert.p12"),
            Path("sub/B.P12"),
            Path("priv.key"),
            Path("client.KeY"),
            Path("Credentials-Prod.JSON"),
            Path("sub/Token.Json"),
            Path(".ENV.local"),
            Path("checkpoints/model.pt"),
            Path("models/weights.safetensors"),
            Path("data/raw.txt"),
            Path("perf-gate/current.json"),
            Path(".vscode/settings.json"),
            Path("foo$py.class"),
        ]
        for path in ignored:
            self.assertTrue(should_ignore_path(path), msg=f"expected {path} to be ignored")

        kept = [
            Path("pyproject.toml"),
            Path("crates/uniqtoken_core/Cargo.toml"),
            Path("crates/uniqtoken_core/src/lib.rs"),
            Path("uniqtoken/tokenizer.py"),
            Path("uniqtoken/models/bpe.py"),
            Path("benchmarks/canonical_benchmark.py"),
            Path("benchmarks/canonical/issue153/results.json"),
            Path("tests/test_canonical_benchmark.py"),
            Path(".env.example"),
            Path("sub/.env.example"),
            Path(".Env.Example"),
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
            Path("FOO.PYD"),
            Path("sub/FOO.PYD"),
            Path(".env"),
            Path("sub/.env"),
            Path(".env.local"),
            Path("sub/.env.prod"),
            Path(".ENV.local"),
            Path(".env.example"),
            Path("sub/.env.example"),
            Path(".Env.Example"),
            Path("credentials.json"),
            Path("sub/credentials-dev.json"),
            Path("Credentials-Prod.JSON"),
            Path("secrets.json"),
            Path("token.json"),
            Path("sub/Token.Json"),
            Path("key.pem"),
            Path("CERT.PEM"),
            Path("sub/a.Pem"),
            Path("sub/B.P12"),
            Path("client.KeY"),
            Path("checkpoints/model.pt"),
            Path("uniqtoken/models/bpe.py"),
            Path("benchmarks/canonical/issue153/results.json"),
            Path("crates/uniqtoken_core/src/lib.rs"),
            Path("tools/modal_bench.py"),
        ]
        for path in samples:
            expected = should_ignore_path(path)
            self.assertEqual(matcher(path), expected, msg=f"FilePatternMatcher mismatch on {path}")

        if (ROOT / ".git").exists():
            tracked = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
            for rel in tracked:
                if rel.startswith("artifacts/"):
                    continue  # Intentionally excluded per MODAL_IGNORE_PATTERNS (heavy untracked run artifacts live here).
                path = Path(rel)
                self.assertFalse(should_ignore_path(path), msg=f"tracked file ignored locally: {rel}")
                self.assertFalse(matcher(path), msg=f"tracked file ignored by Modal: {rel}")

    def test_materialize_receipts_writes_exact_bytes_and_is_cross_file_atomic(self) -> None:
        payload = {
            "results.json": b'{"ok": true}\n',
            "REPORT.md": b"# Report\n",
            "manifest.json": b'{"schema_version": "1.0"}\n',
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "canonical" / "issue153"
            written = materialize_receipts(out_dir, payload)
            self.assertEqual(len(written), 3)
            self.assertEqual(written[-1].name, "manifest.json")
            for name, raw in payload.items():
                dest = out_dir / name
                self.assertTrue(dest.is_file())
                self.assertEqual(dest.read_bytes(), raw)
                self.assertEqual(
                    hashlib.sha256(dest.read_bytes()).hexdigest(),
                    hashlib.sha256(raw).hexdigest(),
                )
            for unsafe_name in ("../evil", "nested/file.json", "", "."):
                with self.assertRaises(ValueError):
                    materialize_receipts(out_dir, {unsafe_name: b"bad"})

            real_write_bytes = Path.write_bytes
            write_calls = 0

            def failing_second_write(self_path: Path, data: bytes) -> int:
                nonlocal write_calls
                write_calls += 1
                if write_calls == 2:
                    raise OSError("simulated disk error")
                return real_write_bytes(self_path, data)

            with (
                mock.patch.object(Path, "write_bytes", new=failing_second_write),
                self.assertRaisesRegex(OSError, "simulated disk error"),
            ):
                materialize_receipts(
                    out_dir,
                    {"results.json": b'{"new": 1}\n', "manifest.json": b'{"new": 2}\n'},
                )
            self.assertEqual((out_dir / "results.json").read_bytes(), payload["results.json"])
            self.assertEqual((out_dir / "manifest.json").read_bytes(), payload["manifest.json"])
            self.assertEqual(list(out_dir.glob(".*.tmp")), [])

            real_replace = Path.replace
            replace_calls = 0

            def failing_second_replace(self_path: Path, target: Path) -> Path:
                nonlocal replace_calls
                if self_path.name.endswith(".tmp"):
                    replace_calls += 1
                    if replace_calls == 2:
                        raise OSError("simulated replace error")
                return real_replace(self_path, target)

            with (
                mock.patch.object(Path, "replace", new=failing_second_replace),
                self.assertRaisesRegex(OSError, "simulated replace error"),
            ):
                materialize_receipts(
                    out_dir,
                    {
                        "results.json": b'{"new": 1}\n',
                        "REPORT.md": b"# New\n",
                        "manifest.json": b'{"new": 2}\n',
                    },
                )
            for name, raw in payload.items():
                self.assertEqual((out_dir / name).read_bytes(), raw)
            self.assertEqual(list(out_dir.glob(".*.tmp")), [])
            self.assertEqual(list(out_dir.glob(".*.bak")), [])

    def test_parse_git_status_dirty_matches_modal_staging(self) -> None:
        self.assertFalse(_parse_git_status_dirty(b""))
        self.assertFalse(
            _parse_git_status_dirty(
                b"?? .zcode/state.json\x00?? .env\x00?? benchmarks/canonical/issue153/artifacts/x\x00"
            )
        )
        self.assertTrue(_parse_git_status_dirty(b" M tools/modal_bench.py\x00"))
        self.assertTrue(_parse_git_status_dirty(b"?? tools/new_untracked.py\x00"))
        self.assertTrue(_parse_git_status_dirty(b"?? .env\x00?? tools/new_untracked.py\x00"))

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
