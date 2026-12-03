"""Unit tests for the canonical end-to-end tokenizer benchmark (Issues #105 / #153).

Verifies:
- Parity gate functionality and corruption rejection.
- Independent alignment oracle behavior.
- Geometric mean mathematical calculation.
- Published receipt files existence and SHA-256 manifest integrity.
- Results schema compliance, optimization ledger, and summary completeness.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import benchmarks.canonical_benchmark as cb
from benchmarks.canonical_benchmark import (
    FIXTURES,
    geomean,
    load_tiktoken_encoding,
    probe_uniqtoken_engine,
    reference_raw_spans,
    run_parity_gate,
    run_worker_cell,
    train_tiktoken_artifacts,
)
from uniqtoken.tokenizer import CustomTokenizer

ROOT = Path(__file__).resolve().parents[1]
RECEIPTS_DIR = ROOT / "benchmarks" / "canonical" / "issue105"
RECEIPTS_153_DIR = ROOT / "benchmarks" / "canonical" / "issue153"


class CanonicalBenchmarkTests(unittest.TestCase):
    def test_populated_output_is_rejected_before_probing_or_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(cb, "check_baseline_availability") as probe:
            out = Path(tmp)
            originals = {name: name.encode() for name in ("results.json", "REPORT.md", "manifest.json")}
            for name, contents in originals.items():
                (out / name).write_bytes(contents)
            with self.assertRaisesRegex(FileExistsError, "fresh directory"):
                cb.execute_canonical_benchmark(out)
            probe.assert_not_called()
            self.assertEqual({p.name: p.read_bytes() for p in out.iterdir()}, originals)

    def test_report_renders_legacy_receipts_with_the_measured_units(self) -> None:
        receipt = json.loads((RECEIPTS_153_DIR / "results.json").read_bytes())
        report = cb.generate_canonical_report(receipt)
        self.assertIn("Raw UTF-8 input MB/s", report)
        self.assertIn("observed min/max", report)
        self.assertNotIn("95% Range", report)
        self.assertIn("--output perf-gate/issue153-rerun", report)
        self.assertNotIn("--output benchmarks/canonical", report)

    def test_geomean_math(self) -> None:
        self.assertEqual(geomean([]), 0.0)
        self.assertEqual(geomean([0.0, 1.0]), 0.0)
        # geomean of [2, 8] is sqrt(16) = 4.0
        self.assertAlmostEqual(geomean([2.0, 8.0]), 4.0)
        # geomean of [1, 2, 4] is (8)^(1/3) = 2.0
        self.assertAlmostEqual(geomean([1.0, 2.0, 4.0]), 2.0)

    def test_reference_raw_spans_oracle(self) -> None:
        corpus = ["The quick brown fox jumps over 42 lazy dogs."] * 5
        tok = CustomTokenizer.train_from_corpus(corpus, target_vocab_size=320, min_frequency=1, verbose=False)
        text = "The quick brown fox"
        tokens = tok.encode(text)
        spans = reference_raw_spans(tok, text, tokens)

        self.assertEqual(len(spans), len(tokens))
        for start, end in spans:
            self.assertGreaterEqual(start, 0)
            self.assertLessEqual(end, len(text))
            self.assertLess(start, end)

    def test_parity_gate_passes_on_canonical_model(self) -> None:
        # The canonical model directory is gitignored ("artifacts/"), so it is
        # absent in CI. Train a tiny deterministic tokenizer to a temp path and
        # run the parity gate against it rather than asserting an on-disk path
        # that is never committed.
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            corpus = ["The quick brown fox jumps over 42 lazy dogs."] * 5
            tok = CustomTokenizer.train_from_corpus(corpus, target_vocab_size=320, min_frequency=1, verbose=False)
            model_path = Path(tmp) / "uniqtoken_model"
            tok.save(model_path)
            run_parity_gate(model_path)

    def test_receipts_files_exist(self) -> None:
        results_file = RECEIPTS_DIR / "results.json"
        report_file = RECEIPTS_DIR / "REPORT.md"
        manifest_file = RECEIPTS_DIR / "manifest.json"

        self.assertTrue(results_file.is_file(), f"Missing {results_file}")
        self.assertTrue(report_file.is_file(), f"Missing {report_file}")
        self.assertTrue(manifest_file.is_file(), f"Missing {manifest_file}")

    def test_manifest_sha256_integrity(self) -> None:
        manifest_file = RECEIPTS_DIR / "manifest.json"
        manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))

        self.assertEqual(manifest_data.get("schema_version"), "1.0")
        sha_map = manifest_data.get("sha256", {})

        for filename, expected_hash in sha_map.items():
            target_path = RECEIPTS_DIR / filename
            self.assertTrue(target_path.is_file(), f"File {filename} in manifest does not exist")
            actual_hash = hashlib.sha256(target_path.read_bytes()).hexdigest()
            self.assertEqual(
                actual_hash,
                expected_hash,
                f"SHA-256 hash mismatch for {filename}: expected {expected_hash}, got {actual_hash}",
            )

    def test_results_json_schema_and_completeness(self) -> None:
        results_file = RECEIPTS_DIR / "results.json"
        data = json.loads(results_file.read_text(encoding="utf-8"))

        # 1. Metadata check
        meta = data.get("metadata", {})
        self.assertEqual(meta.get("benchmark_issue"), 105)
        self.assertEqual(meta.get("worker_count"), 1)
        self.assertIn("primary_metric", meta)
        self.assertIn("throughput_mb_s", meta["primary_metric"])
        self.assertIn("artifact_hashes", meta)
        self.assertIn("fixture_hashes", meta)
        self.assertIn("interpretation_rules", meta)
        self.assertIn("baselines", meta)

        # 2. Historical optimization evidence ledger
        ledger = data.get("optimization_evidence_ledger", [])
        self.assertGreaterEqual(len(ledger), 5)
        issues = {item["issue"] for item in ledger}
        self.assertTrue({"95", "96-99", "100", "101", "103", "104"}.issubset(issues))

        # 3. Summaries & geometric means
        summaries = data.get("summaries", {})
        for tok in ("uniqtoken", "sentencepiece", "tokenizers"):
            self.assertIn(tok, summaries)
            s = summaries[tok]
            self.assertGreater(s["overall_geomean_mb_s"], 0.0)
            self.assertGreater(s["batch_1_geomean_mb_s"], 0.0)
            self.assertGreater(s["batch_128_geomean_mb_s"], 0.0)

        # 4. Workload matrix records
        records = data.get("records", [])
        self.assertEqual(len(records), 60)  # 5 fixtures * 4 batch sizes * 3 tokenizers
        for r in records:
            self.assertIn(r["batch_size"], (1, 8, 32, 128))
            self.assertGreater(r["throughput_mb_s"], 0.0)
            self.assertGreater(r["tokens_per_s"], 0.0)
            self.assertGreater(r["encode_p50_ms"], 0.0)
            self.assertGreater(r["decode_p50_ms"], 0.0)
            self.assertGreater(r["peak_rss_mb"], 0.0)

    def test_train_and_load_tiktoken_artifacts_multilingual(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "tiktoken_model"
            ranks_path, config_path = train_tiktoken_artifacts(
                list(FIXTURES.values()) * 3,
                model_dir,
                vocab_size=400,
            )
            self.assertTrue(ranks_path.is_file())
            self.assertTrue(config_path.is_file())

            enc = load_tiktoken_encoding(model_dir)
            self.assertEqual(enc.n_vocab, 400)
            for b in range(256):
                self.assertEqual(enc._mergeable_ranks[bytes([b])], b)

            for name, text in FIXTURES.items():
                ids = enc.encode(text, allowed_special="all")
                self.assertGreater(len(ids), 0, msg=f"empty encoding for {name}")
                self.assertEqual(enc.decode(ids), text, msg=f"round-trip mismatch for {name}")

    def test_tiktoken_worker_cell_single_and_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "tiktoken_model"
            train_tiktoken_artifacts(list(FIXTURES.values()) * 3, model_dir, vocab_size=400)

            for batch in ([FIXTURES["short"]], [FIXTURES["short"]] * 4):
                stdout = io.StringIO()
                stdin = io.StringIO(json.dumps(batch))
                with mock.patch.object(sys, "stdin", stdin), mock.patch.object(sys, "stdout", stdout):
                    run_worker_cell("tiktoken", str(model_dir), warmup=1, repetitions=2, iterations=1)
                payload = json.loads(stdout.getvalue().strip().splitlines()[-1])
                self.assertEqual(payload["tokenizer"], "tiktoken")
                self.assertEqual(payload["batch_size"], len(batch))
                self.assertGreater(payload["throughput_mb_s"], 0.0)
                self.assertGreater(payload["decode_p50_ms"], 0.0)
                self.assertGreater(payload["tokens"], 0)

    def test_uniqtoken_worker_cell_uses_raw_utf8_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            artifacts_dir = Path(tmp) / "artifacts"
            paths = cb.train_canonical_artifacts(artifacts_dir)
            sample = FIXTURES["short"]
            stdout = io.StringIO()
            stdin = io.StringIO(json.dumps([sample]))
            with mock.patch.object(sys, "stdin", stdin), mock.patch.object(sys, "stdout", stdout):
                run_worker_cell("uniqtoken", str(paths["uniqtoken"]), warmup=1, repetitions=1, iterations=1)
            payload = json.loads(stdout.getvalue().strip().splitlines()[-1])
            self.assertEqual(payload["raw_input_bytes"], 44)
            self.assertEqual(payload["normalized_input_bytes"], len(sample.encode("utf-8")))

    def test_probe_uniqtoken_engine_returns_valid_tuple(self) -> None:
        active, desc = cb.probe_uniqtoken_engine()
        self.assertIsInstance(active, bool)
        self.assertIsInstance(desc, str)
        self.assertTrue(desc)
        if active:
            self.assertIn("Rust", desc)
        else:
            self.assertIn("Python", desc)

    def test_probe_uniqtoken_engine_fallback_branches(self) -> None:
        import uniqtoken.tokenizer as tok_mod

        with mock.patch.object(tok_mod, "_native_core", None):
            active, desc = cb.probe_uniqtoken_engine()
            self.assertFalse(active)
            self.assertIn("unavailable", desc)

        with mock.patch.object(tok_mod, "_native_core", mock.Mock(spec=[])):
            active, desc = cb.probe_uniqtoken_engine()
            self.assertFalse(active)
            self.assertIn("unavailable", desc)

        fake_core = mock.Mock()
        fake_core.rust_encode_text_native_batch = lambda *a, **kw: None
        with (
            mock.patch.object(tok_mod, "_native_core", fake_core),
            mock.patch.object(tok_mod.CustomTokenizer, "_native_pipeline_kwargs", return_value=None),
        ):
            active, desc = cb.probe_uniqtoken_engine()
            self.assertFalse(active)
            self.assertIn("inactive", desc)

    def test_execute_canonical_benchmark_rejects_python_fallback_in_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                cb,
                "probe_uniqtoken_engine",
                return_value=(False, "Python fallback (uniqtoken_core unavailable)"),
            ):
                with self.assertRaisesRegex(RuntimeError, "native"):
                    cb.execute_canonical_benchmark(
                        Path(tmp) / "out",
                        warmup=1,
                        repetitions=1,
                        iterations=1,
                        build_mode="release",
                        allow_python_fallback=False,
                    )

                with (
                    mock.patch.object(cb, "train_canonical_artifacts", side_effect=RuntimeError("reached_training")),
                    self.assertRaisesRegex(RuntimeError, "reached_training"),
                ):
                    cb.execute_canonical_benchmark(
                        Path(tmp) / "out",
                        warmup=1,
                        repetitions=1,
                        iterations=1,
                        build_mode="release",
                        allow_python_fallback=True,
                    )

    def test_execute_canonical_benchmark_checks_benchmarked_model_not_only_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            model_dir = out_dir / "artifacts" / "uniqtoken_model"

            def fake_probe(model_path: Path | None = None) -> tuple[bool, str]:
                if model_path is None:
                    return True, "Rust native core (uniqtoken_core, fused pipeline)"
                return False, "Python fallback (cross-word merges in benchmarked model)"

            fake_artifacts = {
                "uniqtoken": model_dir,
                "tiktoken": out_dir / "artifacts" / "tiktoken_model",
                "sentencepiece": out_dir / "artifacts" / "spm.model",
                "tokenizers": out_dir / "artifacts" / "hf_tokenizer.json",
            }
            with (
                mock.patch.object(cb, "probe_uniqtoken_engine", side_effect=fake_probe),
                mock.patch.object(cb, "train_canonical_artifacts", return_value=fake_artifacts),
                mock.patch.object(cb, "run_parity_gate", side_effect=RuntimeError("reached_parity_gate")),
            ):
                with self.assertRaisesRegex(RuntimeError, "benchmarked model"):
                    cb.execute_canonical_benchmark(
                        out_dir,
                        warmup=1,
                        repetitions=1,
                        iterations=1,
                        build_mode="release",
                        allow_python_fallback=False,
                    )

                with self.assertRaisesRegex(RuntimeError, "reached_parity_gate"):
                    cb.execute_canonical_benchmark(
                        Path(tmp) / "next-run",
                        warmup=1,
                        repetitions=1,
                        iterations=1,
                        build_mode="release",
                        allow_python_fallback=True,
                    )

    def test_train_canonical_artifacts_aligns_corpus_newlines_for_all_models(self) -> None:
        captured: dict[str, list[str]] = {}

        class FakeUniqToken:
            def save(self, path: Path) -> None:
                path.mkdir(parents=True, exist_ok=True)
                (path / "tokenizer.json").write_text("{}", encoding="utf-8")
                (path / "tokenizer.uniqtok").write_bytes(b"UTOK")

        def fake_uniq_train(corpus: list[str], **_kwargs: object) -> FakeUniqToken:
            captured["uniqtoken"] = list(corpus)
            return FakeUniqToken()

        def fake_tiktoken_train(corpus: list[str], out_dir: Path, **_kwargs: object) -> tuple[Path, Path]:
            captured["tiktoken"] = list(corpus)
            out_dir.mkdir(parents=True, exist_ok=True)
            r = out_dir / "ranks.tiktoken"
            c = out_dir / "config.json"
            r.write_text("", encoding="utf-8")
            c.write_text("{}", encoding="utf-8")
            return r, c

        with tempfile.TemporaryDirectory() as tmp:
            artifacts_dir = Path(tmp) / "artifacts"
            with (
                mock.patch("uniqtoken.tokenizer.CustomTokenizer.train_from_corpus", side_effect=fake_uniq_train),
                mock.patch.object(cb, "train_tiktoken_artifacts", side_effect=fake_tiktoken_train),
                mock.patch(
                    "sentencepiece.SentencePieceTrainer.train",
                    side_effect=lambda **kw: Path(f"{kw['model_prefix']}.model").write_bytes(b"spm"),
                ),
                mock.patch("tokenizers.Tokenizer.train"),
                mock.patch(
                    "tokenizers.Tokenizer.save", side_effect=lambda p: Path(p).write_text("{}", encoding="utf-8")
                ),
            ):
                cb.train_canonical_artifacts(artifacts_dir)

            expected_lines = (artifacts_dir / "corpus.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(captured["uniqtoken"], expected_lines)
            self.assertEqual(captured["tiktoken"], expected_lines)
            self.assertTrue(all("\n" not in line for line in expected_lines))

    def test_train_canonical_artifacts_invalidates_stale_cache(self) -> None:
        uniq_calls = 0

        class FakeUniqToken:
            def save(self, path: Path) -> None:
                path.mkdir(parents=True, exist_ok=True)
                (path / "tokenizer.json").write_text("{}", encoding="utf-8")
                (path / "tokenizer.uniqtok").write_bytes(b"UTOK")

        def fake_uniq_train(corpus: list[str], **_kwargs: object) -> FakeUniqToken:
            nonlocal uniq_calls
            uniq_calls += 1
            return FakeUniqToken()

        def fake_tiktoken_train(corpus: list[str], out_dir: Path, **_kwargs: object) -> tuple[Path, Path]:
            out_dir.mkdir(parents=True, exist_ok=True)
            r = out_dir / "ranks.tiktoken"
            c = out_dir / "config.json"
            r.write_text("", encoding="utf-8")
            c.write_text("{}", encoding="utf-8")
            return r, c

        with tempfile.TemporaryDirectory() as tmp:
            artifacts_dir = Path(tmp) / "artifacts"
            with (
                mock.patch("uniqtoken.tokenizer.CustomTokenizer.train_from_corpus", side_effect=fake_uniq_train),
                mock.patch.object(cb, "train_tiktoken_artifacts", side_effect=fake_tiktoken_train),
                mock.patch(
                    "sentencepiece.SentencePieceTrainer.train",
                    side_effect=lambda **kw: Path(f"{kw['model_prefix']}.model").write_bytes(b"spm"),
                ),
                mock.patch("tokenizers.Tokenizer.train"),
                mock.patch(
                    "tokenizers.Tokenizer.save", side_effect=lambda p: Path(p).write_text("{}", encoding="utf-8")
                ),
            ):
                cb.train_canonical_artifacts(artifacts_dir)
                self.assertEqual(uniq_calls, 1)
                cb.train_canonical_artifacts(artifacts_dir)
                self.assertEqual(uniq_calls, 1)

                (artifacts_dir / ".corpus_sha256").write_text("stale-hash\n", encoding="utf-8")
                cb.train_canonical_artifacts(artifacts_dir)
                self.assertEqual(uniq_calls, 2)

    def test_git_commit_env_override(self) -> None:
        fake_sha = "a" * 40
        with mock.patch.dict(
            os.environ,
            {"UNIQTOKEN_GIT_COMMIT": fake_sha, "UNIQTOKEN_GIT_DIRTY": "0"},
            clear=False,
        ):
            self.assertEqual(cb.get_git_commit(), fake_sha)
            self.assertFalse(cb.is_git_dirty())
        with mock.patch.dict(
            os.environ,
            {"UNIQTOKEN_GIT_COMMIT": fake_sha, "UNIQTOKEN_GIT_DIRTY": "1"},
            clear=False,
        ):
            self.assertTrue(cb.is_git_dirty())
        with mock.patch.dict(os.environ, {"UNIQTOKEN_GIT_DIRTY": "flase"}, clear=False):
            with self.assertRaises(ValueError):
                cb.is_git_dirty()
        with (
            mock.patch.dict(os.environ, {"UNIQTOKEN_GIT_DIRTY": "   "}, clear=False),
            mock.patch.object(
                cb.subprocess,
                "run",
                return_value=mock.Mock(stdout=""),
            ) as mock_git,
        ):
            self.assertFalse(cb.is_git_dirty())
            mock_git.assert_called_once()

    def test_issue153_receipts_and_manifest_integrity(self) -> None:
        results_file = RECEIPTS_153_DIR / "results.json"
        report_file = RECEIPTS_153_DIR / "REPORT.md"
        manifest_file = RECEIPTS_153_DIR / "manifest.json"
        self.assertTrue(results_file.is_file(), f"Missing {results_file}")
        self.assertTrue(report_file.is_file(), f"Missing {report_file}")
        self.assertTrue(manifest_file.is_file(), f"Missing {manifest_file}")

        manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
        self.assertEqual(manifest_data.get("schema_version"), "1.0")
        for filename, expected_hash in manifest_data.get("sha256", {}).items():
            target_path = RECEIPTS_153_DIR / filename
            self.assertTrue(target_path.is_file(), f"Missing {target_path}")
            self.assertEqual(hashlib.sha256(target_path.read_bytes()).hexdigest(), expected_hash)

        data = json.loads(results_file.read_text(encoding="utf-8"))
        meta = data["metadata"]
        self.assertEqual(meta["benchmark_issue"], 153)
        self.assertTrue(meta["baselines"]["uniqtoken"]["native_active"])
        self.assertIn("tiktoken_ranks", meta["artifact_hashes"])

        summaries = data["summaries"]
        for tok in ("uniqtoken", "tiktoken", "sentencepiece", "tokenizers"):
            self.assertIn(tok, summaries)
            self.assertGreater(summaries[tok]["overall_geomean_mb_s"], 0.0)

        self.assertEqual(len(data["records"]), 80)  # 5 fixtures * 4 batch sizes * 4 tokenizers


if __name__ == "__main__":
    unittest.main()
