"""The diagnostic replay must fail closed before reporting measurements."""

import hashlib
import json
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from benchmarks import profile_hot_paths as profiler


class HotPathProfilerTests(unittest.TestCase):
    def test_issue154_receipt_digests(self):
        archive = Path(__file__).resolve().parents[1] / "benchmarks" / "profiles" / "issue154"
        manifests = {
            "manifest.json": {"results.json", "REPORT.md", "python_callstack.txt"},
            "canonical/manifest.json": {"results.json", "REPORT.md"},
            "baseline_profile/manifest.json": {"results.json", "REPORT.md"},
            "trigger_manifest.json": {"trigger_stats.json", "trigger_stats_once_normalized.json"},
        }
        for relative_path, required_files in manifests.items():
            manifest = archive / relative_path
            hashes = json.loads(manifest.read_bytes())["sha256"]
            with self.subTest(manifest=relative_path):
                self.assertLessEqual(required_files, hashes.keys())
            for filename, expected in hashes.items():
                receipt = manifest.parent / filename
                with self.subTest(path=receipt):
                    self.assertEqual(hashlib.sha256(receipt.read_bytes()).hexdigest(), expected)

    def test_corrected_trigger_counts_match_once_normalized_fixtures(self):
        from uniqtoken.pre_tokenizer import Normalizer, RegexPreTokenizer

        receipt = (
            Path(__file__).resolve().parents[1] / "benchmarks/profiles/issue154/trigger_stats_once_normalized.json"
        )
        counts = json.loads(receipt.read_bytes())["workloads"]
        normalizer = Normalizer()
        oracle = RegexPreTokenizer().regex
        for name, raw_rows in profiler.workload_cases():
            with self.subTest(workload=name):
                normalized = [normalizer.normalize(row) for row in raw_rows]
                self.assertEqual(
                    counts[name]["tokens_emitted"], sum(1 for row in normalized for _ in oracle.finditer(row))
                )
                self.assertEqual(counts[name]["normalized_metaspace_count"], sum(row.count("▁") for row in normalized))
        self.assertEqual(counts["short_single"]["tokens_emitted"], 10)

    def test_observed_range_includes_all_samples(self):
        self.assertEqual(profiler.observed_range([1.0, 3.0, 2.0]), [1.0, 3.0])

    def test_reference_spans_match_offsets_for_escaped_special_token(self):
        tok = profiler.make_tokenizer()
        text = "  hello <|endoftext|> world  "
        expected = [token.raw_span for token in tok.encode_with_offsets(text)]
        self.assertEqual(profiler.reference_raw_spans(tok, text, tok.encode(text)), expected)

    def test_profile_parity_gate_rejects_corrupt_offsets(self):
        import uniqtoken_core

        tok = profiler.make_tokenizer()
        text = profiler.FIXTURES["short"]
        original = tok.encode_with_offsets

        def corrupt_offsets(value):
            rows = original(value)
            return [replace(rows[0], raw_span=(0, 0)), *rows[1:]]

        with patch.object(tok, "encode_with_offsets", side_effect=corrupt_offsets):
            with self.assertRaisesRegex(AssertionError, "exact offset parity"):
                profiler.validate(tok, uniqtoken_core, [("short_single", [text])])

    def test_profile_parity_gate_rejects_corrupt_ids(self):
        import uniqtoken_core

        tok = profiler.make_tokenizer()
        text = profiler.FIXTURES["short"]
        original = uniqtoken_core.rust_profile_native_batch

        def corrupt_ids(*args, **kwargs):
            rows = original(*args, **kwargs)
            tokens, ids, stages = rows[0]
            return [(tokens, [ids[0] + 1, *ids[1:]], stages)]

        with patch.object(uniqtoken_core, "rust_profile_native_batch", side_effect=corrupt_ids):
            with self.assertRaisesRegex(AssertionError, "diagnostic native replay parity"):
                profiler.validate(tok, uniqtoken_core, [("short_single", [text])])
