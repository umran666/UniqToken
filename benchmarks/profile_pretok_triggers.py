"""Count scanner triggers on the fixed synthetic fixtures from the hot-path profiler."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from benchmarks.profile_hot_paths import workload_cases
from uniqtoken import pre_tokenizer


def collect() -> dict:
    from uniqtoken_core import uniqtoken_core as native

    if not hasattr(native, "rust_pretok_trigger_stats"):
        raise RuntimeError("Build the native extension with --features allocation-profile to count scanner triggers.")
    cases = workload_cases()
    normalizer = pre_tokenizer.Normalizer()
    oracle = pre_tokenizer.RegexPreTokenizer().regex
    workloads = {}
    for name, raw_rows in cases:
        # The native binding takes raw rows and runs production normalization internally.
        counters = native.rust_pretok_trigger_stats(raw_rows)
        with patch.object(pre_tokenizer, "native_function", return_value=None):
            normalized = [normalizer.normalize(row) for row in raw_rows]
        expected = sum(1 for row in normalized for _ in oracle.finditer(row))
        if counters["tokens_emitted"] != expected:
            raise AssertionError(
                f"{name}: native emitted {counters['tokens_emitted']} spans, Python regex found {expected}"
            )
        workloads[name] = {
            "rows": len(raw_rows),
            "normalized_utf8_bytes": sum(len(row.encode("utf-8")) for row in normalized),
            "normalized_metaspace_count": sum(row.count(normalizer.space_char) for row in normalized),
            "python_regex_spans": expected,
            **dict(sorted(counters.items())),
        }
    return {
        "metadata": {
            "feature": "allocation-profile",
            "input": "raw rows from benchmarks.profile_hot_paths.workload_cases",
            "oracle": "Python Normalizer (native calls disabled), then RegexPreTokenizer.regex.finditer before grapheme snapping",
            "fixture_sha256": hashlib.sha256(json.dumps(cases, ensure_ascii=True).encode()).hexdigest(),
            "native_module_sha256": hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        },
        "workloads": workloads,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write UTF-8 JSON to a new file (default: stdout).")
    args = parser.parse_args()
    result = json.dumps(collect(), indent=2) + "\n"
    if args.output is None:
        print(result, end="")
    else:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(result)


if __name__ == "__main__":
    main()
