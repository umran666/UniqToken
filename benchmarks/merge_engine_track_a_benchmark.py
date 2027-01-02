"""End-to-end Issue #157 Track A SuperBPE native pipeline benchmark.

Compares the fused Rust SuperBPE path (``RustMergeTable`` + ``merge_engine.rs``)
against the Python fallback inlined loop, the base non-SuperBPE Unigram native
path (regression baseline), and optional ``tiktoken`` (``cl100k_base``) across
all four public output modes (``encode``, ``encode_to_ids``, ``count_tokens``,
``encode_with_offsets``) for both single (``batch_size=1``) and batch
(``batch_size=32``, exercising Rayon) workloads.

Key guardrails:
- Fails loudly (``RuntimeError``) before training if ``RustMergeTable`` or any
  required fused native function is missing from ``uniqtoken.tokenizer._native_core``.
- Fails loudly (``ParityGateError``) before timing on any output drift between
  ``superbpe_native_track_a`` and ``superbpe_python_fallback``, missing
  cross-word merges, or silent fallback to Python.
- Emits per-run raw ``ns`` and decimal ``MB/s`` (``10^6`` bytes/s) alongside
  ``median_ms``, ``p95_ms``, ``tokens_per_s``, and ``native_vs_python_speedup_mb_s``.
- Run off-laptop only (CI or approved compute after building the native wheel).

Run with::

    python -m benchmarks.merge_engine_track_a_benchmark --output benchmarks/merge_engine/issue157a
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import psutil

import uniqtoken.tokenizer as tokenizer_mod
from benchmarks.canonical_benchmark import (
    get_git_commit,
    get_peak_rss_bytes,
    geomean,
    is_git_dirty,
    sha256_bytes,
)
from benchmarks.merge_engine_benchmark import (
    TEXT_FIXTURES,
    TRAIN_CORPUS,
    train_superbpe_tokenizer,
)
from uniqtoken.tokenizer import CustomTokenizer, Token

ROOT = Path(__file__).resolve().parents[1]

SCHEMA_VERSION = "1.0"
BENCHMARK_ISSUE = "157a"
WARMUP = 3
REPETITIONS = 7
QUICK_WARMUP = 1
QUICK_REPETITIONS = 3
BATCH_SIZE = 32

OUTPUT_MODES: Tuple[str, ...] = (
    "encode",
    "encode_to_ids",
    "count_tokens",
    "encode_with_offsets",
)

SHAPES: Tuple[Tuple[str, int], ...] = (
    ("single", 1),
    (f"batch_{BATCH_SIZE}", BATCH_SIZE),
)

REQUIRED_NATIVE_FNS: Tuple[str, ...] = (
    "rust_encode_text_native",
    "rust_encode_text_native_batch",
    "rust_encode_text_native_ids",
    "rust_encode_text_native_ids_batch",
    "rust_count_tokens",
    "rust_count_tokens_batch",
    "rust_encode_text_native_with_offsets",
    "rust_encode_text_native_with_offsets_batch",
)

COMPARISON_PATHS: Tuple[str, ...] = (
    "superbpe_python_fallback",
    "superbpe_native_track_a",
    "base_unigram_native",
    "tiktoken_cl100k",
)


class ParityGateError(AssertionError):
    """Raised when the pre-timing parity or native-dispatch gate fails."""


# ---------------------------------------------------------------------------
# Environment / optional dependency checks
# ---------------------------------------------------------------------------


def require_rust_merge_table() -> Any:
    """Return ``uniqtoken.tokenizer._native_core`` or raise ``RuntimeError`` loudly."""
    core = getattr(tokenizer_mod, "_native_core", None)
    if core is None or getattr(core, "RustMergeTable", None) is None:
        raise RuntimeError(
            "superbpe_native_track_a requires compiled uniqtoken_core with RustMergeTable; "
            f"got _native_core={core!r}. Build/install the native wheel and run off-laptop."
        )
    missing = [name for name in REQUIRED_NATIVE_FNS if getattr(core, name, None) is None]
    if missing:
        raise RuntimeError(
            f"superbpe_native_track_a requires fused native functions {missing}; "
            "rebuild/install the matching native wheel before benchmarking."
        )
    return core


def get_core_exports(core: Any) -> List[str]:
    """Return sorted export names exposed by ``uniqtoken_core``."""
    exports = getattr(core, "__all__", None)
    if exports is not None:
        return sorted(str(name) for name in exports)
    return sorted(name for name in dir(core) if not name.startswith("_"))


def load_optional_tiktoken() -> Tuple[Optional[Any], Dict[str, Any]]:
    """Load ``cl100k_base`` if installed and available offline; never fail the run."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
    except Exception as exc:
        return None, {
            "status": "skipped",
            "reason": f"{type(exc).__name__}: {exc}",
        }
    return enc, {
        "status": "enabled",
        "encoding": "cl100k_base",
        "version": getattr(tiktoken, "__version__", "unknown"),
        "unsupported_modes": ["encode_with_offsets"],
        "encode_note": (
            "batch uses encode_ordinary_batch(..., num_threads=1) (single-threaded, matching canonical_benchmark.py); "
            "encode performs a per-token Python loop over decode_single_token_bytes returning bytes, not str; "
            "count_tokens uses len(encode_ordinary)."
        ),
    }


@contextlib.contextmanager
def _patch_native_core_none() -> Iterator[None]:
    """Temporarily disable ``uniqtoken.tokenizer._native_core`` to run Python fallback."""
    saved = tokenizer_mod._native_core
    tokenizer_mod._native_core = None
    try:
        yield
    finally:
        tokenizer_mod._native_core = saved


# ---------------------------------------------------------------------------
# Tokenizer construction & callables
# ---------------------------------------------------------------------------


def train_base_unigram_tokenizer() -> CustomTokenizer:
    """Train the base non-SuperBPE Unigram regression baseline on ``TRAIN_CORPUS``."""
    return CustomTokenizer.train_from_corpus(
        TRAIN_CORPUS,
        target_vocab_size=400,
        min_frequency=1,
        verbose=False,
        special_tokens=["<|endoftext|>"],
    )


def _span_snapshot(tokens: Sequence[Token]) -> List[Tuple[str, int, int, int]]:
    return [(t.text, t.id, t.raw_span[0], t.raw_span[1]) for t in tokens]


def _make_uniqtoken_callable(
    tok: CustomTokenizer,
    mode: str,
    text: str,
    batch: List[str],
    batch_size: int,
) -> Callable[[], Any]:
    if batch_size == 1:
        if mode == "encode":
            return lambda t=tok, s=text: t.encode(s)
        if mode == "encode_to_ids":
            return lambda t=tok, s=text: t.encode_to_ids(s)
        if mode == "count_tokens":
            return lambda t=tok, s=text: t.count_tokens(s)
        if mode == "encode_with_offsets":
            return lambda t=tok, s=text: t.encode_with_offsets(s)
    else:
        if mode == "encode":
            return lambda t=tok, b=batch: t.encode_batch(b)
        if mode == "encode_to_ids":
            return lambda t=tok, b=batch: t.encode_to_ids_batch(b)
        if mode == "count_tokens":
            return lambda t=tok, b=batch: t.count_tokens_batch(b)
        if mode == "encode_with_offsets":
            return lambda t=tok, b=batch: t.encode_with_offsets_batch(b)
    raise ValueError(f"Unsupported mode: {mode!r}")


def _make_tiktoken_callable(
    enc: Any,
    mode: str,
    text: str,
    batch: List[str],
    batch_size: int,
) -> Optional[Callable[[], Any]]:
    if mode == "encode_with_offsets":
        return None
    if batch_size == 1:
        if mode == "encode":
            return lambda e=enc, s=text: [e.decode_single_token_bytes(tid) for tid in e.encode_ordinary(s)]
        if mode == "encode_to_ids":
            return lambda e=enc, s=text: e.encode_ordinary(s)
        if mode == "count_tokens":
            return lambda e=enc, s=text: len(e.encode_ordinary(s))
    else:
        if mode == "encode":
            return lambda e=enc, b=batch: [
                [e.decode_single_token_bytes(tid) for tid in ids] for ids in e.encode_ordinary_batch(b, num_threads=1)
            ]
        if mode == "encode_to_ids":
            return lambda e=enc, b=batch: e.encode_ordinary_batch(b, num_threads=1)
        if mode == "count_tokens":
            return lambda e=enc, b=batch: [len(ids) for ids in e.encode_ordinary_batch(b, num_threads=1)]
    raise ValueError(f"Unsupported mode: {mode!r}")


def _count_tokens_out(output: Any, mode: str, batch_size: int) -> int:
    if mode == "count_tokens":
        return int(output) if batch_size == 1 else sum(int(c) for c in output)
    if batch_size == 1:
        return len(output)
    return sum(len(row) for row in output)


# ---------------------------------------------------------------------------
# Pre-timing parity & dispatch gate
# ---------------------------------------------------------------------------


def run_parity_gate(
    sbp_tok: CustomTokenizer,
    base_tok: CustomTokenizer,
) -> Dict[str, Any]:
    """Verify native activation and bit-identical SuperBPE native vs Python parity."""
    cross_word_tokens = sbp_tok._cross_word_tokens()
    if not cross_word_tokens:
        raise ParityGateError("SuperBPE tokenizer has zero cross-word tokens; cannot verify Track A merges.")

    sbp_kwargs = sbp_tok._native_pipeline_kwargs()
    if sbp_kwargs is None or "merge_table" not in sbp_kwargs or sbp_tok.model._get_rust_trie() is None:
        raise ParityGateError(
            f"superbpe_native_track_a did not activate fused native pipeline with merge_table (kwargs={sbp_kwargs!r})."
        )

    if base_tok._cross_word_tokens():
        raise ParityGateError("base_unigram_native unexpectedly contains cross-word tokens.")
    base_kwargs = base_tok._native_pipeline_kwargs()
    if base_kwargs is None or "merge_table" in base_kwargs or base_tok.model._get_rust_trie() is None:
        raise ParityGateError(
            f"base_unigram_native must use fused native pipeline without merge_table (kwargs={base_kwargs!r})."
        )

    with _patch_native_core_none():
        if sbp_tok._native_pipeline_kwargs() is not None:
            raise ParityGateError("superbpe_python_fallback failed to disable native pipeline.")

    merged_workloads: List[str] = []
    for name, text in TEXT_FIXTURES.items():
        if sbp_tok._requires_python_security(text) or base_tok._requires_python_security(text):
            raise ParityGateError(f"Fixture {name!r} triggers Python security fallback; native path would be bypassed.")

        base_count = base_tok.count_tokens(text)
        for _shape_name, batch_size in SHAPES:
            batch = [text] * batch_size
            for mode in OUTPUT_MODES:
                native_out = _make_uniqtoken_callable(sbp_tok, mode, text, batch, batch_size)()
                with _patch_native_core_none():
                    py_out = _make_uniqtoken_callable(sbp_tok, mode, text, batch, batch_size)()

                if mode == "encode_with_offsets":
                    if batch_size == 1:
                        native_cmp: Any = _span_snapshot(native_out)
                        py_cmp: Any = _span_snapshot(py_out)
                    else:
                        native_cmp = [_span_snapshot(row) for row in native_out]
                        py_cmp = [_span_snapshot(row) for row in py_out]
                else:
                    native_cmp = native_out
                    py_cmp = py_out

                if native_cmp != py_cmp:
                    raise ParityGateError(
                        f"Parity mismatch on workload={name!r}, mode={mode!r}, batch_size={batch_size}: "
                        "superbpe_native_track_a != superbpe_python_fallback"
                    )

                if batch_size == 1 and mode == "encode":
                    has_cross_word = any(tok in cross_word_tokens for tok in native_out)
                    if has_cross_word and name not in merged_workloads:
                        merged_workloads.append(name)
                if batch_size == 1 and mode == "count_tokens":
                    if native_out < base_count and name not in merged_workloads:
                        merged_workloads.append(name)

    if not merged_workloads:
        raise ParityGateError("No workload produced a merged cross-word token or lower count than base_unigram_native.")

    return {
        "parity": "pass",
        "cross_word_token_count": len(cross_word_tokens),
        "cross_word_merged_workloads": sorted(merged_workloads),
    }


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile on an ascending-sorted sequence."""
    rank = max(1, math.ceil(q * len(sorted_values)))
    return sorted_values[rank - 1]


def measure_call(
    fn: Callable[[], Any],
    input_bytes: int,
    warmup: int,
    repetitions: int,
) -> Tuple[Dict[str, Any], Any]:
    """Time ``fn`` with warmup + repetitions using ``perf_counter_ns``."""
    for _ in range(warmup):
        fn()
    gc.collect()

    raw_elapsed_ns: List[int] = []
    last_out: Any = None
    for _ in range(repetitions):
        start_ns = time.perf_counter_ns()
        last_out = fn()
        raw_elapsed_ns.append(time.perf_counter_ns() - start_ns)

    raw_mb_s = [(input_bytes / 1e6) / (ns / 1e9) if ns > 0 else 0.0 for ns in raw_elapsed_ns]
    sorted_ms = sorted(ns / 1e6 for ns in raw_elapsed_ns)
    median_ns = float(statistics.median(raw_elapsed_ns))
    median_ms = median_ns / 1e6
    p95_ms = percentile(sorted_ms, 0.95)
    throughput_mb_s = (input_bytes / 1e6) / (median_ns / 1e9) if median_ns > 0 else 0.0

    return (
        {
            "raw_elapsed_ns": raw_elapsed_ns,
            "raw_mb_s": raw_mb_s,
            "median_ms": median_ms,
            "p95_ms": p95_ms,
            "throughput_mb_s": throughput_mb_s,
        },
        last_out,
    )


# ---------------------------------------------------------------------------
# Orchestration, metadata, summaries, report
# ---------------------------------------------------------------------------


def run_benchmark(
    output_dir: Path,
    quick: bool = False,
) -> Tuple[Path, Path]:
    """Run the Track A end-to-end benchmark and emit ``results.json`` and ``report.md``."""
    core = require_rust_merge_table()
    exports = get_core_exports(core)

    warmup = QUICK_WARMUP if quick else WARMUP
    repetitions = QUICK_REPETITIONS if quick else REPETITIONS
    tiktoken_enc, tiktoken_info = load_optional_tiktoken()

    sbp_tok = train_superbpe_tokenizer()
    base_tok = train_base_unigram_tokenizer()
    parity_info = run_parity_gate(sbp_tok, base_tok)

    fixture_sha256 = {name: sha256_bytes(text.encode("utf-8")) for name, text in TEXT_FIXTURES.items()}
    records: List[Dict[str, Any]] = []

    for name, text in TEXT_FIXTURES.items():
        doc_bytes = len(text.encode("utf-8"))
        for shape_name, batch_size in SHAPES:
            batch = [text] * batch_size
            input_bytes = doc_bytes * batch_size
            for mode in OUTPUT_MODES:
                cell_py_mb_s: Optional[float] = None
                path_entries: List[Tuple[str, Callable[[], Any], bool]] = [
                    (
                        "superbpe_python_fallback",
                        _make_uniqtoken_callable(sbp_tok, mode, text, batch, batch_size),
                        True,
                    ),
                    (
                        "superbpe_native_track_a",
                        _make_uniqtoken_callable(sbp_tok, mode, text, batch, batch_size),
                        False,
                    ),
                    (
                        "base_unigram_native",
                        _make_uniqtoken_callable(base_tok, mode, text, batch, batch_size),
                        False,
                    ),
                ]
                if tiktoken_enc is not None:
                    tk_fn = _make_tiktoken_callable(tiktoken_enc, mode, text, batch, batch_size)
                    if tk_fn is not None:
                        path_entries.append(("tiktoken_cl100k", tk_fn, False))

                for path_name, fn, disable_native in path_entries:
                    if disable_native:
                        with _patch_native_core_none():
                            stats, last_out = measure_call(fn, input_bytes, warmup, repetitions)
                    else:
                        stats, last_out = measure_call(fn, input_bytes, warmup, repetitions)

                    tokens_out = _count_tokens_out(last_out, mode, batch_size)
                    median_s = stats["median_ms"] / 1e3
                    tokens_per_s = tokens_out / median_s if median_s > 0 else 0.0

                    if path_name == "superbpe_python_fallback":
                        cell_py_mb_s = stats["throughput_mb_s"]
                        speedup: Optional[float] = None
                    elif path_name == "superbpe_native_track_a":
                        speedup = (
                            stats["throughput_mb_s"] / cell_py_mb_s
                            if cell_py_mb_s is not None and cell_py_mb_s > 0
                            else None
                        )
                    else:
                        speedup = None

                    records.append(
                        {
                            "path": path_name,
                            "workload": name,
                            "shape": shape_name,
                            "mode": mode,
                            "batch_size": batch_size,
                            "doc_bytes": doc_bytes,
                            "input_bytes": input_bytes,
                            "tokens_out": tokens_out,
                            **stats,
                            "tokens_per_s": tokens_per_s,
                            "native_vs_python_speedup_mb_s": speedup,
                            "parity_verified": path_name in ("superbpe_python_fallback", "superbpe_native_track_a"),
                        }
                    )

    metadata = build_metadata(
        exports=exports,
        warmup=warmup,
        repetitions=repetitions,
        quick=quick,
        fixture_sha256=fixture_sha256,
        parity_info=parity_info,
        tiktoken_info=tiktoken_info,
    )
    summaries = build_summaries(records)

    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.json"
    report_path = output_dir / "report.md"

    payload = {"metadata": metadata, "summaries": summaries, "records": records}
    results_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path.write_text(generate_report(metadata, summaries, records), encoding="utf-8")
    return results_path, report_path


def build_metadata(
    exports: List[str],
    warmup: int,
    repetitions: int,
    quick: bool,
    fixture_sha256: Dict[str, str],
    parity_info: Dict[str, Any],
    tiktoken_info: Dict[str, Any],
) -> Dict[str, Any]:
    vm = psutil.virtual_memory()
    return {
        "schema_version": SCHEMA_VERSION,
        "benchmark_issue": BENCHMARK_ISSUE,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "git_dirty": is_git_dirty(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpu_count": psutil.cpu_count(logical=True),
            "total_ram_gb": round(vm.total / 1e9, 2),
        },
        "has_rust_merge_table": True,
        "uniqtoken_core_exports": exports,
        "warmup": warmup,
        "repetitions": repetitions,
        "batch_size": BATCH_SIZE,
        "quick_mode": quick,
        "primary_metric": "throughput_mb_s (decimal MB = 10^6 bytes / s, computed from median elapsed)",
        "fixture_sha256": fixture_sha256,
        "peak_rss_mb": round(get_peak_rss_bytes() / 1e6, 2),
        "cross_word_token_count": parity_info["cross_word_token_count"],
        "cross_word_merged_workloads": parity_info["cross_word_merged_workloads"],
        "tiktoken": tiktoken_info,
        "interpretation_rules": [
            "Pre-timing parity gate verified bit-identical superbpe_native_track_a vs superbpe_python_fallback across all 4 modes (single and batch=32).",
            "Individual workloads remain visible; geometric mean summaries are reported alongside, never hiding per-workload regressions.",
            "pyproject.toml:117 includes 'benchmarks' in python-packages, so this script ships in built wheels.",
            "Do not generalize measurements beyond the recorded hardware, Python version, and wheel build.",
            "Run heavy benchmarks off-laptop only (CI or approved compute); this script never replaces correctness evidence (#110/#114/#157).",
        ],
    }


def build_summaries(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build geomean summaries alongside per-workload speedup maps."""
    by_group: Dict[str, Dict[str, Any]] = {}
    speedup_by_cell: Dict[str, Dict[str, float]] = {}

    for shape_name, _batch_size in SHAPES:
        for mode in OUTPUT_MODES:
            group_key = f"{mode}:{shape_name}"
            group_entry: Dict[str, Any] = {}
            for path_name in COMPARISON_PATHS:
                vals = [
                    r["throughput_mb_s"]
                    for r in records
                    if r["path"] == path_name and r["mode"] == mode and r["shape"] == shape_name
                ]
                if vals:
                    group_entry[path_name] = {
                        "geomean_mb_s": round(geomean(vals), 4),
                        "workload_count": len(vals),
                    }
            raw_speedups = {
                r["workload"]: r["native_vs_python_speedup_mb_s"]
                for r in records
                if r["path"] == "superbpe_native_track_a"
                and r["mode"] == mode
                and r["shape"] == shape_name
                and r["native_vs_python_speedup_mb_s"] is not None
            }
            group_entry["native_vs_python_geomean_speedup_mb_s"] = (
                round(geomean(list(raw_speedups.values())), 4) if raw_speedups else None
            )
            by_group[group_key] = group_entry
            speedup_by_cell[group_key] = {k: round(v, 4) for k, v in raw_speedups.items()}

    return {
        "by_mode_and_shape": by_group,
        "native_vs_python_speedup_mb_s": speedup_by_cell,
    }


def generate_report(
    metadata: Dict[str, Any],
    summaries: Dict[str, Any],
    records: List[Dict[str, Any]],
) -> str:
    lines: List[str] = []
    lines.append("# Issue #157 Track A End-to-End SuperBPE Benchmark Report")
    lines.append("")
    lines.append(f"- Generated: {metadata['generated_at']}")
    lines.append(f"- Commit: `{metadata['git_commit']}` (dirty={metadata['git_dirty']})")
    plat = metadata["platform"]
    lines.append(
        f"- Platform: {plat['system']} {plat['release']} ({plat['machine']}) / "
        f"Python {plat['python']} / {plat['cpu_count']} logical CPUs / {plat['total_ram_gb']} GB RAM"
    )
    lines.append(
        f"- Policy: warmup={metadata['warmup']}, repetitions={metadata['repetitions']}, "
        f"batch_size={metadata['batch_size']}, peak RSS {metadata['peak_rss_mb']} MB"
    )
    lines.append(
        f"- Cross-word tokens: {metadata['cross_word_token_count']} "
        f"(merged workloads: {', '.join(metadata['cross_word_merged_workloads'])})"
    )
    lines.append(f"- tiktoken: `{metadata['tiktoken']['status']}`")
    if metadata["tiktoken"]["status"] == "skipped":
        lines.append(f"  - Reason: {metadata['tiktoken']['reason']}")
    lines.append(f"- `RustMergeTable`: `{metadata['has_rust_merge_table']}`")
    lines.append("")

    lines.append("## Geometric mean summary (reported alongside per-workload tables)")
    lines.append("")
    lines.append(
        "| Mode | Shape | Python fallback MB/s | Native Track A MB/s | Base Unigram MB/s | tiktoken MB/s | Native/Python speedup |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for group_key, entry in summaries["by_mode_and_shape"].items():
        mode, shape_name = group_key.split(":", 1)
        py_gm = entry.get("superbpe_python_fallback", {}).get("geomean_mb_s", "-")
        nat_gm = entry.get("superbpe_native_track_a", {}).get("geomean_mb_s", "-")
        base_gm = entry.get("base_unigram_native", {}).get("geomean_mb_s", "-")
        tk_gm = entry.get("tiktoken_cl100k", {}).get("geomean_mb_s", "-")
        sp_gm = entry.get("native_vs_python_geomean_speedup_mb_s")
        sp_str = f"{sp_gm:.3f}x" if isinstance(sp_gm, (int, float)) else "-"
        lines.append(f"| {mode} | {shape_name} | {py_gm} | {nat_gm} | {base_gm} | {tk_gm} | {sp_str} |")
    lines.append("")

    lines.append("## Individual workload records")
    lines.append("")
    lines.append(
        "| Workload | Shape | Mode | Path | Input B | Tokens | Median ms | p95 ms | MB/s | Tokens/s | Native/Python |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in records:
        sp = r["native_vs_python_speedup_mb_s"]
        sp_str = f"{sp:.3f}x" if isinstance(sp, (int, float)) else "-"
        lines.append(
            f"| {r['workload']} | {r['shape']} | {r['mode']} | {r['path']} | {r['input_bytes']} "
            f"| {r['tokens_out']} | {r['median_ms']:.4f} | {r['p95_ms']:.4f} "
            f"| {r['throughput_mb_s']:.4f} | {r['tokens_per_s']:.0f} | {sp_str} |"
        )
    lines.append("")

    lines.append("## Interpretation rules")
    lines.append("")
    for rule in metadata["interpretation_rules"]:
        lines.append(f"- {rule}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmarks" / "merge_engine" / "issue157a",
        help="Output directory for results.json and report.md",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use 1 warmup / 3 repetitions for smoke runs (still requires compiled RustMergeTable)",
    )
    args = parser.parse_args()
    results_path, report_path = run_benchmark(args.output, quick=args.quick)
    print(f"results: {results_path}")
    print(f"report:  {report_path}")


if __name__ == "__main__":
    main()
