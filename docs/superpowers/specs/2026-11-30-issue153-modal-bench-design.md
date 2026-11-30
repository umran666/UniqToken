# Design Spec: Issue #153 — `tiktoken` Canonical Baseline, Compiled-Rust Enforcement & Modal CPU Runner

**Issue:** [#153](https://github.com/umran666/UniqToken/issues/153)  
**Date:** 2026-11-30  
**Branch:** `bench/issue153-tiktoken-canonical-baseline`

## Intent & Why

UniqToken's existing canonical benchmark (`benchmarks/canonical/issue105/`) and CI gate baseline (`benchmarks/canonical/gate-baseline.json`) suffer from three issues:
1. They recorded pure Python fallback numbers (`0.489 MB/s`) on a Windows host without compiled Rust (`uniqtoken_core`).
2. `benchmarks/canonical_benchmark.py` compares `uniqtoken`, `sentencepiece`, and Hugging Face `tokenizers`, omitting `tiktoken`.
3. `benchmarks/canonical/gate-baseline.json` expired on `2026-11-07`.

Meanwhile, the local development host is disk-constrained (`~11.8 GiB` free on `C:`), while Modal (`modal 1.5.5`, profile `shaikumran487`) is configured. Offloading Rust release compilation and benchmark execution to Modal Linux CPU containers keeps local storage free of `target/` artifacts and produces reproducible Linux receipts.

## Goals & Non-Goals

### Goals
- Add a matched, offline, deterministic 400-piece `tiktoken` baseline to `benchmarks/canonical_benchmark.py` (with `num_threads=1` to obey `workers=1`).
- Replace hardcoded `"Python (native core uncompiled...)"` detection with dynamic inspection of `uniqtoken_core` and `CustomTokenizer._native_pipeline_kwargs()`, failing loudly in release mode unless `--allow-python-fallback` is explicitly set.
- Preserve existing `benchmarks/canonical/issue105/` historical artifacts unchanged; emit new compiled-Rust + `tiktoken` receipts to `benchmarks/canonical/issue153/` and regenerate `benchmarks/canonical/gate-baseline.json`.
- Update `.github/workflows/perf-regression-gate.yml` so CI installs `tiktoken>=0.7.0` for `performance-gate`.
- Provide a reusable `tools/modal_bench.py` CLI that builds `uniqtoken_core` in release mode on Modal Linux CPU (`cpu=2`, `memory=4096`, strict timeout) and returns compact artifacts/logs locally.

### Non-Goals
- Do not modify Rust tokenizer algorithms (`#154`–`#158`), frozen Phase A/B/C research ledgers, or `benchmarks/canonical/issue105/`.
- Do not use Modal GPU for CPU-bound Rust/tokenization benchmarks (save GPU for PyTorch/LM runs in `#161`).
- Do not change `benchmarks/canonical_gate.py` schema `1.0` rules (`enforcement_eligible` stays `false`).

## Architecture & Key Design Decisions

1. **Matched Offline `tiktoken` Artifact (`artifacts/tiktoken_model/`):**
   - Pre-tokenize `corpus` with `TIKTOKEN_PATTERNS["cl100k_base"]`, initialize symbols using exact single-byte tokens `0..255` (mapped bijectively via latin-1 `chr(0)..chr(255)` over UTF-8 bytes), train `BPETrainer` up to `target_vocab_size=400` (`256` single bytes + `141` learned merges + `3` special tokens `["<unk>", "<s>", "</s>"]` = `400`).
   - Persist `ranks.tiktoken` (`<base64(token_bytes)> <rank>` per line, ranks `0..255` for bytes and `256..396` for merges) plus `config.json` (`pat_str`, `special_tokens`).
   - In `run_worker_cell`, construct `tiktoken.Encoding(...)` locally from those files (zero network calls) and call `enc.encode_batch(texts, num_threads=1)` and `enc.decode_batch(ids, num_threads=1)`.
   - Report clearly in `REPORT.md` / `metadata` that `tiktoken` encodes directly to token IDs (`int`), while `uniqtoken` / `sentencepiece` / `tokenizers` encode to token strings (all sharing normalized input decimal MB/s as primary metric).

2. **Dynamic Native-Core Detection & Guard:**
   - `check_baseline_availability(require_native: bool = True)` inspects whether `uniqtoken_core.rust_encode_text_native_batch` is importable and `CustomTokenizer._native_pipeline_kwargs()` returns a non-`None` dict for the canonical Unigram configuration.
   - `execute_canonical_benchmark(..., allow_python_fallback: bool = False)` raises `RuntimeError` before benchmarking when `build_mode == "release"` and native execution is inactive unless `--allow-python-fallback` is passed.

3. **Schema & Provenance Compatibility (`canonical_gate.py`):**
   - `metadata["artifact_hashes"]` keeps `"corpus"` intact and adds `"tiktoken_ranks"` alongside `"uniqtoken_tokenizer_json"`, `"uniqtoken_binary"`, `"sentencepiece_model"`, and `"tokenizers_json"`.
   - `benchmarks/canonical/issue105/` stays untouched so historical provenance and existing `#105` receipt tests remain intact; `test_canonical_benchmark.py` verifies both `#105` receipts and the new `#153` schema (80 records = 5 fixtures * 4 batch sizes * 4 tokenizers) + `tiktoken` + native-guard behavior.

4. **Reusable Modal CPU Runner (`tools/modal_bench.py`):**
   - Builds a cached `modal.Image.debian_slim(python_version="3.11")` image with `git`, `curl`, `build-essential`, `pkg-config`, Rust `1.98.0` via `rustup`, `maturin>=1.15,<2.0`, and `[bench]` Python deps (`numpy`, `psutil`, `sentencepiece`, `tokenizers`, `tiktoken`, `regex`).
   - Stages source via `add_local_dir(ROOT, remote_path="/opt/uniqtoken", copy=True, ignore=[...])`, excluding `.venv`, `.git`, `target`, `artifacts`, `build`, `dist`, `.mypy_cache`, `.ruff_cache`, `.pytest_cache`, `__pycache__`, and `.zcode`.
   - Compiles release wheel (`maturin build --release --manifest-path crates/uniqtoken_core/Cargo.toml`) inside Modal and supports subcommands/modes (`canonical`, `pytest`, `cargo-test`) with strict timeout (`<= 900s`) and single container (`max_containers=1`).
   - Returns output bytes/files (`results.json`, `REPORT.md`, `manifest.json`) to `--output` locally so zero build caches or `target/` artifacts touch `C:`.
