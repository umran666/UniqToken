# Issue #153: `tiktoken` Canonical Baseline & Modal CPU Runner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a matched, offline 400-piece `tiktoken` baseline and fail-loud compiled-Rust guard to `benchmarks/canonical_benchmark.py`, build a reusable Modal CPU Rust/benchmark runner (`tools/modal_bench.py`), and publish compiled-Rust receipts (`benchmarks/canonical/issue153/`) plus a refreshed `benchmarks/canonical/gate-baseline.json`.

**Architecture:** Train a deterministic 400-piece ByteLevel BPE `tiktoken` model alongside UniqToken, SentencePiece, and Hugging Face `tokenizers` on `corpus.txt` using `TIKTOKEN_PATTERNS["cl100k_base"]` and `BPETrainer`, serialize it as `.tiktoken` ranks + `config.json`, and run `tiktoken.Encoding(..., num_threads=1)` in `run_worker_cell`. Replace the hardcoded native engine string in `check_baseline_availability` with live verification of `uniqtoken_core` and `CustomTokenizer._native_pipeline_kwargs()`, then run the release build and canonical benchmark remotely inside a Modal Linux CPU container (`tools/modal_bench.py`) so no Cargo `target/` artifacts touch the disk-constrained local drive.

**Tech Stack:** Python 3.10–3.12, Rust (`crates/uniqtoken_core`, `maturin`), `tiktoken>=0.7.0`, `sentencepiece`, `tokenizers`, `psutil`, `modal>=1.5.5`, `unittest`.

**Spec:** [Issue #153 & Modal Runner Design Spec](../specs/2026-11-30-issue153-modal-bench-design.md); [Issue #153](https://github.com/umran666/UniqToken/issues/153).

## Global Constraints

- Preserve `benchmarks/canonical/issue105/` historical artifacts unchanged; do not rewrite frozen `#105` receipts or Phase A/B/C artifacts.
- Keep `benchmarks/canonical_gate.py` schema `1.0` contract intact (`enforcement_eligible` remains `false`; `metadata.artifact_hashes.corpus` preserved; `metadata.git_commit` recorded cleanly).
- Enforce `workers=1` (`num_threads=1` on `tiktoken.encode_batch`/`decode_batch`, single Rayon worker).
- Fail loudly in `execute_canonical_benchmark(..., build_mode="release")` if `uniqtoken_core` native pipeline is unavailable or inactive, unless `allow_python_fallback=True` (`--allow-python-fallback`) is explicitly set.
- Never compile large Rust `target/` trees locally when Modal CPU is available; keep local `C:` disk footprint minimal and clean up `.gitattributes` LF rules for `benchmarks/canonical/issue153/**`.

## Review Focus

- Multi-byte UTF-8 input in `multilingual` (`Caf\u00e9 \u0928\u092e\u0938\u094d\u0924\u0947 \u4e16\u754c \ud55c\uad6d\uc5b4 \U0001f469\u200d\U0001f4bb`) must tokenize and round-trip cleanly in the 400-piece `tiktoken.Encoding`, requiring all 256 single-byte ranks `0..255` and strictly ordered merge ancestry (`ranks[left] < ranks[merged]` and `ranks[right] < ranks[merged]`).
- `run_worker_cell` for `tiktoken` must handle both `batch_size == 1` and `batch_size > 1` with `num_threads=1`, and pass `allowed_special="all"` or safe ordinary encoding without `ValueError` on text fixtures.
- `check_baseline_availability` and `execute_canonical_benchmark` must reject missing or fallback-only `uniqtoken_core` when `allow_python_fallback=False` in release mode, while reporting the exact active engine string when compiled vs fallback.
- `benchmarks/canonical/issue105/` receipt schema assertions (`len(records) == 60`, `benchmark_issue == 105`) in `tests/test_canonical_benchmark.py` must continue passing alongside new `#153` tests (80 records = 5 × 4 × 4).
- `tools/modal_bench.py` must ignore `.venv/`, `.git/`, `target/`, `artifacts/`, and caches when staging to Modal, yet propagate the exact local `HEAD` SHA and `git_dirty` state via `UNIQTOKEN_GIT_COMMIT` / `UNIQTOKEN_GIT_DIRTY` so `canonical_gate.py` provenance validation succeeds.

---

### Task 1: Add `tiktoken` Baseline, Dynamic Native-Core Guard & Provenance Env Support in `benchmarks/canonical_benchmark.py`

**Files:**
- Modify: `benchmarks/canonical_benchmark.py:106-237`, `benchmarks/canonical_benchmark.py:337-410`, `benchmarks/canonical_benchmark.py:501-635`, `benchmarks/canonical_benchmark.py:660-715`, `benchmarks/canonical_benchmark.py:771-810`
- Test: `tests/test_canonical_benchmark.py`

**Interfaces:**
- Consumes: `uniqtoken.bpe_trainer.BPETrainer`, `uniqtoken.tiktoken_adapter.TIKTOKEN_PATTERNS`, `uniqtoken.tokenizer.CustomTokenizer._native_pipeline_kwargs`, `tiktoken.Encoding`.
- Produces:
  - `probe_uniqtoken_engine() -> Tuple[bool, str]`
  - `train_tiktoken_artifacts(corpus: List[str], out_dir: Path, vocab_size: int = 400) -> Tuple[Path, Path]` (writes `ranks.tiktoken` and `config.json`)
  - `load_tiktoken_encoding(model_dir: Path) -> Any` (`tiktoken.Encoding`)
  - `check_baseline_availability() -> Dict[str, Dict[str, Any]]` (includes `"tiktoken"` and dynamic `"uniqtoken"` engine info + `"native_active": bool`)
  - `execute_canonical_benchmark(output_dir: Path, warmup: int = 3, repetitions: int = 7, iterations: int = 5, workers: int = 1, build_mode: str = "release", allow_python_fallback: bool = False) -> Tuple[Dict[str, Any], str]`
  - CLI flags on `benchmarks/canonical_benchmark.py`: `--allow-python-fallback` and `--benchmark-issue` (default `153` or integer override)

- [ ] **Step 1: Write failing tests for `tiktoken` artifact training/loading, worker cell execution, native fallback guard, and git provenance env override**

Add tests in `tests/test_canonical_benchmark.py`:
- `test_train_and_load_tiktoken_artifacts_multilingual`: calls `train_tiktoken_artifacts(list(FIXTURES.values()) * 3, tmp_path / "tiktoken_model", vocab_size=400)`, loads via `load_tiktoken_encoding`, asserts `enc.n_vocab == 400`, verifies all 256 byte values `0..255` are ranked `0..255`, and round-trips every fixture in `FIXTURES` (including `multilingual` with combining marks, Devanagari, CJK, Hangul, ZWJ emoji) via `enc.decode(enc.encode(text)) == text`.
- `test_tiktoken_worker_cell_single_and_batch`: runs `run_worker_cell("tiktoken", str(model_dir), warmup=1, repetitions=2, iterations=1)` via subprocess/captured stdout for `batch_size=1` and `batch_size=4`, asserting valid JSON with positive `throughput_mb_s`, `decode_p50_ms`, and `tokens > 0`.
- `test_execute_canonical_benchmark_rejects_python_fallback_in_release`: mocks `probe_uniqtoken_engine` to return `(False, "Python fallback (uniqtoken_core unavailable)")` and asserts `execute_canonical_benchmark(tmp_path, build_mode="release", allow_python_fallback=False)` raises `RuntimeError` mentioning native core fallback.
- `test_git_commit_env_override`: sets `UNIQTOKEN_GIT_COMMIT` / `UNIQTOKEN_GIT_DIRTY` and verifies `get_git_commit()` and `is_git_dirty()` respect them.

- [ ] **Step 2: Run the new tests to confirm they fail**

Run: `C:\Users\shaik\AppData\Local\Programs\Python\Python310\python.exe -m unittest tests.test_canonical_benchmark -v`  
Expected: FAIL with `ImportError` / missing `train_tiktoken_artifacts`, `load_tiktoken_encoding`, `probe_uniqtoken_engine`.

- [ ] **Step 3: Implement `probe_uniqtoken_engine`, git env overrides, and `tiktoken` training/loading/worker support in `benchmarks/canonical_benchmark.py`**

Implement cleanly:
1. `get_git_commit()` & `is_git_dirty()`: check `os.environ.get("UNIQTOKEN_GIT_COMMIT")` and `os.environ.get("UNIQTOKEN_GIT_DIRTY")` first when non-empty, falling back to `git`.
2. `probe_uniqtoken_engine() -> Tuple[bool, str]`: import `uniqtoken_core` and `CustomTokenizer`, check `hasattr(uniqtoken_core, "rust_encode_text_native_batch")` and `CustomTokenizer._native_pipeline_kwargs() is not None`; return `(True, "Rust native core (uniqtoken_core, fused pipeline)")` vs `(False, "Python fallback (uniqtoken_core unavailable or inactive)")`.
3. `check_baseline_availability()`: populate `"uniqtoken"` dynamically with `"engine"` and `"native_active"`, and add `"tiktoken"` (`import tiktoken`, version `getattr(tiktoken, "__version__", "unknown")`, `"engine": "Tiktoken Rust CoreBPE"`).
4. `train_tiktoken_artifacts(corpus, out_dir, vocab_size=400)`:
   - Use `regex.compile(TIKTOKEN_PATTERNS["cl100k_base"])` to split `corpus` into chunks, map each chunk's UTF-8 bytes to latin-1 `chr(b)` strings so every symbol is a single byte `0..255`.
   - Train `BPETrainer(target_vocab_size=None, num_merges=vocab_size - 256 - 3, special_tokens=["<unk>", "<s>", "</s>"], byte_fallback=False)` on those byte-mapped chunks (never passing `target_vocab_size=400` directly, because unseen bytes `0..255` would otherwise allow extra merges past 400 when all 256 byte ranks are inserted!).
   - Emit `ranks.tiktoken` (`base64(bytes)` + rank `0..255` for all 256 single bytes and `256..396` in merge order) and `config.json` (`{"name": "uniqtoken_canonical_400", "pat_str": TIKTOKEN_PATTERNS["cl100k_base"], "special_tokens": {"<unk>": 397, "<s>": 398, "</s>": 399}}`), asserting `enc.n_vocab == vocab_size`.
5. `load_tiktoken_encoding(model_dir)`: read `ranks.tiktoken` + `config.json` and return `tiktoken.Encoding(...)`.
6. Update `train_canonical_artifacts`, `metadata["artifact_hashes"]` (`"tiktoken_ranks"`), `run_worker_cell` (`elif tokenizer_name == "tiktoken":`, enforcing `num_threads=1`), `tokenizers = ["uniqtoken", "tiktoken", "sentencepiece", "tokenizers"]`, `execute_canonical_benchmark(..., allow_python_fallback: bool = False)`, and `main()` (`--allow-python-fallback`). Also note clearly in `REPORT.md` that `tiktoken` encodes directly to integer IDs (`encode_batch`) while the other engines emit token strings on the encode step.

- [ ] **Step 4: Run `tests.test_canonical_benchmark` and `tests.test_canonical_gate` locally**

Run:
`C:\Users\shaik\AppData\Local\Programs\Python\Python310\python.exe -m unittest tests.test_canonical_benchmark tests.test_canonical_gate -v`  
Expected: PASS (all existing `#105`/`#106` tests + new Task 1 tests).

- [ ] **Step 5: Commit Task 1**

```bash
git add benchmarks/canonical_benchmark.py tests/test_canonical_benchmark.py
git commit -m "bench: add matched tiktoken baseline and native-core guard (#153)"
```

---

### Task 2: Update CI Workflow & `.gitattributes` for `#153`

**Files:**
- Modify: `.github/workflows/perf-regression-gate.yml:66-78`
- Modify: `.gitattributes:14-18`

**Interfaces:**
- Consumes: `benchmarks/canonical_benchmark.py` (with `tiktoken` dependency and `benchmarks/canonical/issue153/**` receipt path).
- Produces: CI dependency install including `"tiktoken>=0.7.0"` and LF-preserving `.gitattributes` rule `/benchmarks/canonical/issue153/** -text whitespace=cr-at-eol`.

- [ ] **Step 1: Update `.github/workflows/perf-regression-gate.yml`**

Add `"tiktoken>=0.7.0"` to the `pip install` command in the `performance-gate` job so CI does not fail the fail-loud availability check.

- [ ] **Step 2: Update `.gitattributes`**

Add `/benchmarks/canonical/issue153/** -text whitespace=cr-at-eol` right after `/benchmarks/canonical/issue105/** -text whitespace=cr-at-eol` so Windows checkouts preserve byte-exact SHA-256 hashes of `results.json` and `REPORT.md`.

- [ ] **Step 3: Validate YAML syntax & workflow lint**

Run: `C:\Users\shaik\AppData\Local\Programs\Python\Python310\python.exe -m ruff check benchmarks/canonical_benchmark.py tests/test_canonical_benchmark.py`  
Expected: exit code `0`.

- [ ] **Step 4: Commit Task 2**

```bash
git add .github/workflows/perf-regression-gate.yml .gitattributes
git commit -m "ci: install tiktoken in perf-gate workflow and preserve #153 receipts (#153)"
```

---

### Task 3: Create Reusable Modal CPU Runner (`tools/modal_bench.py`)

**Files:**
- Create: `tools/modal_bench.py`
- Test: `tests/test_modal_bench.py`

**Interfaces:**
- Consumes: `modal` SDK (`1.5.5`), `crates/uniqtoken_core/Cargo.toml`, `benchmarks/canonical_benchmark.py`, `benchmarks/canonical_gate.py`.
- Produces:
  - `should_ignore_path(rel_path: Path) -> bool` (excludes `.venv`, `.git`, `target`, `artifacts`, `build`, `dist`, caches, `.zcode`)
  - `modal.App("uniqtoken-cpu-bench")` with `build_image()` (`debian_slim`, Rust `1.98.0`, `maturin>=1.15,<2.0`, `[bench]` deps + `pytest`)
  - `@app.function(image=image, cpu=2, memory=4096, timeout=900, max_containers=1)` `run_remote_task(mode: str, args_list: list[str], git_commit: str, git_dirty: bool) -> dict[str, Any]` supporting modes `"canonical"`, `"pytest"`, `"cargo-test"` and returning stdout, returncode, and any generated receipt bytes (`results.json`, `REPORT.md`, `manifest.json`)
  - `@app.local_entrypoint()` CLI supporting `--mode canonical|pytest|cargo-test --output benchmarks/canonical/issue153`

- [ ] **Step 1: Write failing unit tests in `tests/test_modal_bench.py`**

Test without touching Modal network:
- `test_should_ignore_path_excludes_heavy_and_local_dirs`: asserts `.git/objects`, `.venv/Lib`, `crates/uniqtoken_core/target/release`, `artifacts/data`, `build/foo`, `.zcode/bar` return `True`, while `crates/uniqtoken_core/src/lib.rs`, `uniqtoken/tokenizer.py`, `benchmarks/canonical_benchmark.py`, `pyproject.toml` return `False`.
- `test_materialize_receipts_writes_exact_bytes`: writes returned `{filename: bytes}` payload into a `TemporaryDirectory` and verifies exact SHA-256 match and atomic write behavior.
- `test_build_remote_command_modes`: checks exact CLI argv construction for `"canonical"`, `"pytest"`, and `"cargo-test"`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `C:\Users\shaik\AppData\Local\Programs\Python\Python310\python.exe -m unittest tests.test_modal_bench -v`  
Expected: FAIL with `ModuleNotFoundError: No module named 'tools.modal_bench'`.

- [ ] **Step 3: Implement `tools/modal_bench.py`**

Key implementation details:
- Keep `import modal` guarded (`try: import modal except ImportError: modal = None`) so offline unit tests for `should_ignore_path`, `build_remote_command`, and `materialize_receipts` run in any interpreter without Modal side effects, while `modal run tools/modal_bench.py ...` executes cleanly under Python 3.10 + `modal 1.5.5`.
- Inside `image`, install `rustup` (`1.98.0`), `maturin`, `pytest`, `psutil`, `numpy`, `sentencepiece`, `tokenizers`, `tiktoken`, `regex`, then `add_local_dir(ROOT, "/opt/uniqtoken", copy=True, ignore=should_ignore_path)`, and build + install release wheel (`maturin build --release --manifest-path crates/uniqtoken_core/Cargo.toml -o /tmp/wheels && pip install --no-deps /tmp/wheels/*.whl && pip install --no-deps -e .`).
- Set `RAYON_NUM_THREADS=1`, `PYTHONHASHSEED=0`, `UNIQTOKEN_GIT_COMMIT=git_commit`, `UNIQTOKEN_GIT_DIRTY=1|0` in the remote subprocess.
- For `mode == "canonical"`, run `python -m benchmarks.canonical_benchmark --output /tmp/canonical_out ...` inside `/opt/uniqtoken`, read `results.json`, `REPORT.md`, `manifest.json` as raw bytes, and return them to local `materialize_receipts(output_dir, payload["files"])`—never touching local `target/` or leaving bloat on `C:`.

- [ ] **Step 4: Run `tests.test_modal_bench`, Ruff, and Mypy locally**

Run:
`C:\Users\shaik\AppData\Local\Programs\Python\Python310\python.exe -m unittest tests.test_modal_bench -v`  
`C:\Users\shaik\AppData\Local\Programs\Python\Python310\python.exe -m ruff check tools/modal_bench.py tests/test_modal_bench.py`  
Expected: PASS, exit code `0`.

- [ ] **Step 5: Commit Task 3**

```bash
git add tools/modal_bench.py tests/test_modal_bench.py
git commit -m "feat(tools): add reusable Modal CPU Rust-build and benchmark runner (#153)"
```

---

### Task 4: Run Compiled-Rust Canonical Benchmark on Modal CPU, Refresh `gate-baseline.json`, and Verify Full Suite

**Files:**
- Create: `benchmarks/canonical/issue153/results.json`
- Create: `benchmarks/canonical/issue153/REPORT.md`
- Create: `benchmarks/canonical/issue153/manifest.json`
- Modify: `benchmarks/canonical/gate-baseline.json`
- Modify: `tests/test_canonical_benchmark.py` (add receipt checks for `benchmarks/canonical/issue153/` alongside `#105`)

**Interfaces:**
- Consumes: `tools/modal_bench.py`, `benchmarks/canonical_benchmark.py`, `benchmarks/canonical_gate.py`.
- Produces: committed compiled-Rust Linux receipt bundle `benchmarks/canonical/issue153/` and active `benchmarks/canonical/gate-baseline.json`.

- [ ] **Step 1: Execute Modal CPU `canonical` run**

Run via Modal CPU:
`C:\Users\shaik\AppData\Local\Programs\Python\Python310\python.exe -m modal run tools/modal_bench.py --mode canonical --output benchmarks/canonical/issue153`  
Expected: Modal builds `uniqtoken_core` in `--release`, passes `run_parity_gate` + native-core check, runs all 80 cells (`uniqtoken`, `tiktoken`, `sentencepiece`, `tokenizers`), and writes `results.json`, `REPORT.md`, and `manifest.json` under `benchmarks/canonical/issue153/`.

- [ ] **Step 2: Verify `results.json` provenance & regenerate `benchmarks/canonical/gate-baseline.json`**

Check `metadata.baselines.uniqtoken.native_active == true`, `metadata.git_dirty == false`, `len(records) == 80`, and regenerate `gate-baseline.json`:
`C:\Users\shaik\AppData\Local\Programs\Python\Python310\python.exe -m benchmarks.canonical_gate --write-baseline --results benchmarks/canonical/issue153/results.json --baseline benchmarks/canonical/gate-baseline.json`  
`C:\Users\shaik\AppData\Local\Programs\Python\Python310\python.exe -m benchmarks.canonical_gate --results benchmarks/canonical/issue153/results.json --baseline benchmarks/canonical/gate-baseline.json --out artifacts/issue153_gate_check.json`  
Expected: `status == "pass"` and `provenance_verified == true`. (Delete `artifacts/issue153_gate_check.json` after verifying so untracked artifacts don't accumulate.)

- [ ] **Step 3: Add receipt verification for `benchmarks/canonical/issue153/` in `tests/test_canonical_benchmark.py`**

Assert `benchmarks/canonical/issue153/{results.json, REPORT.md, manifest.json}` exist, manifest SHA-256 digests match, `baselines["uniqtoken"]["native_active"] is True`, `len(records) == 80`, and all four tokenizers (`uniqtoken`, `tiktoken`, `sentencepiece`, `tokenizers`) are present in `summaries`, while keeping all `#105` tests unchanged.

- [ ] **Step 4: Run full verification locally & on Modal CPU**

Run locally:
`C:\Users\shaik\AppData\Local\Programs\Python\Python310\python.exe -m unittest tests.test_canonical_benchmark tests.test_canonical_gate tests.test_modal_bench -v`  
`C:\Users\shaik\AppData\Local\Programs\Python\Python310\python.exe -m ruff check .`  
`C:\Users\shaik\AppData\Local\Programs\Python\Python310\python.exe -m mypy uniqtoken`  
Run on Modal CPU:
`C:\Users\shaik\AppData\Local\Programs\Python\Python310\python.exe -m modal run tools/modal_bench.py --mode pytest`  
`C:\Users\shaik\AppData\Local\Programs\Python\Python310\python.exe -m modal run tools/modal_bench.py --mode cargo-test`  
Expected: All pass cleanly.

- [ ] **Step 5: Commit receipts & baseline, verify `git status`, and prepare PR**

```bash
git add benchmarks/canonical/issue153 benchmarks/canonical/gate-baseline.json tests/test_canonical_benchmark.py
git commit -m "bench(ci): record compiled-Rust + tiktoken #153 baseline on Modal (#153)"
```
