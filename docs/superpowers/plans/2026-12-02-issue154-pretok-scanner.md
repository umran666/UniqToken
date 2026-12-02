# Issue #154: Deterministic UTF-8/ASCII Pre-Tokenizer Scanner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Note: **Do NOT commit until full validation evidence and diff are reviewed by the user.**

**Goal:** Replace the monolithic alternating regex (`get_full_pretok_regex()`) across `pipeline.rs`, `rust_tokenizer.rs`, `c_abi.rs`, and `wasm.rs` with a shared deterministic UTF-8/ASCII scanner (`crates/uniqtoken_core/src/pretokenizer.rs`) that guarantees exact regex/Python parity, linear $O(n)$ execution, zero false emoji triggers on `\u{2581}`, and strict test/profile feature isolation.

**Architecture:** Implement `for_each_pretoken_span` and `scan_pretoken_spans` in a pure-Rust `pretokenizer.rs` module using an ASCII byte-class LUT, Unicode `GeneralCategory` / CJK scalar loops for non-ASCII, deferred linear-time `$O(n)` email/URL candidate cursors (`next_at`, `email_fail_until`), narrow UTF-8 emoji candidate matching (`0xE2 98..9E` and `0xF0 9F 8C..AB`), and lazily initialized `\A`-anchored `OnceLock<Regex>` cold matchers. Keep `get_full_pretok_regex()` strictly under `#[cfg(test)]` as an oracle, `snap_spans_to_graphemes` strictly under `#[cfg(feature = "python")]`, and `ScanTriggerStats` strictly under `#[cfg(any(test, all(feature = "python", feature = "allocation-profile")))]`.

**Tech Stack:** Rust (`crates/uniqtoken_core`, `regex = "1.10"`, `unicode-general-category = "1.1"`, `unicode-segmentation = "1.12"`), PyO3 (`0.29`), Python 3.10–3.12 (`pytest`, `unittest`, `hypothesis`, `maturin`), Modal CPU (`tools/modal_bench.py`).

**Spec:** [Technical Spec & Test Plan](../specs/2026-12-02-issue154-pretok-scanner-design.md); [Issue #154](https://github.com/umran666/UniqToken/issues/154).

## Global Constraints

- Preserve `snap_spans_to_graphemes` `#[cfg(feature = "python")]` feature gating and existing unsnapped span semantics for `c_abi` and `wasm`.
- Keep `get_full_pretok_regex()` strictly under `#[cfg(test)]` as a differential parity oracle; remove all production callers.
- Preserve `pre_tokenize_native` / `get_pretok_regex()` (`rust_encode_text_batch`) behavior, normalization, tokenization semantics, public APIs, and offset contracts unchanged.
- Do not weaken or rewrite existing parity tests (`tests/test_native_pipeline.py`, `tests/test_rust_parity.py`, `tests/test_unicode_graphemes.py`, `tests/fuzz/test_hypothesis_tokenizer.py`) to make the scanner pass.
- Keep production cold matchers lazily compiled and reused once via `OnceLock<Regex>`; enforce strict $O(n)$ worst-case execution without backtracking.
- Keep zero test-only code, oracle regexes, or always-on profiling counters in production builds (`default`, `c_abi`, `wasm`).
- Run heavy Cargo/Maturin/benchmark workloads on Modal Linux CPU (`tools/modal_bench.py` / ephemeral Modal runner) to keep local `C:` free of `target/` bloat.
- Do NOT commit until full validation evidence and diff are reviewed by the user.

## Review Focus

- Leading sentencepiece marker `\u{2581}` (`E2 96 81`) preceding cold tokens (`"▁https://apple.com"`, `"▁foo+bar@baz.com"`, `"▁dev@apple.com"`, `"▁🚀"`, `"▁<|user|>"`) must never jump over `\u{2581}` to trigger `url`/`email`/`emoji`/`special_token` prematurely, and must emit exact regex-order splits (`["▁https", ...]`, `["▁foo", "+bar@baz.com"]`, `["▁", "🚀"]`).
- Email mid-stream precedence (`"foo+bar@baz.com"`, `"123@b.com"`, `"_a@b.com"`, `"+@b.com"`) and failed `@nodot` backoff (`"a+b@nodot+c@ok.com"`) must avoid $O(n^2)$ rescanning via monotonic `email_fail_until` and `next_at` tracking.
- CJK vs non-CJK word continuation (`"a中b"` → `["a中b"]` vs `"中a"` → `["中", "a"]` vs `"▁a中"` vs `"▁中a"`) and mixed ASCII/non-ASCII numbers/words (`"12٣٤"` → `["12٣", "٤"]`, `"ⅡⅢ①"` → `["ⅡⅢ①"]`) must match the regex oracle on every Unicode scalar value.
- All `\A`-anchored cold matchers (`SPECIAL_RE`, `URL_RE`, `EMAIL_DOMAIN_RE`, `EMOJI_RE`) must fail in $O(1)$ / bounded steps on non-matching tails without scanning to EOF.
- `c_abi` (`--no-default-features --features c_abi`) and `wasm` (`--no-default-features --features wasm`) must compile cleanly with zero `pyo3`/`PRETOK_FULL_REGEX`/`ScanTriggerStats` leakage.

---

### Task 1: Capture Pre-Change Baseline on Modal Hardware

**Files:**
- Read-only baseline run (no repository edits; store scratch Modal runner in artifact `scratch/` if needed for `profile_hot_paths`).

**Interfaces:**
- Produces: baseline throughput and `pretokenization_regex` stage median timings (`profile_hot_paths`) + `canonical_benchmark` numbers on current `main` (`863eedf`) on the exact same Modal Linux CPU container class used for post-change validation.

- [ ] **Step 1: Run baseline `profile_hot_paths` and `canonical_benchmark` on `main` via Modal**

Run `tools/modal_bench.py --mode pytest` / Modal `profile_hot_paths` on `main` (`863eedf`) to record exact baseline numbers (throughput, encode/decode wall ms, `pretokenization_regex` stage ms) for comparison against `#154` on identical hardware.

---

### Task 2: TDD Core Deterministic Scanner & Oracle Suite in `crates/uniqtoken_core/src/pretokenizer.rs`

**Files:**
- Create: `crates/uniqtoken_core/src/pretokenizer.rs`
- Modify: `crates/uniqtoken_core/src/lib.rs` (declare `pub(crate) mod pretokenizer;`)
- Modify: `crates/uniqtoken_core/src/pipeline.rs` (temporarily keep wiring cleanly until Task 3, move `PRETOK_FULL_REGEX`/`get_full_pretok_regex()` under `#[cfg(test)]` once wired)

**Interfaces:**
- Produces:
  - `pub(crate) fn for_each_pretoken_span(text: &str, f: impl FnMut(usize, usize))`
  - `pub(crate) fn scan_pretoken_spans(text: &str) -> Vec<(usize, usize)>`
  - `pub(crate) fn is_emoji_candidate_at(bytes: &[u8], pos: usize) -> bool`
  - `#[cfg(any(test, all(feature = "python", feature = "allocation-profile")))] pub struct ScanTriggerStats { ... }` (stricter cfg avoids `-D dead-code` in `--no-default-features --features c_abi,allocation-profile`)
  - `#[cfg(any(test, all(feature = "python", feature = "allocation-profile")))] pub(crate) fn count_pretoken_trigger_stats_for(text: &str, stats: &mut ScanTriggerStats)`
  - `#[cfg(test)] pub(crate) fn scan_pretoken_spans_with_stats(text: &str) -> (Vec<(usize, usize)>, ScanTriggerStats)`
  - `#[cfg(test)] pub(crate) fn get_full_pretok_regex() -> &'static Regex`

- [ ] **Step 1: Write failing Rust unit & exhaustive Unicode / regression / fuzz tests in `pretokenizer.rs`**

Include `#[cfg(test)] mod tests` testing:
1. `test_emoji_candidate_excludes_metaspace_and_triggers_only_emoji`: asserts `is_emoji_candidate_at` is `false` on `"\u{2581}"`, `"▁word"`, `"\u{2019}"`, `"→"`, CJK, Indic, Latin, and `true` strictly on `U+2600..=U+27BF` and `U+1F300..=U+1FAFF`.
2. `test_differential_parity_regression_cases`: asserts `scan_pretoken_spans(s) == oracle_spans(s)` on repeated `▁` (`"▁"`, `"▁▁word"`, `"▁▁#tag"`, `"▁."`, `"▁_"`, `"▁<|user|>"`, `"▁🚀"`, `"▁0x1A"`, `"▁0b2"`, `"▁0xG"`, `"▁1234"`), email mid-stream (`"foo+bar@baz.com"`, `"▁foo+bar@baz.com"`, `"_a@b.com"`, `"+@b.com"`, `"123@b.com"`, `"a+b@nodot+c@ok.com"`, `"dev@apple.com@other.com"`), URL precedence (`"https://apple.com"`, `"https://ab.com/x?y=1#z"`, `"https://a.com/x?y=1#z"`, `"▁https://apple.com"`, `"ahttp://ab.com"`, `"(https://apple.com)"`, `"http://foo@bar.com"`), special tokens (`"<|endoftext|>"`, `"<|>"`, `"a<|b"`, `"<|unclosed"`, `"<|a\x1cb|>"`), emoji/ZWJ (`"👩‍💻"`, `"👨‍👩‍👧‍👦"`, `"👍🏽"`, `"✌🏻"`, `"☀\u{fe0f}"`), CJK/word precedence (`"a中b"`, `"中a"`, `"▁a中"`, `"▁中a"`, `"中'a"`, `"a中'b"`), contractions (`"foo'bar"`, `"foo’bar"`, `"foo'"`, `"foo''bar"`), and mixed digits (`"12٣٤"`).
3. `test_exhaustive_all_unicode_scalar_parity`: iterates every valid Unicode scalar value `'\\u{0}'..=char::MAX` and compares `scan_pretoken_spans` vs `get_full_pretok_regex()` across context templates (`c`, `▁c`, `#c`, `@c`, `acb`, `a'c`, `12c`).
4. `test_differential_fuzz_against_regex_oracle`: multi-seed deterministic PRNG generating 2,500 adversarial UTF-8 strings biasing metaspace, `@`, `+`, `.`, `_`, `0x`, `0b`, `http://`, `https://`, `<|`, `|>`, CJK, Indic + combining marks, `\u{200D}`, emoji, whitespace/control `\x1c-\x1f`, verifying exact span equality against `get_full_pretok_regex()`.
5. `test_linear_time_adversarial_inputs_and_zero_false_emoji_stats`: verifies `"a+".repeat(10_000) + "@nodot"`, `"http://".repeat(5_000)`, `"<|".repeat(5_000)`, and `"\u{2581}Tokenizer ".repeat(1_000)` match oracle and record `emoji_candidates == 0` when no emoji codepoints exist.

- [ ] **Step 2: Run Modal `cargo-test` to confirm compilation/tests fail cleanly (Red)**

Run `python -m modal run tools/modal_bench.py --mode cargo-test` (after wiring `mod pretokenizer;` with minimal `unimplemented!()` stubs). Verify failure before implementing.

- [ ] **Step 3: Implement `crates/uniqtoken_core/src/pretokenizer.rs`**

Implement:
- `ScanObserver` trait (`NoopObserver` zero-sized no-op for production; `#[cfg(any(test, feature = "allocation-profile"))] CountingObserver` for diagnostics).
- Static 128-entry ASCII lookup table + Unicode helpers (`is_word_char`, `is_alnum_or_underscore`, `is_decimal_digit`, `is_cjk_char`, `is_whitespace_or_fs`).
- `OnceLock<Regex>` `\A`-anchored cold matchers (`SPECIAL_RE`, `URL_RE`, `EMAIL_DOMAIN_RE`, `EMOJI_RE`).
- `for_each_pretoken_span_observed` implementing exact alternation precedence #1..#13 with `next_at` / `email_fail_until` $O(n)$ tracking, `url` starting strictly at `h`, and `is_emoji_candidate_at`.

- [ ] **Step 4: Run Modal `cargo-test` on `pretokenizer::tests` to confirm Pass (Green)**

Run `python -m modal run tools/modal_bench.py --mode cargo-test --extra "pretokenizer"` and verify all unit, exhaustive 1,114,112-codepoint, regression, and 2,500-case differential fuzz tests pass.

---

### Task 3: Wire All Production Callers & Feature-Gate Oracle / Diagnostics

**Files:**
- Modify: `crates/uniqtoken_core/src/pipeline.rs` (`PRETOK_FULL_REGEX` / `get_full_pretok_regex` removed from production and moved under `#[cfg(test)]`; `snapped_pretokens` & zero-alloc `for_each_snapped_pretoken` use `pretokenizer::scan_pretoken_spans`; `profile_text_native` stage `ns[2]` times `pretokenizer::scan_pretoken_spans(&normalized)`; expose `rust_pretok_trigger_stats` strictly under `#[cfg(all(feature = "python", feature = "allocation-profile"))]`).
- Modify: `crates/uniqtoken_core/src/lib.rs` (register `rust_pretok_trigger_stats` strictly under `#[cfg(all(feature = "python", feature = "allocation-profile"))]`).
- Modify: `crates/uniqtoken_core/src/rust_tokenizer.rs` (switch `encode`, `encode_batch`, `encode_ids`, `encode_ids_batch`, `rust_diagnostic_batch` to `pipeline` / `pretokenizer` without `get_full_pretok_regex()`).
- Modify: `crates/uniqtoken_core/src/c_abi.rs` (switch `uniqtoken_encode` to `pretokenizer::try_for_each_pretoken_span` via `encode_normalized_chunks`, keeping unsnapped spans and short-circuiting on error; add `#[cfg(test)]` short-circuit test).
- Modify: `crates/uniqtoken_core/src/wasm.rs` (switch `Engine::pieces` to `pretokenizer::try_for_each_pretoken_span` via `pieces_with`, keeping unsnapped spans and short-circuiting on error; add unit tests for URL/email/repeated `\u{2581}`/`\u{200D}` emoji and short-circuit).
- Modify: `crates/uniqtoken_core/tests/c_abi_test.rs` (add C ABI tests covering email precedence, URLs, repeated `\u{2581}`, CJK/Indic, emoji).

**Interfaces:**
- Consumes: `crate::pretokenizer::{for_each_pretoken_span, scan_pretoken_spans}`.
- Produces: production `pipeline.rs`, `rust_tokenizer.rs`, `c_abi.rs`, `wasm.rs` with zero calls to `get_full_pretok_regex()`.

- [ ] **Step 1: Add failing C ABI and WASM scanner regression tests**

Add C ABI tests (`crates/uniqtoken_core/tests/c_abi_test.rs`) and WASM unit tests (`crates/uniqtoken_core/src/wasm.rs`) covering email mid-stream precedence (`"foo+bar@baz.com"`), URLs, special tokens (`"<|endoftext|>"`), repeated `▁`, Indic/CJK, and emoji sequences.

- [ ] **Step 2: Wire `pipeline.rs`, `rust_tokenizer.rs`, `c_abi.rs`, `wasm.rs`, and `lib.rs` and gate `get_full_pretok_regex()` to `#[cfg(test)]`**

Remove production `PRETOK_FULL_REGEX` / `get_full_pretok_regex()` from `pipeline.rs`, keeping `get_full_pretok_regex()` under `#[cfg(test)]` in `pretokenizer.rs` (or `pub(crate) #[cfg(test)]`). Keep `snap_spans_to_graphemes` gated to `#[cfg(feature = "python")]`. Keep `rust_pretok_trigger_stats` strictly gated under `#[cfg(all(feature = "python", feature = "allocation-profile"))]`.

- [ ] **Step 3: Verify Rust build, clippy, and unit/integration tests across ALL feature configurations on Modal**

Run on Modal CPU:
- `cargo check --manifest-path crates/uniqtoken_core/Cargo.toml --all-targets`
- `cargo clippy --manifest-path crates/uniqtoken_core/Cargo.toml --all-targets -- -D warnings`
- `cargo test --manifest-path crates/uniqtoken_core/Cargo.toml --all-targets`
- `cargo clippy / test ... --features allocation-profile`
- `cargo check / test ... --no-default-features --features c_abi` (+ build & run `examples/llamacpp_adapter/uniqtoken_llama.cpp` if `g++` present or check C ABI release build)
- `cargo check / test ... --no-default-features --features wasm`

---

### Task 4: Python Differential Parity, Unicode, Fuzz & Build-Hygiene Verification

**Files:**
- Modify: `tests/test_native_pipeline.py` (append targeted parity tests without modifying existing assertions: repeated `▁`, `foo+bar@baz.com`, URLs, `▁https://...`, `▁foo+bar@baz.com`, `\p{Nl}`/`\p{No}`/`\p{Nd}`, CJK vs `\p{L}`, combining marks, ZWJ sequences).

- [ ] **Step 1: Append additive parity & Unicode-category tests to `tests/test_native_pipeline.py`**

Add additive tests asserting `CustomTokenizer` native vs Python-disabled parity AND `uniqtoken_core.rust_pre_tokenize` vs `RegexPreTokenizer().pre_tokenize` parity on every tricky edge class in Section 5 of the spec (zero modification to existing tests!).

- [ ] **Step 2: Run full Python test suite, Hypothesis fuzz suite, Ruff, Mypy, and symbol leak verification on Modal**

Run on Modal:
- `python -m pytest` (or `python -m unittest discover -s tests -p "test_*.py" -v`) covering `test_native_pipeline.py`, `test_rust_parity.py`, `test_unicode_graphemes.py`, `test_number_tokenization.py`, `test_hypothesis_tokenizer.py` (plus `HYPOTHESIS_PROFILE=ci`!)
- Build release wheel + inspect `uniqtoken_core` attributes & symbols (`nm -D` / Python `hasattr` confirming no `rust_pretok_trigger_stats`, no `rust_allocation_profile_*`, and no `PRETOK_FULL_REGEX` symbol in default release `.so`, `libc_abi`, or `wasm` artifacts).
- Run `ruff check .`, `ruff format --check .`, `mypy uniqtoken`.

---

### Task 5: Before/After Benchmarks & Trigger Frequency Measurement on Modal

**Files:**
- Collect reproducible Modal receipts & tables (ask user before refreshing committed benchmark artifacts or committing).

- [ ] **Step 1: Run `--features allocation-profile` trigger-frequency check on Modal across all fixtures**

Record `ScanTriggerStats` (`tokens_emitted`, `special_candidates`, `url_candidates`, `email_candidates`, `email_domain_checks`, `emoji_candidates`, `emoji_matched`, `ascii_fast_tokens`) on normalized inputs for `short`, `medium`, `long`, `multilingual`, and `source_code` (single & batch), proving `emoji_candidates == 0` on `short`, `medium`, `long`, `source_code`, and `emoji_candidates == emoji_matched` (zero `\u{2581}` triggers) on `multilingual`.

- [ ] **Step 2: Run post-change `profile_hot_paths` & `canonical_benchmark` on Modal (same container config as Task 1 baseline)**

Collect exact Before vs After comparison tables for:
- `short`, `medium`, `long`, `multilingual`, `source_code` (`pretokenization_regex` ms, `encode` wall ms, MB/s, tokens/s)
- `canonical_benchmark` geomean & per-workload comparison vs `tiktoken` / `sentencepiece` / `tokenizers`.

- [ ] **Step 3: Present complete validation report & diff summary to user for review before committing**

Do NOT commit until user reviews the 7 verification items and approves.

---

## Self-Review

- **Spec coverage:** Section 3 precedence (1–13) → Task 2; Correction 1 (narrow UTF-8 emoji trigger excluding `▁`) → Task 2 + Task 5 trigger counts; Correction 2 (email/URL precedence from actual start + linear `$O(n)` tracking) → Task 2 + Task 3 + Task 4; All 4 callers (`pipeline.rs`, `rust_tokenizer.rs`, `c_abi.rs`, `wasm.rs`) + `#[cfg(feature = "python")]` / `#[cfg(test)]` / `#[cfg(feature = "allocation-profile")]` isolation → Task 3; All 7 merge gates → Tasks 1–5.
- **No weakening of existing tests:** Existing tests untouched; only additive assertions in `tests/test_native_pipeline.py`, `crates/uniqtoken_core/src/pretokenizer.rs`, `crates/uniqtoken_core/src/wasm.rs`, and `crates/uniqtoken_core/tests/c_abi_test.rs`.
- **Execution hygiene:** Heavy Cargo/Maturin/benchmarks run on Modal Linux CPU; zero local `target/` bloat; zero commits before user review.
