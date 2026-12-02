# Technical Spec & Test Plan: Issue #154 — Deterministic UTF-8/ASCII Pre-Tokenizer Scanner

- **Issue:** [#154](https://github.com/umran666/UniqToken/issues/154)
- **Date:** 2026-12-02
- **Status:** Implemented & verified on branch `perf/issue154-pretok-scanner`

## 1. Problem Statement & Baseline Evidence

[`benchmarks/profiles/issue95/REPORT.md`](../../../benchmarks/profiles/issue95/REPORT.md) shows that `pretokenization_regex` (`get_full_pretok_regex()` in `crates/uniqtoken_core/src/pipeline.rs`) is the dominant native stage across every measured workload on `main`:

| Workload | Normalized bytes | Regex median (ms) | Encode wall median (ms) | Regex share of encode wall |
| --- | ---: | ---: | ---: | ---: |
| `short_batch` | 2080 | 0.187 | 0.658 | 28.4% |
| `medium_batch` | 40480 | 15.871 | 22.018 | 72.1% |
| `long_batch` | 190240 | 49.587 | 74.449 | 66.6% |
| `multilingual_batch` | 30496 | 18.533 | 24.277 | 76.3% |
| `source_code_batch` | 42080 | 23.193 | 29.846 | 77.7% |

In addition, [`c_abi.rs`](../../../crates/uniqtoken_core/src/c_abi.rs) (`uniqtoken_encode`), [`wasm.rs`](../../../crates/uniqtoken_core/src/wasm.rs) (`Engine::pieces`), and [`rust_tokenizer.rs`](../../../crates/uniqtoken_core/src/rust_tokenizer.rs) (`RustTokenizer`, `rust_diagnostic_batch`) also invoke `get_full_pretok_regex()`.

## 2. Goals, Non-Goals & Mandatory Constraints

### Goals
- Replace the monolithic 13-branch alternating regex (`get_full_pretok_regex()`) in all production paths (`pipeline.rs`, `rust_tokenizer.rs`, `c_abi.rs`, `wasm.rs`) with a shared deterministic UTF-8/ASCII scanner in `crates/uniqtoken_core/src/pretokenizer.rs`.
- Preserve **100% bit-for-bit token, boundary, and offset parity** with both `get_full_pretok_regex()` and Python `RegexPreTokenizer` (for `_native_pretok_parity == true`).
- Deliver measurable end-to-end throughput speedups and large `pretokenization_regex` stage reductions across short, medium, long, multilingual, and source-code workloads, without regressing short inputs.
- Measure exact cold-matcher trigger frequency on all benchmark workloads (`short`, `medium`, `long`, `multilingual`, `source_code`) behind opt-in instrumentation (`#[cfg(any(test, all(feature = "python", feature = "allocation-profile")))]`).

### Non-Goals & Hard Constraints
- Preserve `snap_spans_to_graphemes` `#[cfg(feature = "python")]` feature gating and existing unsnapped span semantics for `c_abi` (`--no-default-features --features c_abi`) and `wasm` (`--no-default-features --features wasm`).
- Keep `get_full_pretok_regex()` strictly under `#[cfg(test)]` as a differential parity oracle (absent from production/release builds).
- Leave legacy `rust_encode_text_batch` (`pre_tokenize_native` / `get_pretok_regex()`, `#[cfg(feature = "python")]`) untouched so public API semantics remain unchanged.
- Do not change normalization, tokenization semantics, public APIs, or offset contracts.
- Keep production cold matchers lazily compiled and reused once via `std::sync::OnceLock<regex::Regex>` (never reconstructed per token or per call), and guarantee $O(n)$ linear worst-case time across adversarial inputs.
- Keep zero test-only code, oracle regexes, or always-on profiling counters in production builds.

---

## 3. Exact Alternation Precedence Contract

The scanner must match left-to-right alternation order from `get_full_pretok_regex()` at every starting byte index `pos`:

1. `special_token`: `<\|[^\s|]+\|>` (no leading `\u{2581}?`)
2. `url`: `https?://[a-zA-Z0-9][-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b(?:[-a-zA-Z0-9()@:%_\+.~#?&/=]*)` (no leading `\u{2581}?`)
3. `email`: `[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+` (no leading `\u{2581}?`)
4. `hashtag`: `\u{2581}?#[\p{L}\p{N}_]+`
5. `mention`: `\u{2581}?@[\p{L}\p{N}_]+`
6. `emoji`: `(?:[\U0001F300-\U0001FAFF]|[\u2600-\u26FF]|[\u2700-\u27BF])(?:[\uFE0E\uFE0F])?(?:[\U0001F3FB-\U0001F3FF])?(?:\u200D(?:[\U0001F300-\U0001FAFF]|[\u2600-\u26FF]|[\u2700-\u27BF])(?:[\uFE0E\uFE0F])?(?:[\U0001F3FB-\U0001F3FF])?)*` (no leading `\u{2581}?`)
7. `cjk`: `\u{2581}?[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]+`
8. `word`: `\u{2581}?[\p{L}\p{Nl}\p{No}]+(?:['’][\p{L}\p{Nl}\p{No}]+)*`
9. `hex_number`: `\u{2581}?0[xX][0-9a-fA-F]+|\u{2581}?0[bB][01]+`
10. `number`: `\u{2581}?\d{1,3}` (`\d` = Unicode `\p{Nd}`)
11. `space_marker`: `\u{2581}+`
12. `whitespace`: `[\s\x1c-\x1f]+`
13. `punctuation`: `\u{2581}?[^\p{L}\p{N}_\s\x1c-\x1f\u{2581}]|\u{2581}?_`

### Critical Proven Invariants from Alternation Order
- **Metaspace (`▁`, `U+2581` = `E2 96 81`):** Because branches 1–3 (`special_token`, `url`, `email`) and 6 (`emoji`) do **not** allow `\u{2581}?`, whenever `bytes[pos..]` starts with `\u{2581}`:
  - Branches 1–3 and 6 never match at `pos` (`"▁https://apple.com"` → `"▁https"`, `":"`, ..., `"▁foo+bar@baz.com"` → `"▁foo"`, `"+bar@baz.com"`, `"▁🚀"` → `"▁"`, `"🚀"`, `"▁<|user|>"` → `"▁"`, `"<|user|>"`).
  - Only `#4` (`▁#...`), `#5` (`▁@...`), `#7` (`▁<cjk>+`), `#8` (`▁<word>`), `#9` (`▁0x`/`▁0b`), `#10` (`▁\d{1,3}`), or `#11` (`▁+`) can match at `pos`. Because `#11` (`▁+`) precedes `#13` (`punctuation`), `\u{2581}` followed by punctuation/underscore/space/extra `\u{2581}` always consumes the maximal `\u{2581}+` run (`"▁▁word"` → `["▁▁", "word"]`, `"▁_"` → `["▁", "_"]`).
- **CJK vs Word Precedence:** `cjk` precedes `word`, and CJK codepoints are `\p{L}`.
  - Starting at CJK (`"中a"` or `"▁中a"`): `#7 cjk` matches `["中"]` / `["▁中"]`, leaving `"a"` for `#8 word`.
  - Starting at non-CJK `\p{L}\p{Nl}\p{No}` (`"a中b"` or `"▁a中"`): `#7 cjk` fails at `'a'`, so `#8 word` consumes `"a中b"` / `"▁a中"` greedily.
- **Unicode Categories:**
  - `\p{Nl}` and `\p{No}` belong to `word` (`"ⅡⅢ①"` → single word).
  - `\d` (`\p{Nd}`) belongs to `number` in 1–3 digit blocks (`"١٢٣٤"` → `["١٢٣", "٤"]`, `"12٣٤"` → `["12٣", "٤"]`).
  - Combining marks (`\p{M}`) are matched singly by `punctuation` in the pre-snap stage (`"a\u{0301}b"` → `["a", "\u{0301}", "b"]`), then fused onto their preceding cluster by `snap_spans_to_graphemes` when the `python` feature is active (`["a\u{0301}", "b"]`).
  - `_` is excluded from `word` and emitted as single punctuation unless inside `email`, `hashtag`, or `mention`.

---

## 4. Scanner Architecture & Linear-Time Design

### Module Layout
- **New module:** `crates/uniqtoken_core/src/pretokenizer.rs` (no `pyo3` dependency; compiled under all feature sets: `python`, `c_abi`, `wasm`, `allocation-profile`).
- **Public-to-crate API:**
  - `pub(crate) fn try_for_each_pretoken_span<E>(text: &str, emit: impl FnMut(usize, usize) -> Result<(), E>) -> Result<(), E>` (short-circuits immediately on callback `Err`)
  - `#[cfg(any(test, feature = "python"))] pub(crate) fn for_each_pretoken_span(text: &str, f: impl FnMut(usize, usize))`
  - `#[cfg(any(test, feature = "python"))] pub(crate) fn scan_pretoken_spans(text: &str) -> Vec<(usize, usize)>`
  - `#[inline] pub(crate) fn is_emoji_candidate_at(bytes: &[u8], pos: usize) -> bool` (bounds-safe slice pattern access via `bytes.get(pos..)`)
  - `#[cfg(any(test, all(feature = "python", feature = "allocation-profile")))]` telemetry struct `ScanTriggerStats` + `count_pretoken_trigger_stats_for` (paired with `#[cfg(test)] scan_pretoken_spans_with_stats` and `#[cfg(all(feature = "python", feature = "allocation-profile"))] rust_pretok_trigger_stats`). Tighter gating than bare `feature = "allocation-profile"` keeps `--no-default-features --features c_abi,allocation-profile` / `wasm,allocation-profile` warning-free under `-D dead-code`.
  - `#[cfg(test)] pub(crate) fn get_full_pretok_regex() -> &'static Regex` relocated here from `pipeline.rs`.

### 4.1 Narrow Unicode-Aware Emoji Trigger (Spec Correction #1)
SentencePiece metaspace `\u{2581}` encodes in UTF-8 as **`E2 96 81`**. A raw `0xE2` check would treat every metaspace as an emoji candidate.

The exact UTF-8 byte encodings of the regex's emoji starter ranges are bijective and gapless:
- `U+2600..=U+27BF` (Misc Symbols + Dingbats) ↔ **`0xE2`, `b1 ∈ 0x98..=0x9E`, `b2 ∈ 0x80..=0xBF`** (`▁` has `b1 = 0x96`, outside `0x98..=0x9E`).
- `U+1F300..=U+1FAFF` ↔ **`0xF0`, `b1 == 0x9F`, `b2 ∈ 0x8C..=0xAB`, `b3 ∈ 0x80..=0xBF`**.

Therefore:
```rust
#[inline]
pub(crate) fn is_emoji_candidate_at(bytes: &[u8], pos: usize) -> bool {
    matches!(
        bytes.get(pos..),
        Some([0xE2, 0x98..=0x9E, _, ..]) | Some([0xF0, 0x9F, 0x8C..=0xAB, _, ..])
    )
}
```
This check runs only when the scanner enters the non-ASCII path at `pos` on `0xE2` or `0xF0`. It achieves **zero false triggers** on `\u{2581}`, smart quotes (`E2 80 xx`), arrows/box drawing (`E2 86..97`), CJK, Indic, Arabic, and Latin-extended characters, and invokes compiled `EMOJI_RE` (`\A...`) only on genuine emoji starters.

### 4.2 Cold Matchers (Compiled & Reused via `OnceLock<Regex>`)
All cold matchers use `\A` anchors so `.find(&text[pos..])` tests **only** at byte offset `pos` and fails immediately on the first mismatch without scanning to EOF:
- `SPECIAL_RE`: `\A<\|[^\s|]+\|>` — invoked only at `pos` when `bytes[pos] == b'<' && bytes.get(pos + 1) == Some(&b'|')`.
- `URL_RE`: `\Ahttps?://[a-zA-Z0-9][-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b(?:[-a-zA-Z0-9()@:%_\+.~#?&/=]*)` — invoked only at `pos` when `bytes[pos] == b'h'` and `bytes.get(pos..)` starts with `b"http://"` or `b"https://"`.
- `EMAIL_DOMAIN_RE`: `\A@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+` — invoked at `at_pos` after `EMAIL_LOCAL` bytes `[a-zA-Z0-9_.+-]+` reach `at_pos`.
- `EMOJI_RE`: `\A(?:[\U0001F300-\U0001FAFF]|[\u2600-\u26FF]|[\u2700-\u27BF])(?:[\uFE0E\uFE0F])?(?:[\U0001F3FB-\U0001F3FF])?(?:\u200D(?:[\U0001F300-\U0001FAFF]|[\u2600-\u26FF]|[\u2700-\u27BF])(?:[\uFE0E\uFE0F])?(?:[\U0001F3FB-\U0001F3FF])?)*` — invoked only when `is_emoji_candidate_at(bytes, pos)` is `true`.

Because each `OnceLock<Regex>` compiles lazily on first real candidate trigger and is reused process-wide, typical inputs containing no `<|`, `http://`/`https://`, `@`, or emoji never compile unused DFAs and never allocate per token.

### 4.3 Precedence & Linear-Time Email/URL Candidate Tracking (Spec Correction #2)
Before the main loop, initialize `next_at: Option<usize> = text.find('@')` (`memchr`-accelerated byte check) and `email_fail_until: usize = 0`:
- When `next_at` is `None` (no `'@'` in string), email lookup is bypassed in $O(1)$ everywhere.
- At any `pos`:
  1. **Special token (`<|`)**: if `bytes[pos] == b'<' && bytes.get(pos + 1) == Some(&b'|')`, run `SPECIAL_RE.find(&text[pos..])`.
  2. **URL at actual start (`h`)**: before committing any `word` or `email` starting at `pos`, if `bytes[pos] == b'h' && (text[pos..].starts_with("http://") || text[pos..].starts_with("https://"))`, run `URL_RE.find(&text[pos..])`. Matching begins at `'h'`, never at `://`. If `URL_RE` fails (e.g. missing/invalid TLD), execution falls through cleanly to email/word at `'h'`. Because `URL_RE` host syntax excludes `'/'`, any failed host scan stops before any later `http://`, guaranteeing $O(n)$ total failed URL work across the string.
  3. **Email deferred candidate check before word/number/punct commit**: while `next_at` is `Some(at)` with `at <= pos`, advance `next_at = find_byte_from(bytes, b'@', pos + 1)` (Wait: if `pos == at`, `@` itself cannot start `email` since `[a-zA-Z0-9_.+-]+` is non-empty, so searching `pos + 1` avoids checking `'@'`). Then if `next_at` is `Some(at)` (`at > pos`) and `pos >= email_fail_until` and `is_email_local_byte(bytes[pos])`:
     - Advance `k` from `pos` while `k < at && is_email_local_byte(bytes[k])`.
     - If `k < at` (a non-`EMAIL_LOCAL` byte blocks reaching `at`), no index in `pos..=k` can start an email; set `email_fail_until = k + 1` and fall through.
     - If `k == at`: `text[pos..at]` is 100% `[a-zA-Z0-9_.+-]+`. Run `EMAIL_DOMAIN_RE.find(&text[at..])`.
       - On match `(0..dlen)` → emit `(pos, at + dlen)`, advance `pos = at + dlen`, before any partial word (`"foo+bar@baz.com"` → one token).
       - On miss (e.g. `"a+b@nodot+c@ok.com"`) → no email can end at `at`; set `email_fail_until = at + 1` and advance `next_at = find_byte_from(bytes, b'@', at + 1)`.

**Linear $O(n)$ proof:**
- Each byte `k` is visited at most once by `EMAIL_LOCAL` forward scanning because both failure paths (`k < at` and invalid domain at `at`) advance `email_fail_until` strictly past `k`/`at`.
- `EMAIL_DOMAIN_RE` runs at most once per distinct `'@'` in the input.
- `SPECIAL_RE` stops at the first `\s` or `'|'`, visiting each byte before `'|'` at most twice.
- `URL_RE` stops at `{1,256}` host bound or `'/'`, never overlapping the next `"http://"`.
- Every hot-path loop (`word`, `cjk`, `hex_number`, `number`, `space_marker`, `whitespace`, `punctuation`) strictly advances `pos` by `>= 1` byte without backtracking.

### 4.4 Common Path Scanning & Caller Integration
- **ASCII lookup table (`[u8; 128]`)** classifies `[A-Za-z]`, `[0-9]`, `_`, `'`, `[a-zA-Z0-9_.+-]`, hex/bin digits, whitespace/FS (`\s\x1c-\x1f`), and punctuation in $O(1)$.
- **Mixed ASCII → non-ASCII continuation:**
  - If an ASCII `[A-Za-z]+` word stops at `b >= 0x80` (`"a中b"`, `"café"`), continuation hands off seamlessly to the Unicode `\p{L}\p{Nl}\p{No}` loop.
  - Contraction `' '` (`0x27`) or `'’'` (`E2 80 99`) continues only when immediately followed by `\p{L}\p{Nl}\p{No}`.
  - ASCII digits up to 3 consume additional Unicode `\p{Nd}` up to 3 total digits (`"12٣"`).
- **Caller updates:**
  - `pipeline.rs`: `rust_pre_tokenize`, `encode_text_native_segments`, `encode_text_native_ids_inner`, `profile_text_native` switch from `get_full_pretok_regex()` to `pretokenizer::{scan_pretoken_spans, for_each_snapped_pretoken}`. `snap_spans_to_graphemes` stays `#[cfg(feature = "python")]`.
  - `rust_tokenizer.rs`: `encode`, `encode_batch`, `encode_ids`, `encode_ids_batch` switch from `get_full_pretok_regex()` to `pipeline::for_each_snapped_pretoken` (same UAX #29 snapping); `rust_diagnostic_batch` switches `re.find_iter(&norm)` to `pretokenizer::scan_pretoken_spans(&norm)`.
  - `c_abi.rs`: `uniqtoken_encode` switches `get_full_pretok_regex().find_iter(&normalized)` to `pretokenizer::try_for_each_pretoken_span(&normalized, ...)` via `encode_normalized_chunks` (unsnapped, short-circuiting immediately on decode error while preserving exact C ABI span semantics).
  - `wasm.rs`: `Engine::pieces` switches `get_full_pretok_regex().find_iter(&normalized)` to `pretokenizer::try_for_each_pretoken_span(&normalized, ...)` via `pieces_with` (unsnapped, short-circuiting immediately on decode error while preserving exact WASM span semantics).

---

## 5. Verification & Test Plan (7 Mandatory Gates)

All Rust/release builds and heavy test/benchmark runs execute on Modal Linux CPU (`tools/modal_bench.py`) to avoid local `C:` disk growth.

1. **Differential parity tests (tokens, boundaries, offsets):**
   - Rust unit tests comparing `scan_pretoken_spans(s)` directly against `get_full_pretok_regex().find_iter(s)` and `try_for_each_pretoken_span` short-circuiting on callback error (`pretokenizer.rs`, `c_abi.rs`, `wasm.rs`).
   - Python tests (`tests/test_native_pipeline.py`, `tests/test_rust_parity.py`, `tests/test_unicode_graphemes.py`) unchanged and passing, plus `TestIssue154ScannerParity` comparing fused native execution against an independent pure-Python `_PurePythonOracle` (bypassing `rust_pre_tokenize`, `rust_normalize*`, and `rust_viterbi*`) across token strings, normalized boundaries, and offsets.
2. **Unicode-category exhaustive & targeted tests:**
   - Exhaustive Rust test sweeping **all 1,114,112 Unicode scalar values (`\u{0}`..=char::MAX`)** against `get_full_pretok_regex()` across 8 context templates (`"\u{2581}{c}"`, `" {c}"`, `"#{c}"`, `"@{c}"`, `"a{c}b"`, `"a'{c}"`, `"12{c}"`, `"{c}"`) to prove exact parity on `Nl`, `No`, `Nd`, CJK, Indic, combining marks (`Mn`/`Mc`/`Me`), `\u{200D}`, and whitespace/control separators (`\s`, `\x1c-\x1f`).
   - Grapheme-snapping parity tests on Devanagari (`क्` virama, `नमस्ते`), Telugu (`శ్రీశైలం`), Tamil, Bengali, Thai, Khmer, Regional Indicator flags, and ZWJ sequences.
3. **Targeted regression tests:**
   - Repeated `\u{2581}` (`"▁"`, `"▁▁word"`, `"▁▁#tag"`, `"▁."`, `"▁_"`, `"▁<|user|>"`, `"▁🚀"`, `"▁0x1A"`, `"▁0b2"`, `"▁0xG"`, `"▁1234"`).
   - Email mid-stream precedence (`"foo+bar@baz.com"`, `"▁foo+bar@baz.com"`, `"_a@b.com"`, `"+@b.com"`, `"123@b.com"`, `"a+b@nodot+c@ok.com"`, `"dev@apple.com@other.com"`).
   - URL start & precedence (`"https://apple.com"`, `"https://ab.com/x?y=1#z"`, `"https://a.com/x?y=1#z"`, `"▁https://apple.com"`, `"ahttp://ab.com"`, `"(https://apple.com)"`, `"http://user@foo.com"`).
   - Special tokens (`"<|endoftext|>"`, `"<|>"`, `"a<|b"`, `"<|unclosed"`, `"<|a\x1cb|>"`), emoji + skin tones + variation selectors + ZWJ sequences (`"👩‍💻"`, `"👨‍👩‍👧‍👦"`, `"👍🏽"`, `"✌🏻"`, `"☀\u{fe0f}"`).
   - Bounds safety (`is_emoji_candidate_at` at `pos == bytes.len()`, `pos > bytes.len()`, truncated prefixes) and linear-time adversarial stress tests (`"a+".repeat(20_000) + "@nodot"`, `"http://".repeat(5_000)`, `"<|".repeat(5_000)`).
4. **Differential fuzzing against the regex oracle:**
   - Deterministic multi-seed PRNG differential fuzz test in `crates/uniqtoken_core/src/pretokenizer.rs` generating 2,500 adversarial UTF-8 strings (biasing `▁`, `@`, `+`, `-`, `.`, `_`, `0x`, `0b`, digits, `http://`, `<|`, `|>`, `'`, `’`, CJK, Indic + combining marks, `\u{200D}`, emoji, `\x1c-\x1f`, `\r\n`, random valid scalar values) asserting `scan_pretoken_spans(s) == oracle_spans(s)`.
   - Python Hypothesis suite (`tests/fuzz/test_hypothesis_tokenizer.py`) + existing `TestNativePipelineParity::test_fuzz_parity`.
5. **All feature configurations & targets:**
   - `cargo check --manifest-path crates/uniqtoken_core/Cargo.toml --all-targets`
   - `cargo clippy --manifest-path crates/uniqtoken_core/Cargo.toml --all-targets -- -D warnings`
   - `cargo test --manifest-path crates/uniqtoken_core/Cargo.toml --all-targets` (default: `python,c_abi`)
   - `cargo clippy / test` with `--features allocation-profile`
   - `cargo clippy / test` with `--no-default-features --features c_abi` (+ C++ `uniqtoken_llama.cpp` ASan/UBSan test)
   - `cargo clippy / test` with `--no-default-features --features wasm` **plus real `wasm32-unknown-unknown` cross-compilation** (`cargo check/clippy/build --release --target wasm32-unknown-unknown --no-default-features --features wasm`).
   - Full Python parity/ruff/mypy suite (and explicit documentation of any tests requiring uninstalled container dependencies).
6. **Before/after benchmarks & trigger frequency measurements (same Modal Linux CPU hardware):**
   - Preserve `benchmarks/profiles/issue95/` and `benchmarks/canonical/` completely untouched; store new evidence under **`benchmarks/profiles/issue154/`** (`REPORT.md`, `results.json`, `python_callstack.txt`, `manifest.json`, plus baseline-vs-after & trigger summary).
   - Measure trigger frequencies via `ScanTriggerStats` (`--features allocation-profile`) across all workloads, confirming **0 false emoji triggers from `\u{2581}`** and near-zero cold-matcher calls on `short`, `medium`, `long`, and `source_code`.
7. **Build hygiene & leak confirmation:**
   - Verify `PRETOK_FULL_REGEX` / `get_full_pretok_regex` has zero references in non-test builds and confirm symbol/artifact inspection shows neither `PRETOK_FULL_REGEX` nor `ScanTriggerStats`/`rust_pretok_trigger_stats` in release `python`, `c_abi`, or `wasm` builds.
