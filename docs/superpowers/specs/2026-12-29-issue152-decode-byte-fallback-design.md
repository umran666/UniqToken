# Issue #152 — Lenient UTF-8 Byte-Fallback Decoding Design

**Status:** Approved (Option A)
**Base commit:** `c59fa29` (`origin/main`)
**Branch / Worktree:** `fix/issue152-decode-byte-fallback` (`c:\Users\shaik\Research\Tokenizer-issue152`)

## Intent & Problem

When a token sequence ends partway through a multi-byte UTF-8 character encoded as `<0xNN>` byte-fallback tokens (or contains an invalid byte sequence), `CustomTokenizer.decode(ids, strict=False)` raises `UnicodeDecodeError`. Today `strict` only gates unknown token IDs, while `ByteFallbackEngine.decode_tokens()` always calls `byte_buffer.decode("utf-8")` strictly.

## Goals, Non-Goals & Anti-Goals

- **Goals:**
  - Make `strict=False` on `BPEModel.decode()`, `UnigramModel.decode()`, and `CustomTokenizer.decode()` replace truncated or malformed UTF-8 byte-fallback sequences with `"\ufffd"` (`errors="replace"`).
  - Keep `strict=True` raising `UnicodeDecodeError` on truncated or malformed UTF-8 byte-fallback sequences.
  - Preserve default strictness (`strict=True`) on `ByteFallbackEngine.decode_tokens()` and `CustomTokenizer.decode_tokens()`.
- **Non-goals:**
  - Changing unknown-ID behavior between `BPEModel.decode(strict=False)` (skips unknown IDs) and `UnigramModel.decode(strict=False)` (emits `self.unk_token`). That is a separate compatibility decision.
  - Changing `StreamingDecoder` (it already replaces invalid/truncated trailing bytes with `"\ufffd"`).
  - Changing `decode_batch()` signature or updating `#162` roadmap checkboxes.
- **Anti-goals:**
  - Breaking any of the five existing strictness expectations (`tests/test_tokenizer.py:79-80`, `tests/test_decode_optimization.py:57-58`, `tests/test_fuzz_properties.py:278-279`, `tests/fuzz/test_hypothesis_tokenizer.py:300-301`, `tests/test_adversarial_stress.py:116-117`).

## Approaches

1. **Option A (Selected):** Add keyword-only `strict: bool = True` to `ByteFallbackEngine.decode_tokens()` and `CustomTokenizer.decode_tokens()`, and forward `strict=strict` from `BPEModel.decode()`, `UnigramModel.decode()`, and `CustomTokenizer.decode_tokens()` (with `CustomTokenizer.decode()` already forwarding `strict=strict`). Keeps all five existing strictness tests intact with a minimal diff.
2. **Option B (Rejected):** Default `ByteFallbackEngine.decode_tokens()` and `CustomTokenizer.decode_tokens()` to `strict=False`. Matches `CustomTokenizer.decode()` defaults everywhere, but breaks documented strictness and forces edits across five existing tests.

## Design Decisions

- `ByteFallbackEngine.decode_tokens(cls, tokens: List[str], space_char: str = "\u2581", *, strict: bool = True) -> str` computes `decode_errors = "strict" if strict else "replace"` and uses it at both flush sites (before a non-byte token and at end of stream).
- `BPEModel.decode(self, token_ids, space_char="\u2581", strict=False)` passes `strict=strict` to `ByteFallbackEngine.decode_tokens()`. Unknown-ID skipping stays unchanged.
- `UnigramModel.decode(self, token_ids, space_char="\u2581", strict=False)` passes `strict=strict` to `ByteFallbackEngine.decode_tokens()`. Unknown-ID `unk_token` substitution stays unchanged.
- `CustomTokenizer.decode_tokens(self, tokens: Sequence[str], *, strict: bool = True) -> str` passes `strict=strict` to `self.decode(token_ids, strict=strict)`.
- `CustomTokenizer.decode(self, token_ids: List[int], strict: bool = False) -> str` already forwards `strict=strict` to `self.model.decode(...)` and requires no code change.
- `CustomTokenizer.decode_batch()` calls `self.decode()` with default `strict=False`, so truncated byte sequences in batch rows automatically decode leniently without signature changes.

## Left to Verification

- Locally on this laptop: run targeted unit tests only (no full suite, fuzzers, or Rust rebuilds).
- Full test suite and CI checks run on GitHub Actions via PR.
