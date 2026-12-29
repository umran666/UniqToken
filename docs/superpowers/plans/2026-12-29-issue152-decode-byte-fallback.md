# Issue #152 Decode Byte-Fallback Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Forward `strict` through BPE, Unigram, and `CustomTokenizer` byte-fallback decoding so `strict=False` replaces truncated or invalid UTF-8 with `"\ufffd"` while `ByteFallbackEngine.decode_tokens()` and `CustomTokenizer.decode_tokens()` stay `strict=True` by default.

**Architecture:** Add keyword-only `strict: bool = True` to `ByteFallbackEngine.decode_tokens()` and `CustomTokenizer.decode_tokens()`, and pass `strict=strict` from `BPEModel.decode()` and `UnigramModel.decode()`. `CustomTokenizer.decode()` already forwards `strict=strict` to `self.model.decode()`, and `decode_batch()` calls `self.decode()` with default `strict=False`, so neither needs structural changes.

**Tech Stack:** Python 3.10+, stdlib `unittest` / `pytest`, `ruff`.

**Spec:** `docs/superpowers/specs/2026-12-29-issue152-decode-byte-fallback-design.md`

## Global Constraints

- Base branch: `origin/main` at `c59fa29` inside `c:\Users\shaik\Research\Tokenizer-issue152` on branch `fix/issue152-decode-byte-fallback`.
- Do not modify `c:\Users\shaik\Research\Tokenizer-issue161` or local `main`.
- Preserve all five existing strictness expectations unchanged (`tests/test_tokenizer.py:79-80`, `tests/test_decode_optimization.py:57-58`, `tests/test_fuzz_properties.py:278-279`, `tests/fuzz/test_hypothesis_tokenizer.py:300-301`, `tests/test_adversarial_stress.py:116-117`).
- Keep `ByteFallbackEngine.decode_tokens()` and `CustomTokenizer.decode_tokens()` default `strict=True`.
- Leave `BPEModel.decode(strict=False)` unknown-ID skipping and `UnigramModel.decode(strict=False)` `unk_token` substitution unchanged.
- Do not run heavyweight test suites, fuzzers, benchmarks, or Rust builds on the local laptop; run targeted unit checks locally and rely on CI for full verification.
- Do not touch `#162` or start `#155`/`#157` in this PR.

## Review Focus

- Multi-byte truncated prefix (first 2 of 3 bytes of `"€"`, `["<0xE2>", "<0x82>"]`) decodes to single `"\ufffd"` with `strict=False` and raises `UnicodeDecodeError` with `strict=True` (tested in Task 1).
- Invalid/truncated byte-fallback token immediately before a subword (`["<0xE2>", "ok"]`) flushes leniently mid-stream as `"\ufffdok"` with `strict=False` and raises with `strict=True` (tested in Task 1).
- Lowercase hex byte tokens (`"<0xe2>"`) behave identically to uppercase (`"<0xE2>"`) in both modes (tested in Task 1).
- Valid UTF-8 multi-byte sequence followed by a truncated tail (`["<0xE2>", "<0x82>", "<0xAC>", "<0xE2>"]`) preserves `"€"` and replaces only the tail (`"€\ufffd"`) under `strict=False` (tested in Task 1).
- `CustomTokenizer.decode_batch()` with a truncated byte-fallback row decodes leniently without raising because it delegates to `self.decode()` with default `strict=False` (tested in Task 2).

---

### Task 1: Add keyword-only `strict: bool = True` to `ByteFallbackEngine.decode_tokens()`

**Files:**
- Modify: `uniqtoken/byte_codec.py:76-102`
- Test: `tests/test_tokenizer.py:73-84` (`ByteFallbackTests`)

**Interfaces:**
- Consumes: existing `BYTE_TOKEN_TO_VAL` and `ByteFallbackEngine`.
- Produces: `ByteFallbackEngine.decode_tokens(cls, tokens: List[str], space_char: str = "\u2581", *, strict: bool = True) -> str`.

- [ ] **Step 1: Write failing tests in `ByteFallbackTests` (`tests/test_tokenizer.py`)**

Add to `ByteFallbackTests`:

```python
    def test_decode_tokens_lenient_replaces_truncated_and_invalid_utf8(self):
        self.assertEqual(ByteFallbackEngine.decode_tokens(["<0xE2>"], strict=False), "\ufffd")
        self.assertEqual(ByteFallbackEngine.decode_tokens(["<0xE2>", "<0x82>"], strict=False), "\ufffd")
        self.assertEqual(ByteFallbackEngine.decode_tokens(["<0xe2>", "ok"], strict=False), "\ufffdok")
        self.assertEqual(
            ByteFallbackEngine.decode_tokens(["<0xE2>", "<0x82>", "<0xAC>", "<0xE2>"], strict=False),
            "\u20ac\ufffd",
        )

    def test_decode_tokens_strict_rejects_truncated_and_midstream_invalid_utf8(self):
        for seq in (["<0xE2>"], ["<0xE2>", "<0x82>"], ["<0xe2>", "ok"]):
            with self.subTest(seq=seq), self.assertRaises(UnicodeDecodeError):
                ByteFallbackEngine.decode_tokens(seq, strict=True)
```

- [ ] **Step 2: Run targeted tests to confirm RED**

Run: `py -3.10-64 -m unittest tests.test_tokenizer.ByteFallbackTests -v`
Expected: FAIL with `TypeError: ByteFallbackEngine.decode_tokens() got an unexpected keyword argument 'strict'`.

- [ ] **Step 3: Implement `strict: bool = True` in `uniqtoken/byte_codec.py:76-102`**

Change signature to `def decode_tokens(cls, tokens: List[str], space_char: str = "\u2581", *, strict: bool = True) -> str:`. Compute `decode_errors = "strict" if strict else "replace"` and pass `errors=decode_errors` to both `byte_buffer.decode("utf-8", errors=decode_errors)` calls. Update docstring to state `strict=True` (default) raises `UnicodeDecodeError` and `strict=False` uses `errors="replace"`.

- [ ] **Step 4: Run targeted tests to confirm GREEN**

Run: `py -3.10-64 -m unittest tests.test_tokenizer.ByteFallbackTests -v`
Expected: PASS (all existing `ByteFallbackTests` + 2 new tests).

---

### Task 2: Forward `strict` in `BPEModel.decode()`, `UnigramModel.decode()`, and `CustomTokenizer.decode_tokens()`

**Files:**
- Modify: `uniqtoken/bpe_model.py:192-207`
- Modify: `uniqtoken/unigram_trainer.py:630-642`
- Modify: `uniqtoken/tokenizer.py:1355-1359`
- Test: `tests/test_tokenizer.py` (`BPETests`, `CustomTokenizerTests`, `DecodeBatchTests`)

**Interfaces:**
- Consumes: `ByteFallbackEngine.decode_tokens(..., space_char=..., strict=strict)` from Task 1.
- Produces:
  - `BPEModel.decode(self, token_ids: List[int], space_char: str = "\u2581", strict: bool = False) -> str`
  - `UnigramModel.decode(self, token_ids: List[int], space_char: str = "\u2581", strict: bool = False) -> str`
  - `CustomTokenizer.decode_tokens(self, tokens: Sequence[str], *, strict: bool = True) -> str`

- [ ] **Step 1: Write failing tests for BPE, Unigram, `CustomTokenizer.decode`, `CustomTokenizer.decode_tokens`, and `CustomTokenizer.decode_batch`**

Add to `BPETests` in `tests/test_tokenizer.py`:

```python
    def test_bpe_decode_strict_controls_truncated_byte_fallback(self):
        trainer = BPETrainer(num_merges=5, byte_fallback=True)
        bpe_model = trainer.train(["hello", "world"])
        ids = bpe_model.encode_to_ids("\u20ac")
        self.assertEqual(bpe_model.decode(ids), "\u20ac")
        self.assertEqual(bpe_model.decode(ids[:1], strict=False), "\ufffd")
        self.assertEqual(bpe_model.decode(ids[:1]), "\ufffd")
        with self.assertRaises(UnicodeDecodeError):
            bpe_model.decode(ids[:1], strict=True)
```

Add to `CustomTokenizerTests` in `tests/test_tokenizer.py`:

```python
    def test_unigram_and_custom_tokenizer_decode_strict_byte_fallback(self):
        tok = CustomTokenizer.train_from_corpus(
            ["hello world 123, price 1,000"] * 20,
            target_vocab_size=500,
            special_tokens=["<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>"],
            byte_fallback=True,
        )
        ids = tok.encode_to_ids("\u20ac")
        self.assertEqual(tok.decode(ids), "\u20ac")
        self.assertEqual(tok.decode(ids[:1]), "\ufffd")
        self.assertEqual(tok.decode(ids[:1], strict=False), "\ufffd")
        self.assertEqual(tok.model.decode(ids[:1], strict=False), "\ufffd")
        with self.assertRaises(UnicodeDecodeError):
            tok.decode(ids[:1], strict=True)
        with self.assertRaises(UnicodeDecodeError):
            tok.model.decode(ids[:1], strict=True)
        with self.assertRaises(UnicodeDecodeError):
            tok.decode_tokens(["<0xE2>"])
        self.assertEqual(tok.decode_tokens(["<0xE2>"], strict=False), "\ufffd")
        self.assertEqual(tok.decode_batch([ids[:1], ids]), ["\ufffd", "\u20ac"])
```

- [ ] **Step 2: Run targeted tests to confirm RED**

Run: `py -3.10-64 -m unittest tests.test_tokenizer.BPETests.test_bpe_decode_strict_controls_truncated_byte_fallback tests.test_tokenizer.CustomTokenizerTests.test_unigram_and_custom_tokenizer_decode_strict_byte_fallback -v`
Expected: FAIL with `UnicodeDecodeError` on `strict=False` / default `decode()` calls and `TypeError` on `decode_tokens(..., strict=False)`.

- [ ] **Step 3: Forward `strict` in all three call sites**

1. `uniqtoken/bpe_model.py:192-207`: pass `strict=strict` to `ByteFallbackEngine.decode_tokens(tokens, space_char=space_char, strict=strict)` and note in the docstring that `strict` covers both unknown IDs and UTF-8 byte-fallback decoding. Keep unknown-ID skipping (`continue`) unchanged.
2. `uniqtoken/unigram_trainer.py:630-642`: pass `strict=strict` to `ByteFallbackEngine.decode_tokens(tokens, space_char=space_char, strict=strict)`. Keep unknown-ID `unk_token` substitution unchanged.
3. `uniqtoken/tokenizer.py:1355-1359`: change signature to `def decode_tokens(self, tokens: Sequence[str], *, strict: bool = True) -> str:` and return `self.decode(token_ids, strict=strict)`.

- [ ] **Step 4: Run lightweight targeted verification locally**

Run:
```powershell
py -3.10-64 -m unittest tests.test_tokenizer.ByteFallbackTests tests.test_tokenizer.BPETests tests.test_tokenizer.CustomTokenizerTests tests.test_tokenizer.DecodeBatchTests tests.test_decode_optimization tests.test_adversarial_stress -v
py -3.10-64 -m ruff check uniqtoken/byte_codec.py uniqtoken/bpe_model.py uniqtoken/unigram_trainer.py uniqtoken/tokenizer.py tests/test_tokenizer.py
py -3.10-64 -m ruff format --check uniqtoken/byte_codec.py uniqtoken/bpe_model.py uniqtoken/unigram_trainer.py uniqtoken/tokenizer.py tests/test_tokenizer.py
```
Expected: all targeted tests PASS (including existing strictness tests in `test_tokenizer.py`, `test_decode_optimization.py`, and `test_adversarial_stress.py`), `ruff check` and `ruff format --check` exit 0.

- [ ] **Step 5: Stage, review diff, and commit (only after explicit user approval)**

Stage only:
- `uniqtoken/byte_codec.py`
- `uniqtoken/bpe_model.py`
- `uniqtoken/unigram_trainer.py`
- `uniqtoken/tokenizer.py`
- `tests/test_tokenizer.py`
- `docs/superpowers/specs/2026-12-29-issue152-decode-byte-fallback-design.md`
- `docs/superpowers/plans/2026-12-29-issue152-decode-byte-fallback.md`

Commit message: `fix(decode): honor strict=False on truncated UTF-8 byte-fallback sequences (#152)`

Open PR against `main` so GitHub Actions CI runs the full suite (including `test_fuzz_properties.py` and `tests/fuzz/test_hypothesis_tokenizer.py`).
