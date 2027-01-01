"""Track A SuperBPE native pipeline parity, cache invalidation, failure modes, and export contract tests (#157)."""

from __future__ import annotations

import importlib
import logging
import unittest
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import uniqtoken.tokenizer as tokenizer_mod
import uniqtoken.unigram_trainer as unigram_mod
from uniqtoken.byte_codec import ByteFallbackEngine
from uniqtoken.merge_engine import ReferenceMergeEngine
from uniqtoken.pre_tokenizer import Normalizer, RegexPreTokenizer
from uniqtoken.tokenizer import CustomTokenizer, Token
from uniqtoken.unigram_trainer import UnigramModel

HAS_NATIVE_OFFSETS = getattr(tokenizer_mod._native_core, "rust_encode_text_native_with_offsets", None) is not None
HAS_RUST_MERGE_TABLE = getattr(tokenizer_mod._native_core, "RustMergeTable", None) is not None
SKIP_NATIVE_REASON = "RustMergeTable not compiled locally; verified in CI"

_ALL_NATIVE_FN_NAMES = (
    "rust_encode_text_native",
    "rust_encode_text_native_batch",
    "rust_encode_text_native_ids",
    "rust_encode_text_native_ids_batch",
    "rust_encode_text_native_with_offsets",
    "rust_encode_text_native_with_offsets_batch",
    "rust_count_tokens",
    "rust_count_tokens_batch",
)

_BATCH_NATIVE_FN_NAMES = (
    "rust_encode_text_native_batch",
    "rust_encode_text_native_ids_batch",
    "rust_encode_text_native_with_offsets_batch",
    "rust_count_tokens_batch",
)

_SPACE = "\u2581"

# Representative clean inputs (no "<|" so Group A always exercises the fused Rust path).
_PARITY_SAMPLES: Tuple[str, ...] = (
    "the quick",
    "the quick brown fox",
    "the quick fox",
    "a e\u0301",  # decomposed combining acute -> NFC "é" byte fallback + cross-word merge into byte span
    "the quick e\u0301 中文 日本語 தமிழ் \U0001f469\u200d\U0001f4bb Cafe\u0301",
    "the quick brown and a \U0001f600 end",
    "single",
)


def _snapshot(tokens: List[Token]) -> List[Tuple[str, int, Tuple[int, int]]]:
    return [(t.text, t.id, t.raw_span) for t in tokens]


def _make_model(
    extra_vocab: Optional[Dict[str, float]] = None,
    *,
    include_cross_word: bool = True,
    special_tokens: Optional[List[str]] = None,
    override_ids: Optional[Dict[str, int]] = None,
) -> UnigramModel:
    vocab: Dict[str, float] = {ByteFallbackEngine.byte_to_token(b): -12.0 for b in range(256)}
    vocab.update(
        {
            "<|unk|>": -20.0,
            "<|endoftext|>": -20.0,
            _SPACE: -0.8,
            "the": -0.5,
            f"{_SPACE}quick": -0.5,
            f"{_SPACE}brown": -0.6,
            f"{_SPACE}fox": -0.6,
            f"{_SPACE}and": -0.8,
            f"{_SPACE}end": -0.8,
            "single": -0.5,
            "a": -0.9,
            "C": -1.0,
            "f": -1.0,
            "e": -1.0,
            "中": -0.7,  # "文", "é", "தமிழ்", and emoji intentionally omitted to force byte fallback
        }
    )
    if include_cross_word:
        vocab.update(
            {
                f"the{_SPACE}quick": -0.1,
                f"the{_SPACE}quick{_SPACE}brown": -0.1,
                f"{_SPACE}quick{_SPACE}brown": -0.1,
                f"{_SPACE}quick{_SPACE}fox": -0.1,
                f"a{_SPACE}": -0.1,
                f"a{_SPACE}<0xC3>": -0.1,
            }
        )
    if extra_vocab:
        vocab.update(extra_vocab)

    specials = list(special_tokens) if special_tokens is not None else ["<|unk|>", "<|endoftext|>"]
    for tok in specials:
        vocab.setdefault(tok, -20.0)

    token_to_id = {tok: idx for idx, tok in enumerate(sorted(vocab))}
    if override_ids:
        used = {v for k, v in token_to_id.items() if k not in override_ids}
        for tok, tid in override_ids.items():
            if tid in used:
                raise ValueError(f"override ID {tid} collides with existing token ID")
            token_to_id[tok] = tid
            used.add(tid)
    id_to_token = {tid: tok for tok, tid in token_to_id.items()}
    return UnigramModel(
        vocab=vocab,
        token_to_id=token_to_id,
        id_to_token=id_to_token,
        special_tokens=specials,
        max_subword_len=32,
        byte_fallback=True,
    )


def _make_tokenizer(
    *,
    include_cross_word: bool = True,
    extra_vocab: Optional[Dict[str, float]] = None,
    special_tokens: Optional[List[str]] = None,
    override_ids: Optional[Dict[str, int]] = None,
    merge_engine: Optional[Any] = None,
    space_char: str = _SPACE,
) -> CustomTokenizer:
    model = _make_model(
        extra_vocab=extra_vocab,
        include_cross_word=include_cross_word,
        special_tokens=special_tokens,
        override_ids=override_ids,
    )
    return CustomTokenizer(
        normalizer=Normalizer(space_char=space_char),
        pre_tokenizer=RegexPreTokenizer(),
        model=model,
        merge_engine=merge_engine,
    )


def _make_batch(size: int = 36) -> List[str]:
    assert size >= 32
    return [_PARITY_SAMPLES[i % len(_PARITY_SAMPLES)] for i in range(size)]


class _FakeRustMergeTableA:
    def __init__(self, entries: Dict[str, int]) -> None:
        self.entries = dict(entries)

    def len(self) -> int:
        return len(self.entries)

    def is_empty(self) -> bool:
        return not self.entries


class _FakeRustMergeTableB:
    def __init__(self, entries: Dict[str, int]) -> None:
        self.entries = dict(entries)

    def len(self) -> int:
        return len(self.entries)

    def is_empty(self) -> bool:
        return not self.entries


class _CustomMergeEngine:
    """Minimal MergeEngine protocol implementation delegating to ReferenceMergeEngine."""

    def __init__(self) -> None:
        self._delegate = ReferenceMergeEngine()

    @property
    def name(self) -> str:
        return "custom-test-engine"

    def apply(self, input_atoms, table, constraints, decisions=None):  # type: ignore[no-untyped-def]
        return self._delegate.apply(input_atoms, table, constraints, decisions)


class _UnvalidatedStubModel:
    """Minimal model stub bypassing UnigramModel._validate_invariants() for bad-ID cache tests."""

    def __init__(self, cross_token: str, bad_id: Any) -> None:
        self.vocab: Dict[str, float] = {
            "<|unk|>": -20.0,
            "the": -0.5,
            f"{_SPACE}quick": -0.5,
            cross_token: -0.1,
        }
        self.token_to_id: Dict[str, Any] = {
            "<|unk|>": 0,
            "the": 1,
            f"{_SPACE}quick": 2,
            cross_token: bad_id,
        }
        self.id_to_token: Dict[int, str] = {0: "<|unk|>", 1: "the", 2: f"{_SPACE}quick"}
        self.special_tokens: List[str] = ["<|unk|>"]
        self.max_subword_len = 32
        self.byte_fallback = False
        self.unk_token = "<|unk|>"
        self._state_version = 1

    def _ensure_validated(self) -> None:
        return None

    def _get_rust_trie(self) -> object:
        return object()


def _make_fake_native_core(
    table_cls: type = _FakeRustMergeTableA,
    *,
    side_effect: Any = None,
) -> Tuple[SimpleNamespace, Dict[str, MagicMock]]:
    spies: Dict[str, MagicMock] = {}
    attrs: Dict[str, Any] = {"RustMergeTable": table_cls}
    for name in _ALL_NATIVE_FN_NAMES:
        mock = MagicMock(name=name, side_effect=side_effect)
        spies[name] = mock
        attrs[name] = mock
    return SimpleNamespace(**attrs), spies


class TestSuperBpeNativePipeline(unittest.TestCase):
    # ------------------------------------------------------------------
    # Group A — Independent 4-mode native parity (compiled Rust only)
    # ------------------------------------------------------------------

    @unittest.skipUnless(HAS_RUST_MERGE_TABLE, SKIP_NATIVE_REASON)
    def test_encode_strings_native_matches_python_inlined(self) -> None:
        tok = _make_tokenizer()
        native = tokenizer_mod._native_core
        assert native is not None
        table_cls = native.RustMergeTable
        batch = _make_batch(36)

        with patch.object(tokenizer_mod, "_native_core", None):
            py_single = [tok.encode(s) for s in _PARITY_SAMPLES]
            py_batch = tok.encode_batch(batch)

        self.assertTrue(any(f"the{_SPACE}quick" in row for row in py_single))

        with (
            patch.object(
                tok,
                "_apply_cross_word_merges",
                side_effect=AssertionError("Python merge fallback must not run"),
            ),
            patch.object(native, "rust_encode_text_native", wraps=native.rust_encode_text_native) as single_spy,
            patch.object(
                native,
                "rust_encode_text_native_batch",
                wraps=native.rust_encode_text_native_batch,
            ) as batch_spy,
        ):
            got_single = [tok.encode(s) for s in _PARITY_SAMPLES]
            got_repeat = [tok.encode(s) for s in _PARITY_SAMPLES]
            got_batch = tok.encode_batch(batch)

        self.assertEqual(got_single, py_single)
        self.assertEqual(got_repeat, py_single)
        self.assertEqual(got_batch, py_batch)
        self.assertTrue(any(f"the{_SPACE}quick" in row for row in got_single))
        self.assertTrue(any(f"the{_SPACE}quick{_SPACE}brown" in row for row in got_single))
        self.assertEqual(single_spy.call_count, 2 * len(_PARITY_SAMPLES))
        for call in single_spy.call_args_list:
            self.assertIsInstance(call.kwargs.get("merge_table"), table_cls)
        batch_spy.assert_called_once()
        self.assertIsInstance(batch_spy.call_args.kwargs.get("merge_table"), table_cls)

    @unittest.skipUnless(HAS_RUST_MERGE_TABLE, SKIP_NATIVE_REASON)
    def test_encode_ids_native_matches_python_inlined(self) -> None:
        tok = _make_tokenizer()
        native = tokenizer_mod._native_core
        assert native is not None
        table_cls = native.RustMergeTable
        batch = _make_batch(36)

        with patch.object(tokenizer_mod, "_native_core", None):
            py_single = [tok.encode_to_ids(s) for s in _PARITY_SAMPLES]
            py_batch = tok.encode_to_ids_batch(batch)

        merged_id = tok.model.token_to_id[f"the{_SPACE}quick"]
        merged_chain_id = tok.model.token_to_id[f"the{_SPACE}quick{_SPACE}brown"]
        unmerged_leaf_id = tok.model.token_to_id[f"{_SPACE}fox"]
        self.assertIn(merged_id, py_single[0])
        self.assertIn(merged_chain_id, py_single[1])
        self.assertIn(unmerged_leaf_id, py_single[1])

        with (
            patch.object(
                tok,
                "_apply_cross_word_merges",
                side_effect=AssertionError("Python merge fallback must not run"),
            ),
            patch.object(
                native,
                "rust_encode_text_native_ids",
                wraps=native.rust_encode_text_native_ids,
            ) as single_spy,
            patch.object(
                native,
                "rust_encode_text_native_ids_batch",
                wraps=native.rust_encode_text_native_ids_batch,
            ) as batch_spy,
        ):
            got_single = [tok.encode_to_ids(s) for s in _PARITY_SAMPLES]
            got_batch = tok.encode_to_ids_batch(batch)

        self.assertEqual(got_single, py_single)
        self.assertEqual(got_batch, py_batch)
        self.assertEqual(single_spy.call_count, len(_PARITY_SAMPLES))
        for call in single_spy.call_args_list:
            self.assertIsInstance(call.kwargs.get("merge_table"), table_cls)
        batch_spy.assert_called_once()
        self.assertIsInstance(batch_spy.call_args.kwargs.get("merge_table"), table_cls)

    @unittest.skipUnless(HAS_RUST_MERGE_TABLE, SKIP_NATIVE_REASON)
    def test_encode_offsets_native_matches_python_inlined(self) -> None:
        self.assertTrue(HAS_NATIVE_OFFSETS)
        tok = _make_tokenizer()
        base_tok = _make_tokenizer(include_cross_word=False)
        native = tokenizer_mod._native_core
        assert native is not None
        table_cls = native.RustMergeTable
        batch = _make_batch(36)

        with patch.object(tokenizer_mod, "_native_core", None):
            py_single = [_snapshot(tok.encode_with_offsets(s)) for s in _PARITY_SAMPLES]
            py_batch = [_snapshot(r) for r in tok.encode_with_offsets_batch(batch)]

        with (
            patch.object(
                tok,
                "_apply_cross_word_merges_with_spans",
                side_effect=AssertionError("Python span merge fallback must not run"),
            ),
            patch.object(
                native,
                "rust_encode_text_native_with_offsets",
                wraps=native.rust_encode_text_native_with_offsets,
            ) as single_spy,
            patch.object(
                native,
                "rust_encode_text_native_with_offsets_batch",
                wraps=native.rust_encode_text_native_with_offsets_batch,
            ) as batch_spy,
        ):
            got_single = [_snapshot(tok.encode_with_offsets(s)) for s in _PARITY_SAMPLES]
            got_batch = [_snapshot(r) for r in tok.encode_with_offsets_batch(batch)]

        self.assertEqual(got_single, py_single)
        self.assertEqual(got_batch, py_batch)
        self.assertEqual(single_spy.call_count, len(_PARITY_SAMPLES))
        for call in single_spy.call_args_list:
            self.assertIsInstance(call.kwargs.get("merge_table"), table_cls)
        batch_spy.assert_called_once()
        self.assertIsInstance(batch_spy.call_args.kwargs.get("merge_table"), table_cls)

        # Verify overlapping byte-fallback spans and (leaf_spans[start].0, leaf_spans[end - 1].1).
        combined = "a e\u0301"
        base_leaves = base_tok.encode_with_offsets(combined)
        merged_out = tok.encode_with_offsets(combined)
        byte_spans = [t.raw_span for t in base_leaves if t.text.startswith("<0x")]
        self.assertEqual(len(byte_spans), 2)
        self.assertEqual(byte_spans[0], byte_spans[1])
        self.assertEqual(merged_out[0].text, f"a{_SPACE}<0xC3>")
        self.assertEqual(merged_out[0].raw_span, (base_leaves[0].raw_span[0], base_leaves[2].raw_span[1]))
        self.assertEqual(merged_out[1].text, "<0xA9>")
        self.assertEqual(merged_out[1].raw_span, byte_spans[1])

    @unittest.skipUnless(HAS_RUST_MERGE_TABLE, SKIP_NATIVE_REASON)
    def test_count_tokens_native_matches_python_inlined(self) -> None:
        tok = _make_tokenizer()
        base_tok = _make_tokenizer(include_cross_word=False)
        native = tokenizer_mod._native_core
        assert native is not None
        table_cls = native.RustMergeTable
        batch = _make_batch(36)

        with patch.object(tokenizer_mod, "_native_core", None):
            py_single = [tok.count_tokens(s) for s in _PARITY_SAMPLES]
            py_batch = tok.count_tokens_batch(batch)

        with (
            patch.object(
                tok,
                "_apply_cross_word_merges",
                side_effect=AssertionError("Python merge fallback must not run"),
            ),
            patch.object(native, "rust_count_tokens", wraps=native.rust_count_tokens) as single_spy,
            patch.object(native, "rust_count_tokens_batch", wraps=native.rust_count_tokens_batch) as batch_spy,
        ):
            got_single = [tok.count_tokens(s) for s in _PARITY_SAMPLES]
            got_batch = tok.count_tokens_batch(batch)

        self.assertEqual(got_single, py_single)
        self.assertEqual(got_batch, py_batch)
        self.assertEqual(single_spy.call_count, len(_PARITY_SAMPLES))
        for call in single_spy.call_args_list:
            self.assertIsInstance(call.kwargs.get("merge_table"), table_cls)
        batch_spy.assert_called_once()
        self.assertIsInstance(batch_spy.call_args.kwargs.get("merge_table"), table_cls)

        # Post-merge count must be strictly lower than unmerged base Viterbi count.
        self.assertLess(got_single[0], base_tok.count_tokens(_PARITY_SAMPLES[0]))
        self.assertLess(got_single[1], base_tok.count_tokens(_PARITY_SAMPLES[1]))

    # ------------------------------------------------------------------
    # Group B — All 5 cache-invalidation triggers (runs locally & in CI)
    # ------------------------------------------------------------------

    def test_cache_invalidation_covers_all_five_triggers(self) -> None:
        tok = _make_tokenizer()
        fake_a, _ = _make_fake_native_core(_FakeRustMergeTableA)
        fake_b, _ = _make_fake_native_core(_FakeRustMergeTableB)

        with patch.object(tokenizer_mod, "_native_core", fake_a):
            # Trigger 5: repeated calls reuse the exact cached instance.
            kw1 = tok._native_pipeline_kwargs()
            kw2 = tok._native_pipeline_kwargs()
            self.assertIsNotNone(kw1)
            self.assertIsNotNone(kw2)
            t1 = kw1["merge_table"]
            t2 = kw2["merge_table"]
            self.assertIsInstance(t1, _FakeRustMergeTableA)
            self.assertIs(t1, t2)

            # Trigger 1: model reassignment invalidates and rebuilds cache.
            extra_tok = f"the{_SPACE}and"
            new_model = _make_model(extra_vocab={extra_tok: -0.1})
            tok.model = new_model
            kw3 = tok._native_pipeline_kwargs()
            self.assertIsNotNone(kw3)
            t3 = kw3["merge_table"]
            self.assertIsNot(t3, t1)
            self.assertIn(extra_tok, t3.entries)
            self.assertEqual(t3.entries[extra_tok], new_model.token_to_id[extra_tok])

            # Trigger 2: vocabulary mutation bumping _state_version invalidates cache.
            mutated_tok = f"the{_SPACE}end"
            new_tid = max(tok.model.token_to_id.values()) + 1
            version_before = tok.model._state_version
            tok.model.vocab[mutated_tok] = -0.1
            tok.model.token_to_id[mutated_tok] = new_tid
            tok.model.id_to_token[new_tid] = mutated_tok
            self.assertGreater(tok.model._state_version, version_before)
            kw4 = tok._native_pipeline_kwargs()
            self.assertIsNotNone(kw4)
            t4 = kw4["merge_table"]
            self.assertIsNot(t4, t3)
            self.assertEqual(t4.entries[mutated_tok], new_tid)

            # Trigger 3: normalizer.space_char change invalidates and rebuilds cache.
            tok.normalizer.space_char = "_"
            kw_no_cross = tok._native_pipeline_kwargs()
            self.assertIsNotNone(kw_no_cross)
            self.assertNotIn("merge_table", kw_no_cross)
            self.assertIsNone(tok._rust_merge_table_cache)

            tok.normalizer.space_char = _SPACE
            kw5 = tok._native_pipeline_kwargs()
            self.assertIsNotNone(kw5)
            t5 = kw5["merge_table"]
            self.assertIsNot(t5, t4)
            self.assertEqual(t5.entries[mutated_tok], new_tid)

            # Also verify switching space_char to one with matching cross-word tokens rebuilds.
            underscore_tok = "the_quick"
            u_tid = max(tok.model.token_to_id.values()) + 1
            tok.model.vocab[underscore_tok] = -0.1
            tok.model.token_to_id[underscore_tok] = u_tid
            tok.model.id_to_token[u_tid] = underscore_tok
            tok.normalizer.space_char = "_"
            kw_underscore = tok._native_pipeline_kwargs()
            self.assertIsNotNone(kw_underscore)
            self.assertEqual(kw_underscore["merge_table"].entries, {underscore_tok: u_tid})
            tok.normalizer.space_char = _SPACE
            t5_restored = tok._native_pipeline_kwargs()["merge_table"]  # type: ignore[index]

        # Trigger 4: native extension availability & _native_core class-identity swaps.
        with patch.object(tokenizer_mod, "_native_core", None):
            self.assertIsNone(tok._native_pipeline_kwargs())

        stub1 = SimpleNamespace(rust_encode_text_native=lambda *a, **kw: [])
        stub2 = SimpleNamespace(rust_encode_text_native=lambda *a, **kw: [])
        with patch.object(tokenizer_mod, "_native_core", stub1):
            with self.assertLogs("uniqtoken.native", level=logging.WARNING) as cm1:
                self.assertIsNone(tok._native_pipeline_kwargs())
                self.assertIsNone(tok._native_pipeline_kwargs())
            warnings1 = [msg for msg in cm1.output if "RustMergeTable unavailable" in msg]
            self.assertEqual(len(warnings1), 1)

        with patch.object(tokenizer_mod, "_native_core", stub2):
            with self.assertLogs("uniqtoken.native", level=logging.WARNING) as cm2:
                self.assertIsNone(tok._native_pipeline_kwargs())
                self.assertIsNone(tok._native_pipeline_kwargs())
            warnings2 = [msg for msg in cm2.output if "RustMergeTable unavailable" in msg]
            self.assertEqual(len(warnings2), 1)

        with patch.object(tokenizer_mod, "_native_core", fake_b):
            kw6 = tok._native_pipeline_kwargs()
            self.assertIsNotNone(kw6)
            t6 = kw6["merge_table"]
            self.assertIs(type(t6), _FakeRustMergeTableB)
            self.assertIsNot(t6, t5_restored)

        with patch.object(tokenizer_mod, "_native_core", fake_a):
            kw7 = tok._native_pipeline_kwargs()
            self.assertIsNotNone(kw7)
            t7 = kw7["merge_table"]
            self.assertIs(type(t7), _FakeRustMergeTableA)

        if HAS_RUST_MERGE_TABLE:
            real_cls = tokenizer_mod._native_core.RustMergeTable
            r1 = tok._native_pipeline_kwargs()["merge_table"]  # type: ignore[index]
            r2 = tok._native_pipeline_kwargs()["merge_table"]  # type: ignore[index]
            self.assertIsInstance(r1, real_cls)
            self.assertIs(r1, r2)

    # ------------------------------------------------------------------
    # Group C — Failure behavior (never emits partially merged output)
    # ------------------------------------------------------------------

    def test_invalid_ids_and_dispatch_guards_stay_on_python(self) -> None:
        sentinel_trie = object()
        cross_key = f"the{_SPACE}quick"

        # 1. ID > u32::MAX on a real UnigramModel passes validation, falls back wholesale to Python.
        big_id = 0x1_0000_0000
        tok_big = _make_tokenizer(override_ids={cross_key: big_id})
        batch = _make_batch(36)
        with (
            patch.object(tokenizer_mod, "_native_core", None),
            patch.object(unigram_mod, "_HAS_UNIQTOKEN_CORE", False),
            patch.object(unigram_mod, "uniqtoken_core", None),
        ):
            exp_tokens = tok_big.encode("the quick")
            exp_ids = tok_big.encode_to_ids("the quick")
            exp_offsets = _snapshot(tok_big.encode_with_offsets("the quick"))
            exp_count = tok_big.count_tokens("the quick")
            exp_batch_tokens = tok_big.encode_batch(batch)
            exp_batch_ids = tok_big.encode_to_ids_batch(batch)
            exp_batch_offsets = [_snapshot(r) for r in tok_big.encode_with_offsets_batch(batch)]
            exp_batch_counts = tok_big.count_tokens_batch(batch)

        self.assertEqual(exp_tokens, [cross_key])
        self.assertEqual(exp_ids, [big_id])

        fake_core, spies = _make_fake_native_core()
        with (
            patch.object(tokenizer_mod, "_native_core", fake_core),
            patch.object(unigram_mod, "uniqtoken_core", None),
            patch.object(tok_big.model, "_get_rust_trie", return_value=sentinel_trie),
        ):
            self.assertIsNone(tok_big._get_rust_merge_table())
            self.assertTrue(tok_big._rust_merge_table_bad_ids)
            self.assertIsNone(tok_big._native_pipeline_kwargs())
            self.assertEqual(tok_big.encode("the quick"), exp_tokens)
            self.assertEqual(tok_big.encode_to_ids("the quick"), exp_ids)
            self.assertEqual(_snapshot(tok_big.encode_with_offsets("the quick")), exp_offsets)
            self.assertEqual(tok_big.count_tokens("the quick"), exp_count)
            self.assertEqual(tok_big.encode_batch(batch), exp_batch_tokens)
            self.assertEqual(tok_big.encode_to_ids_batch(batch), exp_batch_ids)
            self.assertEqual([_snapshot(r) for r in tok_big.encode_with_offsets_batch(batch)], exp_batch_offsets)
            self.assertEqual(tok_big.count_tokens_batch(batch), exp_batch_counts)
        for name, spy in spies.items():
            spy.assert_not_called()

        # 2. Missing (None), bool (True), and negative (-1) cross-word IDs:
        # UnigramModel._validate_invariants() (uniqtoken/unigram_trainer.py:298-305) already rejects
        # bool and negative IDs pre-merge with ValueError (and missing token_to_id keys too).
        for bad_val in (True, -1):
            with self.subTest(real_model_bad_id=bad_val):
                with self.assertRaises(ValueError):
                    _make_model(override_ids={cross_key: bad_val})  # type: ignore[dict-item]
                tok_mut = _make_tokenizer()
                tok_mut.model.token_to_id[cross_key] = bad_val  # type: ignore[assignment]
                with self.assertRaises(ValueError):
                    tok_mut.encode("the quick")

        # Unvalidated stub model exercises _get_rust_merge_table()'s defensive guards directly.
        for bad_val in (None, True, -1):
            with self.subTest(stub_bad_id=bad_val):
                stub_model = _UnvalidatedStubModel(cross_key, bad_val)
                stub_tok = CustomTokenizer(Normalizer(), RegexPreTokenizer(), stub_model)  # type: ignore[arg-type]
                with patch.object(tokenizer_mod, "_native_core", fake_core):
                    self.assertIsNone(stub_tok._get_rust_merge_table())
                    self.assertTrue(stub_tok._rust_merge_table_bad_ids)
                    self.assertIsNone(stub_tok._native_pipeline_kwargs())

        # 3. Explicit merge_engine ("fast", "reference", custom) skips native across all 4 modes.
        for engine in ("fast", "reference", _CustomMergeEngine()):
            with self.subTest(merge_engine=engine):
                tok_eng = _make_tokenizer(merge_engine=engine)
                eng_core, eng_spies = _make_fake_native_core()
                with (
                    patch.object(tokenizer_mod, "_native_core", eng_core),
                    patch.object(unigram_mod, "uniqtoken_core", None),
                    patch.object(tok_eng.model, "_get_rust_trie", return_value=sentinel_trie),
                ):
                    self.assertIsNone(tok_eng._native_pipeline_kwargs())
                    self.assertEqual(tok_eng.encode("the quick"), [cross_key])
                    self.assertEqual(tok_eng.encode_to_ids("the quick"), [tok_eng.model.token_to_id[cross_key]])
                    self.assertEqual(tok_eng.encode_with_offsets("the quick")[0].text, cross_key)
                    self.assertEqual(tok_eng.count_tokens("the quick"), 1)
                    self.assertEqual(len(tok_eng.encode_batch(batch)), len(batch))
                    self.assertEqual(len(tok_eng.encode_to_ids_batch(batch)), len(batch))
                    self.assertEqual(len(tok_eng.encode_with_offsets_batch(batch)), len(batch))
                    self.assertEqual(len(tok_eng.count_tokens_batch(batch)), len(batch))
                for spy in eng_spies.values():
                    spy.assert_not_called()

        # 4. dropout_prob, allowed_special, disallowed_special_action, and indent compression stay on Python.
        tok_std = _make_tokenizer()
        guard_core, guard_spies = _make_fake_native_core()
        with (
            patch.object(tokenizer_mod, "_native_core", guard_core),
            patch.object(unigram_mod, "uniqtoken_core", None),
            patch.object(tok_std.model, "_get_rust_trie", return_value=sentinel_trie),
        ):
            tok_std.encode("the quick", dropout_prob=0.5)
            tok_std.encode_to_ids("the quick", dropout_prob=0.5)
            tok_std.encode_with_offsets("the quick", dropout_prob=0.5)
            tok_std.count_tokens("the quick", dropout_prob=0.5)
            tok_std.encode_batch(batch, dropout_prob=0.5)
            tok_std.encode_to_ids_batch(batch, dropout_prob=0.5)
            tok_std.encode_with_offsets_batch(batch, dropout_prob=0.5)
            tok_std.count_tokens_batch(batch, dropout_prob=0.5)

            tok_std.encode("the quick", allowed_special="all")
            tok_std.encode_to_ids("the quick", allowed_special="all")
            tok_std.encode_with_offsets("the quick", allowed_special="all")
            tok_std.count_tokens("the quick", allowed_special="all")
            tok_std.encode_batch(batch, allowed_special="all")
            tok_std.encode_to_ids_batch(batch, allowed_special="all")
            tok_std.encode_with_offsets_batch(batch, allowed_special="all")
            tok_std.count_tokens_batch(batch, allowed_special="all")

            tok_std.encode("the quick", disallowed_special_action="ignore")
            tok_std.encode_to_ids("the quick", disallowed_special_action="ignore")
            tok_std.encode_with_offsets("the quick", disallowed_special_action="ignore")
            tok_std.count_tokens("the quick", disallowed_special_action="ignore")
            tok_std.encode_batch(batch, disallowed_special_action="ignore")
            tok_std.encode_to_ids_batch(batch, disallowed_special_action="ignore")
            tok_std.encode_with_offsets_batch(batch, disallowed_special_action="ignore")
            tok_std.count_tokens_batch(batch, disallowed_special_action="ignore")
        for spy in guard_spies.values():
            spy.assert_not_called()

        tok_indent = _make_tokenizer(special_tokens=["<|unk|>", "<|endoftext|>", "<|space_2|>"])
        indent_core, indent_spies = _make_fake_native_core()
        with (
            patch.object(tokenizer_mod, "_native_core", indent_core),
            patch.object(unigram_mod, "uniqtoken_core", None),
            patch.object(tok_indent.model, "_get_rust_trie", return_value=sentinel_trie),
        ):
            self.assertIsNone(tok_indent._native_pipeline_kwargs())
            tok_indent.encode("  the quick")
            tok_indent.encode_to_ids("  the quick")
            tok_indent.encode_with_offsets("  the quick")
            tok_indent.count_tokens("  the quick")
            tok_indent.encode_batch(["  the quick"] * 36)
            tok_indent.encode_to_ids_batch(["  the quick"] * 36)
            tok_indent.encode_with_offsets_batch(["  the quick"] * 36)
            tok_indent.count_tokens_batch(["  the quick"] * 36)
        for spy in indent_spies.values():
            spy.assert_not_called()

        # 5. Security-gate text ("<|") inside a >= 32 batch forces whole-batch Python bypass;
        # batch hooks must never fire, and the flagged row must not hit single-text hooks either.
        mixed_batch = ["the quick"] * 35 + ["the quick <|endoftext|>"]
        with (
            patch.object(tokenizer_mod, "_native_core", None),
            patch.object(unigram_mod, "_HAS_UNIQTOKEN_CORE", False),
            patch.object(unigram_mod, "uniqtoken_core", None),
        ):
            clean_tokens = tok_std.encode("the quick")
            clean_ids = tok_std.encode_to_ids("the quick")
            clean_offsets = [
                (t.text, t.id, t.raw_span[0], t.raw_span[1]) for t in tok_std.encode_with_offsets("the quick")
            ]
            clean_count = tok_std.count_tokens("the quick")
            exp_mixed_tokens = tok_std.encode_batch(mixed_batch)
            exp_mixed_ids = tok_std.encode_to_ids_batch(mixed_batch)
            exp_mixed_offsets = [_snapshot(r) for r in tok_std.encode_with_offsets_batch(mixed_batch)]
            exp_mixed_counts = tok_std.count_tokens_batch(mixed_batch)

        def _reject_security(result: Any) -> Any:
            def _handler(text: str, *args: Any, **kwargs: Any) -> Any:
                self.assertNotIn("<|", text)
                return result

            return _handler

        sec_core, sec_spies = _make_fake_native_core()
        sec_spies["rust_encode_text_native"].side_effect = _reject_security(clean_tokens)
        sec_spies["rust_encode_text_native_ids"].side_effect = _reject_security(clean_ids)
        sec_spies["rust_encode_text_native_with_offsets"].side_effect = _reject_security(clean_offsets)
        sec_spies["rust_count_tokens"].side_effect = _reject_security(clean_count)
        with (
            patch.object(tokenizer_mod, "_native_core", sec_core),
            patch.object(unigram_mod, "uniqtoken_core", None),
            patch.object(tok_std.model, "_get_rust_trie", return_value=sentinel_trie),
        ):
            self.assertEqual(tok_std.encode_batch(mixed_batch), exp_mixed_tokens)
            self.assertEqual(tok_std.encode_to_ids_batch(mixed_batch), exp_mixed_ids)
            self.assertEqual([_snapshot(r) for r in tok_std.encode_with_offsets_batch(mixed_batch)], exp_mixed_offsets)
            self.assertEqual(tok_std.count_tokens_batch(mixed_batch), exp_mixed_counts)
        for batch_name in _BATCH_NATIVE_FN_NAMES:
            sec_spies[batch_name].assert_not_called()
        self.assertEqual(sec_spies["rust_encode_text_native"].call_count, 35)
        # encode_to_ids_batch falls back per-row (35 clean calls); count_tokens_batch delegates to it (+35).
        self.assertEqual(sec_spies["rust_encode_text_native_ids"].call_count, 70)
        self.assertEqual(sec_spies["rust_encode_text_native_with_offsets"].call_count, 35)
        sec_spies["rust_count_tokens"].assert_not_called()

        # 6. Genuine ValueError raised from an eligible native hook propagates (not swallowed).
        err_core, err_spies = _make_fake_native_core(side_effect=ValueError("native failure sentinel"))
        with (
            patch.object(tokenizer_mod, "_native_core", err_core),
            patch.object(unigram_mod, "uniqtoken_core", None),
            patch.object(tok_std.model, "_get_rust_trie", return_value=sentinel_trie),
        ):
            for label, fn in (
                ("encode", lambda: tok_std.encode("the quick")),
                ("encode_batch", lambda: tok_std.encode_batch(batch)),
                ("encode_to_ids", lambda: tok_std.encode_to_ids("the quick")),
                ("encode_to_ids_batch", lambda: tok_std.encode_to_ids_batch(batch)),
                ("encode_with_offsets", lambda: tok_std.encode_with_offsets("the quick")),
                ("encode_with_offsets_batch", lambda: tok_std.encode_with_offsets_batch(batch)),
                ("count_tokens", lambda: tok_std.count_tokens("the quick")),
                ("count_tokens_batch", lambda: tok_std.count_tokens_batch(batch)),
            ):
                with self.subTest(propagates=label):
                    with self.assertRaisesRegex(ValueError, "native failure sentinel"):
                        fn()
        for spy in err_spies.values():
            spy.assert_called_once()

    @unittest.skipUnless(HAS_RUST_MERGE_TABLE, SKIP_NATIVE_REASON)
    def test_rust_merge_table_malformed_inputs_and_mutation_isolation(self) -> None:
        native = tokenizer_mod._native_core
        assert native is not None
        table_cls = native.RustMergeTable

        for bad_entries in (
            {f"a{_SPACE}b": True},
            {f"a{_SPACE}b": -1},
            {f"a{_SPACE}b": 2**32},
        ):
            with self.subTest(bad_entries=bad_entries):
                with self.assertRaises((TypeError, OverflowError)):
                    table_cls(bad_entries)

        source: Dict[str, int] = {f"the{_SPACE}quick": 99}
        table = table_cls(source)
        trie = native.RustPrefixTrie(max_subword_len=16)
        trie.insert("the", -0.5, 1)
        trie.insert(f"{_SPACE}quick", -0.5, 2)
        trie.insert(f"{_SPACE}fox", -0.5, 3)

        source[f"the{_SPACE}quick{_SPACE}fox"] = 100
        source.clear()

        self.assertEqual(table.len(), 1)
        self.assertFalse(table.is_empty())
        self.assertEqual(
            native.rust_encode_text_native("the quick fox", trie, False, merge_table=table),
            [f"the{_SPACE}quick", f"{_SPACE}fox"],
        )

        # Pin dict-subclass extraction under pyo3 0.29 (`&Bound<'_, PyDict>` accepts subclasses).
        class _DictSubclass(dict):
            pass

        sub = _DictSubclass({f"the{_SPACE}quick": 99})
        sub_table = table_cls(sub)
        self.assertEqual(sub_table.len(), 1)
        self.assertFalse(sub_table.is_empty())

    @unittest.skipUnless(HAS_RUST_MERGE_TABLE, SKIP_NATIVE_REASON)
    def test_direct_rust_none_leaf_id_fails_pre_merge_without_partial_output(self) -> None:
        native = tokenizer_mod._native_core
        assert native is not None
        trie = native.RustPrefixTrie(max_subword_len=8)
        trie.insert("x", -1.0, None)
        trie.insert("y", -1.0, 1)
        table = native.RustMergeTable({"xy": 99})

        for label, fn in (
            ("ids_2_leaf", lambda: native.rust_encode_text_native_ids("xy", trie, False, merge_table=table)),
            (
                "offsets_2_leaf",
                lambda: native.rust_encode_text_native_with_offsets("xy", trie, False, merge_table=table),
            ),
            ("ids_1_leaf", lambda: native.rust_encode_text_native_ids("x", trie, False, merge_table=table)),
            (
                "offsets_1_leaf",
                lambda: native.rust_encode_text_native_with_offsets("x", trie, False, merge_table=table),
            ),
        ):
            with self.subTest(case=label):
                with self.assertRaises(ValueError) as ctx:
                    fn()
                self.assertIn("has no integer ID", str(ctx.exception))
                self.assertNotIn("merge_engine failed", str(ctx.exception))

        self.assertEqual(native.rust_encode_text_native("xy", trie, False, merge_table=table), ["xy"])
        self.assertEqual(native.rust_count_tokens("xy", trie, False, merge_table=table), 1)

    # ------------------------------------------------------------------
    # Group D — Positional backward compatibility & export contract
    # ------------------------------------------------------------------

    @unittest.skipUnless(HAS_RUST_MERGE_TABLE, SKIP_NATIVE_REASON)
    def test_all_eight_native_functions_accept_positional_calls_without_merge_table(self) -> None:
        native = tokenizer_mod._native_core
        assert native is not None
        trie = native.RustPrefixTrie(max_subword_len=16)
        trie.insert("the", -0.5, 1)
        trie.insert(f"{_SPACE}quick", -0.5, 2)
        text = "the quick"
        texts = [text, "the quick"]
        common = (False, _SPACE, True, True, False, False, False, False)

        self.assertEqual(native.rust_encode_text_native(text, trie, *common), ["the", f"{_SPACE}quick"])
        self.assertEqual(
            native.rust_encode_text_native_batch(texts, trie, *common),
            [["the", f"{_SPACE}quick"], ["the", f"{_SPACE}quick"]],
        )
        self.assertEqual(native.rust_encode_text_native_ids(text, trie, *common), [1, 2])
        self.assertEqual(native.rust_encode_text_native_ids_batch(texts, trie, *common), [[1, 2], [1, 2]])
        self.assertEqual(
            native.rust_encode_text_native_with_offsets(text, trie, *common),
            [("the", 1, 0, 3), (f"{_SPACE}quick", 2, 3, 9)],
        )
        self.assertEqual(
            native.rust_encode_text_native_with_offsets_batch(texts, trie, *common),
            [
                [("the", 1, 0, 3), (f"{_SPACE}quick", 2, 3, 9)],
                [("the", 1, 0, 3), (f"{_SPACE}quick", 2, 3, 9)],
            ],
        )
        self.assertEqual(native.rust_count_tokens(text, trie, *common), 2)
        self.assertEqual(native.rust_count_tokens_batch(texts, trie, *common), [2, 2])

    @unittest.skipUnless(HAS_RUST_MERGE_TABLE, SKIP_NATIVE_REASON)
    def test_rust_merge_table_export_contract(self) -> None:
        uniqtoken = importlib.import_module("uniqtoken")
        uniqtoken_core = importlib.import_module("uniqtoken_core")
        native_sub = importlib.import_module("uniqtoken_core.uniqtoken_core")

        self.assertIn("RustMergeTable", uniqtoken_core.__all__)
        self.assertNotIn("RustMergeTable", uniqtoken.__all__)
        self.assertNotIn("_experimental_merge_plan", uniqtoken_core.__all__)
        # Matches tests/test_native_merge_engine.py:51-58 and crates/uniqtoken_core/src/lib.rs:46:
        # uniqtoken_core/__init__.py re-exports only __all__, so _experimental_merge_plan stays
        # absent from the wrapper package and present only on the compiled submodule.
        self.assertFalse(hasattr(uniqtoken_core, "_experimental_merge_plan"))
        self.assertTrue(hasattr(native_sub, "_experimental_merge_plan"))


if __name__ == "__main__":
    unittest.main()
