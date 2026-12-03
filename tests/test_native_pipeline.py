"""Differential tests: fused native pipeline vs the full Python pipeline.

The native path (rust_encode_text_native / _batch) is only taken when
``CustomTokenizer._native_pipeline_kwargs`` gates it in. These tests pin the
gate's correctness: for every probed input the native-enabled tokenizer must
produce exactly the output of the Python-only pipeline, and gate-negative
configurations must route through Python automatically.
"""

from __future__ import annotations

import dataclasses
import random
from typing import List
from unittest.mock import patch

import pytest

import uniqtoken.tokenizer as tokenizer_module
from uniqtoken.batch_collator import BatchCollator
from uniqtoken.byte_codec import ByteFallbackEngine
from uniqtoken.pre_tokenizer import Normalizer, RegexPreTokenizer
from uniqtoken.tokenizer import CustomTokenizer
from uniqtoken.unigram_trainer import UnigramModel

try:
    HAS_NATIVE = hasattr(tokenizer_module._native_core, "rust_encode_text_native")
except AttributeError:
    HAS_NATIVE = False

CORPUS = [
    "The transformer architecture relies on subword tokenization to compress sequence length.",
    "Exact offset alignment is essential for accurate span extraction and structured decoding.",
    "Cost is $1,499.99 for iPhone 15 Pro (visit https://apple.com, or email dev@apple.com)!",
    "Hex literals like 0xDEADBEEF and 0b1010 and numbers 12345678 stay unsplit.",
    "Emoji test: 👨‍👩‍👧‍👦 family and 👍🏽 thumbs up",
    "我喜欢自然语言处理 and नमस्ते दुनिया",
    "<|user|> Calculate 1.5e-10 + 42 = ? <|endoftext|>",
    "def compute_sum(a: int, b: int) -> int:\n    return a + b  # 100% precision",
]

TRICKY_TEXTS = [
    "",
    " ",
    "plain english sentence with spaces.",
    "NFKC ligature ﬁle ＜fullwidth＞ ｜ vertical bar",
    "<|endoftext|> smuggled <|custom|> tokens",
    "escaped control <\\|endoftext\\|> literal",
    "email me at dev@example.com or https://rust-lang.org/docs",
    "hex 0xDEADBEEF and bin 0b1010 and num 1234567",
    "emoji 👨‍👩‍👧‍👦 family 👍🏽 done",
    "cjk 我喜欢自然语言处理 and hindi हिन्दी",
    "metaspace literal ▁ inside text",
    "private use \ue000\ue001 characters",
    "tabs\tand\nnewlines\r\nand   multi  spaces",
    "…em dash—test",
    "<|>",
    "a<|b",
    "<|unclosed",
    "<|user|>",
]


class _NativeDisabled:
    """Context manager: temporarily disables the native fast path on a tokenizer."""

    def __init__(self, tok: CustomTokenizer):
        self._tok = tok

    def __enter__(self) -> CustomTokenizer:
        self._tok._native_pipeline_kwargs = lambda: None  # type: ignore[method-assign]
        return self._tok

    def __exit__(self, *exc: object) -> None:
        del self._tok._native_pipeline_kwargs


@pytest.mark.skipif(not HAS_NATIVE, reason="native rust_encode_text_native not available")
class TestNativePipelineParity:
    @staticmethod
    def _make() -> CustomTokenizer:
        return CustomTokenizer.train_from_corpus(
            corpus=CORPUS * 5, target_vocab_size=400, min_frequency=1, verbose=False
        )

    def _compare(self, tok: CustomTokenizer, texts: List[str]) -> None:
        """Every public API must agree bit-for-bit with the Python-only pipeline."""
        with _NativeDisabled(tok) as py_tok:
            ref_tokens = [py_tok.encode(t) for t in texts]
            ref_ids = [py_tok.encode_to_ids(t) for t in texts]
            ref_batch_ids = py_tok.encode_to_ids_batch(texts)
            ref_collator = BatchCollator(py_tok).batch_encode(texts, padding=False, add_special_tokens=False).input_ids

        for text, ref in zip(texts, ref_tokens):
            assert tok.encode(text) == ref, f"token mismatch for {text!r}"
        for text, ref_ids_item in zip(texts, ref_ids):
            assert tok.encode_to_ids(text) == ref_ids_item, f"id mismatch for {text!r}"
        assert tok.encode_to_ids_batch(texts) == ref_batch_ids
        assert BatchCollator(tok).batch_encode(texts, padding=False, add_special_tokens=False).input_ids == ref_collator

    def test_tricky_texts_parity(self) -> None:
        self._compare(self._make(), TRICKY_TEXTS)

    def test_corpus_parity(self) -> None:
        self._compare(self._make(), CORPUS)

    def test_fuzz_parity(self) -> None:
        rng = random.Random(1234)
        alphabet = [
            "a",
            "Z",
            "the",
            " ",
            "  ",
            ".",
            "0",
            "1",
            "42",
            "<",
            "|",
            ">",
            "<|",
            "|>",
            "<|endoftext|>",
            "｜",
            "＜",
            "ﬁ",
            "\ue000",
            "▁",
            "é",
            "我",
            "👨",
            "‍",
            "\t",
            "\n",
            "#",
            "@",
            "0x",
            "-",
            "",
        ]
        texts = ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 24))) for _ in range(500)]
        self._compare(self._make(), texts)

    def test_collator_default_settings_parity(self) -> None:
        tok = self._make()
        texts = TRICKY_TEXTS[2:10]
        with _NativeDisabled(tok) as py_tok:
            ref = BatchCollator(py_tok).batch_encode(texts, padding=True, add_special_tokens=True)
        got = BatchCollator(tok).batch_encode(texts, padding=True, add_special_tokens=True)
        assert got.input_ids == ref.input_ids
        assert got.attention_mask == ref.attention_mask
        assert got.tokens == ref.tokens

    def test_specials_allowed_bypasses_native(self) -> None:
        tok = self._make()
        text = "<|user|> hello world"
        assert tok._native_pipeline_kwargs() is not None  # gate is open by default
        with _NativeDisabled(tok) as py_tok:
            ref = py_tok.encode(text, allowed_special="all")
        assert tok.encode(text, allowed_special="all") == ref


class TestNativeGateSelection:
    """Gate must close for every config the native pipeline cannot reproduce."""

    def test_pretok_parity_matrix(self) -> None:
        assert RegexPreTokenizer()._native_pretok_parity is True
        assert RegexPreTokenizer(digit_chunk_size=3)._native_pretok_parity is False
        assert RegexPreTokenizer(hex_literals=False)._native_pretok_parity is False
        assert RegexPreTokenizer(split_digits=True)._native_pretok_parity is False
        assert RegexPreTokenizer(preset="code")._native_pretok_parity is False
        assert RegexPreTokenizer(preset="math")._native_pretok_parity is False
        assert RegexPreTokenizer(split_punctuation=False)._native_pretok_parity is False
        assert RegexPreTokenizer(space_char=" ")._native_pretok_parity is False

    def test_casefold_disables_native(self) -> None:
        tok = CustomTokenizer.train_from_corpus(
            corpus=CORPUS * 3, target_vocab_size=500, min_frequency=1, verbose=False
        )
        assert tok._native_pipeline_kwargs() is not None
        tok.normalizer = type(tok.normalizer)(casefold=True)
        assert tok._native_pipeline_kwargs() is None

    def test_non_pipe_specials_disables_native(self) -> None:
        tok = CustomTokenizer.train_from_corpus(
            corpus=CORPUS * 3, target_vocab_size=500, min_frequency=1, verbose=False
        )
        assert tok._native_pipeline_kwargs() is not None
        # Replace the model object (the documented cache-invalidation path) with
        # one carrying a special token that lacks the <|...|> form.
        tok.model = dataclasses.replace(
            tok.model,
            vocab={**tok.model.vocab, "custom_token_without_pipes": -10.0},
            token_to_id={**tok.model.token_to_id, "custom_token_without_pipes": tok.vocab_size},
            id_to_token={**tok.model.id_to_token, tok.vocab_size: "custom_token_without_pipes"},
            special_tokens=list(tok.model.special_tokens) + ["custom_token_without_pipes"],
        )
        assert tok._native_pipeline_kwargs() is None

    def test_batch_falls_back_when_any_text_needs_security(self) -> None:
        tok = CustomTokenizer.train_from_corpus(
            corpus=CORPUS * 3, target_vocab_size=500, min_frequency=1, verbose=False
        )
        texts = ["clean text", "<|endoftext|> smuggled", "more clean text"]
        with _NativeDisabled(tok) as py_tok:
            ref = py_tok.encode_to_ids_batch(texts)
        assert tok.encode_to_ids_batch(texts) == ref


class _PurePythonOracle:
    """Context manager: disables all compiled Rust hooks (pipeline, pre-tokenizer, normalizer, Viterbi)."""

    def __init__(self, tok: CustomTokenizer):
        self._tok = tok
        self._orig_tok_core = None
        self._orig_pre_norm = False
        self._orig_pre_core = None
        self._orig_ut_flag = False
        self._orig_ut_core = None

    def __enter__(self) -> CustomTokenizer:
        import uniqtoken.pre_tokenizer as pre_mod
        import uniqtoken.unigram_trainer as ut_mod

        self._orig_tok_core = tokenizer_module._native_core
        self._orig_pre_norm = pre_mod._HAS_RUST_NORM
        self._orig_pre_core = pre_mod._uniqtoken_core
        self._orig_ut_flag = ut_mod._HAS_UNIQTOKEN_CORE
        self._orig_ut_core = ut_mod.uniqtoken_core

        tokenizer_module._native_core = None  # type: ignore[assignment]
        pre_mod._HAS_RUST_NORM = False
        pre_mod._uniqtoken_core = None  # type: ignore[assignment]
        ut_mod._HAS_UNIQTOKEN_CORE = False
        ut_mod.uniqtoken_core = None  # type: ignore[assignment]
        return self._tok

    def __exit__(self, *exc: object) -> None:
        import uniqtoken.pre_tokenizer as pre_mod
        import uniqtoken.unigram_trainer as ut_mod

        tokenizer_module._native_core = self._orig_tok_core
        pre_mod._HAS_RUST_NORM = self._orig_pre_norm
        pre_mod._uniqtoken_core = self._orig_pre_core
        ut_mod._HAS_UNIQTOKEN_CORE = self._orig_ut_flag
        ut_mod.uniqtoken_core = self._orig_ut_core


@pytest.mark.skipif(not HAS_NATIVE, reason="native rust_encode_text_native not available")
class TestIssue154ScannerParity:
    """Independent Python-regex differential pre-tokenizer, Unicode-category, offset, and hygiene parity (Issue #154)."""

    EDGE_CASES = [
        "",
        " ",
        "\t\n\r\x1c\x1d\x1e\x1f ",
        "\u2581",
        "\u2581\u2581",
        "\u2581\u2581word",
        "\u2581\u2581#tag",
        "\u2581#tag",
        "\u2581#.",
        "\u2581@user",
        "\u2581@!",
        "\u2581.",
        "\u2581_",
        "\u2581<|user|>",
        "\u2581\U0001f680",
        "\u25810x1A",
        "\u25810b1010",
        "\u25810b2",
        "\u25810xG",
        "\u25811234",
        "0xdeadBEEF+0b10110+0b2+0x+1234567",
        "foo+bar@baz.com",
        "\u2581foo+bar@baz.com",
        "dev@apple.com",
        "\u2581dev@apple.com",
        "_a@b.com",
        "+@b.com",
        "123@b.com",
        "0x1A@b.com",
        "a+b@nodot+c@ok.com",
        "dev@apple.com@other.com",
        "foo.bar@baz",
        "https://apple.com",
        "https://ab.com/x?y=1#z",
        "https://a.com/x?y=1#z",
        "\u2581https://apple.com",
        "ahttp://ab.com",
        "(https://apple.com)",
        "http://foo@bar.com",
        "http://foo.1234567@b.com",
        "http://localhost/foo@bar.com",
        "<|endoftext|> <|user|> <|> a<|b <|unclosed <|a b|>",
        "x\x1c\x1d\x1e\x1fy",
        "\U0001f469\u200d\U0001f4bb\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466\U0001f44d\U0001f3fd\u270c\U0001f3fb\u2600\ufe0f\u2600\ufe0e\U0001f680\u200da",
        "a\u4e2db",
        "\u4e2da",
        "\u2581a\u4e2d",
        "\u2581\u4e2da",
        "\u4e2d'a",
        "a\u4e2d'b",
        "foo'bar foo\u2019bar foo' foo''bar don't've",
        "\u2161\u2162\u2460 12\u0663\u0664 \u0661\u0662\u0663\u0664 a\u0301b \u0928\u092e\u0938\u094d\u0924\u0947 \u0c36\u0c4d\u0c30\u0c40\u0c36\u0c48\u0c32\u0c02",
        "foo_bar \u2581foo_bar _foo_",
    ]

    def test_rust_pre_tokenize_matches_pure_python_regex_edge_cases(self) -> None:
        py_pre = RegexPreTokenizer()
        native = tokenizer_module._native_core
        assert native is not None
        for sample in self.EDGE_CASES:
            # The offset pre-tokenizer always uses its Python regex.
            py_tokens = py_pre.pre_tokenize_with_offsets(sample)
            py_chunks = [pt.text for pt in py_tokens]
            assert "".join(sample[pt.start : pt.end] for pt in py_tokens) == sample
            rust_chunks = native.rust_pre_tokenize(sample)
            assert rust_chunks == py_chunks, f"pre_tokenize mismatch for {sample!r}"

    def test_native_tokens_ids_and_offsets_parity_edge_cases(self) -> None:
        tok = TestNativePipelineParity._make()
        assert tok._native_pipeline_kwargs() is not None
        # A fresh model keeps Python's cached segmentations out of the native offset comparison.
        oracle = CustomTokenizer(tok.normalizer, tok.pre_tokenizer, dataclasses.replace(tok.model))
        with _PurePythonOracle(oracle) as py_tok:
            assert py_tok._native_pipeline_kwargs() is None
            assert py_tok.model._get_rust_trie() is None
            ref_tokens = [py_tok.encode(t) for t in self.EDGE_CASES]
            ref_ids = [py_tok.encode_to_ids(t) for t in self.EDGE_CASES]
            ref_offsets = [
                [(item.text, item.id, item.raw_span) for item in py_tok.encode_with_offsets(t)] for t in self.EDGE_CASES
            ]
            ref_ctrl = py_tok.encode("<|a\x1cb|>")
        for sample, exp_toks, exp_ids, exp_off in zip(self.EDGE_CASES, ref_tokens, ref_ids, ref_offsets):
            assert tok.encode(sample) == exp_toks, f"fused vs Python token mismatch for {sample!r}"
            assert tok.encode(sample) == [item[0] for item in exp_off], f"token/offset mismatch for {sample!r}"
            assert tok.encode_to_ids(sample) == exp_ids, f"fused vs Python id mismatch for {sample!r}"
            assert tok.encode_to_ids(sample) == [item[1] for item in exp_off], f"id/offset mismatch for {sample!r}"
            got_off = [(item.text, item.id, item.raw_span) for item in tok.encode_with_offsets(sample)]
            assert got_off == exp_off, f"offset mismatch for {sample!r}"
        assert tok.encode("<|a\x1cb|>") == ref_ctrl
        assert tok.encode_batch(self.EDGE_CASES) == ref_tokens
        assert tok.encode_to_ids_batch(self.EDGE_CASES) == ref_ids

        # Rows with control-token syntax send the whole mixed batch through per-row encoding.
        eligible = [i for i, text in enumerate(self.EDGE_CASES) if not tok._requires_python_security(text)]
        texts = [self.EDGE_CASES[i] for i in eligible]
        native = tokenizer_module._native_core
        assert native is not None
        with patch.object(native, "rust_encode_text_native_batch", wraps=native.rust_encode_text_native_batch) as batch:
            assert tok.encode_batch(texts) == [ref_tokens[i] for i in eligible]
            batch.assert_called_once()
        with patch.object(
            native, "rust_encode_text_native_ids_batch", wraps=native.rust_encode_text_native_ids_batch
        ) as ids_batch:
            assert tok.encode_to_ids_batch(texts) == [ref_ids[i] for i in eligible]
            ids_batch.assert_called_once()

    @pytest.mark.parametrize("byte_fallback", [False, True])
    def test_url_boundary_tokens_ids_and_raw_spans(self, byte_fallback: bool) -> None:
        url = "http://ab.co"
        pieces = ["<|unk|>", url, "http", ":", "/", "ab", ".", "co", "\u203f", "!", "α"]
        vocab = dict.fromkeys(pieces, -1.0)
        if byte_fallback:
            vocab.update({ByteFallbackEngine.byte_to_token(i): -20.0 for i in range(256)})
        ids = {piece: i for i, piece in enumerate(vocab)}
        model = UnigramModel(vocab, ids, dict(enumerate(vocab)), ["<|unk|>"], byte_fallback=byte_fallback)
        tok = CustomTokenizer(Normalizer(), RegexPreTokenizer(), model)
        # UNDERTIE and punctuation end the URL. A Unicode letter continues the word.
        cases = [
            (url + "\u203f", [url, "\u203f"]),
            (url, [url]),
            (url + "!", [url, "!"]),
            (url + "α", ["http", ":", "/", "/", "ab", ".", "co", "α"]),
        ]
        for text, expected in cases:
            assert tok.encode(text) == expected
            assert tok.encode_to_ids(text) == [ids[piece] for piece in expected]
            offsets = tok.encode_with_offsets(text)
            start = 0
            for token, piece in zip(offsets, expected):
                end = start + len(piece)
                assert (token.text, token.id, token.raw_span) == (piece, ids[piece], (start, end))
                start = end
            assert len(offsets) == len(expected) and start == len(text)
        assert tok.encode_batch([text for text, _ in cases]) == [expected for _, expected in cases]
        assert tok.encode_to_ids_batch([text for text, _ in cases]) == [
            [ids[piece] for piece in expected] for _, expected in cases
        ]
