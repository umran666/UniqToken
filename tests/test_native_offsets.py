"""Parity and fuzz tests for fused native raw-text offset tracking (Issue #156)."""

from __future__ import annotations

import dataclasses
from typing import Any, List
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import uniqtoken.tokenizer as tokenizer_module

try:
    from benchmarks.canonical_benchmark import FIXTURES as ORACLE_FIXTURES, reference_raw_spans
except ModuleNotFoundError:
    from benchmarks.profile_hot_paths import FIXTURES as ORACLE_FIXTURES, reference_raw_spans
from uniqtoken.byte_codec import ByteFallbackEngine
from uniqtoken.pre_tokenizer import Normalizer, RegexPreTokenizer
from uniqtoken.tokenizer import CustomTokenizer, Token
from uniqtoken.unigram_trainer import UnigramModel

try:
    HAS_NATIVE_OFFSETS = hasattr(tokenizer_module._native_core, "rust_encode_text_native_with_offsets")
except AttributeError:
    HAS_NATIVE_OFFSETS = False

CORPUS = [
    "The transformer architecture relies on subword tokenization to compress sequence length.",
    "Exact offset alignment is essential for accurate span extraction and structured decoding.",
    "Cost is $1,499.99 for iPhone 15 Pro (visit https://apple.com, or email dev@apple.com)!",
    "Hex literals like 0xDEADBEEF and 0b1010 and numbers 12345678 stay unsplit.",
    "Emoji test: 👨‍👩‍👧‍👦 family and 👍🏽 thumbs up",
    "मैं हिंदी और संस्कृत भी पढ़ता हूँ। 我喜欢自然语言处理 한국어 데이터",
    "<|user|> Calculate 1.5e-10 + 42 = ? <|endoftext|>",
    "def compute_sum(a: int, b: int) -> int:\n    return a + b  # 100% precision",
]


class _NativeDisabled:
    """Temporarily disables the fused CustomTokenizer native gate while leaving Python oracle intact."""

    def __init__(self, tok: CustomTokenizer):
        self._tok = tok

    def __enter__(self) -> CustomTokenizer:
        self._tok._native_pipeline_kwargs = lambda: None  # type: ignore[method-assign]
        return self._tok

    def __exit__(self, *exc: object) -> None:
        del self._tok._native_pipeline_kwargs


class _PurePythonOracle:
    """Disables every native Rust hook (pipeline, normalizer, pre-tokenizer, Viterbi)."""

    def __init__(self, tok: CustomTokenizer):
        self._tok = tok
        self._orig_tok_core: Any = None
        self._orig_pre_norm: bool = False
        self._orig_pre_core: Any = None
        self._orig_ut_flag: bool = False
        self._orig_ut_core: Any = None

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


def _snapshot(tokens: List[Token]) -> list[tuple[str, int, tuple[int, int]]]:
    return [(t.text, t.id, t.raw_span) for t in tokens]


def _make_tokenizer(**norm_kwargs: object) -> CustomTokenizer:
    tok = CustomTokenizer.train_from_corpus(corpus=CORPUS * 4, target_vocab_size=400, min_frequency=1, verbose=False)
    if norm_kwargs:
        tok.normalizer = Normalizer(**norm_kwargs)  # type: ignore[arg-type]
    return tok


_SHARED_TOK = _make_tokenizer()


def _assert_matches_python_and_oracle(tok: CustomTokenizer, text: str, check_oracle: bool = True) -> None:
    got = tok.encode_with_offsets(text)
    assert isinstance(got, list)
    assert all(isinstance(item, Token) for item in got)

    oracle = CustomTokenizer(tok.normalizer, tok.pre_tokenizer, dataclasses.replace(tok.model))
    with _PurePythonOracle(oracle) as py_tok:
        expected = py_tok.encode_with_offsets(text)

    assert _snapshot(got) == _snapshot(expected), f"offset parity mismatch on {text!r}"
    if check_oracle and not any(0xD800 <= ord(c) <= 0xDFFF for c in text):
        expected_spans = reference_raw_spans(tok, text, [item.text for item in got])
        assert [item.raw_span for item in got] == expected_spans, f"oracle span mismatch on {text!r}"


@pytest.mark.skipif(not HAS_NATIVE_OFFSETS, reason="native rust_encode_text_native_with_offsets not available")
class TestNativeFusedOffsets:
    SAMPLES = [
        "",
        " ",
        "The quick brown fox jumps over 42 lazy dogs.",
        "def f(x: int) -> int:\n    return x + 1\t# comment",
        # NFKC expanding & contracting Unicode
        "ﬁ ﬂ ﬃ ² ³ ½ Å Ω",
        "Cafe\u0301 na\u00efve A\u030a A\u030a\u0323 \u030aA\u0301",
        # Hangul Jamo + precomposed + Indic conjuncts + CJK
        "\u1100\u1161\u11a8 가나다 नमस्ते क् श्रीशैलम 中文日本語",
        # Emoji ZWJ clusters, skin tones, regional indicators, variation selectors
        "👩\u200d💻 👨‍👩‍👧‍👦 👍🏽 ✌🏻 ☀\ufe0f ☀\ufe0e 🇦🇧",
        # Punctuation, unicode spaces, literals
        "…em—dash–test\u00a0\u3000\"quote\" 'single'",
        # Security / escape triggers
        "<|endoftext|> smuggled <|user|> token",
        "\uff1c\uff5cunk\uff5c\uff1e fullwidth smuggle",
        "private \ue000 and \ue001 metaspace \u2581",
        "a<|b <|unclosed <|> <\\|endoftext\\|>",
        # Lone surrogates
        "\ud800",
        "prefix \ud800 middle \udfff suffix",
    ]

    def test_single_tricky_unicode_and_canonical_fixtures(self) -> None:
        tok = _SHARED_TOK
        assert tok._native_pipeline_kwargs() is not None
        for sample in self.SAMPLES + list(ORACLE_FIXTURES.values()):
            _assert_matches_python_and_oracle(tok, sample)

    def test_native_hook_actually_invoked_on_safe_inputs(self) -> None:
        tok = _SHARED_TOK
        native = tokenizer_module._native_core
        assert native is not None
        with patch.object(
            native,
            "rust_encode_text_native_with_offsets",
            wraps=native.rust_encode_text_native_with_offsets,
        ) as fn:
            res = tok.encode_with_offsets("Cafe\u0301 😀 hello world ﬁ!")
            fn.assert_called_once()
        assert len(res) > 0
        assert res[0].raw_span[0] == 0
        assert res[-1].raw_span[1] == len("Cafe\u0301 😀 hello world ﬁ!")

    def test_byte_fallback_multibyte_chars_share_source_span(self) -> None:
        # Vocab deliberately excludes multi-byte characters so they trigger byte fallback.
        pieces = ["<|unk|>", "a", "▁"] + [ByteFallbackEngine.byte_to_token(b) for b in range(256)]
        vocab = dict.fromkeys(pieces, -10.0)
        vocab["a"] = -1.0
        vocab["▁"] = -1.0
        ids = {p: i for i, p in enumerate(vocab)}
        model = UnigramModel(vocab, ids, dict(enumerate(vocab)), ["<|unk|>"], byte_fallback=True)
        tok = CustomTokenizer(Normalizer(), RegexPreTokenizer(), model)

        # 1-byte 'a', 2-byte 'é' (NFC), 2-char decomposed 'e\u0301' -> 'é' (0..2), 3-byte '中', 4-byte '😀'
        text = "a e\u0301 中 😀"
        got = tok.encode_with_offsets(text)
        _assert_matches_python_and_oracle(tok, text)

        # Every UTF-8 byte token of the decomposed e\u0301 (indices 2..4) and 😀 (indices 7..8) shares the char span.
        byte_tokens = [t for t in got if t.text.startswith("<0x")]
        assert len(byte_tokens) == 2 + 3 + 4  # é (2 bytes) + 中 (3 bytes) + 😀 (4 bytes)
        assert [t.raw_span for t in byte_tokens[:2]] == [(2, 4), (2, 4)]
        assert [t.raw_span for t in byte_tokens[2:5]] == [(5, 6), (5, 6), (5, 6)]
        assert [t.raw_span for t in byte_tokens[5:9]] == [(7, 8), (7, 8), (7, 8), (7, 8)]

    @pytest.mark.parametrize(
        "norm_kwargs",
        [
            {"strip_whitespace": True},
            {"collapse_whitespaces": True},
            {"lowercase": True},
            {"normalize_punctuation": True},
            {"normalize_unicode": False},
            {"normalize_unicode_spaces": False},
            {
                "lowercase": True,
                "collapse_whitespaces": True,
                "strip_whitespace": True,
                "normalize_punctuation": True,
            },
            {"casefold": True},
        ],
    )
    def test_normalizer_flag_variants(self, norm_kwargs: dict[str, object]) -> None:
        tok = _make_tokenizer(**norm_kwargs)
        inputs = [
            "",
            "   ",
            "  Hello\t  WORLD!  ",
            "Cafe\u0301\u00a0“Quote”—Test…  \t\n",
            "ﬁancée \U0001f469\u200d\U0001f4bb",
        ]
        for text in inputs:
            _assert_matches_python_and_oracle(tok, text, check_oracle=False)
            assert (
                _snapshot(tok.encode_with_offsets(text))
                == [_snapshot(row) for row in tok.encode_with_offsets_batch([text])][0]
            )

    @pytest.mark.parametrize("batch_size", [0, 1, 10, 100])
    def test_batch_sizes_and_num_workers(self, batch_size: int) -> None:
        tok = _SHARED_TOK
        texts = [
            self.SAMPLES[i % (len(self.SAMPLES) - 2)]  # avoid lone surrogates/mixed security on first pass
            for i in range(batch_size)
        ]
        expected = [_snapshot(tok.encode_with_offsets(t)) for t in texts]
        assert [_snapshot(row) for row in tok.encode_with_offsets_batch(texts)] == expected
        assert [_snapshot(row) for row in tok.encode_with_offsets_batch(texts, num_workers=1)] == expected
        assert [_snapshot(row) for row in tok.encode_with_offsets_batch(tuple(texts))] == expected

    def test_large_byte_batch_hits_rayon_threshold_with_parity(self) -> None:
        tok = _SHARED_TOK
        native = tokenizer_module._native_core
        assert native is not None
        doc = "Cafe\u0301 \u0928\u092e\u0938\u094d\u0924\u0947 \u4e16\u754c \U0001f469\u200d\U0001f4bb hello ﬁ! " * 25
        texts = [f"{doc} row-{i}" for i in range(20)]
        assert sum(len(t.encode("utf-8")) for t in texts) > 16_384

        with patch.object(
            native,
            "rust_encode_text_native_with_offsets_batch",
            wraps=native.rust_encode_text_native_with_offsets_batch,
        ) as batch_fn:
            got = tok.encode_with_offsets_batch(texts)
            batch_fn.assert_called_once()

        with _NativeDisabled(tok) as py_tok:
            expected = py_tok.encode_with_offsets_batch(texts)

        assert [_snapshot(row) for row in got] == [_snapshot(row) for row in expected]

        # num_workers=1 skips fused Rayon batch path and stays sequential
        with patch.object(
            native,
            "rust_encode_text_native_with_offsets_batch",
            wraps=native.rust_encode_text_native_with_offsets_batch,
        ) as batch_fn:
            got_seq = tok.encode_with_offsets_batch(texts, num_workers=1)
            batch_fn.assert_not_called()
        assert [_snapshot(row) for row in got_seq] == [_snapshot(row) for row in expected]

    def test_mixed_security_and_non_default_policy_fallbacks(self) -> None:
        tok = _SHARED_TOK
        mixed = ["clean text", "<|endoftext|> marker", "another clean text"]
        with _NativeDisabled(tok) as py_tok:
            assert [_snapshot(r) for r in tok.encode_with_offsets_batch(mixed)] == [
                _snapshot(r) for r in py_tok.encode_with_offsets_batch(mixed)
            ]

        for action in ("escape", "ignore"):
            got = tok.encode_with_offsets("<|user|> hello", allowed_special="all", disallowed_special_action=action)
            with _NativeDisabled(tok) as py_tok:
                exp = py_tok.encode_with_offsets(
                    "<|user|> hello", allowed_special="all", disallowed_special_action=action
                )
            assert _snapshot(got) == _snapshot(exp)

        with pytest.raises(ValueError, match="Security Exception"):
            tok.encode_with_offsets("<|endoftext|>", disallowed_special_action="raise")

        # dropout_prob > 0 falls back cleanly and preserves exact span tiling
        tok_reg = tok.encode_with_offsets("The quick brown fox", dropout_prob=0.5)
        assert tok_reg[0].raw_span[0] == 0
        assert tok_reg[-1].raw_span[1] == len("The quick brown fox")

    def test_non_native_config_and_superbpe_cross_word_fallbacks(self) -> None:
        tok = _make_tokenizer()

        # _get_rust_trie() returning None falls back cleanly
        with patch.object(tok.model, "_get_rust_trie", return_value=None):
            _assert_matches_python_and_oracle(tok, "The quick brown fox 12345!")
            assert [_snapshot(r) for r in tok.encode_with_offsets_batch(["The quick", "fox"])] == [
                _snapshot(tok.encode_with_offsets("The quick")),
                _snapshot(tok.encode_with_offsets("fox")),
            ]

        # Non-parity pre-tokenizer (split_digits=True)
        digit_tok = CustomTokenizer(Normalizer(), RegexPreTokenizer(split_digits=True), dataclasses.replace(tok.model))
        assert digit_tok._native_pipeline_kwargs() is None
        _assert_matches_python_and_oracle(digit_tok, "Order 12345 ready!", check_oracle=False)

        # Non-pipe special token disables native
        extra_id = max(tok.model.token_to_id.values()) + 1
        non_pipe_model = dataclasses.replace(
            tok.model,
            vocab={**tok.model.vocab, "<custom_sep>": -10.0},
            token_to_id={**tok.model.token_to_id, "<custom_sep>": extra_id},
            id_to_token={**tok.model.id_to_token, extra_id: "<custom_sep>"},
            special_tokens=list(tok.model.special_tokens) + ["<custom_sep>"],
        )
        non_pipe_tok = CustomTokenizer(tok.normalizer, tok.pre_tokenizer, non_pipe_model)
        assert non_pipe_tok._native_pipeline_kwargs() is None
        _assert_matches_python_and_oracle(non_pipe_tok, "hello <custom_sep> world", check_oracle=False)

        # SuperBPE cross-word merges: fused native when RustMergeTable exists, fallback otherwise
        new_id = max(tok.model.token_to_id.values()) + 1
        merged_tok = "The▁quick"
        model = dataclasses.replace(
            tok.model,
            vocab={**tok.model.vocab, merged_tok: -0.1},
            token_to_id={**tok.model.token_to_id, merged_tok: new_id},
            id_to_token={**tok.model.id_to_token, new_id: merged_tok},
        )
        sbp_tok = CustomTokenizer(tok.normalizer, tok.pre_tokenizer, model)
        got = sbp_tok.encode_with_offsets("The quick fox")
        if getattr(tokenizer_module._native_core, "RustMergeTable", None) is not None:
            kwargs = sbp_tok._native_pipeline_kwargs()
            assert kwargs is not None and "merge_table" in kwargs
            with patch.object(tokenizer_module, "_native_core", None):
                py_got = sbp_tok.encode_with_offsets("The quick fox")
            assert _snapshot(got) == _snapshot(py_got)
            fast_tok = CustomTokenizer(
                sbp_tok.normalizer,
                sbp_tok.pre_tokenizer,
                model,
                merge_engine="fast",
            )
            assert fast_tok._native_pipeline_kwargs() is None
            assert _snapshot(got) == _snapshot(fast_tok.encode_with_offsets("The quick fox"))
        else:
            assert sbp_tok._native_pipeline_kwargs() is None
            assert _snapshot(got) == _snapshot(
                CustomTokenizer(
                    sbp_tok.normalizer,
                    sbp_tok.pre_tokenizer,
                    dataclasses.replace(model),
                ).encode_with_offsets("The quick fox")
            )

    def test_byte_fallback_disabled_unknown_chars_and_covered_native(self) -> None:
        # 1. byte_fallback=False with unk_token in vocab emits <unk> via Python fallback
        vocab_unk = {"<|unk|>": -10.0, "h": -1.0, "i": -1.0, "▁": -1.0}
        ids_unk = {tok: i for i, tok in enumerate(sorted(vocab_unk))}
        model_unk = UnigramModel(
            vocab_unk,
            ids_unk,
            {i: tok for tok, i in ids_unk.items()},
            ["<|unk|>"],
            byte_fallback=False,
        )
        tok_unk = CustomTokenizer(Normalizer(), RegexPreTokenizer(), model_unk)
        assert tok_unk.model._get_rust_trie() is None

        text = "hi ∑ hi"
        got = tok_unk.encode_with_offsets(text)
        assert any(t.text == "<|unk|>" and t.raw_span == (3, 4) for t in got)
        _assert_matches_python_and_oracle(tok_unk, text, check_oracle=False)
        assert [_snapshot(r) for r in tok_unk.encode_with_offsets_batch([text, "hi"])] == [
            _snapshot(got),
            _snapshot(tok_unk.encode_with_offsets("hi")),
        ]

        # 2. byte_fallback=False without unk_token routes covered text natively through Rust
        vocab_cov = {"a": -1.0, "b": -1.0, "▁": -1.0}
        ids_cov = {tok: i for i, tok in enumerate(sorted(vocab_cov))}
        model_cov = UnigramModel(
            vocab_cov,
            ids_cov,
            {i: tok for tok, i in ids_cov.items()},
            [],
            unk_token="<|missing_unk|>",
            byte_fallback=False,
        )
        tok_cov = CustomTokenizer(Normalizer(), RegexPreTokenizer(), model_cov)
        assert tok_cov.model._get_rust_trie() is not None
        _assert_matches_python_and_oracle(tok_cov, "ab ba", check_oracle=True)
        assert [_snapshot(r) for r in tok_cov.encode_with_offsets_batch(["ab ba", "a b"])] == [
            _snapshot(tok_cov.encode_with_offsets("ab ba")),
            _snapshot(tok_cov.encode_with_offsets("a b")),
        ]

    def test_parity_after_vocab_score_id_and_max_len_mutations(self) -> None:
        vocab = {ByteFallbackEngine.byte_to_token(b): -10.0 for b in range(256)}
        vocab.update(
            {
                "a": -1.0,
                "b": -1.0,
                "c": -1.0,
                "ab": -1.0,
                "abc": -4.0,
                "\u2581": -0.5,
                "<|unk|>": -20.0,
            }
        )
        token_to_id = {tok: idx for idx, tok in enumerate(sorted(vocab))}
        id_to_token = {idx: tok for tok, idx in token_to_id.items()}
        model = UnigramModel(
            vocab=vocab,
            token_to_id=token_to_id,
            id_to_token=id_to_token,
            special_tokens=["<|unk|>"],
            max_subword_len=8,
            byte_fallback=True,
        )
        tok = CustomTokenizer(Normalizer(), RegexPreTokenizer(), model)

        sample = "abc abc"
        batch = ["abc abc", "ab c"]

        # Warm both native & Python caches first
        base_single = _snapshot(tok.encode_with_offsets(sample))
        base_batch = [_snapshot(r) for r in tok.encode_with_offsets_batch(batch)]
        assert base_batch[0] == base_single
        _assert_matches_python_and_oracle(tok, sample)

        # Mutate vocab scores in-place: strongly prefer "abc"
        tok.model.vocab["abc"] = -0.1
        pref_single = _snapshot(tok.encode_with_offsets(sample))
        pref_batch = [_snapshot(r) for r in tok.encode_with_offsets_batch(batch)]
        assert len(pref_single) < len(base_single)
        assert [t[0] for t in pref_single].count("abc") == 2
        _assert_matches_python_and_oracle(tok, sample)
        assert pref_batch == [_snapshot(tok.encode_with_offsets(t)) for t in batch]

        # Mutate vocab scores in-place: strongly penalize "abc"
        tok.model.vocab["abc"] = -50.0
        pen_single = _snapshot(tok.encode_with_offsets(sample))
        assert len(pen_single) > len(pref_single)
        assert "abc" not in [t[0] for t in pen_single]
        _assert_matches_python_and_oracle(tok, sample)

        # Swap token IDs in-place
        id_a = tok.model.token_to_id["a"]
        id_b = tok.model.token_to_id["b"]
        tok.model.token_to_id["a"] = id_b
        tok.model.token_to_id["b"] = id_a
        tok.model.id_to_token[id_a] = "b"
        tok.model.id_to_token[id_b] = "a"
        swapped_single = _snapshot(tok.encode_with_offsets("a b"))
        assert swapped_single[0][1] == id_b and swapped_single[-1][1] == id_a
        _assert_matches_python_and_oracle(tok, "a b")
        assert [_snapshot(r) for r in tok.encode_with_offsets_batch(["a b", sample])] == [
            swapped_single,
            _snapshot(tok.encode_with_offsets(sample)),
        ]

        # Lower max_subword_len in-place to 1
        tok.model.max_subword_len = 1
        maxlen_single = _snapshot(tok.encode_with_offsets(sample))
        assert len(maxlen_single) == len(sample)
        assert all(t[2] == (idx, idx + 1) for idx, t in enumerate(maxlen_single))
        _assert_matches_python_and_oracle(tok, sample)
        assert [_snapshot(r) for r in tok.encode_with_offsets_batch(batch)] == [
            _snapshot(tok.encode_with_offsets(t)) for t in batch
        ]

    @settings(max_examples=120, deadline=None)
    @given(
        text=st.one_of(
            st.text(min_size=0, max_size=120),
            st.text(
                alphabet=st.sampled_from(
                    [
                        "a",
                        "A",
                        "e",
                        " ",
                        "\t",
                        "\n",
                        "\u0301",
                        "\u030a",
                        "\u0323",
                        "ﬁ",
                        "²",
                        "▁",
                        "\u00a0",
                        "中",
                        "क",
                        "्",
                        "😀",
                        "👩",
                        "\u200d",
                        "💻",
                        "＜",
                        "｜",
                        "<",
                        "|",
                        "\ue000",
                    ]
                ),
                min_size=0,
                max_size=80,
            ),
        )
    )
    def test_hypothesis_unicode_offsets_parity_and_oracle(self, text: str) -> None:
        _assert_matches_python_and_oracle(_SHARED_TOK, text)
