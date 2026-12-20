"""Tests for CustomTokenizer.count_tokens and CustomTokenizer.count_tokens_batch."""

from __future__ import annotations

import unittest
from math import log
from unittest import mock

from hypothesis import given, settings
from hypothesis import strategies as st

from uniqtoken.byte_codec import ByteFallbackEngine
from uniqtoken.pre_tokenizer import Normalizer, RegexPreTokenizer
from uniqtoken.tokenizer import CustomTokenizer
from uniqtoken.unigram_trainer import UnigramModel


def _build_unigram_tokenizer() -> CustomTokenizer:
    corpus = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning and natural language processing in Rust and Python.",
        "def calculate_tokens(text: str, count: int = 0) -> int: return len(text) + count",
        "Numbers 1234567890 and hex 0xDEADBEEF and 0b101010.",
        "Multilingual: नमस्ते दुनिया, 日本語テスト, مرحبا بالعالم, ﬁancée naïve café!",
        "Emoji clusters: 👨‍👩‍👧‍👦 👍🏽 🚀✨",
    ] * 12
    return CustomTokenizer.train_from_corpus(
        corpus,
        target_vocab_size=600,
        min_frequency=1,
        verbose=False,
    )


def _build_superbpe_tokenizer() -> CustomTokenizer:
    vocab = {f"<0x{b:02X}>": -10.0 for b in range(256)}
    vocab.update(
        {
            "the": log(0.4),
            "\u2581quick": log(0.2),
            "the\u2581quick": log(0.25),
            "\u2581fox": log(0.15),
            "the\u2581fox": log(0.1),
            "\u2581the": log(0.09),
            "<|unk|>": -20.0,
        }
    )
    token_to_id = {tok: idx for idx, tok in enumerate(sorted(vocab))}
    model = UnigramModel(
        vocab=vocab,
        token_to_id=token_to_id,
        id_to_token={idx: tok for tok, idx in token_to_id.items()},
        special_tokens=["<|unk|>"],
        max_subword_len=16,
        byte_fallback=True,
    )
    return CustomTokenizer(
        normalizer=Normalizer(),
        pre_tokenizer=RegexPreTokenizer(),
        model=model,
    )


_SHARED_TOK = _build_unigram_tokenizer()


class CountTokensParityTests(unittest.TestCase):
    tok: CustomTokenizer

    @classmethod
    def setUpClass(cls) -> None:
        cls.tok = _SHARED_TOK

    def test_single_text_edge_cases_parity(self) -> None:
        cases = [
            "",
            " ",
            "   \t\n\r\n  ",
            "hello world",
            "The quick brown fox jumps over the lazy dog 123456 0xCAFEBABE!",
            "नमस्ते दुनिया",
            "日本語テスト",
            "مرحبا بالعالم",
            "👨‍👩‍👧‍👦 👍🏽 🚀✨",
            "A\u030a नि क्\u200dष",
            "Rare symbols: ☃ ♠ ♣ ♥ ♦ ₿ ₹ €",
            "ﬁancée naïve café ２＋３",
            "＜｜system｜＞",
            "<|unk|> hello <|eos|>",
            "\ue000escaped\ue001 metaspace \u2581 token",
            "x" * 300,
            "नमस्ते " * 40,
        ]
        for text in cases:
            with self.subTest(text=repr(text[:40])):
                expected = len(self.tok.encode_to_ids(text))
                got = self.tok.count_tokens(text)
                self.assertEqual(got, expected)

    def test_special_token_policies(self) -> None:
        text = "hello <|unk|> world"
        self.assertEqual(
            self.tok.count_tokens(text, allowed_special="all"),
            len(self.tok.encode_to_ids(text, allowed_special="all")),
        )
        self.assertEqual(
            self.tok.count_tokens(text, allowed_special="none", disallowed_special_action="escape"),
            len(self.tok.encode_to_ids(text, allowed_special="none", disallowed_special_action="escape")),
        )
        with self.assertRaises(ValueError):
            self.tok.count_tokens(text, allowed_special="none", disallowed_special_action="raise")

    def test_type_and_dropout_validation(self) -> None:
        with self.assertRaises(TypeError):
            self.tok.count_tokens(123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.tok.count_tokens("hello", dropout_prob=1.0)
        with self.assertRaises(ValueError):
            self.tok.count_tokens_batch(["hello"], dropout_prob=-0.1)
        with self.assertRaises(ValueError):
            self.tok.count_tokens_batch(["hello"], num_workers=0)

    def test_batch_sizes_and_rayon_thresholds(self) -> None:
        # 0 items
        self.assertEqual(self.tok.count_tokens_batch([]), [])
        empty_iter: list[str] = []
        self.assertEqual(self.tok.count_tokens_batch(iter(empty_iter)), [])  # type: ignore[arg-type]

        # 1 item
        self.assertEqual(
            self.tok.count_tokens_batch(["hello world"]),
            [len(x) for x in self.tok.encode_to_ids_batch(["hello world"])],
        )

        # 10 short items (< 32 items and < 16 KB)
        short_10 = [f"short sentence number {i} with 0x{i:02x}!" for i in range(10)]
        self.assertEqual(
            self.tok.count_tokens_batch(short_10),
            [len(x) for x in self.tok.encode_to_ids_batch(short_10)],
        )

        # 20 long items (> 16 KB total bytes -> triggers Rayon par_iter even though len < 32)
        long_20 = [("The quick brown fox jumps over the lazy dog. " * 30) + f"{i}" for i in range(20)]
        self.assertGreater(sum(len(s.encode("utf-8")) for s in long_20), 16_384)
        self.assertEqual(
            self.tok.count_tokens_batch(long_20),
            [len(x) for x in self.tok.encode_to_ids_batch(long_20)],
        )

        # 100 mixed items (triggers >= 32 item Rayon threshold, includes security fallback check)
        mixed_100 = [f"doc {i}: नमस्ते 😀 12345" for i in range(100)]
        self.assertEqual(
            self.tok.count_tokens_batch(mixed_100),
            [len(x) for x in self.tok.encode_to_ids_batch(mixed_100)],
        )
        mixed_with_special = mixed_100 + ["<|unk|> special"]
        self.assertEqual(
            self.tok.count_tokens_batch(mixed_with_special),
            [len(x) for x in self.tok.encode_to_ids_batch(mixed_with_special)],
        )

        # num_workers=1 matches encode_to_ids_batch
        self.assertEqual(
            self.tok.count_tokens_batch(short_10, num_workers=1),
            [len(x) for x in self.tok.encode_to_ids_batch(short_10, num_workers=1)],
        )

    def test_superbpe_dropout_and_non_parity_fallbacks(self) -> None:
        sbp = _build_superbpe_tokenizer()
        text = "the quick the fox"
        self.assertEqual(sbp.count_tokens(text), len(sbp.encode_to_ids(text)))
        self.assertEqual(
            sbp.count_tokens_batch([text, "the quick"]), [len(x) for x in sbp.encode_to_ids_batch([text, "the quick"])]
        )

        with mock.patch("uniqtoken.tokenizer.random.random", return_value=0.0):
            cnt_drop = sbp.count_tokens(text, dropout_prob=0.5)
        with mock.patch("uniqtoken.tokenizer.random.random", return_value=0.0):
            ids_drop = sbp.encode_to_ids(text, dropout_prob=0.5)
        self.assertEqual(cnt_drop, len(ids_drop))

        # Non-parity normalizer/pretokenizer config (casefold=True, split_digits=True)
        non_parity_tok = CustomTokenizer(
            normalizer=Normalizer(casefold=True),
            pre_tokenizer=RegexPreTokenizer(split_digits=True),
            model=self.tok.model,
        )
        sample = "Hello WORLD 2026!"
        self.assertEqual(non_parity_tok.count_tokens(sample), len(non_parity_tok.encode_to_ids(sample)))
        self.assertEqual(
            non_parity_tok.count_tokens_batch([sample, "Test 42"]),
            [len(x) for x in non_parity_tok.encode_to_ids_batch([sample, "Test 42"])],
        )

    def test_missing_rust_trie_fallback(self) -> None:
        text = "The quick brown fox 12345!"
        with mock.patch.object(self.tok.model, "_get_rust_trie", return_value=None):
            self.assertEqual(self.tok.count_tokens(text), len(self.tok.encode_to_ids(text)))
            self.assertEqual(
                self.tok.count_tokens_batch([text, "another test"]),
                [len(x) for x in self.tok.encode_to_ids_batch([text, "another test"])],
            )

    def test_num_workers_one_avoids_rayon_batch(self) -> None:
        texts = [f"sequential worker check {i}" for i in range(40)]
        with mock.patch.object(
            self.tok,
            "_count_tokens_native_batch",
            side_effect=AssertionError("Rayon batch path must not run when num_workers=1"),
        ):
            got = self.tok.count_tokens_batch(texts, num_workers=1)
        expected = [len(x) for x in self.tok.encode_to_ids_batch(texts, num_workers=1)]
        self.assertEqual(got, expected)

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
            max_subword_len=16,
            byte_fallback=True,
        )
        tok = CustomTokenizer(
            normalizer=Normalizer(),
            pre_tokenizer=RegexPreTokenizer(),
            model=model,
        )

        text = "abc abc"
        batch = [text, "abc"]

        # (a) Warm caches on baseline tokenizer
        base_count = tok.count_tokens(text)
        base_ids = tok.encode_to_ids(text)
        base_batch_counts = tok.count_tokens_batch(batch)
        base_batch_ids = tok.encode_to_ids_batch(batch)
        self.assertEqual(base_count, len(base_ids))
        self.assertEqual(base_batch_counts, [len(x) for x in base_batch_ids])

        # (b1) Mutate vocab in-place: make "abc" strongly preferred
        tok.model.vocab["abc"] = -0.05
        pref_count = tok.count_tokens(text)
        pref_ids = tok.encode_to_ids(text)
        pref_batch_counts = tok.count_tokens_batch(batch)
        pref_batch_ids = tok.encode_to_ids_batch(batch)
        self.assertNotEqual(pref_count, base_count)
        self.assertLess(pref_count, base_count)
        self.assertEqual(pref_count, len(pref_ids))
        self.assertEqual(pref_batch_counts, [len(x) for x in pref_batch_ids])

        # (b2) Mutate vocab in-place: strongly penalize multi-char tokens
        tok.model.vocab["abc"] = -50.0
        tok.model.vocab["ab"] = -50.0
        pen_count = tok.count_tokens(text)
        pen_ids = tok.encode_to_ids(text)
        pen_batch_counts = tok.count_tokens_batch(batch)
        pen_batch_ids = tok.encode_to_ids_batch(batch)
        self.assertNotEqual(pen_count, base_count)
        self.assertGreater(pen_count, base_count)
        self.assertEqual(pen_count, len(pen_ids))
        self.assertEqual(pen_batch_counts, [len(x) for x in pen_batch_ids])

        # (c) Swap two token IDs in token_to_id and id_to_token in-place
        id_a = tok.model.token_to_id["a"]
        id_b = tok.model.token_to_id["b"]
        tok.model.token_to_id["a"] = id_b
        tok.model.token_to_id["b"] = id_a
        tok.model.id_to_token[id_a] = "b"
        tok.model.id_to_token[id_b] = "a"

        swapped_ids = tok.encode_to_ids(text)
        swapped_batch_ids = tok.encode_to_ids_batch(batch)
        self.assertNotEqual(swapped_ids, pen_ids)
        self.assertEqual(swapped_ids[0], id_b)
        self.assertEqual(swapped_ids[1], id_a)
        self.assertEqual(tok.count_tokens(text), len(swapped_ids))
        self.assertEqual(tok.count_tokens_batch(batch), [len(x) for x in swapped_batch_ids])

        # (d) Lower max_subword_len to 1 after restoring a multi-char preference
        tok.model.vocab["ab"] = -0.05
        before_max_len_count = tok.count_tokens(text)
        before_max_len_ids = tok.encode_to_ids(text)
        self.assertEqual(before_max_len_count, len(before_max_len_ids))

        tok.model.max_subword_len = 1
        after_max_len_count = tok.count_tokens(text)
        after_max_len_ids = tok.encode_to_ids(text)
        after_max_len_batch_counts = tok.count_tokens_batch(batch)
        after_max_len_batch_ids = tok.encode_to_ids_batch(batch)
        self.assertGreater(after_max_len_count, before_max_len_count)
        self.assertEqual(after_max_len_count, len(after_max_len_ids))
        self.assertEqual(after_max_len_batch_counts, [len(x) for x in after_max_len_batch_ids])

    @settings(max_examples=150, deadline=None)
    @given(text=st.text(max_size=120))
    def test_hypothesis_arbitrary_unicode_parity(self, text: str) -> None:
        self.assertEqual(
            self.tok.count_tokens(text),
            len(self.tok.encode_to_ids(text)),
        )


if __name__ == "__main__":
    unittest.main()
