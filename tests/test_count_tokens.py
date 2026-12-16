"""Tests for CustomTokenizer.count_tokens and CustomTokenizer.count_tokens_batch."""

from __future__ import annotations

import copy
import pickle
import random
import unittest
from math import log
from unittest import mock

from hypothesis import given, settings
from hypothesis import strategies as st

from uniqtoken.pre_tokenizer import Normalizer, RegexPreTokenizer
from uniqtoken.tokenizer import CustomTokenizer
from uniqtoken.unigram_trainer import UnigramModel, _TrackedDict, _TrackedList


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
    vocab = {
        "the": log(0.4),
        "\u2581quick": log(0.2),
        "the\u2581quick": log(0.25),
        "\u2581fox": log(0.15),
        "the\u2581fox": log(0.1),
        "\u2581the": log(0.09),
        "<|unk|>": -20.0,
    }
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

    def test_tracked_containers_mutations_pickle_and_deepcopy(self) -> None:
        d = _TrackedDict({"a": 1})
        d["b"] = 2
        d |= {"c": 3}
        d.update({"d": 4})
        d.setdefault("e", 5)
        d.pop("e")
        d.popitem()
        del d["c"]
        d.clear()
        self.assertEqual(d._version, 9)

        lst = _TrackedList([1, 2])
        lst.append(3)
        lst.extend([4])
        lst.insert(0, 0)
        lst.pop()
        lst.remove(0)
        lst.reverse()
        lst.sort()
        lst += [5]
        lst *= 2
        lst[0] = 99
        del lst[0]
        lst.clear()
        self.assertEqual(lst._version, 13)

        sample = "hello world"
        tok_copy = copy.deepcopy(self.tok)
        self.assertEqual(tok_copy.count_tokens(sample), len(tok_copy.encode_to_ids(sample)))
        tok_copy.model.vocab["<|unk|>"] = -50.0
        self.assertEqual(tok_copy.count_tokens(sample), len(tok_copy.encode_to_ids(sample)))

        tok_unpickled = pickle.loads(pickle.dumps(self.tok))
        self.assertEqual(tok_unpickled.count_tokens(sample), len(tok_unpickled.encode_to_ids(sample)))
        tok_unpickled.model.vocab["<|unk|>"] = -50.0
        self.assertEqual(tok_unpickled.count_tokens(sample), len(tok_unpickled.encode_to_ids(sample)))

    def test_sync_cache_edge_cases(self) -> None:
        def _tiny_model() -> UnigramModel:
            return UnigramModel(
                vocab={"a": -1.0, "b": -1.0, "ab": -1.0, "<|unk|>": -20.0},
                token_to_id={"a": 0, "b": 1, "ab": 2, "<|unk|>": 3},
                id_to_token={0: "a", 1: "b", 2: "ab", 3: "<|unk|>"},
                special_tokens=["<|unk|>"],
                max_subword_len=2,
                byte_fallback=False,
            )

        # 1. Direct __init__ call on existing tracked dict/list bumps version & invalidates cache
        m1 = _tiny_model()
        self.assertEqual(m1.encode("ab"), ["ab"])
        m1.vocab.__init__({"a": -1.0, "b": -1.0, "ab": -10.0, "<|unk|>": -20.0})  # type: ignore[misc]
        self.assertEqual(m1.encode("ab"), ["a", "b"])
        prev_ver = m1.special_tokens._version  # type: ignore[attr-defined]
        m1.special_tokens.__init__(["<|unk|>"])  # type: ignore[misc]
        self.assertGreater(m1.special_tokens._version, prev_ver)  # type: ignore[attr-defined]

        # 2. Partial bulk-mutation failure still bumps version & invalidates cache
        m2 = _tiny_model()
        self.assertEqual(m2.encode("ab"), ["ab"])
        with self.assertRaises(ValueError):
            m2.vocab.update([("ab", -10.0), ("bad",)])  # type: ignore[list-item]
        self.assertEqual(m2.encode("ab"), ["a", "b"])

        # 3. Double container replacement invalidates _cache_sig even if id() is reused
        m3 = _tiny_model()
        self.assertEqual(m3.encode("ab"), ["ab"])
        m3.vocab = {"a": -1.0, "b": -1.0, "ab": -5.0, "<|unk|>": -20.0}
        m3.vocab = {"a": -1.0, "b": -1.0, "ab": -10.0, "<|unk|>": -20.0}
        self.assertNotIn("_cache_sig", m3.__dict__)
        self.assertEqual(m3.encode("ab"), ["a", "b"])

        # 4. Scalar type changes (1 -> True / 1.0, True -> 1) are not masked by tuple equality
        m4 = _tiny_model()
        self.assertEqual(m4.encode("ab"), ["ab"])
        m4.byte_fallback = 1  # type: ignore[assignment]
        with self.assertRaises(TypeError):
            m4.encode("ab")

        m5 = _tiny_model()
        m5.max_subword_len = 1
        self.assertEqual(m5.encode("ab"), ["a", "b"])
        m5.max_subword_len = True  # type: ignore[assignment]
        with self.assertRaises(ValueError):
            m5.encode("ab")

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

    @settings(max_examples=150, deadline=None)
    @given(text=st.text(max_size=120))
    def test_hypothesis_arbitrary_unicode_parity(self, text: str) -> None:
        self.assertEqual(
            self.tok.count_tokens(text),
            len(self.tok.encode_to_ids(text)),
        )


if __name__ == "__main__":
    unittest.main()
