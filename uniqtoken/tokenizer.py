from __future__ import annotations

import json
import logging
import os
import random
import unicodedata
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
    overload,
)

from .bpe_model import BPEModel
from ._native import native_function, native_text_supported
from .byte_codec import ByteFallbackEngine, validate_dropout_prob as _validate_dropout_prob
from .chat_template import BUILTIN_TEMPLATES, ChatTemplateEngine
from .indentation_compressor import IndentationCompressor
from .pre_tokenizer import Normalizer, RegexPreTokenizer
from .security_shield import SecurityShield
from .seed_builder import SeedVocabularyBuilder
from .streaming_decoder import StreamingDecoder
from .unigram_trainer import UnigramModel, UnigramTrainer

if TYPE_CHECKING:
    from .merge_engine import MergeEngine

# Native Rust core. Kept at module level so inner functions never re-import
# it: a stale site-packages copy would have an incompatible class identity.
try:
    import uniqtoken_core as _native_core
except ImportError:
    _native_core = None  # type: ignore[assignment]


@lru_cache(maxsize=32)
def _cached_chat_engine(template_str: str) -> ChatTemplateEngine:
    """Return a cached :class:`ChatTemplateEngine` for a template source string.

    Jinja2 compilation is expensive; ``apply_chat_template`` is typically
    called with the same few templates, so engines are shared per source
    string instead of recompiled on every call.
    """
    return ChatTemplateEngine(template_str)


@dataclass(frozen=True)
class Token:
    """
    Final Token emitted by the Tokenizer with token string, integer ID, and raw text offsets.
    """

    text: str
    id: int
    raw_span: Tuple[int, int]


@dataclass(frozen=True)
class TokenizationReport:
    """
    Detailed runtime diagnostic metrics emitted during tokenization.
    """

    tokens: List[str]
    token_ids: List[int]
    token_spans: List[Tuple[int, int]]
    num_tokens: int
    num_bytes: int
    num_chars: int
    byte_fallback_tokens: int
    byte_fallback_rate: float
    compression_ratio_bytes_per_token: float
    avg_token_length: float


class CustomTokenizer:
    """
    Byte-fallback Unigram tokenizer with normalization and raw-span tracking.
    """

    def __init__(
        self,
        normalizer: Normalizer,
        pre_tokenizer: RegexPreTokenizer,
        model: UnigramModel,
        chat_template: Optional[str] = None,
        merge_engine: Optional[Union[str, MergeEngine]] = None,
    ):
        self.normalizer = normalizer
        self.pre_tokenizer = pre_tokenizer
        self.model = model
        self.security = SecurityShield(special_tokens=self.model.special_tokens)
        self._cross_word_set: Optional[frozenset[str]] = None
        self._tokenizer_model_signature: Optional[Tuple[int, int, str]] = None
        self._specials_pipe_form: Optional[bool] = None

        #: Optional Jinja2 chat template. Stored as passed: a built-in
        #: template name (e.g. ``"chatml"``), a raw Jinja2 string, or ``None``.
        #: Used by :meth:`apply_chat_template` when no override is passed.
        self.chat_template: Optional[str] = chat_template

        self._merge_table_cache: Optional[object] = None
        self._rust_merge_table_cache: Optional[Any] = None
        self._rust_merge_table_bad_ids: bool = False
        self._rust_merge_table_missing_warned_ref: Optional[weakref.ReferenceType[Any]] = None
        self._rust_merge_table_missing_warned_id: Optional[int] = None
        self._merge_engine_arg: Optional[Union[str, MergeEngine]] = None
        self._resolved_merge_engine: Optional[MergeEngine] = None
        self.set_merge_engine(merge_engine)

    @property
    def merge_engine(self) -> Optional[str]:
        """Active experimental merge engine name, or None if using default production."""
        if self._resolved_merge_engine is not None:
            return getattr(self._resolved_merge_engine, "name", "custom")
        return None

    def set_merge_engine(self, engine: Optional[Union[str, MergeEngine]]) -> None:
        """Explicitly configure or disable the merge engine.

        Args:
            engine: "fast", "reference", an instance of MergeEngine, or None/"default"
                to use the default production inlined path.
        """
        from .merge_engine import get_merge_engine

        engine_instance = get_merge_engine(engine)
        self._resolved_merge_engine, self._merge_engine_arg = engine_instance, engine

    def _get_cached_merge_table(self) -> Any:
        self._sync_model_caches()
        if self._merge_table_cache is None:
            from .merge_engine import cross_word_membership_table

            self._merge_table_cache = cross_word_membership_table(self)
        return self._merge_table_cache

    @property
    def vocab_size(self) -> int:
        return self.model.vocab_size

    @staticmethod
    def _span(entry: Union[int, Tuple[int, int]]) -> Tuple[int, int]:
        return entry if isinstance(entry, tuple) else (entry, entry + 1)

    @classmethod
    def _compose_alignment(
        cls,
        inner_alignment: Sequence[Union[int, Tuple[int, int]]],
        outer_alignment: Sequence[Tuple[int, int]],
    ) -> List[Tuple[int, int]]:
        composed: List[Tuple[int, int]] = []
        for entry in inner_alignment:
            start, end = cls._span(entry)
            source_spans = outer_alignment[start:end]
            if not source_spans:
                raise ValueError("alignment contains an empty source span")
            composed.append(
                (
                    min(span[0] for span in source_spans),
                    max(span[1] for span in source_spans),
                )
            )
        return composed

    def _sync_model_caches(self) -> None:
        # O(1) steady-state: full validation + cache invalidation happen only
        # when the model's mutation counter moved. id(model) covers whole-model
        # replacement (e.g. after a CEM/SuperBPE vocabulary swap).
        self.model._ensure_validated()
        signature = (id(self.model), self.model._state_version, self.normalizer.space_char)
        if self._tokenizer_model_signature != signature:
            self._cross_word_set = None
            self._specials_pipe_form = None
            self._merge_table_cache = None
            self._rust_merge_table_cache = None
            self._rust_merge_table_bad_ids = False
            self.security.special_tokens = set(self.model.special_tokens)
            self._tokenizer_model_signature = signature

    @staticmethod
    def _requires_python_security(text: str) -> bool:
        if not native_text_supported(text) or "\ue000" in text or "\ue001" in text:
            return True
        # NFKC sources of ASCII '<' and '|'; exhaustive Unicode tests pin this
        # necessary condition before the unchanged normalized marker check.
        if ("<" in text or "\ufe64" in text or "\uff1c" in text) and ("|" in text or "\uff5c" in text):
            return "<|" in unicodedata.normalize("NFKC", text)
        return False

    def _cross_word_tokens(self) -> frozenset[str]:
        """Vocab tokens containing the space char (SuperBPE spanning tokens).

        These can never be emitted by the per-chunk Unigram lattice (a chunk is
        ``"the"`` or ``"\u2581"``, never ``"the\u2581quick"``), so they are only
        reachable through the post-encode merge pass.

        The result is cached, but invalidated whenever model content or the space marker changes
        so a reassigned ``tokenizer.model`` (e.g. after a CEM/SuperBPE vocabulary
        swap without constructing a fresh tokenizer) cannot leave the cache stale.
        """
        self._sync_model_caches()
        if self._cross_word_set is None:
            sc = self.normalizer.space_char
            # Only internal metaspace (SuperBPE merges like "the▁quick" or "▁the▁quick"); leading
            # metaspace tokens (e.g. "▁quick" from pre-tokenization) are normal chunks.
            self._cross_word_set = frozenset(t for t in self.model.vocab if sc in t[1:] and t.strip(sc))
        return self._cross_word_set

    def _special_tokens_contain_pipe_marker(self) -> bool:
        """True when every special token contains the literal ``<|``.

        This is the exact condition under which text containing a special token
        necessarily contains ``<|`` in its NFKC-canonical form — which is what
        the native pipeline's security gate keys on. Cached per model content
        like ``_cross_word_tokens``.
        """
        self._sync_model_caches()
        if self._specials_pipe_form is None:
            self._specials_pipe_form = all("<|" in tok for tok in self.model.special_tokens)
        return self._specials_pipe_form

    def _warn_rust_merge_table_missing(self, core: Any) -> None:
        warned_ref = self._rust_merge_table_missing_warned_ref
        if warned_ref is not None and core is not None and warned_ref() is core:
            return
        if warned_ref is None and self._rust_merge_table_missing_warned_id == id(core):
            return
        logging.getLogger("uniqtoken.native").warning("RustMergeTable unavailable; using Python implementation")
        try:
            self._rust_merge_table_missing_warned_ref = weakref.ref(core)
            self._rust_merge_table_missing_warned_id = None
        except TypeError:
            self._rust_merge_table_missing_warned_ref = None
            self._rust_merge_table_missing_warned_id = id(core)

    def _get_rust_merge_table(self) -> Optional[Any]:
        """Lazily build and cache an immutable ``RustMergeTable`` for cross-word merges."""
        cross = self._cross_word_tokens()
        if not cross:
            return None
        core = _native_core
        cls = getattr(core, "RustMergeTable", None)
        if cls is None:
            self._warn_rust_merge_table_missing(core)
            return None
        self._rust_merge_table_missing_warned_ref = None
        self._rust_merge_table_missing_warned_id = None
        if self._rust_merge_table_cache is not None and type(self._rust_merge_table_cache) is cls:
            return self._rust_merge_table_cache
        if self._rust_merge_table_bad_ids:
            return None
        entries: Dict[str, int] = {}
        token_to_id = self.model.token_to_id
        for tok in cross:
            tid = token_to_id.get(tok)
            if tid is None or isinstance(tid, bool) or not isinstance(tid, int) or tid < 0 or tid > 0xFFFF_FFFF:
                self._rust_merge_table_bad_ids = True
                return None
            entries[tok] = tid
        table = cls(entries)
        self._rust_merge_table_cache = table
        return table

    def _native_pipeline_kwargs(self) -> Optional[Dict[str, Any]]:
        """Kwargs for the fused native pipeline, or None when any configured
        stage would diverge from the native implementation.

        The native path replaces the Python SecurityShield/normalizer/
        pre-tokenizer/Viterbi/cross-word-merge stages with one Rust call, so
        it is only taken when every stage is provably equivalent:
        - no indent compression
        - deterministic supported SuperBPE cross-word merges via cached
          ``RustMergeTable`` (disabled when an explicit ``merge_engine`` is set)
        - all special tokens contain ``<|`` (see _special_tokens_contain_pipe_marker)
        - normalizer config expressible by the native normalizer (no casefold)
        - pre-tokenizer config exactly matches the native regex
        - the native side additionally refuses any text whose NFKC form could
          contain control-token syntax, falling back to the full Python path
        """
        if native_function(_native_core, "rust_encode_text_native") is None:
            return None
        if self._indent_compression_enabled:
            return None
        if not self._special_tokens_contain_pipe_marker():
            return None
        normalizer = self.normalizer
        if normalizer.casefold or not self.pre_tokenizer._native_pretok_parity:
            return None
        cross = self._cross_word_tokens()
        merge_table: Optional[Any] = None
        if cross:
            if self._resolved_merge_engine is not None:
                return None
            merge_table = self._get_rust_merge_table()
            if merge_table is None:
                return None
        kwargs: Dict[str, Any] = {
            "space_char": normalizer.space_char,
            "normalize_unicode": normalizer.normalize_unicode,
            "normalize_unicode_spaces": normalizer.normalize_unicode_spaces,
            "normalize_punctuation": normalizer.normalize_punctuation,
            "lowercase": normalizer.lowercase,
            "collapse_whitespaces": normalizer.collapse_whitespaces,
            "strip_whitespace": normalizer.strip_whitespace,
        }
        if merge_table is not None:
            kwargs["merge_table"] = merge_table
        return kwargs

    def _encode_tokens_native_batch(self, texts: Sequence[str]) -> Optional[List[List[str]]]:
        """Batch-encode via the fused native pipeline (one FFI, Rayon across
        texts). Returns None whenever the caller must use the Python pipeline."""
        kwargs = self._native_pipeline_kwargs()
        if kwargs is None or not hasattr(_native_core, "rust_encode_text_native_batch"):
            return None
        assert _native_core is not None
        rust_trie = self.model._get_rust_trie()
        if rust_trie is None:
            return None
        if any(self._requires_python_security(text) for text in texts):
            return None
        return _native_core.rust_encode_text_native_batch(texts, rust_trie, self.model.byte_fallback, **kwargs)

    def _encode_ids_native_batch(self, texts: Sequence[str]) -> Optional[List[List[int]]]:
        """Batch-encode to token IDs via fused native pipeline (one FFI, Rayon across texts,
        zero intermediate string allocations). Returns None whenever the caller must use the Python pipeline."""
        kwargs = self._native_pipeline_kwargs()
        if kwargs is None or not hasattr(_native_core, "rust_encode_text_native_ids_batch"):
            return None
        assert _native_core is not None
        rust_trie = self.model._get_rust_trie()
        if rust_trie is None:
            return None
        if any(self._requires_python_security(text) for text in texts):
            return None
        return _native_core.rust_encode_text_native_ids_batch(texts, rust_trie, self.model.byte_fallback, **kwargs)

    def _count_tokens_native_batch(self, texts: Sequence[str]) -> Optional[List[int]]:
        """Batch-count tokens via fused native pipeline (one FFI, allocation-free Viterbi, Rayon across texts)."""
        kwargs = self._native_pipeline_kwargs()
        if kwargs is None:
            return None
        native_count_batch = native_function(_native_core, "rust_count_tokens_batch")
        if native_count_batch is None:
            return None
        assert _native_core is not None
        rust_trie = self.model._get_rust_trie()
        if rust_trie is None:
            return None
        if any(self._requires_python_security(text) for text in texts):
            return None
        return native_count_batch(texts, rust_trie, self.model.byte_fallback, **kwargs)

    def _encode_offsets_native_batch(self, texts: Sequence[str]) -> Optional[List[List[Token]]]:
        """Batch-encode with raw offsets via fused native pipeline (one FFI, Rayon across texts)."""
        kwargs = self._native_pipeline_kwargs()
        if kwargs is None:
            return None
        native_offsets_batch = native_function(_native_core, "rust_encode_text_native_with_offsets_batch")
        if native_offsets_batch is None:
            return None
        rust_trie = self.model._get_rust_trie()
        if rust_trie is None:
            return None
        if any(self._requires_python_security(text) for text in texts):
            return None
        raw_batch = native_offsets_batch(texts, rust_trie, self.model.byte_fallback, **kwargs)
        return [[Token(t, t_id, (start, end)) for t, t_id, start, end in row] for row in raw_batch]

    def _apply_cross_word_merges(self, tokens: List[str], dropout_prob: float = 0.0) -> List[str]:
        """Greedily fuses adjacent tokens until no SuperBPE merge remains.

        With ``dropout_prob > 0`` each candidate merge is independently
        skipped with that probability (SuperBPE merge dropout), which keeps
        the constituent tokens intact so stochastic regularization reaches
        cross-word merges as well. A boundary dropped by dropout stays
        blocked for the rest of this call: later merge passes never retry
        it unless one of its constituent pieces changes (e.g. by absorbing
        a neighbour), so the drawn segmentation cannot depend on unrelated
        merges elsewhere in the sequence.
        """
        if self._resolved_merge_engine is not None:
            if len(tokens) < 2:
                return tokens
            cross = self._cross_word_tokens()
            if not cross:
                return tokens
            table = self._get_cached_merge_table()
            if not table.eligible:
                return tokens
            from .merge_engine import (
                DropoutDecisions,
                PythonRandomDecisions,
                apply_engine_to_pieces,
                production_constraints,
            )

            constraints = production_constraints(table)
            # PythonRandomDecisions draws lazily only for visited eligible unblocked pairs,
            # strictly matching production random.random consumption order.
            active_decisions: Optional[DropoutDecisions] = (
                PythonRandomDecisions(dropout_prob) if dropout_prob > 0.0 else None
            )
            pieces, _ = apply_engine_to_pieces(
                self._resolved_merge_engine, tokens, table, constraints, active_decisions
            )
            return pieces

        cross = self._cross_word_tokens()
        if not cross:
            return tokens
        current = tokens
        # Positions (in ``current``) whose right-hand merge boundary was
        # dropped by dropout. They persist across passes — remapped as
        # elements shift — and are only released when one of the two
        # constituent pieces changes (absorbed by a neighbouring merge).
        blocked: Set[int] = set()
        while True:
            merged: List[str] = []
            changed = False
            i = 0
            remap: Dict[int, int] = {}  # old pass position -> position in ``merged``
            while i < len(current):
                m = len(merged)
                remap[i] = m
                if i + 1 < len(current) and i not in blocked and current[i] + current[i + 1] in cross:
                    if dropout_prob > 0.0 and random.random() < dropout_prob:
                        merged.append(current[i])
                        blocked.add(i)
                        i += 1
                    else:
                        merged.append(current[i] + current[i + 1])
                        remap[i + 1] = m
                        # Elements i and i+1 fuse: boundary (i, i+1) disappears
                        # and the neighbouring boundaries (i-1, i) / (i+1, i+2)
                        # gain a changed constituent, so unblock all three.
                        blocked.difference_update((i - 1, i, i + 1))
                        i += 2
                        changed = True
                else:
                    merged.append(current[i])
                    i += 1
            if not changed:
                return merged
            current = merged
            blocked = {remap[j] for j in blocked}

    def _apply_cross_word_merges_with_spans(self, tokens: List[Token], dropout_prob: float = 0.0) -> List[Token]:
        """Span-preserving counterpart of :meth:`_apply_cross_word_merges`.

        Merged tokens carry the union of their constituents' raw spans, and
        boundaries dropped by ``dropout_prob > 0`` stay blocked for the rest
        of the call exactly as in :meth:`_apply_cross_word_merges`.
        """
        if self._resolved_merge_engine is not None:
            if len(tokens) < 2:
                return tokens
            cross = self._cross_word_tokens()
            if not cross:
                return tokens
            table = self._get_cached_merge_table()
            if not table.eligible:
                return tokens
            from .merge_engine import (
                DropoutDecisions,
                PythonRandomDecisions,
                apply_engine_to_tokens,
                production_constraints,
            )

            constraints = production_constraints(table)
            # PythonRandomDecisions draws lazily only for visited eligible unblocked pairs,
            # strictly matching production random.random consumption order.
            active_decisions: Optional[DropoutDecisions] = (
                PythonRandomDecisions(dropout_prob) if dropout_prob > 0.0 else None
            )
            tokens_out, _ = apply_engine_to_tokens(
                self._resolved_merge_engine, tokens, table, constraints, active_decisions
            )
            return tokens_out

        cross = self._cross_word_tokens()
        if not cross:
            return tokens
        current = tokens
        # Positions (in ``current``) whose right-hand merge boundary was
        # dropped by dropout; same persistence/remap rules as in
        # :meth:`_apply_cross_word_merges`.
        blocked: Set[int] = set()
        while True:
            merged: List[Token] = []
            changed = False
            i = 0
            remap: Dict[int, int] = {}  # old pass position -> position in ``merged``
            while i < len(current):
                m = len(merged)
                remap[i] = m
                if i + 1 < len(current) and i not in blocked and current[i].text + current[i + 1].text in cross:
                    if dropout_prob > 0.0 and random.random() < dropout_prob:
                        merged.append(current[i])
                        blocked.add(i)
                        i += 1
                        continue
                    a, b = current[i], current[i + 1]
                    text = a.text + b.text
                    merged.append(
                        Token(
                            text=text,
                            id=self.model.token_to_id[text],
                            raw_span=(a.raw_span[0], b.raw_span[1]),
                        )
                    )
                    remap[i + 1] = m
                    blocked.difference_update((i - 1, i, i + 1))
                    i += 2
                    changed = True
                else:
                    merged.append(current[i])
                    i += 1
            if not changed:
                return merged
            current = merged
            blocked = {remap[j] for j in blocked}

    def _prepare_text(
        self,
        text: str,
        allowed_special: Union[str, Set[str], List[str]],
        disallowed_special_action: str,
    ) -> str:
        self._sync_model_caches()
        sanitized = self.security.sanitize(
            text,
            allowed_special=allowed_special,
            disallowed_special_action=disallowed_special_action,
        )
        if self._indent_compression_enabled:
            return IndentationCompressor.compress_indents(sanitized, vocab=self.model.vocab)
        return sanitized

    def _prepare_text_with_alignment(
        self,
        text: str,
        allowed_special: Union[str, Set[str], List[str]],
        disallowed_special_action: str,
    ) -> Tuple[str, List[Tuple[int, int]]]:
        self._sync_model_caches()
        sanitized, sanitized_alignment = self.security.sanitize_with_alignment(
            text,
            allowed_special=allowed_special,
            disallowed_special_action=disallowed_special_action,
        )
        if not self._indent_compression_enabled:
            return sanitized, sanitized_alignment

        compressed, compressed_alignment = IndentationCompressor.compress_indents_with_alignment(
            sanitized, vocab=self.model.vocab
        )
        return compressed, self._compose_alignment(compressed_alignment, sanitized_alignment)

    @classmethod
    def train_from_corpus(
        cls,
        corpus: Iterable[str],
        target_vocab_size: int = 8000,
        seed_multiplier: float = 3.0,
        max_ngram_length: int = 16,
        min_frequency: int = 2,
        byte_fallback: bool = True,
        split_digits: bool = False,
        hex_literals: bool = True,
        digit_chunk_size: Optional[int] = None,
        digit_chunking: Literal["block3", "single", "greedy"] = "block3",
        preset: Optional[str] = None,
        special_tokens: Optional[List[str]] = None,
        compress_indents: bool = False,
        ranking_strategy: str = "char_savings",
        adaptive_multiplier: bool = False,
        max_edges_per_node: Optional[int] = None,
        min_edge_log_prob: Optional[float] = None,
        convergence_tolerance: float = 1e-4,
        script_balance_temperature: Optional[float] = None,
        min_boundary_entropy: Optional[float] = None,
        length_exponent: float = 1.0,
        pruning_length_exponent: float = 0.0,
        verbose: bool = True,
        streaming: bool = False,
        chunk_size_bytes: int = 500 * 1024 * 1024,
        normalizer: Optional[Normalizer] = None,
        pre_tokenizer: Optional[RegexPreTokenizer] = None,
    ) -> CustomTokenizer:
        if normalizer is None:
            normalizer = Normalizer()
        if pre_tokenizer is None:
            pre_tokenizer = RegexPreTokenizer(
                split_digits=split_digits,
                hex_literals=hex_literals,
                digit_chunk_size=digit_chunk_size,
                digit_chunking=digit_chunking,
                preset=preset,
            )

        combined_special = (
            list(SeedVocabularyBuilder.DEFAULT_SPECIAL_TOKENS) if special_tokens is None else list(special_tokens)
        )
        if compress_indents:
            for it in IndentationCompressor.INDENT_SPECIAL_TOKENS:
                if it not in combined_special:
                    combined_special.append(it)

        trainer = UnigramTrainer(
            target_vocab_size=target_vocab_size,
            seed_multiplier=seed_multiplier,
            max_ngram_length=max_ngram_length,
            min_frequency=min_frequency,
            byte_fallback=byte_fallback,
            special_tokens=combined_special if combined_special else None,
            ranking_strategy=ranking_strategy,
            adaptive_multiplier=adaptive_multiplier,
            max_edges_per_node=max_edges_per_node,
            min_edge_log_prob=min_edge_log_prob,
            convergence_tolerance=convergence_tolerance,
            script_balance_temperature=script_balance_temperature,
            min_boundary_entropy=min_boundary_entropy,
            length_exponent=length_exponent,
            pruning_length_exponent=pruning_length_exponent,
            streaming=streaming,
            chunk_size_bytes=chunk_size_bytes,
        )

        if streaming:

            def _stream_chunks() -> Iterable[str]:
                produced = False
                for doc in corpus:
                    if compress_indents:
                        doc = IndentationCompressor.compress_indents(doc)
                    norm = normalizer.normalize(doc)
                    for tok in pre_tokenizer.pre_tokenize(norm):
                        produced = True
                        yield tok
                if not produced:
                    raise ValueError(
                        "Empty corpus: no pre-tokenized chunks were produced. "
                        "Provide non-empty text (and disable compress_indents if it "
                        "reduces everything to whitespace)."
                    )

            model = trainer.train(
                _stream_chunks(),
                verbose=verbose,
                streaming=True,
                chunk_size_bytes=chunk_size_bytes,
            )
        else:
            chunks: List[str] = []
            for doc in corpus:
                if compress_indents:
                    doc = IndentationCompressor.compress_indents(doc)
                norm = normalizer.normalize(doc)
                chunks.extend(pre_tokenizer.pre_tokenize(norm))

            if not chunks:
                raise ValueError(
                    "Empty corpus: no pre-tokenized chunks were produced. "
                    "Provide non-empty text (and disable compress_indents if it "
                    "reduces everything to whitespace)."
                )

            model = trainer.train(chunks, verbose=verbose)

        return cls(normalizer=normalizer, pre_tokenizer=pre_tokenizer, model=model)

    # ------------------------------------------------------------------
    # Chat template API
    # ------------------------------------------------------------------

    @overload
    def apply_chat_template(
        self,
        conversation: List[Dict[str, Any]],
        tokenize: Literal[True] = True,
        add_generation_prompt: bool = False,
        chat_template: Optional[str] = None,
    ) -> List[int]: ...

    @overload
    def apply_chat_template(
        self,
        conversation: List[Dict[str, Any]],
        tokenize: Literal[False],
        add_generation_prompt: bool = False,
        chat_template: Optional[str] = None,
    ) -> str: ...

    @overload
    def apply_chat_template(
        self,
        conversation: List[Dict[str, Any]],
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        chat_template: Optional[str] = None,
    ) -> Union[str, List[int]]: ...

    def apply_chat_template(
        self,
        conversation: List[Dict[str, Any]],
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        chat_template: Optional[str] = None,
    ) -> Union[str, List[int]]:
        """Format a list of chat messages using a Jinja2 template and optionally
        tokenize the result.

        The method signature mirrors
        ``transformers.PreTrainedTokenizerBase.apply_chat_template`` so that
        code written for HuggingFace tokenizers can be ported with minimal
        changes.

        Template resolution order
        -------------------------
        1. The *chat_template* argument (if provided).
        2. ``self.chat_template`` (set on the instance or persisted via
           :meth:`save` / :meth:`load`).
        3. ``ValueError`` — no template available.

        A template value may be either:

        * A raw Jinja2 source string (containing ``{%`` or ``{{``), **or**
        * The name of a pre-bundled template: one of
          ``"chatml"``, ``"llama3"``, ``"mistral"``, ``"zephyr"``.

        Security: untrusted message *content* is sanitized (control-token
        sequences escaped) before rendering, so content cannot spoof turn
        boundaries in the tokenized output. Roles are restricted to
        ``[A-Za-z0-9_-]+`` for the same reason.

        Parameters
        ----------
        conversation:
            A list of message dicts.  Each dict must have the keys
            ``"role"`` (e.g. ``"user"``, ``"assistant"``, ``"system"``) and
            ``"content"`` (the message text).  Additional keys are forwarded
            to the template as-is.
        tokenize:
            * ``True`` (default) — return a ``List[int]`` of token IDs.
            * ``False`` — return the rendered string without tokenizing.
        add_generation_prompt:
            When ``True``, append the model's turn-opening markup so the
            model can begin generating immediately after the prompt.
        chat_template:
            Override the instance-level template for this call only.  Accepts
            a built-in template name or a raw Jinja2 string.

        Returns
        -------
        Union[str, List[int]]
            The rendered chat string (``tokenize=False``) or a list of integer
            token IDs (``tokenize=True``).

        Raises
        ------
        ImportError
            If ``jinja2`` is not installed.
        ValueError
            If no chat template is configured and none is passed as an argument.
        ValueError
            If *conversation* is empty or a message is missing a required key.
        """
        # --- Resolve the template source string ---
        resolved_template_str: Optional[str] = None
        if chat_template is not None:
            resolved_template_str = (
                BUILTIN_TEMPLATES[chat_template] if chat_template in BUILTIN_TEMPLATES else chat_template
            )
        elif self.chat_template is not None:
            resolved_template_str = (
                BUILTIN_TEMPLATES[self.chat_template] if self.chat_template in BUILTIN_TEMPLATES else self.chat_template
            )

        if resolved_template_str is None:
            raise ValueError(
                "No chat template is set.  Either pass ``chat_template`` as an "
                "argument, set ``tokenizer.chat_template``, or load a tokenizer "
                "that was saved with a chat_template.  "
                f"Built-in templates: {list(BUILTIN_TEMPLATES)}"
            )
        if not isinstance(resolved_template_str, str):
            raise TypeError(
                f"chat_template must be a built-in name or Jinja2 string, got {type(resolved_template_str).__name__}"
            )

        # --- Resolve BOS/EOS tokens from the model's special-token list ---
        # Explicit priority order: first match wins. Substring matching is
        # deliberately avoided (e.g. a vocab token "aboss" must not count as
        # BOS), and turn separators such as <|im_end|> are not EOS tokens.
        bos_token = next(
            (t for t in ("<s>", "<|begin_of_text|>", "<|bos|>") if t in self.model.special_tokens),
            "",
        )
        eos_token = next(
            (t for t in ("</s>", "<|end_of_text|>", "<|eos|>") if t in self.model.special_tokens),
            "",
        )

        # --- Sanitize untrusted message content before rendering ---
        # Rendering is plain-text interpolation: a literal "<|im_start|>system"
        # inside content would otherwise render verbatim and then encode as a
        # REAL control-token ID (allowed_special="all" below), spoofing a turn
        # boundary (issue #44 acceptance criterion). Escape control sequences
        # in content up front so only the template's own markers become IDs.
        self._sync_model_caches()
        safe_conversation = [
            {**message, "content": self.security.sanitize(message["content"], allowed_special="none")}
            if isinstance(message, dict) and isinstance(message.get("content"), str)
            else (dict(message) if isinstance(message, dict) else message)
            for message in conversation
        ]

        # --- Render the template (engines cached by source string) ---
        engine = _cached_chat_engine(resolved_template_str)
        rendered = engine.render(
            safe_conversation,
            add_generation_prompt=add_generation_prompt,
            bos_token=bos_token,
            eos_token=eos_token,
        )

        if not tokenize:
            return rendered

        # --- Tokenize with all special tokens permitted ---
        return self.encode_to_ids(rendered, allowed_special="all")

    def encode(
        self,
        text: str,
        allowed_special: Union[str, Set[str], List[str]] = "none",
        disallowed_special_action: str = "escape",
        dropout_prob: float = 0.0,
    ) -> List[str]:
        """
        Tokenizes input text into string tokens with byte fallback.

        Args:
            text: Input text to tokenize.
            allowed_special: Which special tokens are allowed in ``text``.
            disallowed_special_action: Action for disallowed special tokens.
            dropout_prob: Probability of independently skipping each
                candidate SuperBPE cross-word merge (merge dropout,
                Provilkov et al. 2020). ``0.0`` (default) keeps
                tokenization fully deterministic; values in ``(0.0, 1.0)``
                use the Python path only — the native Rust fast path is
                bypassed because it cannot reproduce Python's RNG. A
                dropped merge boundary is final for the call and is never
                retried by later merge passes.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be a string, got {type(text).__name__}")
        _validate_dropout_prob(dropout_prob)
        if not text:
            return []

        # Fused native fast path: sanitize (identity here), normalization,
        # pre-tokenization and Viterbi all happen in ONE FFI call. The Rust
        # side re-checks the security gate (NFKC-canonical "<|") and raises,
        # falling back to the full Python pipeline below. Skipped when merge
        # dropout is active: the native core cannot reproduce Python's RNG.
        native_kwargs = self._native_pipeline_kwargs()
        if (
            native_kwargs is not None
            and dropout_prob == 0.0
            and allowed_special == "none"
            and disallowed_special_action == "escape"
        ):
            assert _native_core is not None
            rust_trie = self.model._get_rust_trie()
            if rust_trie is None:
                native_kwargs = None
            else:
                if not self._requires_python_security(text):
                    return _native_core.rust_encode_text_native(
                        text, rust_trie, self.model.byte_fallback, **native_kwargs
                    )

        sanitized_text = self._prepare_text(
            text,
            allowed_special=allowed_special,
            disallowed_special_action=disallowed_special_action,
        )

        norm = self.normalizer.normalize(sanitized_text)
        chunks = self.pre_tokenizer.pre_tokenize(norm)

        # ponytail: batch per-text chunks 46→1 call; keep special-token bypass
        all_tokens: List[str] = []
        if not chunks:
            return []
        special = set(self.model.special_tokens)
        # fast path: no specials in this text (common)
        if not any(c in special for c in chunks):
            for lst in self.model.encode_batch(chunks):
                all_tokens.extend(lst)
        else:
            # mixed — batch only non-specials
            non_special = [c for c in chunks if c not in special]
            batch = self.model.encode_batch(non_special) if non_special else []
            it = iter(batch)
            for c in chunks:
                if c in special:
                    all_tokens.append(c)
                else:
                    all_tokens.extend(next(it))

        return self._apply_cross_word_merges(all_tokens, dropout_prob=dropout_prob)

    def sample(
        self,
        text: str,
        alpha: float = 0.5,
        allowed_special: Union[str, Set[str], List[str]] = "none",
        disallowed_special_action: str = "escape",
        dropout_prob: float = 0.0,
    ) -> List[str]:
        """Sample tokenization using Subword Regularization (Kudo 2018).

        Args:
            text: Input text to tokenize.
            alpha: Sampling temperature for the lattice sampler.
            allowed_special: Which special tokens are allowed in ``text``.
            disallowed_special_action: Action for disallowed special tokens.
            dropout_prob: Merge-dropout probability applied to SuperBPE
                cross-word merges; behaves as in :meth:`encode`.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be a string, got {type(text).__name__}")
        _validate_dropout_prob(dropout_prob)
        if not text:
            return []
        if alpha <= 0:
            raise ValueError(f"alpha must be greater than zero, got {alpha}")

        sanitized_text = self._prepare_text(
            text,
            allowed_special=allowed_special,
            disallowed_special_action=disallowed_special_action,
        )
        norm = self.normalizer.normalize(sanitized_text)
        chunks = self.pre_tokenizer.pre_tokenize(norm)

        all_tokens: List[str] = []
        for chunk in chunks:
            if chunk in self.model.special_tokens:
                all_tokens.append(chunk)
            else:
                all_tokens.extend(self.model.sample(chunk, alpha=alpha))

        return self._apply_cross_word_merges(all_tokens, dropout_prob=dropout_prob)

    def encode_to_ids(
        self,
        text: str,
        allowed_special: Union[str, Set[str], List[str]] = "none",
        disallowed_special_action: str = "escape",
        dropout_prob: float = 0.0,
    ) -> List[int]:
        """Encodes text to token IDs; ``dropout_prob`` behaves as in :meth:`encode`."""
        if not isinstance(text, str):
            raise TypeError(f"text must be a string, got {type(text).__name__}")
        _validate_dropout_prob(dropout_prob)
        if not text:
            return []

        native_kwargs = self._native_pipeline_kwargs()
        if (
            native_kwargs is not None
            and dropout_prob == 0.0
            and allowed_special == "none"
            and disallowed_special_action == "escape"
            and hasattr(_native_core, "rust_encode_text_native_ids")
        ):
            assert _native_core is not None
            rust_trie = self.model._get_rust_trie()
            if rust_trie is not None:
                if not self._requires_python_security(text):
                    return _native_core.rust_encode_text_native_ids(
                        text, rust_trie, self.model.byte_fallback, **native_kwargs
                    )

        tokens = self.encode(
            text,
            allowed_special=allowed_special,
            disallowed_special_action=disallowed_special_action,
            dropout_prob=dropout_prob,
        )
        unk_id = self.model.token_to_id.get(self.model.unk_token, 0)
        return [self.model.token_to_id.get(t, unk_id) for t in tokens]

    def count_tokens(
        self,
        text: str,
        allowed_special: Union[str, Set[str], List[str]] = "none",
        disallowed_special_action: str = "escape",
        dropout_prob: float = 0.0,
    ) -> int:
        """Counts the number of tokens produced for ``text`` without allocating token lists or IDs."""
        if not isinstance(text, str):
            raise TypeError(f"text must be a string, got {type(text).__name__}")
        _validate_dropout_prob(dropout_prob)
        if not text:
            return 0

        native_kwargs = self._native_pipeline_kwargs()
        if (
            native_kwargs is not None
            and dropout_prob == 0.0
            and allowed_special == "none"
            and disallowed_special_action == "escape"
        ):
            native_count = native_function(_native_core, "rust_count_tokens")
            if native_count is not None:
                rust_trie = self.model._get_rust_trie()
                if rust_trie is not None and not self._requires_python_security(text):
                    return native_count(text, rust_trie, self.model.byte_fallback, **native_kwargs)

        return len(
            self.encode_to_ids(
                text,
                allowed_special=allowed_special,
                disallowed_special_action=disallowed_special_action,
                dropout_prob=dropout_prob,
            )
        )

    def sample_to_ids(
        self,
        text: str,
        alpha: float = 0.5,
        allowed_special: Union[str, Set[str], List[str]] = "none",
        disallowed_special_action: str = "escape",
        dropout_prob: float = 0.0,
    ) -> List[int]:
        tokens = self.sample(
            text,
            alpha=alpha,
            allowed_special=allowed_special,
            disallowed_special_action=disallowed_special_action,
            dropout_prob=dropout_prob,
        )
        unk_id = self.model.token_to_id.get(self.model.unk_token, 0)
        return [self.model.token_to_id.get(t, unk_id) for t in tokens]

    def encode_with_offsets(
        self,
        text: str,
        allowed_special: Union[str, Set[str], List[str]] = "none",
        disallowed_special_action: str = "escape",
        dropout_prob: float = 0.0,
    ) -> List[Token]:
        """Encodes text to tokens with exact character spans.

        Merges dropped by ``dropout_prob > 0`` keep their constituents'
        spans intact, so the emitted spans always tile the input without
        gaps or overlaps and decode reconstruction is preserved.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be a string, got {type(text).__name__}")
        _validate_dropout_prob(dropout_prob)
        if not text:
            return []

        native_kwargs = self._native_pipeline_kwargs()
        if (
            native_kwargs is not None
            and dropout_prob == 0.0
            and allowed_special == "none"
            and disallowed_special_action == "escape"
        ):
            native_offsets = native_function(_native_core, "rust_encode_text_native_with_offsets")
            if native_offsets is not None:
                rust_trie = self.model._get_rust_trie()
                if rust_trie is not None and not self._requires_python_security(text):
                    raw_tokens = native_offsets(text, rust_trie, self.model.byte_fallback, **native_kwargs)
                    return [Token(t, t_id, (start, end)) for t, t_id, start, end in raw_tokens]

        prepared_text, prepared_alignment = self._prepare_text_with_alignment(
            text,
            allowed_special=allowed_special,
            disallowed_special_action=disallowed_special_action,
        )
        norm, normalization_alignment = self.normalizer.normalize_with_alignment(prepared_text)
        alignment = self._compose_alignment(normalization_alignment, prepared_alignment)
        pre_tokens = self.pre_tokenizer.pre_tokenize_with_offsets(norm, alignment)

        result: List[Token] = []
        unk_id = self.model.token_to_id.get(self.model.unk_token, 0)

        for pt in pre_tokens:
            chunk = pt.text
            if chunk in self.model.special_tokens:
                t_id = self.model.token_to_id.get(chunk, unk_id)
                result.append(Token(text=chunk, id=t_id, raw_span=pt.raw_span))
            else:
                for st, start, end in self.model.encode_with_spans(chunk):
                    t_id = self.model.token_to_id.get(st, unk_id)
                    norm_start = pt.norm_span[0] + start
                    norm_end = pt.norm_span[0] + end
                    source_spans = alignment[norm_start:norm_end]
                    raw_span = (
                        min(span[0] for span in source_spans),
                        max(span[1] for span in source_spans),
                    )
                    result.append(Token(text=st, id=t_id, raw_span=raw_span))

        return self._apply_cross_word_merges_with_spans(result, dropout_prob=dropout_prob)

    def encode_batch(
        self,
        texts: Sequence[str],
        allowed_special: Union[str, Set[str], List[str]] = "none",
        disallowed_special_action: str = "escape",
        num_workers: Optional[int] = None,
        dropout_prob: float = 0.0,
    ) -> List[List[str]]:
        """Encodes a sequence of texts, parallelizing across workers when batch is large.

        ``dropout_prob`` is honored on every row; non-zero values bypass the
        native Rust fused batch path and use the per-text Python path
        (the native core cannot reproduce Python's RNG). With
        ``dropout_prob > 0`` and ``num_workers > 1``, rows draw from the
        shared global ``random`` module under thread scheduling, so
        per-row segmentations are not reproducible across runs even with
        a fixed seed.
        """
        _validate_dropout_prob(dropout_prob)
        if not texts:
            return []
        texts = list(texts) if not isinstance(texts, (list, tuple)) else texts
        if num_workers is not None and num_workers < 1:
            raise ValueError(f"num_workers must be >= 1 (or None), got {num_workers}")

        # Fused native batch: one FFI + Rayon across texts
        if (
            allowed_special == "none"
            and disallowed_special_action == "escape"
            and (num_workers is None or num_workers > 1)
            and dropout_prob == 0.0
        ):
            native_tokens = self._encode_tokens_native_batch(texts)
            if native_tokens is not None:
                return native_tokens

        if len(texts) <= 64 or num_workers == 1:
            return [
                self.encode(
                    t,
                    allowed_special=allowed_special,
                    disallowed_special_action=disallowed_special_action,
                    dropout_prob=dropout_prob,
                )
                for t in texts
            ]

        workers = num_workers or min(os.cpu_count() or 1, 8)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            return list(
                executor.map(
                    lambda t: self.encode(
                        t,
                        allowed_special=allowed_special,
                        disallowed_special_action=disallowed_special_action,
                        dropout_prob=dropout_prob,
                    ),
                    texts,
                )
            )

    def encode_to_ids_batch(
        self,
        texts: Sequence[str],
        allowed_special: Union[str, Set[str], List[str]] = "none",
        disallowed_special_action: str = "escape",
        num_workers: Optional[int] = None,
        dropout_prob: float = 0.0,
    ) -> List[List[int]]:
        """Encodes a sequence of texts to token IDs, parallelizing across workers when batch is large.

        Non-zero ``dropout_prob`` bypasses the native Rust fused batch path
        and encodes each text through the Python path. With
        ``dropout_prob > 0`` and ``num_workers > 1``, per-row results are
        not reproducible across runs because rows share the global RNG.
        """
        _validate_dropout_prob(dropout_prob)
        if not texts:
            return []
        texts = list(texts) if not isinstance(texts, (list, tuple)) else texts
        if num_workers is not None and num_workers < 1:
            raise ValueError(f"num_workers must be >= 1 (or None), got {num_workers}")

        # Fused native batch: one FFI + Rayon directly to token IDs with zero intermediate string allocations.
        # Only when the whole batch can be proven equivalent to the per-text Python path (gates below).
        if (
            allowed_special == "none"
            and disallowed_special_action == "escape"
            and (num_workers is None or num_workers > 1)
            and dropout_prob == 0.0
        ):
            native_ids = self._encode_ids_native_batch(texts)
            if native_ids is not None:
                return native_ids

            native_tokens = self._encode_tokens_native_batch(texts)
            if native_tokens is not None:
                token_to_id = self.model.token_to_id
                unk_id = token_to_id.get(self.model.unk_token, 0)
                return [[token_to_id.get(tok, unk_id) for tok in toks] for toks in native_tokens]

        if len(texts) <= 64 or num_workers == 1:
            return [
                self.encode_to_ids(
                    t,
                    allowed_special=allowed_special,
                    disallowed_special_action=disallowed_special_action,
                    dropout_prob=dropout_prob,
                )
                for t in texts
            ]

        workers = num_workers or min(os.cpu_count() or 1, 8)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            return list(
                executor.map(
                    lambda t: self.encode_to_ids(
                        t,
                        allowed_special=allowed_special,
                        disallowed_special_action=disallowed_special_action,
                        dropout_prob=dropout_prob,
                    ),
                    texts,
                )
            )

    def count_tokens_batch(
        self,
        texts: Sequence[str],
        allowed_special: Union[str, Set[str], List[str]] = "none",
        disallowed_special_action: str = "escape",
        num_workers: Optional[int] = None,
        dropout_prob: float = 0.0,
    ) -> List[int]:
        """Counts tokens for a sequence of texts without allocating per-text token lists or IDs."""
        _validate_dropout_prob(dropout_prob)
        if not texts:
            return []
        texts = list(texts) if not isinstance(texts, (list, tuple)) else texts
        if not texts:
            return []
        if num_workers is not None and num_workers < 1:
            raise ValueError(f"num_workers must be >= 1 (or None), got {num_workers}")

        if (
            allowed_special == "none"
            and disallowed_special_action == "escape"
            and (num_workers is None or num_workers > 1)
            and dropout_prob == 0.0
        ):
            native_counts = self._count_tokens_native_batch(texts)
            if native_counts is not None:
                return native_counts

        if num_workers == 1:
            return [
                self.count_tokens(
                    t,
                    allowed_special=allowed_special,
                    disallowed_special_action=disallowed_special_action,
                    dropout_prob=dropout_prob,
                )
                for t in texts
            ]

        return [
            len(ids)
            for ids in self.encode_to_ids_batch(
                texts,
                allowed_special=allowed_special,
                disallowed_special_action=disallowed_special_action,
                num_workers=num_workers,
                dropout_prob=dropout_prob,
            )
        ]

    def encode_with_offsets_batch(
        self,
        texts: Sequence[str],
        allowed_special: Union[str, Set[str], List[str]] = "none",
        disallowed_special_action: str = "escape",
        num_workers: Optional[int] = None,
        dropout_prob: float = 0.0,
    ) -> List[List[Token]]:
        """Encodes a sequence of texts with exact spans, parallelizing across workers when batch is large.

        Merges dropped by non-zero ``dropout_prob`` keep their constituents'
        spans intact, so spans tile each input without gaps or overlaps.
        With ``dropout_prob > 0`` and ``num_workers > 1``, per-row results
        are not reproducible across runs because rows share the global RNG.
        """
        _validate_dropout_prob(dropout_prob)
        if not texts:
            return []
        texts = list(texts) if not isinstance(texts, (list, tuple)) else texts
        if not texts:
            return []
        if num_workers is not None and num_workers < 1:
            raise ValueError(f"num_workers must be >= 1 (or None), got {num_workers}")

        if (
            allowed_special == "none"
            and disallowed_special_action == "escape"
            and (num_workers is None or num_workers > 1)
            and dropout_prob == 0.0
        ):
            native_offsets = self._encode_offsets_native_batch(texts)
            if native_offsets is not None:
                return native_offsets

        if len(texts) <= 64 or num_workers == 1:
            return [
                self.encode_with_offsets(
                    t,
                    allowed_special=allowed_special,
                    disallowed_special_action=disallowed_special_action,
                    dropout_prob=dropout_prob,
                )
                for t in texts
            ]

        workers = num_workers or min(os.cpu_count() or 1, 8)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            return list(
                executor.map(
                    lambda t: self.encode_with_offsets(
                        t,
                        allowed_special=allowed_special,
                        disallowed_special_action=disallowed_special_action,
                        dropout_prob=dropout_prob,
                    ),
                    texts,
                )
            )

    def encode_with_metrics(
        self,
        text: str,
        allowed_special: Union[str, Set[str], List[str]] = "none",
        disallowed_special_action: str = "escape",
    ) -> TokenizationReport:
        """
        Encodes text and computes runtime diagnostic metrics (byte-fallback rate, compression ratio).
        """
        tokens_with_offsets = self.encode_with_offsets(
            text,
            allowed_special=allowed_special,
            disallowed_special_action=disallowed_special_action,
        )
        tokens = [t.text for t in tokens_with_offsets]
        token_ids = [t.id for t in tokens_with_offsets]
        token_spans = [t.raw_span for t in tokens_with_offsets]
        raw_bytes = text.encode("utf-8")
        num_tokens = len(tokens)
        num_bytes = len(raw_bytes)
        num_chars = len(text)

        byte_fallback_tokens = sum(1 for t in tokens if ByteFallbackEngine.is_byte_token(t))
        byte_fallback_rate = (byte_fallback_tokens / num_tokens) if num_tokens > 0 else 0.0
        compression_ratio = (num_bytes / num_tokens) if num_tokens > 0 else 0.0
        avg_token_len = (sum(len(t) for t in tokens) / num_tokens) if num_tokens > 0 else 0.0

        return TokenizationReport(
            tokens=tokens,
            token_ids=token_ids,
            token_spans=token_spans,
            num_tokens=num_tokens,
            num_bytes=num_bytes,
            num_chars=num_chars,
            byte_fallback_tokens=byte_fallback_tokens,
            byte_fallback_rate=byte_fallback_rate,
            compression_ratio_bytes_per_token=compression_ratio,
            avg_token_length=avg_token_len,
        )

    @property
    def _indent_compression_enabled(self) -> bool:
        return any(tok in self.model.special_tokens for tok in IndentationCompressor.INDENT_SPECIAL_TOKENS)

    def decode(self, token_ids: List[int], strict: bool = False) -> str:
        decoded = self.model.decode(token_ids, space_char=self.normalizer.space_char, strict=strict)
        if self._indent_compression_enabled:
            decoded = IndentationCompressor.decompress_indents(decoded)
        return self.normalizer.restore_escaped_metaspace(decoded)

    def decode_tokens(self, tokens: Sequence[str], *, strict: bool = True) -> str:
        """Decodes a list of token strings directly back to the original text string.

        strict=True (default): raises UnicodeDecodeError on truncated or invalid
        UTF-8 byte-fallback sequences.
        strict=False: replaces truncated or invalid UTF-8 byte-fallback sequences
        with U+FFFD. Unknown token string handling preserves the previous
        fallback behavior when the fallback ID is absent from the vocabulary.
        """
        unk_id = self.model.token_to_id.get(self.model.unk_token, 0)
        token_ids = [self.model.token_to_id.get(t, unk_id) for t in tokens]
        if strict and unk_id not in self.model.id_to_token:
            resolved_tokens: List[str] = []
            for token_id in token_ids:
                tok = self.model.id_to_token.get(token_id)
                if tok is None:
                    if isinstance(self.model, UnigramModel):
                        resolved_tokens.append(self.model.unk_token)
                    continue
                resolved_tokens.append(tok)
            decoded = ByteFallbackEngine.decode_tokens(
                resolved_tokens,
                space_char=self.normalizer.space_char,
                strict=True,
            )
            if self._indent_compression_enabled:
                decoded = IndentationCompressor.decompress_indents(decoded)
            return self.normalizer.restore_escaped_metaspace(decoded)
        return self.decode(token_ids, strict=strict)

    def decode_batch(
        self,
        token_id_sequences: Sequence[Sequence[int]],
        num_workers: Optional[int] = None,
    ) -> List[str]:
        """Decodes a batch of token-ID sequences in parallel.

        This is the batch counterpart of :meth:`encode_batch`. It
        delegates to :meth:`decode` for each row; for large batches a
        thread pool provides modest speedup because the inner
        :meth:`BPEModel.decode` is Python-bound and the GIL is
        released during the byte-fallback decoding step.
        """
        if not token_id_sequences:
            return []
        if num_workers is not None and num_workers < 1:
            raise ValueError(f"num_workers must be >= 1 (or None), got {num_workers}")
        if len(token_id_sequences) <= 64 or num_workers == 1:
            return [self.decode(seq if isinstance(seq, list) else list(seq)) for seq in token_id_sequences]
        workers = num_workers or min(os.cpu_count() or 1, 8)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            return list(
                executor.map(
                    lambda seq: self.decode(seq if isinstance(seq, list) else list(seq)),
                    token_id_sequences,
                )
            )

    def get_streaming_decoder(self, skip_special_tokens: bool = True) -> StreamingDecoder:
        indent_replacements = {}
        if self._indent_compression_enabled:
            indent_replacements = {token: " " * count for count, token in IndentationCompressor.INDENT_MAP}
            indent_replacements["<|tab|>"] = "\t"
        return StreamingDecoder(
            id_to_token=self.model.id_to_token,
            space_char=self.normalizer.space_char,
            skip_special_tokens=skip_special_tokens,
            special_tokens=self.model.special_tokens,
            special_replacements=indent_replacements,
            metaspace_escape=(
                self.normalizer._ESCAPE_PREFIX,
                self.normalizer._ESCAPED_METASPACE,
            ),
        )

    def save(self, directory: Union[str, Path], save_binary: bool = True) -> None:
        """Saves tokenizer configuration and vocabulary. Automatically generates .uniqtok binary format."""
        dir_path = Path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)

        config = {
            "vocab": self.model.vocab,
            "token_to_id": self.model.token_to_id,
            "special_tokens": self.model.special_tokens,
            "space_char": self.normalizer.space_char,
            "split_digits": self.pre_tokenizer.split_digits,
            "max_subword_len": self.model.max_subword_len,
            "byte_fallback": self.model.byte_fallback,
            "unk_token": self.model.unk_token,
            "normalizer": {
                "space_char": self.normalizer.space_char,
                "lowercase": self.normalizer.lowercase,
                "casefold": self.normalizer.casefold,
                "normalize_unicode": self.normalizer.normalize_unicode,
                "normalize_punctuation": self.normalizer.normalize_punctuation,
                "normalize_unicode_spaces": self.normalizer.normalize_unicode_spaces,
                "collapse_whitespaces": self.normalizer.collapse_whitespaces,
                "strip_whitespace": self.normalizer.strip_whitespace,
            },
            "pre_tokenizer": {
                "space_char": self.pre_tokenizer.space_char,
                "split_digits": self.pre_tokenizer.split_digits,
                "split_punctuation": self.pre_tokenizer.split_punctuation,
                "keep_special_tokens": self.pre_tokenizer.keep_special_tokens,
                "special_token_pattern": self.pre_tokenizer.special_token_pattern,
                "hex_literals": self.pre_tokenizer.hex_literals,
                "digit_chunk_size": self.pre_tokenizer.digit_chunk_size,
                "digit_chunking": self.pre_tokenizer.digit_chunking,
                "preset": self.pre_tokenizer.preset,
            },
        }

        if self.chat_template is not None:
            config["chat_template"] = self.chat_template
        if self._merge_engine_arg is not None:
            if isinstance(self._merge_engine_arg, str):
                config["merge_engine"] = self._merge_engine_arg
            else:
                warnings.warn(
                    "Custom MergeEngine instance cannot be serialized to tokenizer config and will revert to default on load.",
                    UserWarning,
                    stacklevel=2,
                )

        with open(dir_path / "tokenizer.json", "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        if save_binary:
            from uniqtoken.binary_format import export_binary

            binary_path = dir_path / "tokenizer.uniqtok"
            try:
                export_binary(self, binary_path)
            except (ValueError, OSError) as e:
                # Sparse token IDs, inconsistent vocab, or I/O export failure:
                # preserve successful JSON save and remove any stale binary file.
                if binary_path.is_file():
                    binary_path.unlink()
                if isinstance(e, OSError):
                    warnings.warn(
                        f"Failed to export binary model to {binary_path} ({e}); continuing with JSON-only save.",
                        UserWarning,
                        stacklevel=2,
                    )

    @classmethod
    def load(
        cls,
        directory: Union[str, Path],
        prefer_binary: bool = True,
        merge_engine: Optional[Union[str, MergeEngine]] = None,
    ) -> CustomTokenizer:
        """Loads a CustomTokenizer. Prefers zero-copy .uniqtok format for sub-millisecond cold starts."""
        dir_path = Path(directory)
        binary_file = dir_path / "tokenizer.uniqtok"

        if prefer_binary and binary_file.is_file():
            try:
                from uniqtoken.binary_format import load_binary

                return load_binary(binary_file, use_mmap=True, merge_engine=merge_engine)
            except (ValueError, OSError) as e:
                # Safe fallback to standard JSON on corrupted binary or I/O failure
                warnings.warn(
                    f"Failed to load binary model from {binary_file} ({e}); falling back to JSON format.",
                    UserWarning,
                    stacklevel=2,
                )

        with open(dir_path / "tokenizer.json", "r", encoding="utf-8") as f:
            config = json.load(f)

        vocab = config["vocab"]
        token_to_id = config["token_to_id"]
        id_to_token = {int(v): k for k, v in token_to_id.items()}
        special_tokens = config["special_tokens"]

        model = UnigramModel(
            vocab=vocab,
            token_to_id=token_to_id,
            id_to_token=id_to_token,
            special_tokens=special_tokens,
            max_subword_len=config.get("max_subword_len", 16),
            byte_fallback=config.get("byte_fallback", True),
            unk_token=config.get("unk_token", "<|unk|>"),
        )

        normalizer_config = config.get("normalizer", {})
        pre_tokenizer_config = config.get("pre_tokenizer", {})

        normalizer = Normalizer(
            space_char=normalizer_config.get("space_char", config.get("space_char", "\u2581")),
            lowercase=normalizer_config.get("lowercase", False),
            casefold=normalizer_config.get("casefold", False),
            normalize_unicode=normalizer_config.get("normalize_unicode", True),
            normalize_punctuation=normalizer_config.get("normalize_punctuation", False),
            normalize_unicode_spaces=normalizer_config.get("normalize_unicode_spaces", True),
            collapse_whitespaces=normalizer_config.get("collapse_whitespaces", False),
            strip_whitespace=normalizer_config.get("strip_whitespace", False),
        )
        pre_tokenizer = RegexPreTokenizer(
            space_char=pre_tokenizer_config.get("space_char", config.get("space_char", "\u2581")),
            split_digits=pre_tokenizer_config.get("split_digits", config.get("split_digits", False)),
            split_punctuation=pre_tokenizer_config.get("split_punctuation", True),
            keep_special_tokens=pre_tokenizer_config.get("keep_special_tokens", True),
            special_token_pattern=pre_tokenizer_config.get("special_token_pattern", r"<\|[^\s|]+\|>"),
            hex_literals=pre_tokenizer_config.get("hex_literals", True),
            digit_chunk_size=pre_tokenizer_config.get("digit_chunk_size"),
            # Legacy configs predate digit_chunking: they trained with greedy
            # digits (digit_chunk_size=None) or an explicit chunk size.
            digit_chunking=pre_tokenizer_config.get(
                "digit_chunking",
                "greedy" if pre_tokenizer_config.get("digit_chunk_size") is None else "block3",
            ),
            preset=pre_tokenizer_config.get("preset"),
        )

        resolved_engine = merge_engine if merge_engine is not None else config.get("merge_engine", None)
        tokenizer = cls(
            normalizer=normalizer,
            pre_tokenizer=pre_tokenizer,
            model=model,
            merge_engine=resolved_engine,
        )
        tokenizer.chat_template = config.get("chat_template", None)
        return tokenizer

    def export_to_huggingface(self, directory: Union[str, Path]) -> None:
        """
        Exports the tokenizer to canonical HuggingFace tokenizer.json and tokenizer_config.json schema.
        """
        from .hf_exporter import HuggingFaceExporter

        HuggingFaceExporter.save_hf_pretrained(self, directory)

    def push_to_hub(
        self,
        repo_id: str,
        token: Optional[str] = None,
        commit_message: str = "Upload UniqToken model",
        private: bool = False,
        **kwargs: Any,
    ) -> str:
        """Pushes the HuggingFace-compatible tokenizer files to the Hugging Face Hub.

        Args:
            repo_id: Hub repository id of the form ``"owner/model"``.
            token: Optional Hub access token used for authentication.
            commit_message: Commit message recorded for the upload commit.
            private: Repository visibility applied when the repo is created. Has no
                effect on an already existing repo.
            **kwargs: Forwarded to ``HfApi.upload_folder``.

        Returns:
            The commit URL of the completed synchronous upload, or the PR URL
            string when ``multi_commits=True`` is passed.
        """
        from .hf_exporter import HuggingFaceExporter

        return HuggingFaceExporter.push_to_hub(
            self, repo_id, token=token, commit_message=commit_message, private=private, **kwargs
        )

    def export_to_gguf(self, output_path: Optional[Union[str, Path]] = None, model_name: str = "llama") -> bytes:
        """
        Exports the tokenizer to LLaMA.cpp GGUF v3 binary format.
        Optionally writes to output_path if provided, and returns the binary GGUF bytes.
        """
        from .hf_exporter import HuggingFaceExporter

        return HuggingFaceExporter.export_to_gguf(self, output_path=output_path, model_name=model_name)

    def memory_footprint(self) -> Dict[str, Any]:
        """Computes memory footprint of the loaded tokenizer components."""
        import sys

        footprint: Dict[str, Any] = {
            "tokenizer_type": type(self.model).__name__,
            "vocab_size": len(self.model.vocab) if hasattr(self.model, "vocab") else 0,
        }
        if hasattr(self.model, "memory_footprint"):
            footprint["model"] = self.model.memory_footprint()
        else:
            footprint["model"] = {"total_model_bytes": sys.getsizeof(self.model)}

        footprint["special_tokens_count"] = len(self.model.special_tokens)
        model_bytes = footprint["model"].get("total_model_bytes", 0)
        footprint["total_bytes"] = model_bytes + sys.getsizeof(self)
        return footprint
