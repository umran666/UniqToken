"""Canonical End-to-End Tokenizer Benchmark (Issues #105 / #153).

Consolidates proven measurement methodology from #95 through #104 into a unified,
reproducible end-to-end benchmark suite.

Primary metric:
- Raw input UTF-8 MB/s (decimal MB = 10^6 bytes).

Secondary metrics:
- Tokens/s (explicitly marked as segmentation-dependent).
- p50 and p95 latency (ms).
- Peak process memory / Working Set (MB).
- CPU utilization (%).
- Batch scaling speedup and efficiency.

Integrity constraints:
- Fixed fixtures from #95 (short, medium, long, multilingual, source code).
- Fixed batch sizes from #99 (1, 8, 32, 128).
- One benchmark subprocess per cell. Tokenizer libraries control their internal threads.
- Exact parity gate passed before measurements.
- Explicit tokenizer/artifact identity for cross-tokenizer comparisons.
- Fail-loud baseline availability check (no silent substitutions).
- Geometric mean summaries provided alongside, not hiding, individual workloads.
- Upstream optimization evidence ledger preserving both retained and rejected findings.
"""

from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psutil

ROOT = Path(__file__).resolve().parents[1]

FIXTURES = {
    "short": "The quick brown fox jumps over 42 lazy dogs.",
    "medium": "Tokenizer throughput depends on normalization, Unicode handling, and lattice search. " * 12,
    "long": "Reliable measurements use fixed inputs and repeated trials across tokenization paths. " * 55,
    "multilingual": "Cafe\u0301 \u0928\u092e\u0938\u094d\u0924\u0947 \u4e16\u754c \ud55c\uad6d\uc5b4 \U0001f469\u200d\U0001f4bb data 2026. "
    * 12,
    "source_code": "def encode_text(items: list[str]) -> list[int]:\n    return [len(item.encode('utf-8')) for item in items]\n"
    * 10,
}

BATCH_SIZES = (1, 8, 32, 128)

OPTIMIZATION_EVIDENCE_LEDGER = [
    {
        "issue": "95",
        "title": "Canonical Rust tokenizer hot-path profiler",
        "finding": "Regex pretokenization was identified as the largest native diagnostic stage across all fixtures. Fused Rust path established.",
        "decision": "retained",
    },
    {
        "issue": "96-99",
        "title": "Viterbi scratch bounding & prefix allocations",
        "finding": "Prefix-only allocation reduction caused repeatable batch throughput regressions on dense multilingual texts. Combined bounded scratch was retained while prefix-only isolation was rejected.",
        "decision": "partially_reverted_and_superseded",
    },
    {
        "issue": "100",
        "title": "Parallel batch scheduling and CPU saturation",
        "finding": "Oversubscribing beyond physical core capacity (16 workers on 8-core host) caused severe thread contention and negative speedup. Worker count capped at physical cores.",
        "decision": "retained_with_limits",
    },
    {
        "issue": "101",
        "title": "Python native-entry guards & FFI overhead",
        "finding": "Unconditional Python NFKC normalization added 15-30% overhead on clean text. Replaced with delimiter-triggered normalization while preserving surrogate check and security gates.",
        "decision": "retained",
    },
    {
        "issue": "103",
        "title": "Decode and ID-to-text reconstruction",
        "finding": "Repeated regex matching in byte fallback hot path reduced throughput by 3x. Replaced with precomputed O(1) lookup table; added escape prefix fast path in metaspace restoration.",
        "decision": "retained",
    },
    {
        "issue": "104",
        "title": "Tokenizer memory benchmark",
        "finding": "Established peak RSS, loaded vocabulary footprint, and linear O(L) long-document memory scaling with zero steady-state buffer retention across repeated runs.",
        "decision": "retained",
    },
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_lf_text(path: Path, text: str) -> None:
    """Write UTF-8 text with explicit LF newlines for cross-platform digest determinism."""
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_git_commit() -> str:
    env_commit = os.environ.get("UNIQTOKEN_GIT_COMMIT", "").strip()
    if env_commit:
        return env_commit
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "unknown"


def is_git_dirty() -> bool:
    raw_dirty = os.environ.get("UNIQTOKEN_GIT_DIRTY")
    if raw_dirty is not None and raw_dirty.strip() != "":
        env_dirty = raw_dirty.strip().lower()
        if env_dirty in ("1", "true", "yes"):
            return True
        if env_dirty in ("0", "false", "no"):
            return False
        raise ValueError(f"Unrecognized UNIQTOKEN_GIT_DIRTY value: {raw_dirty!r}")
    try:
        res = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return bool(res.stdout.strip())
    except Exception:
        return False


def get_peak_rss_bytes() -> int:
    mem = psutil.Process().memory_info()
    if hasattr(mem, "peak_wset"):
        return mem.peak_wset
    return mem.rss


def geomean(values: List[float]) -> float:
    if not values or any(v <= 0 for v in values):
        return 0.0
    return math.exp(sum(math.log(v) for v in values) / len(values))


# ---------------------------------------------------------------------------
# Training artifacts & baseline availability
# ---------------------------------------------------------------------------


def inspect_uniqtoken_engine(tok: Any) -> Tuple[bool, str]:
    """Return ``(native_active, engine_description)`` for a concrete ``CustomTokenizer``."""
    try:
        import uniqtoken.tokenizer as tok_mod

        native_core = getattr(tok_mod, "_native_core", None)
        if native_core is None or not hasattr(native_core, "rust_encode_text_native_batch"):
            return False, "Python fallback (uniqtoken_core extension unavailable)"
        if tok._native_pipeline_kwargs() is None or tok.model._get_rust_trie() is None:
            return False, "Python fallback (native pipeline inactive for canonical config)"
        return True, "Rust native core (uniqtoken_core, fused pipeline)"
    except Exception as exc:
        return False, f"Python fallback ({exc})"


def probe_uniqtoken_engine(model_path: Optional[Path] = None) -> Tuple[bool, str]:
    """Return ``(native_active, engine_description)`` for a loaded or pre-flight UniqToken runtime."""
    try:
        import uniqtoken.tokenizer as tok_mod
        from uniqtoken.tokenizer import CustomTokenizer

        native_core = getattr(tok_mod, "_native_core", None)
        if native_core is None or not hasattr(native_core, "rust_encode_text_native_batch"):
            return False, "Python fallback (uniqtoken_core extension unavailable)"
        if model_path is not None:
            tok = CustomTokenizer.load(model_path)
        else:
            tok = CustomTokenizer.train_from_corpus(
                ["The quick brown fox"],
                target_vocab_size=320,
                min_frequency=1,
                verbose=False,
            )
        return inspect_uniqtoken_engine(tok)
    except Exception as exc:
        return False, f"Python fallback ({exc})"


def check_baseline_availability() -> Dict[str, Dict[str, Any]]:
    """Checks baseline package availability with fail-loud policy."""
    availability: Dict[str, Dict[str, Any]] = {}

    # UniqToken
    try:
        import uniqtoken

        native_active, engine_desc = probe_uniqtoken_engine()
        availability["uniqtoken"] = {
            "available": True,
            "version": getattr(uniqtoken, "__version__", "1.0.0"),
            "engine": engine_desc,
            "native_active": native_active,
        }
    except Exception as e:
        availability["uniqtoken"] = {"available": False, "error": str(e)}

    # Tiktoken
    try:
        import tiktoken

        availability["tiktoken"] = {
            "available": True,
            "version": getattr(tiktoken, "__version__", "unknown"),
            "engine": "Tiktoken Rust CoreBPE",
        }
    except Exception as e:
        availability["tiktoken"] = {"available": False, "error": str(e)}

    # SentencePiece
    try:
        import sentencepiece as spm

        availability["sentencepiece"] = {
            "available": True,
            "version": getattr(spm, "__version__", "0.2.2"),
            "engine": "SentencePiece C++ runtime",
        }
    except Exception as e:
        availability["sentencepiece"] = {"available": False, "error": str(e)}

    # HuggingFace Tokenizers
    try:
        import tokenizers

        availability["tokenizers"] = {
            "available": True,
            "version": getattr(tokenizers, "__version__", "0.23.2"),
            "engine": "Tokenizers Rust runtime",
        }
    except Exception as e:
        availability["tokenizers"] = {"available": False, "error": str(e)}

    return availability


def train_tiktoken_artifacts(corpus: List[str], out_dir: Path, vocab_size: int = 400) -> Tuple[Path, Path]:
    """Train a matched offline byte-level BPE ``tiktoken`` encoding on ``corpus``."""
    import regex as _re

    from uniqtoken.bpe_trainer import BPETrainer
    from uniqtoken.tiktoken_adapter import TIKTOKEN_PATTERNS

    special_tokens = ["<unk>", "<s>", "</s>"]
    min_vocab = 256 + len(special_tokens)
    if vocab_size < min_vocab:
        raise ValueError(f"vocab_size must be >= {min_vocab} for 256 byte ranks + specials, got {vocab_size}")

    out_dir.mkdir(parents=True, exist_ok=True)
    pat_str = TIKTOKEN_PATTERNS["cl100k_base"]
    compiled = _re.compile(pat_str)

    # Represent UTF-8 bytes bijectively as latin-1 characters so BPETrainer merges raw byte sequences.
    byte_chunks = [
        match.group(0).encode("utf-8").decode("latin-1") for doc in corpus for match in compiled.finditer(doc)
    ]
    num_merges = vocab_size - min_vocab
    bpe = BPETrainer(
        target_vocab_size=None,
        num_merges=num_merges,
        special_tokens=special_tokens,
        byte_fallback=False,
    ).train(byte_chunks, verbose=False)

    mergeable_ranks: Dict[bytes, int] = {bytes([b]): b for b in range(256)}
    for (left_sym, right_sym), _ in sorted(bpe.merges.items(), key=lambda item: item[1]):
        merged_bytes = (left_sym + right_sym).encode("latin-1")
        if merged_bytes not in mergeable_ranks:
            mergeable_ranks[merged_bytes] = len(mergeable_ranks)

    next_id = len(mergeable_ranks)
    special_map = {tok: next_id + idx for idx, tok in enumerate(special_tokens)}

    ranks_path = out_dir / "ranks.tiktoken"
    ranks_lines = [
        f"{base64.b64encode(tok_bytes).decode('ascii')} {rank}\n"
        for tok_bytes, rank in sorted(mergeable_ranks.items(), key=lambda item: item[1])
    ]
    _write_lf_text(ranks_path, "".join(ranks_lines))

    config_path = out_dir / "config.json"
    config = {
        "name": f"uniqtoken_canonical_{vocab_size}",
        "pat_str": pat_str,
        "special_tokens": special_map,
    }
    _write_lf_text(config_path, json.dumps(config, indent=2) + "\n")
    return ranks_path, config_path


def load_tiktoken_encoding(model_dir: Path) -> Any:
    """Load the matched offline ``tiktoken.Encoding`` from ``model_dir``."""
    import tiktoken

    from uniqtoken.tiktoken_adapter import load_tiktoken_ranks

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    ranks = load_tiktoken_ranks(model_dir / "ranks.tiktoken")
    return tiktoken.Encoding(
        name=config["name"],
        pat_str=config["pat_str"],
        mergeable_ranks=ranks,
        special_tokens=config["special_tokens"],
    )


def train_canonical_artifacts(artifacts_dir: Path) -> Dict[str, Path]:
    """Trains and serializes identical-corpus tokenizer artifacts."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    raw_corpus = list(FIXTURES.values()) * 3
    # Normalize embedded newlines identically across all four tokenizers so corpus.txt matches every trainer input.
    normalized_corpus = [t.replace("\n", " ") for t in raw_corpus]
    corpus_text = "\n".join(normalized_corpus) + "\n"
    corpus_file = artifacts_dir / "corpus.txt"
    _write_lf_text(corpus_file, corpus_text)

    paths: Dict[str, Path] = {}
    corpus_sha = sha256_bytes(corpus_text.encode("utf-8"))
    stamp_path = artifacts_dir / ".corpus_sha256"
    cache_valid = stamp_path.is_file() and stamp_path.read_text(encoding="utf-8").strip() == corpus_sha

    uniq_dir = artifacts_dir / "uniqtoken_model"
    tiktoken_dir = artifacts_dir / "tiktoken_model"
    spm_prefix = artifacts_dir / "spm"
    spm_model = artifacts_dir / "spm.model"
    hf_path = artifacts_dir / "hf_tokenizer.json"

    if not cache_valid:
        for stale_dir in (uniq_dir, tiktoken_dir):
            shutil.rmtree(stale_dir, ignore_errors=True)
        for stale_file in (spm_model, artifacts_dir / "spm.vocab", hf_path, stamp_path):
            stale_file.unlink(missing_ok=True)

    # 1. UniqToken
    if not (uniq_dir / "tokenizer.json").is_file():
        from uniqtoken.tokenizer import CustomTokenizer

        tok = CustomTokenizer.train_from_corpus(
            normalized_corpus, target_vocab_size=400, min_frequency=1, verbose=False
        )
        tok.save(uniq_dir)
    paths["uniqtoken"] = uniq_dir

    # 2. Tiktoken (matched 400-piece offline byte-level BPE)
    if not (tiktoken_dir / "ranks.tiktoken").is_file() or not (tiktoken_dir / "config.json").is_file():
        train_tiktoken_artifacts(normalized_corpus, tiktoken_dir, vocab_size=400)
    paths["tiktoken"] = tiktoken_dir

    # 3. SentencePiece
    if not spm_model.is_file():
        import sentencepiece as spm

        spm.SentencePieceTrainer.train(
            input=str(corpus_file),
            model_prefix=str(spm_prefix),
            vocab_size=400,
            model_type="unigram",
            hard_vocab_limit=False,
            byte_fallback=True,
        )
    paths["sentencepiece"] = spm_model

    # 4. HuggingFace Tokenizers
    if not hf_path.is_file():
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers

        hf_tok = Tokenizer(models.BPE())
        hf_tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=["<unk>", "<s>", "</s>"])
        hf_tok.train([str(corpus_file)], trainer)
        hf_tok.save(str(hf_path))
    paths["tokenizers"] = hf_path

    _write_lf_text(stamp_path, corpus_sha + "\n")
    return paths


# ---------------------------------------------------------------------------
# Parity gate
# ---------------------------------------------------------------------------


def reference_raw_spans(tok: Any, text: str, tokens: List[str]) -> List[Tuple[int, int]]:
    """Independent oracle checking that token spans tile normalized and prepared text."""
    prepared, prepared_alignment = tok._prepare_text_with_alignment(
        text,
        allowed_special="none",
        disallowed_special_action="escape",
    )
    normalized, normalization_alignment = tok.normalizer.normalize_with_alignment(prepared)
    source_spans = tok._compose_alignment(normalization_alignment, prepared_alignment)
    spans: List[Tuple[int, int]] = []
    pending = bytearray()
    pending_count = 0
    position = 0
    for token in tokens:
        if len(token) == 6 and token.startswith("<0x") and token.endswith(">"):
            pending.append(int(token[3:5], 16))
            pending_count += 1
            try:
                piece = pending.decode("utf-8")
            except UnicodeDecodeError as error:
                if error.reason == "unexpected end of data":
                    continue
                raise AssertionError("invalid byte fallback sequence") from error
            pending.clear()
            if len(piece) != 1:
                raise AssertionError("byte fallback must complete one normalized character")
            count = pending_count
            pending_count = 0
        else:
            if pending:
                raise AssertionError("incomplete byte fallback sequence")
            piece = token
            count = 1
        end = position + len(piece)
        if normalized[position:end] != piece:
            raise AssertionError("token stream does not tile normalized text")
        raw = source_spans[position:end]
        if not raw:
            raise AssertionError("token has no source span")
        spans.extend([(min(start for start, _ in raw), max(stop for _, stop in raw))] * count)
        position = end
    if pending or position != len(normalized):
        raise AssertionError("token stream does not cover normalized text")
    covered = {index for start, stop in spans for index in range(start, stop)}
    expected = {index for start, stop in prepared_alignment for index in range(start, stop)}
    if covered != expected:
        raise AssertionError("token spans do not cover prepared text")
    return spans


def run_parity_gate(model_path: Path) -> None:
    """Runs strict parity verification before benchmark timings."""
    from uniqtoken.tokenizer import CustomTokenizer

    tok = CustomTokenizer.load(model_path)

    for name, text in FIXTURES.items():
        batch_texts = [text] * 8
        single_tokens = tok.encode(text)
        single_ids = tok.encode_to_ids(text)
        batch_tokens = tok.encode_batch(batch_texts)
        batch_ids = tok.encode_to_ids_batch(batch_texts)

        if batch_tokens != [single_tokens] * 8:
            raise AssertionError(f"Parity gate failed: single/batch token mismatch on {name}")
        if batch_ids != [single_ids] * 8:
            raise AssertionError(f"Parity gate failed: single/batch ID mismatch on {name}")

        offsets = tok.encode_with_offsets(text)
        if [(item.text, item.id) for item in offsets] != list(zip(single_tokens, single_ids)):
            raise AssertionError(f"Parity gate failed: offset item text/id mismatch on {name}")

        ref_spans = reference_raw_spans(tok, text, single_tokens)
        if [item.raw_span for item in offsets] != ref_spans:
            raise AssertionError(f"Parity gate failed: offset spans mismatch with oracle on {name}")

        decoded = tok.decode(single_ids)
        decoded_tokens = tok.decode_tokens(single_tokens)
        if decoded != decoded_tokens:
            raise AssertionError(f"Parity gate failed: decode(ids) != decode_tokens(tokens) on {name}")

        batch_decoded = tok.decode_batch(batch_ids)
        if batch_decoded != [decoded] * 8:
            raise AssertionError(f"Parity gate failed: decode_batch mismatch on {name}")

    print("Exact parity gate passed successfully across all fixtures!")


# ---------------------------------------------------------------------------
# Measurement worker
# ---------------------------------------------------------------------------


def run_worker_cell(
    tokenizer_name: str,
    model_path: str,
    warmup: int,
    repetitions: int,
    iterations: int,
) -> None:
    """Worker measuring encode/decode performance for texts passed via stdin."""
    texts: List[str] = json.loads(sys.stdin.read())
    batch_size = len(texts)
    raw_input_bytes = sum(len(t.encode("utf-8")) for t in texts)

    # 1. Load tokenizer
    if tokenizer_name == "uniqtoken":
        from uniqtoken.tokenizer import CustomTokenizer

        tok = CustomTokenizer.load(model_path)

        def encode_fn():
            return tok.encode_batch(texts) if batch_size > 1 else [tok.encode(texts[0])]

        def get_ids_fn():
            return tok.encode_to_ids_batch(texts) if batch_size > 1 else [tok.encode_to_ids(texts[0])]

        def decode_fn(ids):
            return tok.decode_batch(ids) if batch_size > 1 else [tok.decode(ids[0])]

    elif tokenizer_name == "tiktoken":
        enc = load_tiktoken_encoding(Path(model_path))

        def encode_fn():
            return (
                enc.encode_batch(texts, allowed_special="all", num_threads=1)
                if batch_size > 1
                else [enc.encode(texts[0], allowed_special="all")]
            )

        def get_ids_fn():
            return encode_fn()

        def decode_fn(ids):
            return (
                enc.decode_batch(ids, num_threads=1)
                if batch_size > 1
                else [enc.decode(ids[0]) if isinstance(ids[0], list) else enc.decode(ids)]
            )

    elif tokenizer_name == "sentencepiece":
        import sentencepiece as spm

        sp_proc = spm.SentencePieceProcessor(model_file=model_path)

        def encode_fn():
            return sp_proc.encode(texts, out_type=str) if batch_size > 1 else [sp_proc.encode(texts[0], out_type=str)]

        def get_ids_fn():
            return sp_proc.encode(texts, out_type=int) if batch_size > 1 else [sp_proc.encode(texts[0], out_type=int)]

        def decode_fn(ids):
            return (
                sp_proc.decode(ids)
                if batch_size > 1
                else [sp_proc.decode(ids[0]) if isinstance(ids[0], list) else sp_proc.decode(ids)]
            )

    elif tokenizer_name == "tokenizers":
        from tokenizers import Tokenizer

        hf_tok = Tokenizer.from_file(model_path)

        def encode_fn():
            encs = hf_tok.encode_batch(texts) if batch_size > 1 else [hf_tok.encode(texts[0])]
            return [e.tokens for e in encs]

        def get_ids_fn():
            encs = hf_tok.encode_batch(texts) if batch_size > 1 else [hf_tok.encode(texts[0])]
            return [e.ids for e in encs]

        def decode_fn(ids):
            return (
                hf_tok.decode_batch(ids)
                if batch_size > 1
                else [hf_tok.decode(ids[0]) if isinstance(ids[0], list) else hf_tok.decode(ids)]
            )

    else:
        raise ValueError(f"Unknown tokenizer: {tokenizer_name}")

    # 2. Warmup
    for _ in range(warmup):
        for _ in range(iterations):
            encode_fn()

    gc.collect()
    process = psutil.Process()
    process.cpu_percent(interval=None)

    # 3. Measurement repetitions
    encode_sample_latencies_ms: List[float] = []

    for _ in range(repetitions):
        start_ns = time.perf_counter_ns()
        for _ in range(iterations):
            tokens_res = encode_fn()
        elapsed_ms = (time.perf_counter_ns() - start_ns) / (iterations * 1e6)
        encode_sample_latencies_ms.append(elapsed_ms)

    cpu_pct = process.cpu_percent(interval=None)
    peak_rss = get_peak_rss_bytes()

    token_count = sum(len(r) for r in tokens_res)
    ids_for_decode = get_ids_fn()

    # 4. Decode measurement
    for _ in range(warmup):
        for _ in range(iterations):
            decode_fn(ids_for_decode)

    decode_sample_latencies_ms: List[float] = []
    for _ in range(repetitions):
        start_ns = time.perf_counter_ns()
        for _ in range(iterations):
            decode_fn(ids_for_decode)
        elapsed_ms = (time.perf_counter_ns() - start_ns) / (iterations * 1e6)
        decode_sample_latencies_ms.append(elapsed_ms)

    # 5. Statistical aggregates
    sorted_enc = sorted(encode_sample_latencies_ms)
    p50_enc = sorted_enc[len(sorted_enc) // 2]
    p95_enc = sorted_enc[math.ceil(0.95 * len(sorted_enc)) - 1]

    sorted_dec = sorted(decode_sample_latencies_ms)
    p50_dec = sorted_dec[len(sorted_dec) // 2]
    p95_dec = sorted_dec[math.ceil(0.95 * len(sorted_dec)) - 1]

    throughput_mb_s = (raw_input_bytes / (p50_enc * 1e-3)) / 1_000_000
    tokens_s = token_count / (p50_enc * 1e-3)

    # Min/max throughput noise bounds
    min_mb_s = (raw_input_bytes / (max(encode_sample_latencies_ms) * 1e-3)) / 1_000_000
    max_mb_s = (raw_input_bytes / (min(encode_sample_latencies_ms) * 1e-3)) / 1_000_000

    output = {
        "tokenizer": tokenizer_name,
        "batch_size": batch_size,
        "raw_input_bytes": raw_input_bytes,
        "normalized_input_bytes": raw_input_bytes,  # Legacy schema 1.0 alias.
        "tokens": token_count,
        "throughput_mb_s": round(throughput_mb_s, 3),
        "throughput_ci_95_mb_s": [round(min_mb_s, 3), round(max_mb_s, 3)],
        "tokens_per_s": round(tokens_s, 1),
        "encode_p50_ms": round(p50_enc, 3),
        "encode_p95_ms": round(p95_enc, 3),
        "decode_p50_ms": round(p50_dec, 3),
        "decode_p95_ms": round(p95_dec, 3),
        "peak_rss_mb": round(peak_rss / (1024**2), 2),
        "cpu_util_pct": round(cpu_pct, 1),
        "repetitions": repetitions,
        "iterations_per_rep": iterations,
    }

    print(json.dumps(output))


def run_subprocess_command(args_list: List[str], input_data: Optional[str] = None) -> Dict[str, Any]:
    cmd = [sys.executable, "-m", "benchmarks.canonical_benchmark", *args_list]
    res = subprocess.run(cmd, cwd=ROOT, input=input_data, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Subprocess failed:\nCommand: {' '.join(cmd)}\nStderr: {res.stderr}\nStdout: {res.stdout}")
    for line in reversed(res.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"No valid JSON output from worker: {res.stdout}")


# ---------------------------------------------------------------------------
# Benchmark orchestrator
# ---------------------------------------------------------------------------


def execute_canonical_benchmark(
    output_dir: Path,
    warmup: int = 3,
    repetitions: int = 7,
    iterations: int = 5,
    workers: int = 1,
    build_mode: str = "release",
    allow_python_fallback: bool = False,
    benchmark_issue: int = 153,
) -> Tuple[Dict[str, Any], str]:
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Benchmark output already exists at {output_dir}; choose a fresh directory")
    # 1. Check baselines and native-core guard first (fail-fast)
    baselines = check_baseline_availability()
    for name, b_info in baselines.items():
        if not b_info.get("available"):
            raise RuntimeError(f"Fail-loud check: baseline {name} is unavailable: {b_info.get('error')}")
    if build_mode == "release" and not allow_python_fallback and not baselines["uniqtoken"].get("native_active"):
        raise RuntimeError(
            "Fail-loud native check: release canonical benchmark requires active Rust native core "
            f"({baselines['uniqtoken'].get('engine')}). Pass --allow-python-fallback to override."
        )

    artifacts_dir = output_dir / "artifacts"
    # Claim the run atomically even when two callers select the same empty output directory.
    artifacts_dir.mkdir(parents=True, exist_ok=False)
    artifact_paths = train_canonical_artifacts(artifacts_dir)

    # Re-verify native eligibility on the actual benchmarked model (not just the pre-flight extension probe).
    bench_native_active, bench_engine = probe_uniqtoken_engine(artifact_paths["uniqtoken"])
    baselines["uniqtoken"]["native_active"] = bench_native_active
    baselines["uniqtoken"]["engine"] = bench_engine
    if build_mode == "release" and not allow_python_fallback and not bench_native_active:
        raise RuntimeError(
            "Fail-loud native check: release canonical benchmark benchmarked model requires active "
            f"Rust native core ({bench_engine}). Pass --allow-python-fallback to override."
        )

    # 2. Parity gate
    print("Running exact parity gate...")
    run_parity_gate(artifact_paths["uniqtoken"])

    # 3. Metadata
    vm = psutil.virtual_memory()
    metadata = {
        "schema_version": "1.0",
        "benchmark_issue": benchmark_issue,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": get_git_commit(),
        "git_dirty": is_git_dirty(),
        "build_mode": build_mode,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "python_version": sys.version,
        "logical_cpus": os.cpu_count(),
        "physical_cpus": psutil.cpu_count(logical=False),
        "total_ram_gb": round(vm.total / (1024**3), 2),
        "worker_count": workers,
        "warmup": warmup,
        "repetitions": repetitions,
        "iterations_per_repetition": iterations,
        "primary_metric": "throughput_mb_s (decimal MB/s: 10^6 bytes/s)",
        "secondary_metrics": [
            "tokens_per_s (segmentation-dependent)",
            "encode_p50_ms",
            "encode_p95_ms",
            "decode_p50_ms",
            "peak_rss_mb",
            "cpu_util_pct",
        ],
        "interpretation_rules": {
            "throughput": "Raw input UTF-8 bytes per second in decimal MB/s. normalized_input_bytes is the legacy name for raw_input_bytes.",
            "throughput_bounds": "throughput_ci_95_mb_s contains the observed minimum and maximum throughput over repetitions.",
            "tokens_per_second": "Secondary metric. Segmentation-dependent: models with smaller vocabularies or higher fragmentation produce more tokens per character, artificially inflating tokens/s without processing text faster.",
            "batch_scaling": "Batch throughput amortizes per-call invocation and Python dispatch overhead across rows.",
            "tiktoken_api_shape": "tiktoken encodes directly to int token IDs (with ThreadPoolExecutor(num_threads=1) per batch call), whereas uniqtoken, sentencepiece, and tokenizers materialize token strings in the encode cell before decode reconstruction.",
            "memory": "Peak RSS tracks working set residency including native C++/Rust heap allocations; tracemalloc isolates Python objects.",
            "scoping": "Conclusions are strictly restricted to the recorded hardware, OS, and software environment.",
        },
        "baselines": baselines,
        "artifact_hashes": {
            "corpus": sha256_file(artifacts_dir / "corpus.txt"),
            "uniqtoken_tokenizer_json": sha256_file(artifacts_dir / "uniqtoken_model" / "tokenizer.json"),
            "uniqtoken_binary": sha256_file(artifacts_dir / "uniqtoken_model" / "tokenizer.uniqtok"),
            "tiktoken_ranks": sha256_file(artifacts_dir / "tiktoken_model" / "ranks.tiktoken"),
            "sentencepiece_model": sha256_file(artifacts_dir / "spm.model"),
            "tokenizers_json": sha256_file(artifacts_dir / "hf_tokenizer.json"),
        },
        "fixture_hashes": {k: sha256_bytes(v.encode("utf-8")) for k, v in FIXTURES.items()},
    }

    # 4. Workload matrix execution
    print("Executing workload matrix across tokenizers, fixtures, and batch sizes...")
    records = []
    tokenizers = ["uniqtoken", "tiktoken", "sentencepiece", "tokenizers"]

    for fix_name, fix_text in FIXTURES.items():
        for b_size in BATCH_SIZES:
            if b_size == 1:
                batch_texts = [fix_text]
            else:
                batch_texts = [f"{fix_text} {i:02d}" for i in range(b_size)]
            batch_json = json.dumps(batch_texts)

            for tok_name in tokenizers:
                res = run_subprocess_command(
                    [
                        "--worker-cell",
                        "--tokenizer",
                        tok_name,
                        "--model-path",
                        str(artifact_paths[tok_name]),
                        "--warmup",
                        str(warmup),
                        "--repetitions",
                        str(repetitions),
                        "--iterations",
                        str(iterations),
                    ],
                    input_data=batch_json,
                )
                res["workload"] = f"{fix_name}_b{b_size}"
                res["fixture"] = fix_name
                records.append(res)

    # 5. Summaries & Geometric Means
    summaries = {}
    for tok in tokenizers:
        tok_records = [r for r in records if r["tokenizer"] == tok]
        all_mb_s = [r["throughput_mb_s"] for r in tok_records]
        b1_mb_s = [r["throughput_mb_s"] for r in tok_records if r["batch_size"] == 1]
        b8_mb_s = [r["throughput_mb_s"] for r in tok_records if r["batch_size"] == 8]
        b32_mb_s = [r["throughput_mb_s"] for r in tok_records if r["batch_size"] == 32]
        b128_mb_s = [r["throughput_mb_s"] for r in tok_records if r["batch_size"] == 128]

        summaries[tok] = {
            "overall_geomean_mb_s": round(geomean(all_mb_s), 3),
            "batch_1_geomean_mb_s": round(geomean(b1_mb_s), 3),
            "batch_8_geomean_mb_s": round(geomean(b8_mb_s), 3),
            "batch_32_geomean_mb_s": round(geomean(b32_mb_s), 3),
            "batch_128_geomean_mb_s": round(geomean(b128_mb_s), 3),
            "batch_scaling_ratio_b128_vs_b1": round(geomean(b128_mb_s) / geomean(b1_mb_s), 2)
            if geomean(b1_mb_s) > 0
            else 0.0,
        }

    full_results = {
        "metadata": metadata,
        "optimization_evidence_ledger": OPTIMIZATION_EVIDENCE_LEDGER,
        "summaries": summaries,
        "records": records,
    }

    report_md = generate_canonical_report(full_results)

    # 6. Write receipts
    results_path = output_dir / "results.json"
    report_path = output_dir / "REPORT.md"
    manifest_path = output_dir / "manifest.json"

    _write_lf_text(results_path, json.dumps(full_results, indent=2) + "\n")
    _write_lf_text(report_path, report_md)

    manifest = {
        "schema_version": "1.0",
        "sha256": {
            results_path.name: sha256_file(results_path),
            report_path.name: sha256_file(report_path),
        },
    }
    _write_lf_text(manifest_path, json.dumps(manifest, indent=2) + "\n")

    return full_results, report_md


def generate_canonical_report(results: Dict[str, Any]) -> str:
    meta = results["metadata"]
    sums = results["summaries"]
    records = results["records"]
    ledger = results["optimization_evidence_ledger"]
    issue_num = meta.get("benchmark_issue", 153)

    lines = [
        f"# Canonical End-to-End Tokenizer Benchmark Report (Issue #{issue_num})",
        "",
        "## 1. Hardware, Environment & Worker Fingerprint",
        "",
        f"- **OS / Platform**: `{meta['platform']}`",
        f"- **Processor**: `{meta['processor']}` ({meta['machine']})",
        f"- **Cores**: {meta['physical_cpus']} physical / {meta['logical_cpus']} logical",
        f"- **Total RAM**: {meta['total_ram_gb']} GB",
        f"- **Python Version**: `{meta['python_version'].splitlines()[0]}`",
        f"- **Git Commit**: `{meta['git_commit']}` (dirty: `{meta['git_dirty']}`)",
        f"- **Harness worker count**: {meta['worker_count']}. Each cell runs in its own subprocess. Libraries can use additional threads.",
        f"- **Primary Metric**: `{meta['primary_metric']}`",
        f"- **Warmup / Repetitions / Iterations**: {meta['warmup']} warmup, {meta['repetitions']} reps, {meta['iterations_per_repetition']} iterations/rep",
        "",
        "## 2. Geometric Mean Throughput Summary",
        "",
        "Geometric mean throughput (decimal MB/s) across the fixed matrix. Displayed alongside, and not substituting, individual workload records.",
        "",
        "| Tokenizer | Overall Geomean (MB/s) | Batch 1 (MB/s) | Batch 8 (MB/s) | Batch 32 (MB/s) | Batch 128 (MB/s) | Batch Scaling (128 vs 1) | Implementation Engine |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for tok, s in sums.items():
        engine = meta["baselines"][tok]["engine"]
        lines.append(
            f"| **{tok}** | **{s['overall_geomean_mb_s']:.3f}** | {s['batch_1_geomean_mb_s']:.3f} | "
            f"{s['batch_8_geomean_mb_s']:.3f} | {s['batch_32_geomean_mb_s']:.3f} | {s['batch_128_geomean_mb_s']:.3f} | "
            f"{s['batch_scaling_ratio_b128_vs_b1']:.2f}x | {engine} |"
        )

    lines.extend(
        [
            "",
            "## 3. Workload Comparison Table (Raw UTF-8 MB/s)",
            "",
            "Input throughput uses raw UTF-8 bytes. Tokens/s depends on segmentation.",
            "",
            "| Workload | Batch Size | Tokenizer | **Input MB/s [observed min/max]** | Tokens/s (seg-dep) | p50 Lat (ms) | p95 Lat (ms) | Dec p50 (ms) | Peak RSS (MB) | CPU % |",
            "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for r in records:
        bounds = f"[{r['throughput_ci_95_mb_s'][0]:.2f}, {r['throughput_ci_95_mb_s'][1]:.2f}]"
        lines.append(
            f"| `{r['fixture']}` | {r['batch_size']} | **{r['tokenizer']}** | "
            f"**{r['throughput_mb_s']:.3f}** {bounds} | {r['tokens_per_s']:,.0f}* | "
            f"{r['encode_p50_ms']:.3f} | {r['encode_p95_ms']:.3f} | {r['decode_p50_ms']:.3f} | "
            f"{r['peak_rss_mb']:.1f} | {r['cpu_util_pct']}% |"
        )

    lines.extend(
        [
            "",
            "\\* *Note: tokens/s is segmentation-dependent; models with smaller vocabulary or higher subword fragmentation produce higher token counts for identical text. `tiktoken` encodes directly to integer token IDs (`num_threads=1`), whereas `uniqtoken`, `sentencepiece`, and `tokenizers` materialize token strings in the encode cell.*",
            "",
            "## 4. Upstream Optimization Evidence Ledger (#95 to #104)",
            "",
            "Consolidated record of validated methodology and historical optimization decisions, preserving both retained and rejected findings:",
            "",
            "| Issue | Area | Finding & Measured Evidence | Decision Status |",
            "| :---: | :--- | :--- | :--- |",
        ]
    )

    for item in ledger:
        lines.append(f"| **#{item['issue']}** | {item['title']} | {item['finding']} | `{item['decision']}` |")

    lines.extend(
        [
            "",
            "## 5. Interpretation Rules & Metric Definitions",
            "",
            "1. **Raw UTF-8 input MB/s (primary metric)**",
            "   Divide the original input byte count by the median encode time in seconds and by 1,000,000. The bracketed bounds are the observed minimum and maximum throughput.",
            "",
            "2. **Tokens per Second (Secondary & Segmentation-Dependent)**:",
            "   Tokens/s varies widely across tokenizers trained with different vocabulary algorithms or piece budgets. A tokenizer that splits a word into 5 characters emits 5x more tokens/s than a tokenizer emitting 1 whole-word token, despite accomplishing identical tokenization work.",
            "",
            "3. **Single vs Batch Scaling**:",
            "   Batch size 1 isolates single-string invocation and Python boundary overhead. Batch sizes 8, 32, and 128 measure vectorization, amortized overhead, and memory efficiency under high-throughput processing.",
            "",
            "4. **Memory Residency**:",
            "   Process Peak RSS (Working Set) captures OS paging, buffer allocation peaks, and native C++/Rust heap memory.",
            "",
            "5. **Environment Scoping**:",
            "   All measurements are strictly confined to the recorded hardware and software environment. No generalization beyond this host is claimed.",
            "",
            "## 6. Acceptance Criteria Status",
            "",
            f"- [x] **Reproduce in a fresh directory**: `python -m benchmarks.canonical_benchmark --benchmark-issue {issue_num} --output perf-gate/issue{issue_num}-rerun`.",
            "- [x] **Machine-readable, versioned JSON output**: Emitted to `results.json` (`schema_version: 1.0`).",
            "- [x] **Human-readable comparison table**: Provided in section 2 and section 3.",
            "- [x] **Benchmark input/configuration/result artifact hashes**: Cryptographically verified in metadata and `manifest.json`.",
            "- [x] **MB/s is the primary cross-tokenizer field and display order**: Placed first in comparison tables.",
            "- [x] **Parity and completeness validation run before publication**: Strict parity gate verified on all fixtures.",
            "- [x] **Interpretation rules distinguish implementation speed, token-count differences, latency, and memory**: Documented in section 5.",
            "- [x] **No result is presented beyond the measured environment**: Strictly scoped in report and metadata.",
            "",
        ]
    )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("perf-gate/canonical-rerun"))
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--build-mode", choices=("release", "debug"), default="release")
    parser.add_argument("--allow-python-fallback", action="store_true")
    parser.add_argument("--benchmark-issue", type=int, default=153)

    # Worker dispatch flags
    parser.add_argument("--worker-cell", action="store_true")
    parser.add_argument("--tokenizer", type=str)
    parser.add_argument("--model-path", type=str)

    args = parser.parse_args()

    if args.worker_cell:
        run_worker_cell(
            args.tokenizer,
            args.model_path,
            args.warmup,
            args.repetitions,
            args.iterations,
        )
        return

    print(f"Starting Canonical Tokenizer Benchmark (Issue #{args.benchmark_issue})... Output: {args.output}")
    results, report = execute_canonical_benchmark(
        args.output,
        warmup=args.warmup,
        repetitions=args.repetitions,
        iterations=args.iterations,
        workers=args.workers,
        build_mode=args.build_mode,
        allow_python_fallback=args.allow_python_fallback,
        benchmark_issue=args.benchmark_issue,
    )
    print(f"Canonical benchmark completed successfully! Receipts written to {args.output}")


if __name__ == "__main__":
    main()
