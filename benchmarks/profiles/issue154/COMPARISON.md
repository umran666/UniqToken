# Issue #154 Before/After Benchmark & Trigger Summary

Historical baseline receipts (`benchmarks/profiles/issue95/` and `benchmarks/canonical/`) were left untouched. All post-optimization measurements on branch `perf/issue154-pretok-scanner` (base commit `863eedf9c521165bdf6210082790e759fd5efb2f`, `working_tree_dirty: true`) are archived under `benchmarks/profiles/issue154/`.

## 1. Hot-Path Profiler Before vs After (`python -m benchmarks.profile_hot_paths`, Modal CPU)

Both runs executed on identical Modal Linux containers (`18` logical CPUs, `RAYON_NUM_THREADS=1`, release wheel, `2` warmup, `7` repetitions, `10` iterations/rep):
- **Before (base `863eedf`, unmodified):** archived in scratch (`baseline_profile/REPORT.md`)
- **After (`perf/issue154-pretok-scanner`):** `benchmarks/profiles/issue154/REPORT.md` & `results.json` (manifest SHA-256 verified)

| Workload | Before MB/s | After MB/s | Throughput Gain | Before Encode ms | After Encode ms | Before Regex ms | After Scanner ms | Scanner Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `short_single` | 4.36 | 7.21 | 1.66x | 0.014 | 0.008 | 0.005 | 0.000 | 22.1x |
| `short_batch` | 4.25 | 11.43 | 2.69x | 0.490 | 0.182 | 0.225 | 0.008 | 27.4x |
| `medium_single` | 3.55 | 38.03 | 10.72x | 0.355 | 0.033 | 0.339 | 0.002 | 137.3x |
| `medium_batch` | 3.46 | 42.55 | 12.29x | 11.690 | 0.951 | 10.529 | 0.092 | 114.8x |
| `long_single` | 3.88 | 40.74 | 10.49x | 1.530 | 0.146 | 1.332 | 0.012 | 107.3x |
| `long_batch` | 3.62 | 46.67 | 12.87x | 52.485 | 4.077 | 47.307 | 0.371 | 127.7x |
| `multilingual_single` | 2.15 | 9.21 | 4.28x | 0.440 | 0.103 | 0.323 | 0.003 | 108.8x |
| `multilingual_batch` | 1.81 | 9.19 | 5.07x | 16.820 | 3.318 | 11.023 | 0.110 | 100.4x |
| `source_code_single` | 2.35 | 21.78 | 9.27x | 0.558 | 0.060 | 0.429 | 0.005 | 92.3x |
| `source_code_batch` | 2.09 | 26.88 | 12.88x | 20.164 | 1.565 | 17.457 | 0.140 | 124.5x |

Largest measured stage shifted on every workload from `pretokenization_regex` (10/10 at baseline) to `cached_trie_viterbi_byte_fallback` (8/10) and `unicode_grapheme_and_chunk_copy` (`multilingual_single` and `multilingual_batch`).

## 2. Cold-Path Trigger Frequency on Normalized Inputs (`benchmarks/profiles/issue154/trigger_stats.json`)

Measured via `uniqtoken_core.rust_pretok_trigger_stats` built with `--features allocation-profile` over `benchmarks.profile_hot_paths.workload_cases()` normalized with `CustomTokenizer.normalizer.normalize` (which converts spaces into UTF-8 `E2 96 81` / `▁`):

| Workload | Tokens Emitted | ASCII Fast Tokens | Unicode Word Scans | Emoji Candidates | Emoji Matched | Email / URL / Special Triggers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `short_single` | 26 | 10 | 0 | 0 | 0 | 0 / 0 / 0 |
| `short_batch` | 928 | 352 | 0 | 0 | 0 | 0 / 0 / 0 |
| `medium_single` | 396 | 156 | 0 | 0 | 0 | 0 / 0 / 0 |
| `medium_batch` | 12,768 | 5,024 | 0 | 0 | 0 | 0 / 0 / 0 |
| `long_single` | 1,870 | 660 | 0 | 0 | 0 | 0 / 0 / 0 |
| `long_batch` | 59,936 | 21,152 | 0 | 0 | 0 | 0 / 0 / 0 |
| `multilingual_single` | 312 | 60 | 24 | 12 | 12 | 0 / 0 / 0 |
| `multilingual_batch` | 10,080 | 1,952 | 768 | 384 | 384 | 0 / 0 / 0 |
| `source_code_single` | 670 | 410 | 0 | 0 | 0 | 0 / 0 / 0 |
| `source_code_batch` | 21,536 | 13,152 | 0 | 0 | 0 | 0 / 0 / 0 |

Result: `0` false emoji/special/url/email triggers on SentencePiece `▁` across all workloads, and `100%` precision (`12/12` and `384/384`) on ZWJ emoji sequences in `multilingual`.

## 3. Canonical End-to-End Comparison (`benchmarks/profiles/issue154/canonical/REPORT.md` vs `benchmarks/canonical/issue153/REPORT.md`)

| Metric | Issue #153 Baseline (`uniqtoken`) | Issue #154 Final (`uniqtoken`) | Speedup |
| --- | ---: | ---: | ---: |
| Overall Geomean (`MB/s`) | 2.771 | 17.836 | 6.44x |
| Batch 1 Geomean (`MB/s`) | 2.642 | 14.688 | 5.56x |
| Batch 8 Geomean (`MB/s`) | 2.956 | 20.104 | 6.80x |
| Batch 32 Geomean (`MB/s`) | 2.665 | 17.174 | 6.44x |
| Batch 128 Geomean (`MB/s`) | 2.834 | 19.957 | 7.04x |
| Batch Scaling (128 vs 1) | 1.07x | 1.36x | — |

Comparator overall geomeans measured in the same Issue #154 Modal canonical run: `tiktoken` `5.086 MB/s`, `sentencepiece` `9.026 MB/s`, `tokenizers` `2.762 MB/s`.

## 4. Receipt Integrity & Schema Notes

- `benchmarks/profiles/issue154/REPORT.md` and `benchmarks/profiles/issue154/canonical/REPORT.md` are kept byte-identical to tool output so their `manifest.json` SHA-256 hashes remain verifiable.
- **Scanner stage naming (`REPORT.md`):** For `perf/issue154-pretok-scanner`, `profile_text_native` times `scan_pretoken_spans` in that stage; the `Regex` column heading and `pretokenization_regex` JSON key are legacy names retained by `benchmarks/profile_hot_paths.py` for baseline schema comparability.
- **Sample bounds & reproduction path (`canonical/REPORT.md`):** The `95% Range` heading / `throughput_ci_95_mb_s` JSON key emitted by `benchmarks/canonical_benchmark.py` stores observed minimum and maximum sample throughput across repetitions, not a 95% confidence interval. To reproduce Issue #154 canonical receipts without touching historical `benchmarks/canonical/issue153/`, pass `--output benchmarks/profiles/issue154/canonical` (or a fresh scratch directory).
