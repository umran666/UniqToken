# Issue #154 benchmark comparison

The historical Modal Linux measurements compare the clean base commit `863eedf9c521165bdf6210082790e759fd5efb2f` with a dirty checkout of that base during scanner development. Both scanner receipts identify the base commit. The hot-path receipt also fingerprints the native library. The unrecorded dirty source tree limits attribution to an exact revision. These timings predate the subsequent review fixes.

## Hot-path profiler

The ten cases use the same synthetic fixtures, vocabulary, Python and Rust versions, and reported container configuration. Both runs report 18 visible logical CPUs, one Rayon thread, a release build, two warmups, seven repetitions and ten iterations per repetition. The baseline and scanner JSON metadata differ only in the dirty flag and native module SHA-256. The baseline files were recovered byte-for-byte from the original scratch output. Both JSON files contain the individual samples. [Baseline report](baseline_profile/REPORT.md) · [Baseline results](baseline_profile/results.json) · [Scanner report](REPORT.md) · [Scanner results](results.json)

Encode throughput uses decimal MB of **normalized UTF-8 input** per second. The stage timings below use microseconds so the shortest scanner measurement remains visible. Ratios use the underlying medians before display rounding.

| Workload | Before MB/s | After MB/s | Encode gain | Before encode ms | After encode ms | Before regex µs | After scanner µs | Stage speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `short_single` | 4.36 | 7.21 | 1.66x | 0.014 | 0.008 | 4.533 | 0.205 | 22.1x |
| `short_batch` | 4.25 | 11.43 | 2.69x | 0.490 | 0.182 | 225.056 | 8.207 | 27.4x |
| `medium_single` | 3.55 | 38.03 | 10.72x | 0.355 | 0.033 | 339.465 | 2.473 | 137.3x |
| `medium_batch` | 3.46 | 42.55 | 12.29x | 11.690 | 0.951 | 10,528.806 | 91.694 | 114.8x |
| `long_single` | 3.88 | 40.74 | 10.49x | 1.530 | 0.146 | 1,332.296 | 12.422 | 107.3x |
| `long_batch` | 3.62 | 46.67 | 12.87x | 52.485 | 4.077 | 47,307.340 | 370.563 | 127.7x |
| `multilingual_single` | 2.15 | 9.21 | 4.28x | 0.440 | 0.103 | 323.283 | 2.971 | 108.8x |
| `multilingual_batch` | 1.81 | 9.19 | 5.07x | 16.820 | 3.318 | 11,022.930 | 109.828 | 100.4x |
| `source_code_single` | 2.35 | 21.78 | 9.27x | 0.558 | 0.060 | 429.193 | 4.650 | 92.3x |
| `source_code_batch` | 2.09 | 26.88 | 12.88x | 20.164 | 1.565 | 17,457.180 | 140.273 | 124.5x |

The archived profiler measured the former regex stage under its original JSON key `pretokenization_regex` in both builds. In the scanner build this stage timed `scan_pretoken_spans`. Cached segmentation was the largest **diagnostic** stage for eight workloads. For the two multilingual workloads the largest stage included grapheme snapping and an owned string copy per span (0.028 ms single, 0.889 ms batch). Production encoding already borrowed slices. This additional diagnostic work leaves the production multilingual bottleneck undetermined. The encode MB/s and encode ms columns use separate public-API wall measurements.

## Corrected scanner trigger counts

The original collector normalized each row in Python before calling the native helper, which itself normalizes raw input. On the second pass the normalizer escapes each literal U+2581 metaspace as U+E000 U+E001. For the short single fixture it then scans 84 bytes and emits 26 spans. The production path scans 60 bytes and emits 10 spans. The original counts are retained for audit and their metaspace interpretation is withdrawn. [Original trigger receipt](trigger_stats.json)

The correction calls `rust_pretok_trigger_stats` on raw rows from the five fixed profiler fixtures. For every row, an independent Python normalizer produces the once-normalized text and the Python regex enumerates spans before grapheme snapping. The collector checks the resulting workload span counts against the native helper. The native module and fixture SHA-256 are recorded alongside all counters. These are event counts from a local instrumented build. [Corrected trigger receipt](trigger_stats_once_normalized.json) · [Collector](../../profile_pretok_triggers.py)

| Workload | Normalized bytes | U+2581 occurrences | Native and Python spans | ASCII fast tokens | Unicode word scans | Emoji candidates / matched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `short_single` | 60 | 8 | 10 | 10 | 0 | 0 / 0 |
| `short_batch` | 2,080 | 288 | 352 | 352 | 0 | 0 / 0 |
| `medium_single` | 1,260 | 120 | 157 | 156 | 0 | 0 / 0 |
| `medium_batch` | 40,480 | 3,872 | 5,056 | 5,024 | 0 | 0 / 0 |
| `long_single` | 5,940 | 605 | 661 | 660 | 0 | 0 / 0 |
| `long_batch` | 190,240 | 19,392 | 21,184 | 21,152 | 0 | 0 / 0 |
| `multilingual_single` | 948 | 84 | 157 | 60 | 24 | 12 / 12 |
| `multilingual_batch` | 30,496 | 2,720 | 5,056 | 1,952 | 768 | 384 / 384 |
| `source_code_single` | 1,310 | 130 | 440 | 410 | 0 | 0 / 0 |
| `source_code_batch` | 42,080 | 4,192 | 14,112 | 13,152 | 0 | 0 / 0 |

Email, URL and special-token candidate counters were zero across these ten cases. The multilingual fixture contains a repeated woman-technologist ZWJ sequence. Every recorded emoji candidate matched, with 12 matches in the single workload and 384 in the 32-row workload.

To reproduce the correction in a local Python environment with the native extension built using `maturin develop --release --features allocation-profile`, run `python -m benchmarks.profile_pretok_triggers`. It prints JSON. Pass `--output` with a new filename to save a copy. The generator uses synthetic rows directly and requires no trained model.

## Canonical end-to-end comparison

The canonical matrix contains five fixtures, four batch sizes and four tokenizers. All five fixture hashes, six corpus/model artifact hashes, engine versions, and per-cell input byte and token counts agree across the two archives. The clean #153 run used `d48ca8d`, whose source code matches the #154 base. [Issue #153 report](../../canonical/issue153/REPORT.md) · [Issue #154 report](canonical/REPORT.md) · [Issue #154 results](canonical/results.json)

| Metric | Issue #153 UniqToken MB/s | Issue #154 UniqToken MB/s | Ratio |
| --- | ---: | ---: | ---: |
| Overall geometric mean | 2.771 | 17.836 | 6.44x |
| Batch 1 geometric mean | 2.642 | 14.688 | 5.56x |
| Batch 8 geometric mean | 2.956 | 20.104 | 6.80x |
| Batch 32 geometric mean | 2.665 | 17.174 | 6.44x |
| Batch 128 geometric mean | 2.834 | 19.957 | 7.04x |

The batch-128 to batch-1 throughput ratio was 1.07x for #153 and 1.36x for #154. The #154 comparator geometric means were 5.086 MB/s for tiktoken, 9.026 MB/s for SentencePiece and 2.762 MB/s for Hugging Face Tokenizers.

The original canonical report uses the following measurement conventions.

- The numerator is the **raw input UTF-8 byte count** before tokenizer normalization despite the historical `normalized_input_bytes` label. For the short single fixture, canonical uses 44 bytes and the hot-path profiler uses 60. Rates within each table use the same denominator across its builds.
- The `95% Range` column and `throughput_ci_95_mb_s` field contain the observed minimum and maximum throughput over seven repetitions. These extrema describe sample spread.
- `worker_count: 1` denotes one harness worker process per cell. Libraries can use internal threads. The SentencePiece short batch-128 cell recorded 419.0% process CPU utilization. Cross-engine comparisons apply to each engine's recorded API and thread configuration.

For a future canonical run, supply `--output` with a fresh directory outside the receipt archives. For example, in the benchmark environment run `python -m benchmarks.canonical_benchmark --output "$(mktemp -d)/canonical"`. The output path printed in the original report names the historical #153 archive.

## Receipt integrity

The original scanner reports, samples and call-stack are covered by their original manifests. [Hot-path manifest](manifest.json) · [Canonical manifest](canonical/manifest.json)

The original and corrected trigger-count receipts have a separate SHA-256 manifest. [Trigger-count manifest](trigger_manifest.json)

The recovered baseline scratch directory contained its report and samples. The recovery manifest records their SHA-256 digests at archival time. [Recovery manifest](baseline_profile/manifest.json)
