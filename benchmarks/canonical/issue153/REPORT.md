# Canonical End-to-End Tokenizer Benchmark Report (Issue #153)

## 1. Hardware, Environment & Worker Fingerprint

- **OS / Platform**: `Linux-4.19.0-gvisor-x86_64-with-glibc2.36`
- **Processor**: `` (x86_64)
- **Cores**: 18 physical / 18 logical
- **Total RAM**: 396.47 GB
- **Python Version**: `3.11.12 (main, May 21 2025, 23:34:13) [GCC 12.2.0]`
- **Git Commit**: `70876d556908070ca494e4612281a5bc19a34ba6` (dirty: `False`)
- **Worker Count**: 1 (strictly single-worker controlled execution)
- **Primary Metric**: `throughput_mb_s (decimal MB/s: 10^6 bytes/s)`
- **Warmup / Repetitions / Iterations**: 3 warmup, 7 reps, 5 iterations/rep

## 2. Geometric Mean Throughput Summary

Geometric mean throughput (decimal MB/s) across the fixed matrix. Displayed alongside, and not substituting, individual workload records.

| Tokenizer | Overall Geomean (MB/s) | Batch 1 (MB/s) | Batch 8 (MB/s) | Batch 32 (MB/s) | Batch 128 (MB/s) | Batch Scaling (128 vs 1) | Implementation Engine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **uniqtoken** | **3.331** | 3.430 | 3.326 | 3.043 | 3.545 | 1.03x | Rust native core (uniqtoken_core, fused pipeline) |
| **tiktoken** | **4.558** | 10.883 | 2.614 | 3.279 | 4.625 | 0.43x | Tiktoken Rust CoreBPE |
| **sentencepiece** | **8.686** | 16.885 | 4.280 | 6.851 | 11.497 | 0.68x | SentencePiece C++ runtime |
| **tokenizers** | **2.616** | 3.229 | 2.147 | 2.272 | 2.972 | 0.92x | Tokenizers Rust runtime |

## 3. Workload Comparison Table (Normalized MB/s Primary)

Primary column order prioritizes normalized input MB/s. Tokens/s is marked as segmentation-dependent.

| Workload | Batch Size | Tokenizer | **Input MB/s [95% Range]** | Tokens/s (seg-dep) | p50 Lat (ms) | p95 Lat (ms) | Dec p50 (ms) | Peak RSS (MB) | CPU % |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `short` | 1 | **uniqtoken** | **4.599** [2.94, 4.68] | 766,577* | 0.013 | 0.020 | 0.005 | 36.6 | 0.0% |
| `short` | 1 | **tiktoken** | **5.037** [2.77, 5.14] | 4,350,514* | 0.009 | 0.016 | 0.002 | 38.2 | 0.0% |
| `short` | 1 | **sentencepiece** | **9.776** [5.38, 9.95] | 8,221,126* | 0.005 | 0.008 | 0.004 | 39.5 | 0.0% |
| `short` | 1 | **tokenizers** | **2.710** [2.00, 2.80] | 615,877* | 0.016 | 0.022 | 0.001 | 44.8 | 0.0% |
| `short` | 8 | **uniqtoken** | **4.021** [3.54, 4.79] | 804,164* | 0.129 | 0.147 | 0.065 | 36.5 | 217.8% |
| `short` | 8 | **tiktoken** | **0.351** [0.15, 0.36] | 306,298* | 1.071 | 2.432 | 0.755 | 40.6 | 112.7% |
| `short` | 8 | **sentencepiece** | **0.512** [0.43, 0.62] | 435,359* | 0.735 | 0.883 | 0.621 | 40.4 | 156.3% |
| `short` | 8 | **tokenizers** | **1.162** [0.89, 1.31] | 306,023* | 0.324 | 0.422 | 0.064 | 45.0 | 336.4% |
| `short` | 32 | **uniqtoken** | **3.862** [3.23, 4.82] | 772,412* | 0.539 | 0.643 | 0.164 | 36.7 | 154.0% |
| `short` | 32 | **tiktoken** | **0.517** [0.41, 0.54] | 450,860* | 2.910 | 3.702 | 1.640 | 40.6 | 113.8% |
| `short` | 32 | **sentencepiece** | **0.961** [0.85, 1.13] | 818,029* | 1.565 | 1.767 | 1.384 | 41.1 | 316.5% |
| `short` | 32 | **tokenizers** | **1.009** [0.91, 1.62] | 259,593* | 1.491 | 1.658 | 0.110 | 45.1 | 101.5% |
| `short` | 128 | **uniqtoken** | **7.673** [5.17, 8.42] | 1,553,302* | 1.088 | 1.615 | 6.429 | 36.7 | 100.1% |
| `short` | 128 | **tiktoken** | **0.716** [0.63, 0.82] | 625,401* | 8.436 | 9.584 | 4.898 | 40.7 | 104.4% |
| `short` | 128 | **sentencepiece** | **3.235** [3.04, 3.35] | 2,755,671* | 1.868 | 1.992 | 1.541 | 41.1 | 451.8% |
| `short` | 128 | **tokenizers** | **2.403** [2.28, 2.53] | 610,815* | 2.515 | 2.651 | 0.325 | 45.3 | 91.1% |
| `medium` | 1 | **uniqtoken** | **3.747** [3.54, 3.81] | 466,934* | 0.336 | 0.356 | 0.033 | 36.7 | 167.0% |
| `medium` | 1 | **tiktoken** | **18.668** [15.19, 19.66] | 3,513,884* | 0.055 | 0.067 | 0.004 | 38.2 | 0.0% |
| `medium` | 1 | **sentencepiece** | **18.814** [15.25, 19.82] | 13,280,310* | 0.054 | 0.067 | 0.042 | 39.5 | 0.0% |
| `medium` | 1 | **tokenizers** | **3.752** [3.42, 3.83] | 577,505* | 0.272 | 0.298 | 0.015 | 45.0 | 102.0% |
| `medium` | 8 | **uniqtoken** | **3.844** [3.80, 3.88] | 486,179* | 2.633 | 2.661 | 0.266 | 36.8 | 97.6% |
| `medium` | 8 | **tiktoken** | **4.408** [2.95, 5.26] | 840,312* | 1.856 | 2.776 | 0.902 | 40.6 | 114.3% |
| `medium` | 8 | **sentencepiece** | **6.927** [6.26, 7.13] | 4,895,641* | 1.181 | 1.308 | 1.135 | 41.0 | 189.2% |
| `medium` | 8 | **tokenizers** | **2.150** [1.57, 3.66] | 334,913* | 3.807 | 5.199 | 0.242 | 45.4 | 112.3% |
| `medium` | 32 | **uniqtoken** | **3.856** [3.41, 3.89] | 487,671* | 10.499 | 11.882 | 1.773 | 38.0 | 99.1% |
| `medium` | 32 | **tiktoken** | **5.561** [4.00, 7.43] | 1,060,071* | 5.886 | 8.187 | 2.322 | 40.8 | 105.4% |
| `medium` | 32 | **sentencepiece** | **9.900** [9.42, 11.01] | 6,996,901* | 3.307 | 3.475 | 2.259 | 44.2 | 275.4% |
| `medium` | 32 | **tokenizers** | **2.683** [1.82, 3.65] | 417,202* | 12.203 | 18.006 | 0.927 | 47.0 | 99.0% |
| `medium` | 128 | **uniqtoken** | **3.814** [3.73, 3.93] | 482,952* | 42.464 | 43.370 | 11.070 | 40.8 | 99.6% |
| `medium` | 128 | **tiktoken** | **7.756** [6.79, 8.94] | 1,479,746* | 16.887 | 19.279 | 7.033 | 42.2 | 105.5% |
| `medium` | 128 | **sentencepiece** | **15.048** [12.09, 16.40] | 10,635,822* | 8.704 | 10.837 | 6.217 | 54.3 | 209.8% |
| `medium` | 128 | **tokenizers** | **3.548** [3.21, 3.74] | 551,291* | 36.917 | 40.846 | 2.126 | 51.3 | 99.2% |
| `long` | 1 | **uniqtoken** | **4.433** [4.26, 4.51] | 493,329* | 1.340 | 1.393 | 0.151 | 36.8 | 105.4% |
| `long` | 1 | **tiktoken** | **18.533** [17.77, 20.06] | 2,589,906* | 0.255 | 0.266 | 0.018 | 38.2 | 112.6% |
| `long` | 1 | **sentencepiece** | **18.644** [15.98, 19.02] | 15,826,128* | 0.254 | 0.296 | 0.229 | 39.9 | 108.9% |
| `long` | 1 | **tokenizers** | **4.302** [4.17, 4.35] | 601,251* | 1.099 | 1.136 | 0.061 | 45.4 | 77.3% |
| `long` | 8 | **uniqtoken** | **4.198** [4.13, 4.38] | 468,857* | 11.330 | 11.519 | 1.222 | 37.9 | 96.4% |
| `long` | 8 | **tiktoken** | **8.676** [5.07, 9.29] | 1,217,156* | 4.364 | 7.470 | 1.106 | 40.7 | 95.8% |
| `long` | 8 | **sentencepiece** | **11.174** [10.37, 12.47] | 9,486,326* | 3.388 | 3.650 | 2.314 | 43.9 | 118.9% |
| `long` | 8 | **tokenizers** | **3.787** [2.58, 4.03] | 530,797* | 9.998 | 14.671 | 1.185 | 47.5 | 100.5% |
| `long` | 32 | **uniqtoken** | **4.224** [3.98, 4.41] | 471,731* | 45.043 | 47.842 | 4.693 | 41.6 | 100.7% |
| `long` | 32 | **tiktoken** | **11.112** [9.74, 12.00] | 1,558,913* | 13.630 | 15.545 | 2.549 | 42.1 | 100.3% |
| `long` | 32 | **sentencepiece** | **16.324** [14.25, 17.27] | 13,858,347* | 9.278 | 10.626 | 6.068 | 56.2 | 190.9% |
| `long` | 32 | **tokenizers** | **3.997** [3.68, 4.05] | 559,928* | 37.896 | 41.113 | 2.107 | 52.5 | 98.6% |
| `long` | 128 | **uniqtoken** | **4.156** [3.96, 4.29] | 464,291* | 183.118 | 191.924 | 35.724 | 54.9 | 98.5% |
| `long` | 128 | **tiktoken** | **15.343** [10.92, 17.30] | 2,153,163* | 39.486 | 55.503 | 7.680 | 47.6 | 105.3% |
| `long` | 128 | **sentencepiece** | **15.756** [14.50, 17.40] | 13,376,213* | 38.451 | 41.792 | 22.439 | 77.7 | 411.1% |
| `long` | 128 | **tokenizers** | **3.793** [3.41, 3.98] | 531,344* | 159.716 | 177.752 | 10.380 | 73.3 | 98.6% |
| `multilingual` | 1 | **uniqtoken** | **2.257** [2.14, 2.29] | 288,088* | 0.420 | 0.443 | 0.025 | 36.8 | 67.0% |
| `multilingual` | 1 | **tiktoken** | **10.673** [9.66, 10.97] | 6,468,514* | 0.074 | 0.082 | 0.010 | 38.2 | 0.0% |
| `multilingual` | 1 | **sentencepiece** | **18.793** [15.13, 19.87] | 7,687,854* | 0.042 | 0.052 | 0.022 | 39.5 | 0.0% |
| `multilingual` | 1 | **tokenizers** | **3.358** [3.02, 3.42] | 614,760* | 0.236 | 0.262 | 0.017 | 44.8 | 116.1% |
| `multilingual` | 8 | **uniqtoken** | **2.271** [2.15, 2.32] | 295,443* | 3.358 | 3.543 | 0.214 | 36.8 | 100.9% |
| `multilingual` | 8 | **tiktoken** | **2.708** [1.56, 3.23] | 1,645,343* | 2.348 | 4.088 | 0.957 | 41.2 | 112.4% |
| `multilingual` | 8 | **sentencepiece** | **5.206** [4.41, 5.55] | 2,141,329* | 1.222 | 1.444 | 0.855 | 40.3 | 320.9% |
| `multilingual` | 8 | **tokenizers** | **2.188** [1.76, 3.02] | 405,586* | 2.907 | 3.623 | 0.329 | 45.4 | 99.8% |
| `multilingual` | 32 | **uniqtoken** | **1.961** [1.33, 2.35] | 255,197* | 15.549 | 22.918 | 1.037 | 38.0 | 102.8% |
| `multilingual` | 32 | **tiktoken** | **3.653** [2.61, 3.88] | 2,219,273* | 6.964 | 9.764 | 2.241 | 41.5 | 103.2% |
| `multilingual` | 32 | **sentencepiece** | **8.108** [7.41, 8.53] | 3,335,046* | 3.138 | 3.433 | 1.857 | 43.0 | 186.4% |
| `multilingual` | 32 | **tokenizers** | **3.186** [2.88, 3.41] | 589,507* | 7.985 | 8.849 | 0.683 | 46.9 | 102.7% |
| `multilingual` | 128 | **uniqtoken** | **1.739** [1.53, 2.16] | 226,597* | 70.169 | 79.723 | 11.456 | 39.8 | 98.3% |
| `multilingual` | 128 | **tiktoken** | **4.549** [3.79, 5.40] | 2,764,153* | 22.376 | 26.887 | 7.746 | 43.5 | 111.3% |
| `multilingual` | 128 | **sentencepiece** | **14.108** [12.64, 16.47] | 5,805,209* | 7.215 | 8.055 | 3.392 | 49.3 | 198.4% |
| `multilingual` | 128 | **tokenizers** | **3.211** [3.05, 3.33] | 593,653* | 31.695 | 33.330 | 2.075 | 51.4 | 97.7% |
| `source_code` | 1 | **uniqtoken** | **2.752** [2.59, 2.77] | 924,279* | 0.476 | 0.506 | 0.068 | 36.8 | 118.0% |
| `source_code` | 1 | **tiktoken** | **8.208** [7.30, 8.60] | 4,612,178* | 0.128 | 0.144 | 0.011 | 38.1 | 0.0% |
| `source_code` | 1 | **sentencepiece** | **21.299** [17.38, 21.78] | 12,576,575* | 0.049 | 0.060 | 0.052 | 39.6 | 0.0% |
| `source_code` | 1 | **tokenizers** | **2.390** [2.22, 2.47] | 842,071* | 0.439 | 0.472 | 0.041 | 45.0 | 127.6% |
| `source_code` | 8 | **uniqtoken** | **2.762** [2.49, 2.85] | 930,516* | 3.809 | 4.225 | 0.566 | 36.9 | 95.9% |
| `source_code` | 8 | **tiktoken** | **3.358** [1.72, 3.93] | 1,890,909* | 2.509 | 4.898 | 0.778 | 40.7 | 90.9% |
| `source_code` | 8 | **sentencepiece** | **6.963** [5.38, 7.64] | 4,119,493* | 1.210 | 1.567 | 1.004 | 40.9 | 183.3% |
| `source_code` | 8 | **tokenizers** | **2.206** [1.47, 2.35] | 780,022* | 3.819 | 5.729 | 0.762 | 45.6 | 98.2% |
| `source_code` | 32 | **uniqtoken** | **2.116** [1.61, 2.33] | 712,915* | 19.885 | 26.113 | 2.261 | 38.3 | 100.1% |
| `source_code` | 32 | **tiktoken** | **3.247** [2.75, 4.03] | 1,828,511* | 10.378 | 12.242 | 2.364 | 41.0 | 104.3% |
| `source_code` | 32 | **sentencepiece** | **11.982** [11.46, 12.81] | 7,089,300* | 2.812 | 2.941 | 2.330 | 43.8 | 339.7% |
| `source_code` | 32 | **tokenizers** | **1.755** [1.48, 2.29] | 620,272* | 19.196 | 22.797 | 1.456 | 47.8 | 97.3% |
| `source_code` | 128 | **uniqtoken** | **2.648** [2.29, 2.73] | 892,173* | 63.586 | 73.414 | 21.173 | 42.6 | 98.6% |
| `source_code` | 128 | **tiktoken** | **5.462** [4.59, 5.54] | 3,076,446* | 24.682 | 29.389 | 6.189 | 44.0 | 102.5% |
| `source_code` | 128 | **sentencepiece** | **18.565** [16.76, 19.59] | 10,985,613* | 7.261 | 8.044 | 5.007 | 51.5 | 226.2% |
| `source_code` | 128 | **tokenizers** | **2.234** [2.03, 2.32] | 788,928* | 60.355 | 66.547 | 4.487 | 56.6 | 99.2% |

\* *Note: tokens/s is segmentation-dependent; models with smaller vocabulary or higher subword fragmentation produce higher token counts for identical text. `tiktoken` encodes directly to integer token IDs (`num_threads=1`), whereas `uniqtoken`, `sentencepiece`, and `tokenizers` materialize token strings in the encode cell.*

## 4. Upstream Optimization Evidence Ledger (#95 to #104)

Consolidated record of validated methodology and historical optimization decisions, preserving both retained and rejected findings:

| Issue | Area | Finding & Measured Evidence | Decision Status |
| :---: | :--- | :--- | :--- |
| **#95** | Canonical Rust tokenizer hot-path profiler | Regex pretokenization was identified as the largest native diagnostic stage across all fixtures. Fused Rust path established. | `retained` |
| **#96-99** | Viterbi scratch bounding & prefix allocations | Prefix-only allocation reduction caused repeatable batch throughput regressions on dense multilingual texts. Combined bounded scratch was retained while prefix-only isolation was rejected. | `partially_reverted_and_superseded` |
| **#100** | Parallel batch scheduling and CPU saturation | Oversubscribing beyond physical core capacity (16 workers on 8-core host) caused severe thread contention and negative speedup. Worker count capped at physical cores. | `retained_with_limits` |
| **#101** | Python native-entry guards & FFI overhead | Unconditional Python NFKC normalization added 15-30% overhead on clean text. Replaced with delimiter-triggered normalization while preserving surrogate check and security gates. | `retained` |
| **#103** | Decode and ID-to-text reconstruction | Repeated regex matching in byte fallback hot path reduced throughput by 3x. Replaced with precomputed O(1) lookup table; added escape prefix fast path in metaspace restoration. | `retained` |
| **#104** | Tokenizer memory benchmark | Established peak RSS, loaded vocabulary footprint, and linear O(L) long-document memory scaling with zero steady-state buffer retention across repeated runs. | `retained` |

## 5. Interpretation Rules & Metric Definitions

1. **Normalized Input MB/s (Primary Metric)**:
   Calculated as `normalized_input_bytes / (encode_time_seconds * 1_000_000)` using decimal megabytes. Measures raw text processing throughput and is the only valid cross-tokenizer comparison metric.

2. **Tokens per Second (Secondary & Segmentation-Dependent)**:
   Tokens/s varies widely across tokenizers trained with different vocabulary algorithms or piece budgets. A tokenizer that splits a word into 5 characters emits 5x more tokens/s than a tokenizer emitting 1 whole-word token, despite accomplishing identical tokenization work.

3. **Single vs Batch Scaling**:
   Batch size 1 isolates single-string invocation and Python boundary overhead. Batch sizes 8, 32, and 128 measure vectorization, amortized overhead, and memory efficiency under high-throughput processing.

4. **Memory Residency**:
   Process Peak RSS (Working Set) captures OS paging, buffer allocation peaks, and native C++/Rust heap memory.

5. **Environment Scoping**:
   All measurements are strictly confined to the recorded hardware and software environment. No generalization beyond this host is claimed.

## 6. Acceptance Criteria Status

- [x] **One documented CLI command**: `python -m benchmarks.canonical_benchmark --output benchmarks/canonical/issue153`.
- [x] **Machine-readable, versioned JSON output**: Emitted to `results.json` (`schema_version: 1.0`).
- [x] **Human-readable comparison table**: Provided in section 2 and section 3.
- [x] **Benchmark input/configuration/result artifact hashes**: Cryptographically verified in metadata and `manifest.json`.
- [x] **MB/s is the primary cross-tokenizer field and display order**: Placed first in comparison tables.
- [x] **Parity and completeness validation run before publication**: Strict parity gate verified on all fixtures.
- [x] **Interpretation rules distinguish implementation speed, token-count differences, latency, and memory**: Documented in section 5.
- [x] **No result is presented beyond the measured environment**: Strictly scoped in report and metadata.
