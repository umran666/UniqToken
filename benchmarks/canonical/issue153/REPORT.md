# Canonical End-to-End Tokenizer Benchmark Report (Issue #153)

## 1. Hardware, Environment & Worker Fingerprint

- **OS / Platform**: `Linux-4.19.0-gvisor-x86_64-with-glibc2.36`
- **Processor**: `` (x86_64)
- **Cores**: 18 physical / 18 logical
- **Total RAM**: 396.47 GB
- **Python Version**: `3.11.12 (main, May 21 2025, 23:34:13) [GCC 12.2.0]`
- **Git Commit**: `d48ca8d649d3363b6c186181470a64d31ddb5a6c` (dirty: `False`)
- **Worker Count**: 1 (strictly single-worker controlled execution)
- **Primary Metric**: `throughput_mb_s (decimal MB/s: 10^6 bytes/s)`
- **Warmup / Repetitions / Iterations**: 3 warmup, 7 reps, 5 iterations/rep

## 2. Geometric Mean Throughput Summary

Geometric mean throughput (decimal MB/s) across the fixed matrix. Displayed alongside, and not substituting, individual workload records.

| Tokenizer | Overall Geomean (MB/s) | Batch 1 (MB/s) | Batch 8 (MB/s) | Batch 32 (MB/s) | Batch 128 (MB/s) | Batch Scaling (128 vs 1) | Implementation Engine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **uniqtoken** | **2.771** | 2.642 | 2.956 | 2.665 | 2.834 | 1.07x | Rust native core (uniqtoken_core, fused pipeline) |
| **tiktoken** | **5.398** | 11.743 | 3.457 | 4.189 | 4.994 | 0.43x | Tiktoken Rust CoreBPE |
| **sentencepiece** | **9.399** | 16.323 | 4.879 | 7.616 | 12.868 | 0.79x | SentencePiece C++ runtime |
| **tokenizers** | **2.859** | 2.988 | 2.583 | 2.949 | 2.936 | 0.98x | Tokenizers Rust runtime |

## 3. Workload Comparison Table (Normalized MB/s Primary)

Primary column order prioritizes normalized input MB/s. Tokens/s is marked as segmentation-dependent.

| Workload | Batch Size | Tokenizer | **Input MB/s [95% Range]** | Tokens/s (seg-dep) | p50 Lat (ms) | p95 Lat (ms) | Dec p50 (ms) | Peak RSS (MB) | CPU % |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `short` | 1 | **uniqtoken** | **3.095** [2.05, 3.33] | 703,354* | 0.014 | 0.021 | 0.005 | 36.6 | 1533.9% |
| `short` | 1 | **tiktoken** | **5.180** [3.26, 5.24] | 4,473,430* | 0.008 | 0.014 | 0.002 | 38.1 | 0.0% |
| `short` | 1 | **sentencepiece** | **8.302** [4.78, 8.74] | 6,980,869* | 0.005 | 0.009 | 0.005 | 39.5 | 0.0% |
| `short` | 1 | **tokenizers** | **2.279** [1.43, 2.41] | 517,936* | 0.019 | 0.031 | 0.001 | 44.8 | 0.0% |
| `short` | 8 | **uniqtoken** | **4.882** [3.49, 5.23] | 1,350,418* | 0.077 | 0.108 | 0.045 | 36.5 | 322.0% |
| `short` | 8 | **tiktoken** | **0.377** [0.16, 0.39] | 328,470* | 0.999 | 2.289 | 0.692 | 40.6 | 119.1% |
| `short` | 8 | **sentencepiece** | **0.540** [0.42, 0.59] | 460,000* | 0.696 | 0.894 | 0.559 | 40.3 | 550.8% |
| `short` | 8 | **tokenizers** | **1.462** [1.27, 1.52] | 384,944* | 0.257 | 0.296 | 0.046 | 45.0 | 0.0% |
| `short` | 32 | **uniqtoken** | **4.063** [3.70, 4.35] | 1,123,773* | 0.370 | 0.406 | 0.167 | 36.7 | 75.4% |
| `short` | 32 | **tiktoken** | **0.585** [0.38, 0.63] | 510,106* | 2.572 | 3.969 | 1.299 | 40.6 | 113.0% |
| `short` | 32 | **sentencepiece** | **1.194** [0.92, 1.31] | 1,015,918* | 1.260 | 1.635 | 1.111 | 40.9 | 199.1% |
| `short` | 32 | **tokenizers** | **1.943** [1.80, 2.02] | 500,050* | 0.774 | 0.837 | 0.096 | 45.1 | 109.1% |
| `short` | 128 | **uniqtoken** | **5.368** [4.74, 5.74] | 1,500,840* | 1.126 | 1.274 | 5.387 | 36.7 | 98.3% |
| `short` | 128 | **tiktoken** | **0.734** [0.66, 0.80] | 640,308* | 8.240 | 9.153 | 3.969 | 40.6 | 109.3% |
| `short` | 128 | **sentencepiece** | **3.412** [2.23, 3.74] | 2,905,994* | 1.772 | 2.706 | 1.379 | 41.6 | 282.5% |
| `short` | 128 | **tokenizers** | **2.264** [2.23, 2.37] | 575,490* | 2.669 | 2.717 | 0.278 | 45.3 | 129.2% |
| `medium` | 1 | **uniqtoken** | **2.849** [2.71, 2.95] | 438,550* | 0.358 | 0.376 | 0.034 | 36.8 | 79.0% |
| `medium` | 1 | **tiktoken** | **16.983** [14.51, 17.43] | 3,196,888* | 0.060 | 0.070 | 0.005 | 38.2 | 0.0% |
| `medium` | 1 | **sentencepiece** | **19.038** [14.47, 19.42] | 13,438,402* | 0.054 | 0.071 | 0.044 | 39.5 | 0.0% |
| `medium` | 1 | **tokenizers** | **3.704** [3.51, 3.88] | 570,056* | 0.275 | 0.290 | 0.015 | 44.8 | 101.6% |
| `medium` | 8 | **uniqtoken** | **3.125** [3.08, 3.17] | 488,713* | 2.619 | 2.660 | 0.280 | 36.8 | 97.8% |
| `medium` | 8 | **tiktoken** | **6.055** [2.27, 6.39] | 1,154,181* | 1.352 | 3.613 | 0.670 | 40.6 | 102.9% |
| `medium` | 8 | **sentencepiece** | **6.838** [5.13, 8.39] | 4,832,994* | 1.197 | 1.595 | 1.119 | 40.8 | 234.3% |
| `medium` | 8 | **tokenizers** | **3.105** [2.97, 3.44] | 483,745* | 2.636 | 2.752 | 0.291 | 45.3 | 98.9% |
| `medium` | 32 | **uniqtoken** | **2.541** [2.38, 2.89] | 397,351* | 12.885 | 13.777 | 1.159 | 38.0 | 99.0% |
| `medium` | 32 | **tiktoken** | **6.820** [4.09, 8.06] | 1,300,067* | 4.800 | 8.008 | 2.004 | 40.8 | 127.7% |
| `medium` | 32 | **sentencepiece** | **10.361** [9.35, 12.44] | 7,322,272* | 3.160 | 3.502 | 2.170 | 44.0 | 270.4% |
| `medium` | 32 | **tokenizers** | **3.605** [3.54, 3.79] | 560,566* | 9.082 | 9.256 | 0.672 | 47.0 | 101.6% |
| `medium` | 128 | **uniqtoken** | **2.459** [2.39, 2.95] | 385,093* | 53.255 | 54.707 | 14.463 | 40.8 | 98.6% |
| `medium` | 128 | **tiktoken** | **7.955** [6.52, 8.74] | 1,517,719* | 16.464 | 20.075 | 6.616 | 42.2 | 109.8% |
| `medium` | 128 | **sentencepiece** | **18.133** [16.40, 18.79] | 12,816,270* | 7.223 | 7.985 | 5.442 | 53.2 | 268.6% |
| `medium` | 128 | **tokenizers** | **3.751** [3.25, 3.84] | 582,937* | 34.913 | 40.327 | 2.011 | 51.3 | 99.8% |
| `long` | 1 | **uniqtoken** | **3.489** [3.25, 3.62] | 487,630* | 1.356 | 1.457 | 0.151 | 36.7 | 83.3% |
| `long` | 1 | **tiktoken** | **26.728** [23.80, 26.98] | 3,735,075* | 0.177 | 0.199 | 0.019 | 38.2 | 0.0% |
| `long` | 1 | **sentencepiece** | **15.989** [13.63, 16.45] | 13,572,296* | 0.296 | 0.347 | 0.266 | 39.9 | 92.8% |
| `long` | 1 | **tokenizers** | **3.575** [2.45, 4.37] | 499,532* | 1.323 | 1.933 | 0.062 | 45.1 | 103.1% |
| `long` | 8 | **uniqtoken** | **3.326** [3.20, 3.40] | 466,612* | 11.384 | 11.831 | 1.240 | 37.9 | 100.1% |
| `long` | 8 | **tiktoken** | **12.435** [7.36, 14.23] | 1,744,471* | 3.045 | 5.143 | 0.868 | 40.7 | 96.0% |
| `long` | 8 | **sentencepiece** | **16.036** [14.86, 17.42] | 13,613,363* | 2.361 | 2.549 | 2.405 | 43.9 | 109.6% |
| `long` | 8 | **tokenizers** | **3.817** [3.50, 3.90] | 535,024* | 9.919 | 10.813 | 0.747 | 47.5 | 99.0% |
| `long` | 32 | **uniqtoken** | **3.278** [3.15, 3.33] | 459,851* | 46.206 | 48.090 | 4.890 | 41.6 | 97.8% |
| `long` | 32 | **tiktoken** | **17.104** [13.68, 17.67] | 2,399,534* | 8.855 | 11.069 | 2.105 | 42.1 | 96.9% |
| `long` | 32 | **sentencepiece** | **17.185** [15.33, 20.43] | 14,588,495* | 8.814 | 9.883 | 6.241 | 55.0 | 262.9% |
| `long` | 32 | **tokenizers** | **3.972** [3.89, 4.05] | 556,442* | 38.133 | 38.927 | 2.160 | 52.5 | 98.6% |
| `long` | 128 | **uniqtoken** | **3.217** [3.08, 3.29] | 451,418* | 188.340 | 197.020 | 25.200 | 54.9 | 98.5% |
| `long` | 128 | **tiktoken** | **17.448** [15.94, 18.60] | 2,448,532* | 34.723 | 38.013 | 6.988 | 47.6 | 105.0% |
| `long` | 128 | **sentencepiece** | **18.258** [15.62, 19.34] | 15,500,344* | 33.182 | 38.795 | 19.232 | 77.2 | 468.7% |
| `long` | 128 | **tokenizers** | **3.810** [3.64, 3.99] | 533,645* | 159.027 | 166.269 | 10.936 | 73.3 | 98.6% |
| `multilingual` | 1 | **uniqtoken** | **1.921** [1.81, 1.94] | 293,466* | 0.412 | 0.438 | 0.025 | 36.8 | 136.1% |
| `multilingual` | 1 | **tiktoken** | **11.181** [9.26, 11.29] | 6,776,483* | 0.071 | 0.086 | 0.010 | 38.2 | 0.0% |
| `multilingual` | 1 | **sentencepiece** | **21.086** [15.96, 21.25] | 8,626,014* | 0.038 | 0.050 | 0.022 | 39.5 | 0.0% |
| `multilingual` | 1 | **tokenizers** | **3.195** [2.62, 3.48] | 584,870* | 0.248 | 0.302 | 0.014 | 44.8 | 110.4% |
| `multilingual` | 8 | **uniqtoken** | **1.986** [1.77, 2.00] | 309,751* | 3.203 | 3.584 | 0.206 | 36.8 | 105.2% |
| `multilingual` | 8 | **tiktoken** | **4.540** [2.07, 4.90] | 2,757,972* | 1.401 | 3.077 | 0.810 | 41.2 | 140.4% |
| `multilingual` | 8 | **sentencepiece** | **6.183** [4.45, 6.65] | 2,543,393* | 1.029 | 1.428 | 0.849 | 40.4 | 293.5% |
| `multilingual` | 8 | **tokenizers** | **3.305** [3.08, 3.44] | 612,613* | 1.925 | 2.069 | 0.187 | 45.5 | 102.9% |
| `multilingual` | 32 | **uniqtoken** | **1.990** [1.95, 2.01] | 310,417* | 12.783 | 13.075 | 0.799 | 38.0 | 100.4% |
| `multilingual` | 32 | **tiktoken** | **4.696** [3.39, 4.77] | 2,853,097* | 5.417 | 7.499 | 2.608 | 41.5 | 99.7% |
| `multilingual` | 32 | **sentencepiece** | **9.516** [8.74, 9.87] | 3,913,995* | 2.673 | 2.912 | 1.735 | 43.0 | 137.4% |
| `multilingual` | 32 | **tokenizers** | **3.460** [3.31, 3.50] | 640,110* | 7.353 | 7.675 | 0.568 | 46.9 | 99.9% |
| `multilingual` | 128 | **uniqtoken** | **1.958** [1.85, 1.98] | 305,904* | 51.977 | 54.888 | 9.653 | 39.8 | 98.4% |
| `multilingual` | 128 | **tiktoken** | **5.805** [4.09, 6.11] | 3,527,580* | 17.534 | 24.880 | 8.679 | 43.5 | 103.7% |
| `multilingual` | 128 | **sentencepiece** | **14.804** [14.11, 16.24] | 6,091,716* | 6.876 | 7.214 | 3.094 | 49.6 | 163.3% |
| `multilingual` | 128 | **tokenizers** | **3.293** [2.72, 3.50] | 608,765* | 30.908 | 37.436 | 1.933 | 51.4 | 98.2% |
| `source_code` | 1 | **uniqtoken** | **2.180** [2.10, 2.22] | 975,932* | 0.482 | 0.500 | 0.081 | 36.8 | 117.1% |
| `source_code` | 1 | **tiktoken** | **8.493** [7.77, 8.70] | 4,772,173* | 0.124 | 0.135 | 0.010 | 38.2 | 0.0% |
| `source_code` | 1 | **sentencepiece** | **21.747** [16.42, 22.10] | 12,840,852* | 0.048 | 0.064 | 0.037 | 39.5 | 0.0% |
| `source_code` | 1 | **tokenizers** | **2.470** [2.28, 2.48] | 870,437* | 0.425 | 0.460 | 0.033 | 45.0 | 131.6% |
| `source_code` | 8 | **uniqtoken** | **2.238** [2.11, 2.28] | 1,005,326* | 3.764 | 4.000 | 0.658 | 36.9 | 97.3% |
| `source_code` | 8 | **tiktoken** | **3.834** [1.95, 4.07] | 2,158,882* | 2.197 | 4.318 | 0.973 | 40.7 | 102.2% |
| `source_code` | 8 | **sentencepiece** | **7.550** [6.99, 8.11] | 4,466,990* | 1.116 | 1.206 | 1.065 | 40.9 | 307.8% |
| `source_code` | 8 | **tokenizers** | **2.009** [1.79, 2.36] | 710,546* | 4.193 | 4.700 | 0.536 | 45.6 | 103.6% |
| `source_code` | 32 | **uniqtoken** | **1.995** [1.90, 2.01] | 896,342* | 16.886 | 17.745 | 2.665 | 38.3 | 102.0% |
| `source_code` | 32 | **tiktoken** | **4.025** [2.84, 4.60] | 2,266,487* | 8.372 | 11.882 | 2.451 | 41.0 | 100.6% |
| `source_code` | 32 | **sentencepiece** | **12.664** [11.65, 13.05] | 7,492,409* | 2.661 | 2.892 | 2.215 | 43.9 | 158.0% |
| `source_code` | 32 | **tokenizers** | **2.316** [2.16, 2.42] | 818,453* | 14.548 | 15.568 | 1.157 | 47.7 | 101.0% |
| `source_code` | 128 | **uniqtoken** | **2.197** [2.12, 2.24] | 986,927* | 61.372 | 63.481 | 19.303 | 43.6 | 98.7% |
| `source_code` | 128 | **tiktoken** | **5.251** [4.59, 5.60] | 2,957,563* | 25.674 | 29.376 | 7.526 | 42.9 | 103.1% |
| `source_code` | 128 | **sentencepiece** | **21.100** [19.36, 22.71] | 12,485,221* | 6.389 | 6.963 | 5.324 | 52.1 | 244.3% |
| `source_code` | 128 | **tokenizers** | **2.046** [1.92, 2.30] | 722,764* | 65.880 | 70.213 | 4.555 | 56.6 | 98.6% |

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
