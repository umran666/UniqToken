# Canonical End-to-End Tokenizer Benchmark Report (Issue #153)

## 1. Hardware, Environment & Worker Fingerprint

- **OS / Platform**: `Linux-4.19.0-gvisor-x86_64-with-glibc2.36`
- **Processor**: `` (x86_64)
- **Cores**: 18 physical / 18 logical
- **Total RAM**: 396.47 GB
- **Python Version**: `3.11.12 (main, May 21 2025, 23:34:13) [GCC 12.2.0]`
- **Git Commit**: `863eedf9c521165bdf6210082790e759fd5efb2f` (dirty: `True`)
- **Worker Count**: 1 (strictly single-worker controlled execution)
- **Primary Metric**: `throughput_mb_s (decimal MB/s: 10^6 bytes/s)`
- **Warmup / Repetitions / Iterations**: 3 warmup, 7 reps, 5 iterations/rep

## 2. Geometric Mean Throughput Summary

Geometric mean throughput (decimal MB/s) across the fixed matrix. Displayed alongside, and not substituting, individual workload records.

| Tokenizer | Overall Geomean (MB/s) | Batch 1 (MB/s) | Batch 8 (MB/s) | Batch 32 (MB/s) | Batch 128 (MB/s) | Batch Scaling (128 vs 1) | Implementation Engine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **uniqtoken** | **17.836** | 14.688 | 20.104 | 17.174 | 19.957 | 1.36x | Rust native core (uniqtoken_core, fused pipeline) |
| **tiktoken** | **5.086** | 11.472 | 3.149 | 3.923 | 4.722 | 0.41x | Tiktoken Rust CoreBPE |
| **sentencepiece** | **9.026** | 15.305 | 4.708 | 7.526 | 12.235 | 0.80x | SentencePiece C++ runtime |
| **tokenizers** | **2.762** | 3.012 | 2.547 | 2.688 | 2.820 | 0.94x | Tokenizers Rust runtime |

## 3. Workload Comparison Table (Normalized MB/s Primary)

Primary column order prioritizes normalized input MB/s. Tokens/s is marked as segmentation-dependent.

| Workload | Batch Size | Tokenizer | **Input MB/s [95% Range]** | Tokens/s (seg-dep) | p50 Lat (ms) | p95 Lat (ms) | Dec p50 (ms) | Peak RSS (MB) | CPU % |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `short` | 1 | **uniqtoken** | **4.916** [3.00, 5.61] | 1,117,169* | 0.009 | 0.015 | 0.005 | 35.7 | 0.0% |
| `short` | 1 | **tiktoken** | **5.627** [3.62, 6.75] | 4,859,832* | 0.008 | 0.012 | 0.001 | 38.1 | 0.0% |
| `short` | 1 | **sentencepiece** | **9.539** [5.45, 9.80] | 8,021,158* | 0.005 | 0.008 | 0.004 | 39.5 | 0.0% |
| `short` | 1 | **tokenizers** | **2.578** [1.85, 2.82] | 585,995* | 0.017 | 0.024 | 0.001 | 44.8 | 0.0% |
| `short` | 8 | **uniqtoken** | **14.448** [10.03, 15.12] | 3,996,280* | 0.026 | 0.037 | 0.041 | 35.7 | 0.0% |
| `short` | 8 | **tiktoken** | **0.362** [0.17, 0.37] | 315,513* | 1.040 | 2.207 | 0.758 | 40.6 | 70.1% |
| `short` | 8 | **sentencepiece** | **0.529** [0.47, 0.59] | 450,622* | 0.710 | 0.809 | 0.612 | 40.4 | 320.5% |
| `short` | 8 | **tokenizers** | **1.283** [1.05, 1.40] | 337,708* | 0.293 | 0.359 | 0.053 | 45.0 | 185.9% |
| `short` | 32 | **uniqtoken** | **7.036** [6.30, 7.74] | 1,946,217* | 0.214 | 0.239 | 0.168 | 35.8 | 262.8% |
| `short` | 32 | **tiktoken** | **0.549** [0.36, 0.59] | 478,545* | 2.742 | 4.144 | 1.326 | 40.6 | 98.4% |
| `short` | 32 | **sentencepiece** | **1.240** [0.93, 1.27] | 1,055,670* | 1.213 | 1.611 | 1.204 | 41.2 | 388.8% |
| `short` | 32 | **tokenizers** | **1.443** [1.20, 1.68] | 371,176* | 1.043 | 1.253 | 0.118 | 45.1 | 136.1% |
| `short` | 128 | **uniqtoken** | **15.101** [14.16, 16.36] | 4,222,454* | 0.400 | 0.427 | 5.935 | 35.8 | 71.3% |
| `short` | 128 | **tiktoken** | **0.611** [0.59, 0.72] | 533,370* | 9.892 | 10.297 | 4.538 | 40.7 | 105.8% |
| `short` | 128 | **sentencepiece** | **3.295** [2.64, 3.38] | 2,806,835* | 1.834 | 2.288 | 1.705 | 41.4 | 419.0% |
| `short` | 128 | **tokenizers** | **2.144** [1.86, 2.22] | 544,854* | 2.819 | 3.257 | 0.352 | 45.4 | 97.9% |
| `medium` | 1 | **uniqtoken** | **30.306** [21.82, 30.84] | 4,664,706* | 0.034 | 0.047 | 0.039 | 35.7 | 0.0% |
| `medium` | 1 | **tiktoken** | **17.377** [14.80, 18.33] | 3,271,014* | 0.059 | 0.069 | 0.004 | 38.2 | 438.9% |
| `medium` | 1 | **sentencepiece** | **18.064** [15.70, 19.28] | 12,751,262* | 0.056 | 0.065 | 0.047 | 39.5 | 0.0% |
| `medium` | 1 | **tokenizers** | **3.743** [3.47, 3.82] | 576,074* | 0.273 | 0.294 | 0.014 | 44.8 | 102.8% |
| `medium` | 8 | **uniqtoken** | **35.712** [30.62, 36.15] | 5,585,407* | 0.229 | 0.267 | 0.277 | 35.7 | 120.3% |
| `medium` | 8 | **tiktoken** | **4.772** [2.43, 5.34] | 909,712* | 1.715 | 3.364 | 0.807 | 40.7 | 102.0% |
| `medium` | 8 | **sentencepiece** | **7.455** [5.95, 7.76] | 5,268,624* | 1.098 | 1.375 | 0.976 | 40.8 | 274.7% |
| `medium` | 8 | **tokenizers** | **3.460** [3.08, 3.61] | 539,098* | 2.365 | 2.661 | 0.213 | 45.4 | 130.9% |
| `medium` | 32 | **uniqtoken** | **33.912** [28.42, 34.91] | 5,303,913* | 0.965 | 1.152 | 1.205 | 36.9 | 144.3% |
| `medium` | 32 | **tiktoken** | **6.620** [3.92, 7.19] | 1,261,859* | 4.945 | 8.361 | 2.083 | 40.8 | 100.7% |
| `medium` | 32 | **sentencepiece** | **10.906** [9.68, 11.55] | 7,707,634* | 3.002 | 3.383 | 2.381 | 44.4 | 311.6% |
| `medium` | 32 | **tokenizers** | **3.583** [3.37, 3.68] | 557,276* | 9.136 | 9.706 | 0.759 | 47.0 | 96.1% |
| `medium` | 128 | **uniqtoken** | **36.516** [28.19, 37.05] | 5,717,821* | 3.587 | 4.646 | 9.968 | 39.6 | 106.9% |
| `medium` | 128 | **tiktoken** | **9.014** [6.49, 9.96] | 1,719,791* | 14.530 | 20.190 | 5.511 | 42.2 | 100.9% |
| `medium` | 128 | **sentencepiece** | **17.488** [16.44, 19.17] | 12,360,686* | 7.489 | 7.967 | 5.950 | 53.4 | 180.8% |
| `medium` | 128 | **tokenizers** | **3.353** [3.01, 3.46] | 521,045* | 39.060 | 43.516 | 2.226 | 51.3 | 98.2% |
| `long` | 1 | **uniqtoken** | **34.346** [29.20, 35.06] | 4,799,740* | 0.138 | 0.162 | 0.161 | 35.7 | 0.0% |
| `long` | 1 | **tiktoken** | **24.090** [15.15, 24.71] | 3,366,551* | 0.196 | 0.312 | 0.013 | 38.2 | 128.8% |
| `long` | 1 | **sentencepiece** | **18.296** [14.75, 18.42] | 15,530,149* | 0.259 | 0.321 | 0.232 | 39.9 | 105.3% |
| `long` | 1 | **tokenizers** | **3.294** [2.21, 4.22] | 460,296* | 1.436 | 2.137 | 0.062 | 45.1 | 95.2% |
| `long` | 8 | **uniqtoken** | **37.127** [32.32, 37.68] | 5,208,610* | 1.020 | 1.171 | 1.297 | 36.9 | 108.4% |
| `long` | 8 | **tiktoken** | **12.431** [5.53, 12.79] | 1,743,900* | 3.046 | 6.842 | 0.933 | 40.8 | 118.1% |
| `long` | 8 | **sentencepiece** | **14.519** [12.96, 16.03] | 12,325,904* | 2.608 | 2.922 | 2.841 | 44.4 | 283.1% |
| `long` | 8 | **tokenizers** | **3.685** [3.28, 3.84] | 516,451* | 10.276 | 11.559 | 0.926 | 47.4 | 101.4% |
| `long` | 32 | **uniqtoken** | **34.663** [29.45, 36.07] | 4,862,966* | 4.369 | 5.143 | 5.408 | 40.5 | 102.0% |
| `long` | 32 | **tiktoken** | **11.622** [10.51, 14.35] | 1,630,512* | 13.031 | 14.414 | 2.437 | 42.1 | 114.1% |
| `long` | 32 | **sentencepiece** | **19.063** [15.41, 19.72] | 16,183,561* | 7.945 | 9.826 | 5.330 | 55.8 | 248.9% |
| `long` | 32 | **tokenizers** | **3.694** [3.59, 3.75] | 517,576* | 40.997 | 42.136 | 2.304 | 52.5 | 98.9% |
| `long` | 128 | **uniqtoken** | **32.606** [25.97, 38.80] | 4,575,639* | 18.581 | 23.331 | 30.993 | 53.9 | 99.6% |
| `long` | 128 | **tiktoken** | **15.664** [14.23, 16.57] | 2,198,095* | 38.679 | 42.569 | 7.688 | 47.6 | 105.7% |
| `long` | 128 | **sentencepiece** | **15.560** [14.39, 16.15] | 13,209,363* | 38.937 | 42.112 | 20.177 | 77.1 | 409.3% |
| `long` | 128 | **tokenizers** | **3.462** [3.25, 3.61] | 484,992* | 174.980 | 186.436 | 8.956 | 73.3 | 98.6% |
| `multilingual` | 1 | **uniqtoken** | **6.588** [3.69, 7.19] | 1,006,503* | 0.120 | 0.215 | 0.025 | 35.7 | 0.0% |
| `multilingual` | 1 | **tiktoken** | **10.433** [8.60, 11.02] | 6,323,228* | 0.076 | 0.092 | 0.010 | 38.2 | 0.0% |
| `multilingual` | 1 | **sentencepiece** | **12.293** [10.00, 15.12] | 5,028,994* | 0.064 | 0.079 | 0.028 | 39.5 | 0.0% |
| `multilingual` | 1 | **tokenizers** | **3.169** [2.96, 3.26] | 580,179* | 0.250 | 0.267 | 0.016 | 44.8 | 0.0% |
| `multilingual` | 8 | **uniqtoken** | **7.734** [7.47, 8.20] | 1,206,340* | 0.822 | 0.852 | 0.206 | 35.7 | 70.1% |
| `multilingual` | 8 | **tiktoken** | **3.719** [1.60, 4.11] | 2,259,692* | 1.710 | 3.966 | 0.862 | 41.3 | 114.1% |
| `multilingual` | 8 | **sentencepiece** | **5.250** [4.65, 6.22] | 2,159,231* | 1.212 | 1.368 | 0.924 | 40.3 | 361.5% |
| `multilingual` | 8 | **tokenizers** | **2.730** [2.44, 2.85] | 506,043* | 2.330 | 2.607 | 0.219 | 45.3 | 133.0% |
| `multilingual` | 32 | **uniqtoken** | **8.235** [7.60, 8.45] | 1,284,505* | 3.089 | 3.346 | 0.796 | 37.0 | 100.6% |
| `multilingual` | 32 | **tiktoken** | **4.749** [2.82, 4.80] | 2,885,520* | 5.356 | 9.018 | 2.551 | 41.5 | 100.6% |
| `multilingual` | 32 | **sentencepiece** | **8.247** [7.80, 9.13] | 3,392,051* | 3.085 | 3.260 | 1.987 | 43.6 | 262.3% |
| `multilingual` | 32 | **tokenizers** | **3.280** [2.86, 3.45] | 606,794* | 7.757 | 8.889 | 0.731 | 46.9 | 100.6% |
| `multilingual` | 128 | **uniqtoken** | **8.094** [7.87, 8.40] | 1,264,334* | 12.576 | 12.927 | 10.040 | 38.5 | 98.0% |
| `multilingual` | 128 | **tiktoken** | **5.426** [4.42, 5.82] | 3,296,954* | 18.760 | 23.005 | 8.080 | 43.5 | 109.2% |
| `multilingual` | 128 | **sentencepiece** | **13.910** [11.89, 15.76] | 5,723,840* | 7.317 | 8.557 | 3.832 | 49.5 | 210.9% |
| `multilingual` | 128 | **tokenizers** | **3.336** [3.05, 3.42] | 616,666* | 30.512 | 33.372 | 1.921 | 51.4 | 101.3% |
| `source_code` | 1 | **uniqtoken** | **20.280** [16.91, 20.86] | 9,077,916* | 0.052 | 0.062 | 0.078 | 35.7 | 0.0% |
| `source_code` | 1 | **tiktoken** | **8.084** [7.47, 8.37] | 4,542,697* | 0.130 | 0.140 | 0.010 | 38.2 | 214.2% |
| `source_code` | 1 | **sentencepiece** | **21.672** [16.26, 22.23] | 12,796,803* | 0.048 | 0.065 | 0.037 | 39.5 | 0.0% |
| `source_code` | 1 | **tokenizers** | **2.460** [2.13, 2.53] | 866,916* | 0.427 | 0.494 | 0.032 | 44.9 | 130.0% |
| `source_code` | 8 | **uniqtoken** | **22.165** [18.68, 22.45] | 9,956,166* | 0.380 | 0.451 | 0.641 | 35.7 | 145.3% |
| `source_code` | 8 | **tiktoken** | **3.876** [1.87, 4.14] | 2,182,796* | 2.173 | 4.497 | 1.047 | 40.6 | 92.3% |
| `source_code` | 8 | **sentencepiece** | **7.697** [5.21, 8.27] | 4,553,654* | 1.095 | 1.617 | 1.085 | 40.9 | 264.7% |
| `source_code` | 8 | **tokenizers** | **2.401** [2.30, 2.41] | 849,079* | 3.509 | 3.656 | 0.489 | 45.6 | 105.1% |
| `source_code` | 32 | **uniqtoken** | **21.935** [19.55, 22.36] | 9,853,098* | 1.536 | 1.724 | 2.626 | 37.2 | 107.7% |
| `source_code` | 32 | **tiktoken** | **4.633** [3.35, 4.87] | 2,609,109* | 7.273 | 10.064 | 2.119 | 41.0 | 100.2% |
| `source_code` | 32 | **sentencepiece** | **11.360** [11.03, 14.05] | 6,721,270* | 2.966 | 3.054 | 1.942 | 44.2 | 256.3% |
| `source_code` | 32 | **tokenizers** | **2.242** [1.91, 2.38] | 792,396* | 15.027 | 17.665 | 1.177 | 47.8 | 99.9% |
| `source_code` | 128 | **uniqtoken** | **21.753** [17.37, 22.28] | 9,773,327* | 6.197 | 7.761 | 17.571 | 42.5 | 104.5% |
| `source_code` | 128 | **tiktoken** | **5.013** [4.70, 5.33] | 2,823,314* | 26.895 | 28.662 | 7.857 | 43.0 | 105.4% |
| `source_code` | 128 | **sentencepiece** | **21.987** [19.50, 24.73] | 13,010,172* | 6.132 | 6.915 | 5.479 | 52.2 | 256.4% |
| `source_code` | 128 | **tokenizers** | **2.147** [1.91, 2.36] | 758,289* | 62.794 | 70.770 | 4.574 | 56.6 | 98.8% |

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
