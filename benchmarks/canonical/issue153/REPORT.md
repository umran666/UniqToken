# Canonical End-to-End Tokenizer Benchmark Report (Issue #153)

## 1. Hardware, Environment & Worker Fingerprint

- **OS / Platform**: `Linux-4.19.0-gvisor-x86_64-with-glibc2.36`
- **Processor**: `` (x86_64)
- **Cores**: 18 physical / 18 logical
- **Total RAM**: 329.34 GB
- **Python Version**: `3.11.12 (main, May 21 2025, 23:34:13) [GCC 12.2.0]`
- **Git Commit**: `87b58dd21911a47d05aff3adcb0f6101e2d25a82` (dirty: `False`)
- **Worker Count**: 1 (strictly single-worker controlled execution)
- **Primary Metric**: `throughput_mb_s (decimal MB/s: 10^6 bytes/s)`
- **Warmup / Repetitions / Iterations**: 3 warmup, 7 reps, 5 iterations/rep

## 2. Geometric Mean Throughput Summary

Geometric mean throughput (decimal MB/s) across the fixed matrix. Displayed alongside, and not substituting, individual workload records.

| Tokenizer | Overall Geomean (MB/s) | Batch 1 (MB/s) | Batch 8 (MB/s) | Batch 32 (MB/s) | Batch 128 (MB/s) | Batch Scaling (128 vs 1) | Implementation Engine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **uniqtoken** | **3.848** | 3.585 | 4.036 | 3.744 | 4.047 | 1.13x | Rust native core (uniqtoken_core, fused pipeline) |
| **tiktoken** | **5.546** | 12.788 | 3.282 | 4.645 | 4.854 | 0.38x | Tiktoken Rust CoreBPE |
| **sentencepiece** | **9.579** | 16.940 | 4.773 | 7.639 | 13.633 | 0.80x | SentencePiece C++ runtime |
| **tokenizers** | **3.097** | 3.429 | 2.807 | 3.025 | 3.160 | 0.92x | Tokenizers Rust runtime |

## 3. Workload Comparison Table (Normalized MB/s Primary)

Primary column order prioritizes normalized input MB/s. Tokens/s is marked as segmentation-dependent.

| Workload | Batch Size | Tokenizer | **Input MB/s [95% Range]** | Tokens/s (seg-dep) | p50 Lat (ms) | p95 Lat (ms) | Dec p50 (ms) | Peak RSS (MB) | CPU % |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `short` | 1 | **uniqtoken** | **5.080** [3.21, 5.47] | 846,597* | 0.012 | 0.019 | 0.004 | 36.6 | 0.0% |
| `short` | 1 | **tiktoken** | **7.056** [3.43, 7.20] | 6,093,650* | 0.006 | 0.013 | 0.001 | 38.2 | 0.0% |
| `short` | 1 | **sentencepiece** | **9.977** [4.56, 10.54] | 8,389,642* | 0.004 | 0.010 | 0.004 | 39.5 | 0.0% |
| `short` | 1 | **tokenizers** | **2.878** [2.04, 2.92] | 654,185* | 0.015 | 0.022 | 0.001 | 44.8 | 0.0% |
| `short` | 8 | **uniqtoken** | **8.342** [6.76, 8.51] | 1,668,324* | 0.062 | 0.077 | 0.038 | 36.6 | 421.1% |
| `short` | 8 | **tiktoken** | **0.299** [0.19, 0.67] | 260,683* | 1.258 | 1.986 | 0.548 | 40.6 | 94.7% |
| `short` | 8 | **sentencepiece** | **0.640** [0.53, 0.87] | 544,414* | 0.588 | 0.716 | 0.619 | 40.2 | 246.0% |
| `short` | 8 | **tokenizers** | **1.440** [1.15, 1.76] | 379,171* | 0.261 | 0.327 | 0.056 | 45.0 | 208.9% |
| `short` | 32 | **uniqtoken** | **5.734** [5.44, 7.13] | 1,146,795* | 0.363 | 0.382 | 0.152 | 36.8 | 161.0% |
| `short` | 32 | **tiktoken** | **0.544** [0.48, 0.75] | 474,452* | 2.765 | 3.110 | 1.247 | 40.6 | 97.0% |
| `short` | 32 | **sentencepiece** | **1.155** [0.97, 1.20] | 982,815* | 1.302 | 1.544 | 1.273 | 40.6 | 321.2% |
| `short` | 32 | **tokenizers** | **1.815** [1.71, 1.94] | 466,983* | 0.829 | 0.880 | 0.107 | 45.1 | 103.7% |
| `short` | 128 | **uniqtoken** | **8.102** [7.82, 8.24] | 1,640,261* | 1.030 | 1.067 | 4.142 | 36.7 | 137.4% |
| `short` | 128 | **tiktoken** | **0.615** [0.57, 0.68] | 537,169* | 9.822 | 10.631 | 4.279 | 40.7 | 110.6% |
| `short` | 128 | **sentencepiece** | **3.286** [2.00, 3.46] | 2,799,040* | 1.839 | 3.020 | 1.587 | 41.1 | 303.9% |
| `short` | 128 | **tokenizers** | **2.466** [2.18, 2.55] | 626,792* | 2.451 | 2.775 | 0.283 | 45.4 | 112.0% |
| `medium` | 1 | **uniqtoken** | **3.787** [3.17, 3.85] | 471,863* | 0.333 | 0.397 | 0.031 | 36.8 | 82.1% |
| `medium` | 1 | **tiktoken** | **19.591** [16.20, 20.50] | 3,687,769* | 0.052 | 0.063 | 0.004 | 38.2 | 0.0% |
| `medium` | 1 | **sentencepiece** | **19.261** [10.11, 20.57] | 13,596,193* | 0.053 | 0.101 | 0.044 | 39.6 | 0.0% |
| `medium` | 1 | **tokenizers** | **3.930** [3.06, 4.15] | 604,940* | 0.260 | 0.333 | 0.013 | 44.8 | 102.3% |
| `medium` | 8 | **uniqtoken** | **4.115** [3.73, 4.17] | 520,412* | 2.460 | 2.716 | 0.254 | 36.8 | 103.0% |
| `medium` | 8 | **tiktoken** | **7.094** [3.68, 7.76] | 1,352,274* | 1.154 | 2.222 | 0.734 | 40.7 | 65.9% |
| `medium` | 8 | **sentencepiece** | **6.747** [6.33, 7.16] | 4,768,438* | 1.213 | 1.293 | 1.150 | 40.9 | 162.7% |
| `medium` | 8 | **tokenizers** | **3.835** [3.39, 3.89] | 597,462* | 2.134 | 2.415 | 0.192 | 45.4 | 117.2% |
| `medium` | 32 | **uniqtoken** | **4.122** [4.07, 4.13] | 521,314* | 9.821 | 9.954 | 1.011 | 37.9 | 98.6% |
| `medium` | 32 | **tiktoken** | **8.700** [5.73, 10.66] | 1,658,304* | 3.763 | 5.716 | 1.274 | 40.8 | 102.9% |
| `medium` | 32 | **sentencepiece** | **12.707** [10.31, 12.87] | 8,980,635* | 2.576 | 3.175 | 2.327 | 44.7 | 331.4% |
| `medium` | 32 | **tokenizers** | **4.016** [3.83, 4.05] | 624,536* | 8.152 | 8.543 | 0.614 | 46.9 | 103.9% |
| `medium` | 128 | **uniqtoken** | **4.070** [3.96, 4.12] | 515,446* | 39.787 | 40.932 | 9.173 | 40.8 | 100.4% |
| `medium` | 128 | **tiktoken** | **9.805** [8.83, 11.29] | 1,870,624* | 13.358 | 14.839 | 5.788 | 42.2 | 98.4% |
| `medium` | 128 | **sentencepiece** | **22.076** [19.28, 23.39] | 15,603,300* | 5.933 | 6.793 | 4.933 | 52.7 | 229.0% |
| `medium` | 128 | **tokenizers** | **3.899** [3.81, 4.02] | 605,843* | 33.593 | 34.419 | 1.960 | 51.3 | 98.5% |
| `long` | 1 | **uniqtoken** | **4.542** [3.99, 4.58] | 505,485* | 1.308 | 1.488 | 0.153 | 36.8 | 106.5% |
| `long` | 1 | **tiktoken** | **25.474** [20.32, 26.19] | 3,559,965* | 0.186 | 0.233 | 0.012 | 38.2 | 144.2% |
| `long` | 1 | **sentencepiece** | **19.766** [16.55, 20.50] | 16,778,103* | 0.239 | 0.286 | 0.210 | 39.9 | 114.5% |
| `long` | 1 | **tokenizers** | **4.591** [4.43, 4.68] | 641,627* | 1.030 | 1.069 | 0.056 | 45.4 | 82.4% |
| `long` | 8 | **uniqtoken** | **4.452** [4.22, 4.55] | 497,212* | 10.684 | 11.282 | 1.140 | 37.9 | 97.0% |
| `long` | 8 | **tiktoken** | **16.073** [10.28, 16.45] | 2,254,945* | 2.356 | 3.682 | 0.637 | 40.7 | 100.4% |
| `long` | 8 | **sentencepiece** | **17.455** [15.71, 18.70] | 14,817,862* | 2.169 | 2.410 | 2.155 | 44.8 | 337.9% |
| `long` | 8 | **tokenizers** | **4.224** [3.71, 4.33] | 591,999* | 8.965 | 10.219 | 0.583 | 47.5 | 99.1% |
| `long` | 32 | **uniqtoken** | **4.525** [4.41, 4.58] | 505,365* | 42.045 | 43.116 | 4.454 | 41.5 | 99.5% |
| `long` | 32 | **tiktoken** | **18.866** [14.96, 19.76] | 2,646,735* | 8.028 | 10.128 | 2.202 | 42.0 | 100.1% |
| `long` | 32 | **sentencepiece** | **19.037** [14.98, 20.58] | 16,161,281* | 7.956 | 10.111 | 5.557 | 54.5 | 231.3% |
| `long` | 32 | **tokenizers** | **4.147** [4.00, 4.19] | 581,044* | 36.519 | 37.881 | 1.996 | 52.4 | 100.5% |
| `long` | 128 | **uniqtoken** | **4.618** [4.41, 4.64] | 515,951* | 164.783 | 172.756 | 26.304 | 54.9 | 98.2% |
| `long` | 128 | **tiktoken** | **17.870** [16.66, 18.62] | 2,507,756* | 33.903 | 36.354 | 7.313 | 47.5 | 101.0% |
| `long` | 128 | **sentencepiece** | **20.427** [17.62, 21.75] | 17,341,275* | 29.659 | 34.388 | 15.928 | 77.1 | 597.2% |
| `long` | 128 | **tokenizers** | **4.056** [3.94, 4.17] | 568,196* | 149.357 | 153.568 | 9.860 | 73.3 | 98.2% |
| `multilingual` | 1 | **uniqtoken** | **2.402** [2.12, 2.43] | 306,629* | 0.395 | 0.447 | 0.023 | 36.8 | 70.0% |
| `multilingual` | 1 | **tiktoken** | **11.390** [8.66, 11.58] | 6,903,296* | 0.070 | 0.091 | 0.009 | 38.2 | 0.0% |
| `multilingual` | 1 | **sentencepiece** | **17.265** [11.61, 18.41] | 7,063,132* | 0.046 | 0.068 | 0.021 | 39.5 | 0.0% |
| `multilingual` | 1 | **tokenizers** | **3.612** [3.38, 3.68] | 661,298* | 0.219 | 0.234 | 0.013 | 44.8 | 127.7% |
| `multilingual` | 8 | **uniqtoken** | **2.423** [2.37, 2.44] | 315,296* | 3.146 | 3.219 | 0.195 | 36.8 | 99.1% |
| `multilingual` | 8 | **tiktoken** | **3.318** [2.18, 4.00] | 2,015,892* | 1.917 | 2.920 | 0.851 | 41.2 | 124.5% |
| `multilingual` | 8 | **sentencepiece** | **5.039** [3.79, 5.63] | 2,072,464* | 1.262 | 1.678 | 0.759 | 40.6 | 285.0% |
| `multilingual` | 8 | **tokenizers** | **3.202** [2.94, 3.46] | 593,540* | 1.986 | 2.167 | 0.202 | 45.4 | 100.1% |
| `multilingual` | 32 | **uniqtoken** | **2.457** [2.39, 2.53] | 319,716* | 12.411 | 12.781 | 0.771 | 38.0 | 101.1% |
| `multilingual` | 32 | **tiktoken** | **5.381** [3.46, 5.92] | 3,269,466* | 4.727 | 7.359 | 1.988 | 41.5 | 101.8% |
| `multilingual` | 32 | **sentencepiece** | **8.387** [6.64, 9.86] | 3,449,624* | 3.033 | 3.830 | 1.982 | 43.5 | 336.3% |
| `multilingual` | 32 | **tokenizers** | **3.634** [3.50, 3.68] | 672,360* | 7.001 | 7.274 | 0.578 | 46.9 | 101.1% |
| `multilingual` | 128 | **uniqtoken** | **2.488** [2.46, 2.51] | 324,221* | 49.041 | 49.701 | 8.957 | 39.8 | 99.6% |
| `multilingual` | 128 | **tiktoken** | **5.215** [4.52, 5.82] | 3,168,797* | 19.519 | 22.499 | 6.157 | 43.5 | 110.3% |
| `multilingual` | 128 | **sentencepiece** | **16.048** [13.89, 17.51] | 6,603,293* | 6.343 | 7.330 | 3.754 | 50.9 | 232.4% |
| `multilingual` | 128 | **tokenizers** | **3.400** [3.26, 3.44] | 628,421* | 29.942 | 31.193 | 1.862 | 51.4 | 99.3% |
| `source_code` | 1 | **uniqtoken** | **2.820** [2.58, 2.85] | 1,011,727* | 0.465 | 0.507 | 0.077 | 36.8 | 119.7% |
| `source_code` | 1 | **tiktoken** | **8.527** [7.45, 9.02] | 4,791,294* | 0.123 | 0.141 | 0.010 | 38.2 | 0.0% |
| `source_code` | 1 | **sentencepiece** | **21.271** [16.71, 23.18] | 12,559,760* | 0.049 | 0.063 | 0.036 | 39.5 | 0.0% |
| `source_code` | 1 | **tokenizers** | **2.527** [2.21, 2.60] | 890,510* | 0.415 | 0.475 | 0.031 | 44.9 | 132.5% |
| `source_code` | 8 | **uniqtoken** | **2.892** [2.83, 2.97] | 1,040,389* | 3.637 | 3.714 | 0.627 | 36.9 | 94.2% |
| `source_code` | 8 | **tiktoken** | **3.367** [2.26, 3.83] | 1,896,302* | 2.502 | 3.725 | 0.702 | 40.7 | 95.9% |
| `source_code` | 8 | **sentencepiece** | **6.525** [4.63, 8.62] | 3,860,245* | 1.291 | 1.820 | 1.228 | 41.2 | 305.7% |
| `source_code` | 8 | **tokenizers** | **2.334** [1.90, 2.48] | 825,276* | 3.610 | 4.435 | 0.450 | 45.6 | 98.3% |
| `source_code` | 32 | **uniqtoken** | **2.800** [2.57, 2.85] | 1,007,139* | 15.029 | 16.354 | 2.479 | 38.3 | 99.5% |
| `source_code` | 32 | **tiktoken** | **4.499** [3.29, 4.98] | 2,533,553* | 7.490 | 10.238 | 2.129 | 41.1 | 96.5% |
| `source_code` | 32 | **sentencepiece** | **11.099** [7.97, 12.88] | 6,566,432* | 3.036 | 4.229 | 2.881 | 45.1 | 205.8% |
| `source_code` | 32 | **tokenizers** | **2.305** [2.12, 2.40] | 814,638* | 14.616 | 15.932 | 1.222 | 47.8 | 104.4% |
| `source_code` | 128 | **uniqtoken** | **2.865** [2.73, 2.90] | 1,030,817* | 58.759 | 61.746 | 17.308 | 43.6 | 98.4% |
| `source_code` | 128 | **tiktoken** | **4.794** [4.49, 5.26] | 2,700,106* | 28.122 | 30.057 | 6.270 | 44.6 | 101.1% |
| `source_code` | 128 | **sentencepiece** | **19.806** [17.73, 23.08] | 11,719,599* | 6.807 | 7.605 | 6.448 | 53.2 | 417.1% |
| `source_code` | 128 | **tokenizers** | **2.377** [2.31, 2.40] | 839,547* | 56.716 | 58.433 | 4.292 | 56.6 | 98.4% |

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
