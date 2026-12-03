# UniqToken hot-path profile

Commit: `863eedf9c521165bdf6210082790e759fd5efb2f`; build: `release`; Rayon threads: `1`.
Warmup: 2; repetitions: 7; iterations per repetition: 10.

Exact parity gate passed before timings. Input MB/s uses normalized UTF-8 bytes (decimal MB).

| Workload | Normalized bytes | Encode MB/s | Encode ms | Decode ms | Tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| short_single | 60 | 7.21 | 0.008 | 0.005 | 1202212 |
| short_batch | 2080 | 11.43 | 0.182 | 0.172 | 2285928 |
| medium_single | 1260 | 38.03 | 0.033 | 0.033 | 4738636 |
| medium_batch | 40480 | 42.55 | 0.951 | 1.120 | 5381863 |
| long_single | 5940 | 40.74 | 0.146 | 0.159 | 4533259 |
| long_batch | 190240 | 46.67 | 4.077 | 5.065 | 5212128 |
| multilingual_single | 948 | 9.21 | 0.103 | 0.025 | 1175653 |
| multilingual_batch | 30496 | 9.19 | 3.318 | 0.840 | 1195885 |
| source_code_single | 1310 | 21.78 | 0.060 | 0.078 | 7314316 |
| source_code_batch | 42080 | 26.88 | 1.565 | 2.281 | 9055869 |

Diagnostic stage elapsed time (ms, summed across rows):

| Workload | Gate | Normalize | Regex | Grapheme + chunks | Cached segmentation | Output copy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| short_single | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 | 0.001 |
| short_batch | 0.004 | 0.016 | 0.008 | 0.019 | 0.035 | 0.033 |
| medium_single | 0.000 | 0.005 | 0.002 | 0.006 | 0.012 | 0.007 |
| medium_batch | 0.011 | 0.253 | 0.092 | 0.198 | 0.460 | 0.284 |
| long_single | 0.001 | 0.022 | 0.012 | 0.024 | 0.053 | 0.030 |
| long_batch | 0.024 | 0.816 | 0.371 | 0.701 | 1.677 | 0.941 |
| multilingual_single | 0.009 | 0.012 | 0.003 | 0.028 | 0.009 | 0.006 |
| multilingual_batch | 0.384 | 0.421 | 0.110 | 0.889 | 0.327 | 0.203 |
| source_code_single | 0.000 | 0.006 | 0.005 | 0.014 | 0.036 | 0.021 |
| source_code_batch | 0.009 | 0.340 | 0.140 | 0.418 | 1.074 | 0.640 |

Largest measured stage per workload (median and observed min/max, ms):

| Workload | Stage | Median | Observed range |
| --- | --- | ---: | ---: |
| short_single | cached_trie_viterbi_byte_fallback | 0.001 | 0.001-0.001 |
| short_batch | cached_trie_viterbi_byte_fallback | 0.035 | 0.031-0.038 |
| medium_single | cached_trie_viterbi_byte_fallback | 0.012 | 0.012-0.014 |
| medium_batch | cached_trie_viterbi_byte_fallback | 0.460 | 0.444-0.491 |
| long_single | cached_trie_viterbi_byte_fallback | 0.053 | 0.050-0.056 |
| long_batch | cached_trie_viterbi_byte_fallback | 1.677 | 1.644-1.821 |
| multilingual_single | unicode_grapheme_and_chunk_copy | 0.028 | 0.025-0.029 |
| multilingual_batch | unicode_grapheme_and_chunk_copy | 0.889 | 0.860-0.938 |
| source_code_single | cached_trie_viterbi_byte_fallback | 0.036 | 0.036-0.039 |
| source_code_batch | cached_trie_viterbi_byte_fallback | 1.074 | 1.042-1.112 |

All stage ranges and raw wall samples are in `results.json`.
`python_callstack.txt` is a cProfile call-stack report; native Rust frames are opaque there.
The native diagnostic replays the exact normalization, regex, grapheme, cached segmentation, and token-copy calls.
Cached segmentation combines trie lookup, Viterbi/lattice work, and byte fallback. Merge application is inactive for the fused path.
Python/Rust conversion and allocation cannot be subtracted reliably from parallel wall time; no separate percentage is claimed.
