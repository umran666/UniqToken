# UniqToken hot-path profile

Commit: `863eedf9c521165bdf6210082790e759fd5efb2f`; build: `release`; Rayon threads: `1`.
Warmup: 2; repetitions: 7; iterations per repetition: 10.

Exact parity gate passed before timings. Input MB/s uses normalized UTF-8 bytes (decimal MB).

| Workload | Normalized bytes | Encode MB/s | Encode ms | Decode ms | Tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| short_single | 60 | 4.36 | 0.014 | 0.005 | 725974 |
| short_batch | 2080 | 4.25 | 0.490 | 0.171 | 849404 |
| medium_single | 1260 | 3.55 | 0.355 | 0.033 | 441836 |
| medium_batch | 40480 | 3.46 | 11.690 | 1.111 | 437996 |
| long_single | 5940 | 3.88 | 1.530 | 0.150 | 432010 |
| long_batch | 190240 | 3.62 | 52.485 | 5.165 | 404836 |
| multilingual_single | 948 | 2.15 | 0.440 | 0.025 | 274836 |
| multilingual_batch | 30496 | 1.81 | 16.820 | 0.923 | 235908 |
| source_code_single | 1310 | 2.35 | 0.558 | 0.077 | 788629 |
| source_code_batch | 42080 | 2.09 | 20.164 | 2.494 | 703042 |

Diagnostic stage elapsed time (ms, summed across rows):

| Workload | Gate | Normalize | Regex | Grapheme + chunks | Cached segmentation | Output copy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| short_single | 0.000 | 0.000 | 0.005 | 0.000 | 0.001 | 0.001 |
| short_batch | 0.005 | 0.018 | 0.225 | 0.025 | 0.037 | 0.036 |
| medium_single | 0.000 | 0.005 | 0.339 | 0.005 | 0.012 | 0.008 |
| medium_batch | 0.013 | 0.249 | 10.529 | 0.199 | 0.463 | 0.299 |
| long_single | 0.001 | 0.020 | 1.332 | 0.024 | 0.052 | 0.030 |
| long_batch | 0.032 | 0.899 | 47.307 | 0.860 | 1.716 | 0.984 |
| multilingual_single | 0.010 | 0.013 | 0.323 | 0.027 | 0.010 | 0.006 |
| multilingual_batch | 0.418 | 0.448 | 11.023 | 0.935 | 0.344 | 0.223 |
| source_code_single | 0.000 | 0.005 | 0.429 | 0.014 | 0.034 | 0.020 |
| source_code_batch | 0.011 | 0.202 | 17.457 | 0.512 | 1.174 | 0.682 |

Largest measured stage per workload (median and observed min/max, ms):

| Workload | Stage | Median | Observed range |
| --- | --- | ---: | ---: |
| short_single | pretokenization_regex | 0.005 | 0.004-0.006 |
| short_batch | pretokenization_regex | 0.225 | 0.213-0.259 |
| medium_single | pretokenization_regex | 0.339 | 0.315-0.375 |
| medium_batch | pretokenization_regex | 10.529 | 10.354-13.025 |
| long_single | pretokenization_regex | 1.332 | 1.304-1.358 |
| long_batch | pretokenization_regex | 47.307 | 44.950-52.438 |
| multilingual_single | pretokenization_regex | 0.323 | 0.316-0.327 |
| multilingual_batch | pretokenization_regex | 11.023 | 9.928-14.681 |
| source_code_single | pretokenization_regex | 0.429 | 0.416-0.458 |
| source_code_batch | pretokenization_regex | 17.457 | 16.261-19.449 |

All stage ranges and raw wall samples are in `results.json`.
`python_callstack.txt` is a cProfile call-stack report; native Rust frames are opaque there.
The native diagnostic replays the exact normalization, regex, grapheme, cached segmentation, and token-copy calls.
Cached segmentation combines trie lookup, Viterbi/lattice work, and byte fallback. Merge application is inactive for the fused path.
Python/Rust conversion and allocation cannot be subtracted reliably from parallel wall time; no separate percentage is claimed.
