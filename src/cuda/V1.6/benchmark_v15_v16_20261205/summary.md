## ocean (2400 x 3600, 69.12 MB of float32 for U and V together)

52 repetitions per variant; the starting variant rotates from one repetition to the next (order.txt). Each program prints its GPU-resident end-to-end time twice: as the time between two CUDA events on the device, and as the host clock around the same code including the wait for the stop event. Tables give the median over the repetitions and the fastest repetition in parentheses; throughput = uncompressed bytes / median time, in GB/s (10^9 bytes).

CUDA-event time:

| Variant | File bytes | Ratio | Compress ms, median (min) | GB/s | Decompress ms, median (min) | GB/s |
|---|---|---|---|---|---|---|
| V1.5 Huffman | 30458044 | 2.269 | 4.091 (3.520) | 16.9 | 3.085 (3.000) | 22.4 |
| V1.5 ANS | 31114532 | 2.221 | 3.974 (3.809) | 17.4 | 2.114 (1.997) | 32.7 |
| V1.6 fixed-length, 16x16 tiles | 21380903 | 3.233 | 1.558 (1.501) | 44.4 | 0.442 (0.437) | 156.4 |
| V1.6 fixed-length, 8x8 tiles | 18441763 | 3.748 | 1.812 (1.762) | 38.1 | 0.423 (0.415) | 163.4 |

Host-clock time:

| Variant | File bytes | Ratio | Compress ms, median (min) | GB/s | Decompress ms, median (min) | GB/s |
|---|---|---|---|---|---|---|
| V1.5 Huffman | 30458044 | 2.269 | 4.215 (3.575) | 16.4 | 3.195 (3.043) | 21.6 |
| V1.5 ANS | 31114532 | 2.221 | 4.126 (3.932) | 16.8 | 2.192 (2.064) | 31.5 |
| V1.6 fixed-length, 16x16 tiles | 21380903 | 3.233 | 1.664 (1.574) | 41.5 | 0.500 (0.470) | 138.1 |
| V1.6 fixed-length, 8x8 tiles | 18441763 | 3.748 | 1.922 (1.801) | 36.0 | 0.483 (0.446) | 143.0 |

Correctness of the file produced by the last repetition, decoded once more after the timed runs (critical points by factz_verify_cpszg_2d; points over their bound by factz_check_flcpsz_2d, which exists only for .flcpsz):

| Variant | Critical points original / decompressed / matched | False positive / false negative / type mismatch | Points over bound |
|---|---|---|---|
| V1.5 Huffman | 20929 / 20929 / 20929 | 0 / 0 / 0 (PASS) | not checked |
| V1.5 ANS | 20929 / 20929 / 20929 | 0 / 0 / 0 (PASS) | not checked |
| V1.6 fixed-length, 16x16 tiles | 20929 / 20929 / 20929 | 0 / 0 / 0 (PASS) | 0 (PASS) |
| V1.6 fixed-length, 8x8 tiles | 20929 / 20929 / 20929 | 0 / 0 / 0 (PASS) | 0 (PASS) |

V1.6 against V1.5. Speed-up = V1.5 time / V1.6 time, from the medians, with a 95% bootstrap interval of that ratio in brackets (10000 resamples, the runs of each variant resampled independently), and from the fastest repetitions. The last column counts the repetitions in which V1.6 was the slower of the two (compression / decompression, CUDA event).

| V1.6 variant | Baseline | Ratio change | Compress, CUDA event | Decompress, CUDA event | Compress, host clock | Decompress, host clock | V1.6 slower in the same repetition |
|---|---|---|---|---|---|---|---|
| V1.6 fixed-length, 16x16 tiles | V1.5 Huffman | +42.5% | 2.63x [2.48, 2.75]; fastest 2.35x | 6.98x [6.94, 7.02]; fastest 6.86x | 2.53x [2.42, 2.68]; fastest 2.27x | 6.38x [6.22, 6.46]; fastest 6.47x | 0 of 52 / 0 of 52 |
| V1.6 fixed-length, 16x16 tiles | V1.5 ANS | +45.5% | 2.55x [2.52, 2.57]; fastest 2.54x | 4.78x [4.70, 4.84]; fastest 4.57x | 2.48x [2.45, 2.52]; fastest 2.50x | 4.38x [4.25, 4.44]; fastest 4.39x | 0 of 52 / 0 of 52 |
| V1.6 fixed-length, 8x8 tiles | V1.5 Huffman | +65.2% | 2.26x [2.13, 2.36]; fastest 2.00x | 7.29x [7.26, 7.38]; fastest 7.23x | 2.19x [2.09, 2.32]; fastest 1.99x | 6.61x [6.52, 6.77]; fastest 6.82x | 0 of 52 / 0 of 52 |
| V1.6 fixed-length, 8x8 tiles | V1.5 ANS | +68.7% | 2.19x [2.17, 2.21]; fastest 2.16x | 5.00x [4.92, 5.08]; fastest 4.81x | 2.15x [2.12, 2.18]; fastest 2.18x | 4.53x [4.45, 4.65]; fastest 4.63x | 0 of 52 / 0 of 52 |

Spread of the end-to-end times (min - max, mean, SD over the repetitions, ms):

| Variant | Compress CUDA event | Compress host clock | Decompress CUDA event | Decompress host clock |
|---|---|---|---|---|
| V1.5 Huffman | 3.520 - 7.405, mean 4.262, SD 0.764 | 3.575 - 7.475, mean 4.420, SD 0.764 | 3.000 - 5.184, mean 3.182, SD 0.394 | 3.043 - 5.223, mean 3.293, SD 0.402 |
| V1.5 ANS | 3.809 - 4.627, mean 3.994, SD 0.147 | 3.932 - 4.791, mean 4.157, SD 0.163 | 1.997 - 2.481, mean 2.127, SD 0.092 | 2.064 - 2.605, mean 2.200, SD 0.107 |
| V1.6 fixed-length, 16x16 tiles | 1.501 - 2.159, mean 1.574, SD 0.090 | 1.574 - 2.259, mean 1.678, SD 0.098 | 0.437 - 0.479, mean 0.444, SD 0.008 | 0.470 - 1.175, mean 0.519, SD 0.096 |
| V1.6 fixed-length, 8x8 tiles | 1.762 - 3.563, mean 1.885, SD 0.288 | 1.801 - 3.722, mean 1.989, SD 0.300 | 0.415 - 0.463, mean 0.424, SD 0.011 | 0.446 - 0.890, mean 0.499, SD 0.071 |

Compression stages (median of each stage's CUDA-event time, ms; a stage a variant does not have is blank). Medians of separate stages do not add up to the median of the whole. `huffman` is the figure V1.5 prints: the longer of the two histogram kernels plus the two encode kernels; the two encodes run at the same time on two host threads, and the CPU codebook construction is not included, so this column is neither additive nor the elapsed time of the Huffman step.

| Variant | derive_eb | special_cls | word_scan | zero_pack | lorenzo | huffman | ans | fl_encode | End to end |
|---|---|---|---|---|---|---|---|---|---|
| V1.5 Huffman | 0.663 | 0.315 | 0.034 | 0.077 | 0.260 | 1.032 |  |  | 4.091 |
| V1.5 ANS | 0.666 | 0.317 | 0.034 | 0.077 | 0.260 |  | 2.354 |  | 3.974 |
| V1.6 fixed-length, 16x16 tiles | 0.665 | 0.317 | 0.034 | 0.077 |  |  |  | 0.377 | 1.558 |
| V1.6 fixed-length, 8x8 tiles | 0.667 | 0.622 | 0.034 | 0.076 |  |  |  | 0.323 | 1.812 |

Position check: median `derive_eb` time (the first timed kernel, identical code in every variant) by the position of the run inside its repetition, over all variants (ms):

| Position | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| derive_eb median | 0.665 (n=52) | 0.665 (n=52) | 0.665 (n=52) | 0.667 (n=52) |

## cesm_tau (1800 x 3600, 51.84 MB of float32 for U and V together)

52 repetitions per variant; the starting variant rotates from one repetition to the next (order.txt). Each program prints its GPU-resident end-to-end time twice: as the time between two CUDA events on the device, and as the host clock around the same code including the wait for the stop event. Tables give the median over the repetitions and the fastest repetition in parentheses; throughput = uncompressed bytes / median time, in GB/s (10^9 bytes).

CUDA-event time:

| Variant | File bytes | Ratio | Compress ms, median (min) | GB/s | Decompress ms, median (min) | GB/s |
|---|---|---|---|---|---|---|
| V1.5 Huffman | 11302578 | 4.587 | 3.301 (2.965) | 15.7 | 2.745 (2.640) | 18.9 |
| V1.5 ANS | 11945084 | 4.340 | 3.630 (2.603) | 14.3 | 1.844 (1.760) | 28.1 |
| V1.6 fixed-length, 16x16 tiles | 14158148 | 3.661 | 1.153 (1.108) | 45.0 | 0.248 (0.245) | 209.0 |
| V1.6 fixed-length, 8x8 tiles | 12652686 | 4.097 | 1.369 (1.324) | 37.9 | 0.237 (0.232) | 218.7 |

Host-clock time:

| Variant | File bytes | Ratio | Compress ms, median (min) | GB/s | Decompress ms, median (min) | GB/s |
|---|---|---|---|---|---|---|
| V1.5 Huffman | 11302578 | 4.587 | 3.453 (3.114) | 15.0 | 2.848 (2.728) | 18.2 |
| V1.5 ANS | 11945084 | 4.340 | 3.785 (2.696) | 13.7 | 1.917 (1.820) | 27.0 |
| V1.6 fixed-length, 16x16 tiles | 14158148 | 3.661 | 1.247 (1.168) | 41.6 | 0.425 (0.310) | 122.0 |
| V1.6 fixed-length, 8x8 tiles | 12652686 | 4.097 | 1.470 (1.401) | 35.3 | 0.417 (0.328) | 124.2 |

Correctness of the file produced by the last repetition, decoded once more after the timed runs (critical points by factz_verify_cpszg_2d; points over their bound by factz_check_flcpsz_2d, which exists only for .flcpsz):

| Variant | Critical points original / decompressed / matched | False positive / false negative / type mismatch | Points over bound |
|---|---|---|---|
| V1.5 Huffman | 376 / 376 / 376 | 0 / 0 / 0 (PASS) | not checked |
| V1.5 ANS | 376 / 376 / 376 | 0 / 0 / 0 (PASS) | not checked |
| V1.6 fixed-length, 16x16 tiles | 376 / 376 / 376 | 0 / 0 / 0 (PASS) | 0 (PASS) |
| V1.6 fixed-length, 8x8 tiles | 376 / 376 / 376 | 0 / 0 / 0 (PASS) | 0 (PASS) |

V1.6 against V1.5. Speed-up = V1.5 time / V1.6 time, from the medians, with a 95% bootstrap interval of that ratio in brackets (10000 resamples, the runs of each variant resampled independently), and from the fastest repetitions. The last column counts the repetitions in which V1.6 was the slower of the two (compression / decompression, CUDA event).

| V1.6 variant | Baseline | Ratio change | Compress, CUDA event | Decompress, CUDA event | Compress, host clock | Decompress, host clock | V1.6 slower in the same repetition |
|---|---|---|---|---|---|---|---|
| V1.6 fixed-length, 16x16 tiles | V1.5 Huffman | -20.2% | 2.86x [2.78, 2.96]; fastest 2.68x | 11.07x [10.95, 11.18]; fastest 10.78x | 2.77x [2.68, 2.85]; fastest 2.67x | 6.70x [6.20, 7.06]; fastest 8.80x | 0 of 52 / 0 of 52 |
| V1.6 fixed-length, 16x16 tiles | V1.5 ANS | -15.6% | 3.15x [3.12, 3.17]; fastest 2.35x | 7.44x [7.33, 7.50]; fastest 7.18x | 3.04x [3.01, 3.07]; fastest 2.31x | 4.51x [4.19, 4.75]; fastest 5.87x | 0 of 52 / 0 of 52 |
| V1.6 fixed-length, 8x8 tiles | V1.5 Huffman | -10.7% | 2.41x [2.35, 2.50]; fastest 2.24x | 11.58x [11.42, 11.68]; fastest 11.38x | 2.35x [2.28, 2.42]; fastest 2.22x | 6.82x [6.56, 7.17]; fastest 8.32x | 0 of 52 / 0 of 52 |
| V1.6 fixed-length, 8x8 tiles | V1.5 ANS | -5.6% | 2.65x [2.63, 2.68]; fastest 1.97x | 7.78x [7.65, 7.84]; fastest 7.59x | 2.58x [2.55, 2.61]; fastest 1.92x | 4.59x [4.41, 4.82]; fastest 5.55x | 0 of 52 / 0 of 52 |

Spread of the end-to-end times (min - max, mean, SD over the repetitions, ms):

| Variant | Compress CUDA event | Compress host clock | Decompress CUDA event | Decompress host clock |
|---|---|---|---|---|
| V1.5 Huffman | 2.965 - 4.545, mean 3.406, SD 0.347 | 3.114 - 4.727, mean 3.552, SD 0.357 | 2.640 - 4.497, mean 2.787, SD 0.254 | 2.728 - 4.629, mean 2.888, SD 0.260 |
| V1.5 ANS | 2.603 - 5.089, mean 3.640, SD 0.303 | 2.696 - 5.259, mean 3.791, SD 0.311 | 1.760 - 2.010, mean 1.844, SD 0.052 | 1.820 - 2.094, mean 1.918, SD 0.061 |
| V1.6 fixed-length, 16x16 tiles | 1.108 - 1.281, mean 1.162, SD 0.036 | 1.168 - 1.351, mean 1.249, SD 0.038 | 0.245 - 0.310, mean 0.251, SD 0.011 | 0.310 - 1.634, mean 0.516, SD 0.271 |
| V1.6 fixed-length, 8x8 tiles | 1.324 - 1.468, mean 1.371, SD 0.031 | 1.401 - 1.610, mean 1.471, SD 0.043 | 0.232 - 0.291, mean 0.240, SD 0.009 | 0.328 - 7.394, mean 0.668, SD 1.124 |

Compression stages (median of each stage's CUDA-event time, ms; a stage a variant does not have is blank). Medians of separate stages do not add up to the median of the whole. `huffman` is the figure V1.5 prints: the longer of the two histogram kernels plus the two encode kernels; the two encodes run at the same time on two host threads, and the CPU codebook construction is not included, so this column is neither additive nor the elapsed time of the Huffman step.

| Variant | derive_eb | special_cls | word_scan | zero_pack | lorenzo | huffman | ans | fl_encode | End to end |
|---|---|---|---|---|---|---|---|---|---|
| V1.5 Huffman | 0.550 | 0.224 | 0.030 | 0.051 | 0.189 | 0.823 |  |  | 3.301 |
| V1.5 ANS | 0.552 | 0.225 | 0.030 | 0.051 | 0.189 |  | 2.337 |  | 3.630 |
| V1.6 fixed-length, 16x16 tiles | 0.552 | 0.224 | 0.030 | 0.051 |  |  |  | 0.208 | 1.153 |
| V1.6 fixed-length, 8x8 tiles | 0.549 | 0.459 | 0.030 | 0.051 |  |  |  | 0.186 | 1.369 |

Position check: median `derive_eb` time (the first timed kernel, identical code in every variant) by the position of the run inside its repetition, over all variants (ms):

| Position | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| derive_eb median | 0.550 (n=52) | 0.549 (n=52) | 0.551 (n=52) | 0.552 (n=52) |

