## ocean (2400 x 3600, 69.12 MB of float32 for U and V together)

30 repetitions per variant; the starting variant rotates from one repetition to the next (order.txt). Each program prints its GPU-resident end-to-end time twice: as the time between two CUDA events on the device, and as the host clock around the same code including the wait for the stop event. Tables give the median over the repetitions and the fastest repetition in parentheses; throughput = uncompressed bytes / median time, in GB/s (10^9 bytes).

CUDA-event time:

| Variant | File bytes | Ratio | Compress ms, median (min) | GB/s | Decompress ms, median (min) | GB/s |
|---|---|---|---|---|---|---|
| V1.5 Huffman | 30458044 | 2.269 | 4.610 (3.824) | 15.0 | 3.443 (3.311) | 20.1 |
| V1.5 ANS | 31114532 | 2.221 | 3.987 (3.820) | 17.3 | 2.540 (2.409) | 27.2 |
| V1.5 Huffman, radius 4096 | 22354600 | 3.092 | 5.195 (4.700) | 13.3 | 3.734 (3.608) | 18.5 |
| V1.5 ANS, radius 4096 | 22632748 | 3.054 | 3.944 (3.816) | 17.5 | 2.451 (2.393) | 28.2 |
| V1.6 fixed-length, 16x16 tiles | 21380903 | 3.233 | 1.571 (1.525) | 44.0 | 0.442 (0.439) | 156.6 |

Host-clock time:

| Variant | File bytes | Ratio | Compress ms, median (min) | GB/s | Decompress ms, median (min) | GB/s |
|---|---|---|---|---|---|---|
| V1.5 Huffman | 30458044 | 2.269 | 4.662 (3.888) | 14.8 | 3.494 (3.351) | 19.8 |
| V1.5 ANS | 31114532 | 2.221 | 4.052 (3.870) | 17.1 | 2.558 (2.433) | 27.0 |
| V1.5 Huffman, radius 4096 | 22354600 | 3.092 | 5.244 (4.761) | 13.2 | 3.781 (3.648) | 18.3 |
| V1.5 ANS, radius 4096 | 22632748 | 3.054 | 4.002 (3.889) | 17.3 | 2.479 (2.414) | 27.9 |
| V1.6 fixed-length, 16x16 tiles | 21380903 | 3.233 | 1.632 (1.582) | 42.4 | 0.487 (0.471) | 141.8 |

Correctness of the file produced by the last repetition, decoded once more after the timed runs (critical points by factz_verify_cpszg_2d; points over their bound by factz_check_flcpsz_2d, which exists only for .flcpsz):

| Variant | Critical points original / decompressed / matched | False positive / false negative / type mismatch | Points over bound |
|---|---|---|---|
| V1.5 Huffman | 20929 / 20929 / 20929 | 0 / 0 / 0 (PASS) | not checked |
| V1.5 ANS | 20929 / 20929 / 20929 | 0 / 0 / 0 (PASS) | not checked |
| V1.5 Huffman, radius 4096 | 20929 / 20929 / 20929 | 0 / 0 / 0 (PASS) | not checked |
| V1.5 ANS, radius 4096 | 20929 / 20929 / 20929 | 0 / 0 / 0 (PASS) | not checked |
| V1.6 fixed-length, 16x16 tiles | 20929 / 20929 / 20929 | 0 / 0 / 0 (PASS) | 0 (PASS) |

V1.6 against V1.5. Speed-up = V1.5 time / V1.6 time, from the medians, with a 95% bootstrap interval of that ratio in brackets (10000 resamples, the runs of each variant resampled independently), and from the fastest repetitions. The last column counts the repetitions in which V1.6 was the slower of the two (compression / decompression, CUDA event).

| V1.6 variant | Baseline | Ratio change | Compress, CUDA event | Decompress, CUDA event | Compress, host clock | Decompress, host clock | V1.6 slower in the same repetition |
|---|---|---|---|---|---|---|---|
| V1.6 fixed-length, 16x16 tiles | V1.5 Huffman | +42.5% | 2.94x [2.59, 3.14]; fastest 2.51x | 7.80x [7.68, 7.99]; fastest 7.54x | 2.86x [2.53, 3.04]; fastest 2.46x | 7.17x [6.83, 7.31]; fastest 7.11x | 0 of 30 / 0 of 30 |
| V1.6 fixed-length, 16x16 tiles | V1.5 ANS | +45.5% | 2.54x [2.52, 2.57]; fastest 2.50x | 5.75x [5.69, 5.79]; fastest 5.49x | 2.48x [2.45, 2.50]; fastest 2.45x | 5.25x [5.04, 5.30]; fastest 5.17x | 0 of 30 / 0 of 30 |
| V1.6 fixed-length, 16x16 tiles | V1.5 Huffman, radius 4096 | +4.6% | 3.31x [3.17, 3.57]; fastest 3.08x | 8.46x [8.40, 8.63]; fastest 8.22x | 3.21x [3.08, 3.46]; fastest 3.01x | 7.76x [7.44, 7.90]; fastest 7.75x | 0 of 30 / 0 of 30 |
| V1.6 fixed-length, 16x16 tiles | V1.5 ANS, radius 4096 | +5.9% | 2.51x [2.50, 2.54]; fastest 2.50x | 5.55x [5.49, 5.61]; fastest 5.45x | 2.45x [2.43, 2.47]; fastest 2.46x | 5.08x [4.87, 5.13]; fastest 5.13x | 0 of 30 / 0 of 30 |

Spread of the end-to-end times (min - max, mean, SD over the repetitions, ms):

| Variant | Compress CUDA event | Compress host clock | Decompress CUDA event | Decompress host clock |
|---|---|---|---|---|
| V1.5 Huffman | 3.824 - 10.577, mean 5.419, SD 2.080 | 3.888 - 10.635, mean 5.477, SD 2.076 | 3.311 - 5.078, mean 3.521, SD 0.312 | 3.351 - 5.104, mean 3.564, SD 0.310 |
| V1.5 ANS | 3.820 - 11.124, mean 4.230, SD 1.305 | 3.870 - 11.221, mean 4.292, SD 1.312 | 2.409 - 2.699, mean 2.543, SD 0.065 | 2.433 - 2.740, mean 2.567, SD 0.070 |
| V1.5 Huffman, radius 4096 | 4.700 - 10.557, mean 5.976, SD 1.813 | 4.761 - 10.614, mean 6.037, SD 1.814 | 3.608 - 6.363, mean 3.884, SD 0.502 | 3.648 - 6.403, mean 3.927, SD 0.502 |
| V1.5 ANS, radius 4096 | 3.816 - 4.337, mean 3.975, SD 0.114 | 3.889 - 4.362, mean 4.036, SD 0.115 | 2.393 - 3.107, mean 2.489, SD 0.134 | 2.414 - 3.129, mean 2.513, SD 0.135 |
| V1.6 fixed-length, 16x16 tiles | 1.525 - 1.675, mean 1.570, SD 0.027 | 1.582 - 1.805, mean 1.639, SD 0.040 | 0.439 - 0.453, mean 0.443, SD 0.004 | 0.471 - 1.322, mean 0.541, SD 0.162 |

Compression stages (median of each stage's CUDA-event time, ms; a stage a variant does not have is blank). Medians of separate stages do not add up to the median of the whole. `huffman` is the figure V1.5 prints: the longer of the two histogram kernels plus the two encode kernels; the two encodes run at the same time on two host threads, and the CPU codebook construction is not included, so this column is neither additive nor the elapsed time of the Huffman step.

| Variant | derive_eb | special_cls | word_scan | zero_pack | lorenzo | huffman | ans | fl_encode | End to end |
|---|---|---|---|---|---|---|---|---|---|
| V1.5 Huffman | 0.671 | 0.314 | 0.033 | 0.077 | 0.267 | 1.086 |  |  | 4.610 |
| V1.5 ANS | 0.669 | 0.314 | 0.033 | 0.077 | 0.267 |  | 2.333 |  | 3.987 |
| V1.5 Huffman, radius 4096 | 0.669 | 0.315 | 0.033 | 0.077 | 0.241 | 1.087 |  |  | 5.195 |
| V1.5 ANS, radius 4096 | 0.676 | 0.314 | 0.033 | 0.077 | 0.241 |  | 2.339 |  | 3.944 |
| V1.6 fixed-length, 16x16 tiles | 0.674 | 0.314 | 0.034 | 0.077 |  |  |  | 0.378 | 1.571 |

Position check: median `derive_eb` time (the first timed kernel, identical code in every variant) by the position of the run inside its repetition, over all variants (ms):

| Position | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| derive_eb median | 0.669 (n=30) | 0.673 (n=30) | 0.672 (n=30) | 0.670 (n=30) | 0.673 (n=30) |

## cesm_tau (1800 x 3600, 51.84 MB of float32 for U and V together)

30 repetitions per variant; the starting variant rotates from one repetition to the next (order.txt). Each program prints its GPU-resident end-to-end time twice: as the time between two CUDA events on the device, and as the host clock around the same code including the wait for the stop event. Tables give the median over the repetitions and the fastest repetition in parentheses; throughput = uncompressed bytes / median time, in GB/s (10^9 bytes).

CUDA-event time:

| Variant | File bytes | Ratio | Compress ms, median (min) | GB/s | Decompress ms, median (min) | GB/s |
|---|---|---|---|---|---|---|
| V1.5 Huffman | 11302578 | 4.587 | 3.410 (3.054) | 15.2 | 2.970 (2.906) | 17.5 |
| V1.5 ANS | 11945084 | 4.340 | 3.610 (3.505) | 14.4 | 2.144 (2.075) | 24.2 |
| V1.5 Huffman, radius 4096 | 10651066 | 4.867 | 4.120 (3.750) | 12.6 | 3.183 (3.001) | 16.3 |
| V1.5 ANS, radius 4096 | 11254708 | 4.606 | 3.618 (3.521) | 14.3 | 2.159 (2.070) | 24.0 |
| V1.6 fixed-length, 16x16 tiles | 14158148 | 3.661 | 1.160 (1.105) | 44.7 | 0.247 (0.245) | 209.9 |

Host-clock time:

| Variant | File bytes | Ratio | Compress ms, median (min) | GB/s | Decompress ms, median (min) | GB/s |
|---|---|---|---|---|---|---|
| V1.5 Huffman | 11302578 | 4.587 | 3.473 (3.119) | 14.9 | 3.000 (2.932) | 17.3 |
| V1.5 ANS | 11945084 | 4.340 | 3.677 (3.544) | 14.1 | 2.168 (2.098) | 23.9 |
| V1.5 Huffman, radius 4096 | 10651066 | 4.867 | 4.167 (3.796) | 12.4 | 3.246 (3.027) | 16.0 |
| V1.5 ANS, radius 4096 | 11254708 | 4.606 | 3.667 (3.583) | 14.1 | 2.182 (2.094) | 23.8 |
| V1.6 fixed-length, 16x16 tiles | 14158148 | 3.661 | 1.218 (1.162) | 42.6 | 0.357 (0.293) | 145.0 |

Correctness of the file produced by the last repetition, decoded once more after the timed runs (critical points by factz_verify_cpszg_2d; points over their bound by factz_check_flcpsz_2d, which exists only for .flcpsz):

| Variant | Critical points original / decompressed / matched | False positive / false negative / type mismatch | Points over bound |
|---|---|---|---|
| V1.5 Huffman | 376 / 376 / 376 | 0 / 0 / 0 (PASS) | not checked |
| V1.5 ANS | 376 / 376 / 376 | 0 / 0 / 0 (PASS) | not checked |
| V1.5 Huffman, radius 4096 | 376 / 376 / 376 | 0 / 0 / 0 (PASS) | not checked |
| V1.5 ANS, radius 4096 | 376 / 376 / 376 | 0 / 0 / 0 (PASS) | not checked |
| V1.6 fixed-length, 16x16 tiles | 376 / 376 / 376 | 0 / 0 / 0 (PASS) | 0 (PASS) |

V1.6 against V1.5. Speed-up = V1.5 time / V1.6 time, from the medians, with a 95% bootstrap interval of that ratio in brackets (10000 resamples, the runs of each variant resampled independently), and from the fastest repetitions. The last column counts the repetitions in which V1.6 was the slower of the two (compression / decompression, CUDA event).

| V1.6 variant | Baseline | Ratio change | Compress, CUDA event | Decompress, CUDA event | Compress, host clock | Decompress, host clock | V1.6 slower in the same repetition |
|---|---|---|---|---|---|---|---|
| V1.6 fixed-length, 16x16 tiles | V1.5 Huffman | -20.2% | 2.94x [2.81, 3.24]; fastest 2.76x | 12.02x [11.94, 12.31]; fastest 11.86x | 2.85x [2.72, 3.12]; fastest 2.68x | 8.39x [7.84, 8.97]; fastest 10.01x | 0 of 30 / 0 of 30 |
| V1.6 fixed-length, 16x16 tiles | V1.5 ANS | -15.6% | 3.11x [3.08, 3.16]; fastest 3.17x | 8.68x [8.63, 8.92]; fastest 8.47x | 3.02x [2.97, 3.06]; fastest 3.05x | 6.07x [5.65, 6.49]; fastest 7.16x | 0 of 30 / 0 of 30 |
| V1.6 fixed-length, 16x16 tiles | V1.5 Huffman, radius 4096 | -24.8% | 3.55x [3.45, 3.74]; fastest 3.39x | 12.89x [12.54, 13.41]; fastest 12.25x | 3.42x [3.34, 3.61]; fastest 3.27x | 9.08x [8.39, 9.68]; fastest 10.33x | 0 of 30 / 0 of 30 |
| V1.6 fixed-length, 16x16 tiles | V1.5 ANS, radius 4096 | -20.5% | 3.12x [3.09, 3.16]; fastest 3.19x | 8.74x [8.62, 8.91]; fastest 8.45x | 3.01x [2.97, 3.06]; fastest 3.08x | 6.10x [5.69, 6.51]; fastest 7.15x | 0 of 30 / 0 of 30 |

Spread of the end-to-end times (min - max, mean, SD over the repetitions, ms):

| Variant | Compress CUDA event | Compress host clock | Decompress CUDA event | Decompress host clock |
|---|---|---|---|---|
| V1.5 Huffman | 3.054 - 8.273, mean 3.823, SD 1.155 | 3.119 - 8.319, mean 3.877, SD 1.155 | 2.906 - 3.952, mean 3.034, SD 0.194 | 2.932 - 3.976, mean 3.066, SD 0.194 |
| V1.5 ANS | 3.505 - 3.746, mean 3.608, SD 0.058 | 3.544 - 3.825, mean 3.670, SD 0.063 | 2.075 - 2.307, mean 2.172, SD 0.058 | 2.098 - 2.348, mean 2.201, SD 0.067 |
| V1.5 Huffman, radius 4096 | 3.750 - 7.874, mean 4.399, SD 0.866 | 3.796 - 7.943, mean 4.457, SD 0.867 | 3.001 - 5.614, mean 3.352, SD 0.517 | 3.027 - 5.640, mean 3.388, SD 0.515 |
| V1.5 ANS, radius 4096 | 3.521 - 3.823, mean 3.624, SD 0.064 | 3.583 - 3.899, mean 3.684, SD 0.064 | 2.070 - 2.490, mean 2.175, SD 0.085 | 2.094 - 2.534, mean 2.203, SD 0.091 |
| V1.6 fixed-length, 16x16 tiles | 1.105 - 1.716, mean 1.172, SD 0.105 | 1.162 - 1.804, mean 1.233, SD 0.111 | 0.245 - 0.259, mean 0.248, SD 0.003 | 0.293 - 2.828, mean 0.486, SD 0.482 |

Compression stages (median of each stage's CUDA-event time, ms; a stage a variant does not have is blank). Medians of separate stages do not add up to the median of the whole. `huffman` is the figure V1.5 prints: the longer of the two histogram kernels plus the two encode kernels; the two encodes run at the same time on two host threads, and the CPU codebook construction is not included, so this column is neither additive nor the elapsed time of the Huffman step.

| Variant | derive_eb | special_cls | word_scan | zero_pack | lorenzo | huffman | ans | fl_encode | End to end |
|---|---|---|---|---|---|---|---|---|---|
| V1.5 Huffman | 0.556 | 0.223 | 0.030 | 0.057 | 0.189 | 0.833 |  |  | 3.410 |
| V1.5 ANS | 0.554 | 0.224 | 0.030 | 0.056 | 0.189 |  | 2.320 |  | 3.610 |
| V1.5 Huffman, radius 4096 | 0.552 | 0.224 | 0.030 | 0.056 | 0.181 | 0.781 |  |  | 4.120 |
| V1.5 ANS, radius 4096 | 0.556 | 0.224 | 0.030 | 0.055 | 0.181 |  | 2.346 |  | 3.618 |
| V1.6 fixed-length, 16x16 tiles | 0.556 | 0.223 | 0.030 | 0.054 |  |  |  | 0.208 | 1.160 |

Position check: median `derive_eb` time (the first timed kernel, identical code in every variant) by the position of the run inside its repetition, over all variants (ms):

| Position | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| derive_eb median | 0.556 (n=30) | 0.554 (n=30) | 0.554 (n=30) | 0.555 (n=30) | 0.554 (n=30) |

