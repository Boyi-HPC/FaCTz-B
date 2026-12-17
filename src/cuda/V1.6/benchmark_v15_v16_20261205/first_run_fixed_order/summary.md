## ocean (2400 x 3600, 69.12 MB of float32 for U and V together)

50 repetitions per variant; no order.txt, so the order of the variants inside a repetition is not recorded (sessions run by the script before it rotated the order used one fixed order). Each program prints its GPU-resident end-to-end time twice: as the time between two CUDA events on the device, and as the host clock around the same code including the wait for the stop event. Tables give the median over the repetitions and the fastest repetition in parentheses; throughput = uncompressed bytes / median time, in GB/s (10^9 bytes).

V1.5 Huffman: 3 of 50 decompression runs ended with an error before the timed section and have no time; the statistics use the other 47.

CUDA-event time:

| Variant | File bytes | Ratio | Compress ms, median (min) | GB/s | Decompress ms, median (min) | GB/s |
|---|---|---|---|---|---|---|
| V1.5 Huffman | 30458044 | 2.269 | 5.713 (3.946) | 12.1 | 5.375 (3.244) | 12.9 |
| V1.5 ANS | 31114532 | 2.221 | 4.270 (3.159) | 16.2 | 2.668 (2.385) | 25.9 |
| V1.6 fixed-length, 16x16 tiles | 21380903 | 3.233 | 1.664 (1.496) | 41.5 | 0.446 (0.421) | 155.0 |
| V1.6 fixed-length, 8x8 tiles | 18441763 | 3.748 | 1.919 (1.620) | 36.0 | 0.424 (0.399) | 162.8 |

Host-clock time:

| Variant | File bytes | Ratio | Compress ms, median (min) | GB/s | Decompress ms, median (min) | GB/s |
|---|---|---|---|---|---|---|
| V1.5 Huffman | 30458044 | 2.269 | 6.005 (4.152) | 11.5 | 5.640 (3.411) | 12.3 |
| V1.5 ANS | 31114532 | 2.221 | 4.513 (3.362) | 15.3 | 2.807 (2.523) | 24.6 |
| V1.6 fixed-length, 16x16 tiles | 21380903 | 3.233 | 1.821 (1.627) | 38.0 | 0.754 (0.468) | 91.6 |
| V1.6 fixed-length, 8x8 tiles | 18441763 | 3.748 | 2.100 (1.757) | 32.9 | 0.790 (0.466) | 87.5 |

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
| V1.6 fixed-length, 16x16 tiles | V1.5 Huffman | +42.5% | 3.43x [1.79, 4.49]; fastest 2.64x | 12.05x [8.75, 16.74]; fastest 7.71x | 3.30x [1.76, 4.32]; fastest 2.55x | 7.48x [5.19, 11.28]; fastest 7.29x | 8 of 50 / 0 of 47 |
| V1.6 fixed-length, 16x16 tiles | V1.5 ANS | +45.5% | 2.57x [1.30, 2.83]; fastest 2.11x | 5.98x [5.70, 6.62]; fastest 5.67x | 2.48x [1.31, 2.72]; fastest 2.07x | 3.72x [3.20, 4.82]; fastest 5.39x | 11 of 50 / 3 of 50 |
| V1.6 fixed-length, 8x8 tiles | V1.5 Huffman | +65.2% | 2.98x [2.56, 3.88]; fastest 2.44x | 12.66x [9.18, 17.93]; fastest 8.13x | 2.86x [2.49, 3.77]; fastest 2.36x | 7.14x [4.84, 10.93]; fastest 7.32x | 4 of 50 / 0 of 47 |
| V1.6 fixed-length, 8x8 tiles | V1.5 ANS | +68.7% | 2.22x [2.07, 2.47]; fastest 1.95x | 6.29x [5.97, 6.93]; fastest 5.98x | 2.15x [2.00, 2.39]; fastest 1.91x | 3.56x [2.68, 4.31]; fastest 5.41x | 6 of 50 / 5 of 50 |

Spread of the end-to-end times (min - max, mean, SD over the repetitions, ms):

| Variant | Compress CUDA event | Compress host clock | Decompress CUDA event | Decompress host clock |
|---|---|---|---|---|
| V1.5 Huffman | 3.946 - 11.131, mean 6.648, SD 2.337 | 4.152 - 11.658, mean 6.999, SD 2.443 | 3.244 - 10.377, mean 5.899, SD 2.194 | 3.411 - 10.873, mean 6.189, SD 2.291 |
| V1.5 ANS | 3.159 - 11.333, mean 5.238, SD 2.108 | 3.362 - 11.898, mean 5.527, SD 2.195 | 2.385 - 7.543, mean 3.479, SD 1.467 | 2.523 - 7.897, mean 3.659, SD 1.537 |
| V1.6 fixed-length, 16x16 tiles | 1.496 - 8.565, mean 2.999, SD 2.008 | 1.627 - 8.999, mean 3.193, SD 2.094 | 0.421 - 2.767, mean 0.724, SD 0.660 | 0.468 - 3.458, mean 1.078, SD 0.820 |
| V1.6 fixed-length, 8x8 tiles | 1.620 - 7.933, mean 2.707, SD 1.598 | 1.757 - 8.319, mean 2.896, SD 1.657 | 0.399 - 3.047, mean 0.862, SD 0.834 | 0.466 - 4.268, mean 1.222, SD 0.987 |

Compression stages (median of each stage's CUDA-event time, ms; a stage a variant does not have is blank). Medians of separate stages do not add up to the median of the whole. `huffman` is the figure V1.5 prints: the longer of the two histogram kernels plus the two encode kernels; the two encodes run at the same time on two host threads, and the CPU codebook construction is not included, so this column is neither additive nor the elapsed time of the Huffman step.

| Variant | derive_eb | special_cls | word_scan | zero_pack | lorenzo | huffman | ans | fl_encode | End to end |
|---|---|---|---|---|---|---|---|---|---|
| V1.5 Huffman | 0.764 | 0.317 | 0.034 | 0.077 | 0.260 | 1.240 |  |  | 5.713 |
| V1.5 ANS | 0.774 | 0.316 | 0.034 | 0.076 | 0.259 |  | 2.389 |  | 4.270 |
| V1.6 fixed-length, 16x16 tiles | 0.754 | 0.315 | 0.034 | 0.077 |  |  |  | 0.376 | 1.664 |
| V1.6 fixed-length, 8x8 tiles | 0.764 | 0.620 | 0.034 | 0.077 |  |  |  | 0.320 | 1.919 |

## cesm_tau (1800 x 3600, 51.84 MB of float32 for U and V together)

50 repetitions per variant; no order.txt, so the order of the variants inside a repetition is not recorded (sessions run by the script before it rotated the order used one fixed order). Each program prints its GPU-resident end-to-end time twice: as the time between two CUDA events on the device, and as the host clock around the same code including the wait for the stop event. Tables give the median over the repetitions and the fastest repetition in parentheses; throughput = uncompressed bytes / median time, in GB/s (10^9 bytes).

V1.5 Huffman: 2 of 50 decompression runs ended with an error before the timed section and have no time; the statistics use the other 48.

CUDA-event time:

| Variant | File bytes | Ratio | Compress ms, median (min) | GB/s | Decompress ms, median (min) | GB/s |
|---|---|---|---|---|---|---|
| V1.5 Huffman | 11302578 | 4.587 | 3.918 (3.358) | 13.2 | 3.500 (2.972) | 14.8 |
| V1.5 ANS | 11945084 | 4.340 | 3.832 (2.614) | 13.5 | 2.375 (1.788) | 21.8 |
| V1.6 fixed-length, 16x16 tiles | 14158148 | 3.661 | 1.238 (1.110) | 41.9 | 0.250 (0.239) | 207.4 |
| V1.6 fixed-length, 8x8 tiles | 12652686 | 4.097 | 1.475 (1.257) | 35.1 | 0.242 (0.230) | 214.2 |

Host-clock time:

| Variant | File bytes | Ratio | Compress ms, median (min) | GB/s | Decompress ms, median (min) | GB/s |
|---|---|---|---|---|---|---|
| V1.5 Huffman | 11302578 | 4.587 | 4.149 (3.576) | 12.5 | 3.679 (3.126) | 14.1 |
| V1.5 ANS | 11945084 | 4.340 | 4.059 (2.788) | 12.8 | 2.500 (1.910) | 20.7 |
| V1.6 fixed-length, 16x16 tiles | 14158148 | 3.661 | 1.357 (1.191) | 38.2 | 0.567 (0.397) | 91.5 |
| V1.6 fixed-length, 8x8 tiles | 12652686 | 4.097 | 1.595 (1.386) | 32.5 | 0.575 (0.386) | 90.2 |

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
| V1.6 fixed-length, 16x16 tiles | V1.5 Huffman | -20.2% | 3.17x [2.98, 3.39]; fastest 3.03x | 14.00x [12.71, 15.71]; fastest 12.44x | 3.06x [2.89, 3.27]; fastest 3.00x | 6.50x [5.29, 7.98]; fastest 7.87x | 8 of 50 / 0 of 48 |
| V1.6 fixed-length, 16x16 tiles | V1.5 ANS | -15.6% | 3.10x [2.96, 3.81]; fastest 2.35x | 9.50x [8.82, 14.20]; fastest 7.48x | 2.99x [2.87, 3.72]; fastest 2.34x | 4.41x [3.61, 6.86]; fastest 4.81x | 8 of 50 / 0 of 50 |
| V1.6 fixed-length, 8x8 tiles | V1.5 Huffman | -10.7% | 2.66x [2.48, 2.85]; fastest 2.67x | 14.46x [13.18, 16.98]; fastest 12.92x | 2.60x [2.43, 2.76]; fastest 2.58x | 6.40x [5.12, 7.74]; fastest 8.10x | 8 of 50 / 0 of 48 |
| V1.6 fixed-length, 8x8 tiles | V1.5 ANS | -5.6% | 2.60x [2.45, 3.18]; fastest 2.08x | 9.81x [9.15, 14.68]; fastest 7.77x | 2.54x [2.40, 3.12]; fastest 2.01x | 4.35x [3.45, 6.51]; fastest 4.95x | 6 of 50 / 0 of 50 |

Spread of the end-to-end times (min - max, mean, SD over the repetitions, ms):

| Variant | Compress CUDA event | Compress host clock | Decompress CUDA event | Decompress host clock |
|---|---|---|---|---|
| V1.5 Huffman | 3.358 - 13.696, mean 4.848, SD 2.057 | 3.576 - 14.347, mean 5.112, SD 2.147 | 2.972 - 8.567, mean 4.423, SD 1.781 | 3.126 - 8.995, mean 4.654, SD 1.863 |
| V1.5 ANS | 2.614 - 9.171, mean 4.762, SD 1.811 | 2.788 - 9.588, mean 5.031, SD 1.893 | 1.788 - 7.113, mean 3.484, SD 1.708 | 1.910 - 7.452, mean 3.660, SD 1.783 |
| V1.6 fixed-length, 16x16 tiles | 1.110 - 6.303, mean 2.197, SD 1.639 | 1.191 - 6.608, mean 2.347, SD 1.705 | 0.239 - 0.334, mean 0.257, SD 0.017 | 0.397 - 12.641, mean 0.892, SD 1.720 |
| V1.6 fixed-length, 8x8 tiles | 1.257 - 7.466, mean 2.481, SD 1.820 | 1.386 - 7.842, mean 2.650, SD 1.900 | 0.230 - 1.292, mean 0.280, SD 0.172 | 0.386 - 2.614, mean 0.758, SD 0.437 |

Compression stages (median of each stage's CUDA-event time, ms; a stage a variant does not have is blank). Medians of separate stages do not add up to the median of the whole. `huffman` is the figure V1.5 prints: the longer of the two histogram kernels plus the two encode kernels; the two encodes run at the same time on two host threads, and the CPU codebook construction is not included, so this column is neither additive nor the elapsed time of the Huffman step.

| Variant | derive_eb | special_cls | word_scan | zero_pack | lorenzo | huffman | ans | fl_encode | End to end |
|---|---|---|---|---|---|---|---|---|---|
| V1.5 Huffman | 0.655 | 0.224 | 0.030 | 0.050 | 0.189 | 0.817 |  |  | 3.918 |
| V1.5 ANS | 0.660 | 0.224 | 0.030 | 0.050 | 0.190 |  | 2.354 |  | 3.832 |
| V1.6 fixed-length, 16x16 tiles | 0.643 | 0.224 | 0.030 | 0.050 |  |  |  | 0.208 | 1.238 |
| V1.6 fixed-length, 8x8 tiles | 0.653 | 0.460 | 0.030 | 0.050 |  |  |  | 0.186 | 1.475 |

