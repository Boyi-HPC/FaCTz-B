# V1.6 robustness tests

Columns: a single verdict means all listed tile sizes agree, otherwise one verdict per tile size. `Exact check` is the sign-of-determinant check of check_critical_points.py over the whole domain; `FTK verifier` is factz_verify_cpszg_2d on its interior domain. `V1.5 on the same input` is filled in only when V1.6 does not pass a critical-point check.

### Sizes at and around block and tile limits (smooth field with critical points)

| Case | Size | Bound | Tiles | Exit codes | Verbatim blocks | Bound check | FTK verifier | Exact check | Critical points (verifier / exact) | V1.5 on the same input |
|---|---|---|---|---|---|---|---|---|---|---|
| size_4x4 | 4x4 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 0 |  |
| size_4x5 | 4x5 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 0 |  |
| size_5x4 | 5x4 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 0 |  |
| size_7x9 | 7x9 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 0 |  |
| size_8x8 | 8x8 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 2 |  |
| size_9x9 | 9x9 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 1 / 1 |  |
| size_15x17 | 15x17 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 5 / 6 |  |
| size_16x16 | 16x16 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 3 / 5 |  |
| size_17x33 | 17x33 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 8 / 9 |  |
| size_31x33 | 31x33 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 11 / 14 |  |
| size_32x32 | 32x32 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 21 / 22 |  |
| size_33x31 | 33x31 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 12 / 12 |  |
| size_4x500 | 4x500 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 3 / 18 |  |
| size_500x4 | 500x4 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 11 / 24 |  |
| size_64x64 | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 84 / 95 |  |
| size_67x101 | 67x101 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 50 / 55 |  |
| size_130x200 | 130x200 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 724 / 749 |  |
| size_257x259 | 257x259 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 1511 / 1541 |  |

### Constant fields, land and exact zeros in one component

| Case | Size | Bound | Tiles | Exit codes | Verbatim blocks | Bound check | FTK verifier | Exact check | Critical points (verifier / exact) | V1.5 on the same input |
|---|---|---|---|---|---|---|---|---|---|---|
| all_zero | 64x96 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 0 |  |
| constant_nonzero | 64x96 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 0 |  |
| U_constant_V_smooth | 64x96 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 0 |  |
| U_zero_V_smooth | 64x96 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 0 |  |
| land_isolated_points | 64x96 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 107 / 110 |  |
| land_stripes_one_cell_wide | 64x96 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 76 / 77 |  |
| land_whole_tiles | 64x96 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 89 / 92 |  |
| land_unaligned_rectangle | 64x96 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 94 / 97 |  |
| U_zero_on_stripes_noise_amp1 | 130x200 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | FAIL (FP 48, FN 54, type 0) / FAIL (FP 50, FN 57, type 0) / FAIL (FP 54, FN 52, type 0) | PASS | 14688 / 15591 | verifier FAIL (FP 50, FN 57, type 0); exact PASS |
| U_zero_on_stripes_noise_amp100000 | 130x200 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | FAIL (FP 61, FN 46, type 0) | PASS | 14658 / 15608 | verifier FAIL (FP 62, FN 46, type 0); exact PASS |

### One analytic critical point at chosen positions

| Case | Size | Bound | Tiles | Exit codes | Verbatim blocks | Bound check | FTK verifier | Exact check | Critical points (verifier / exact) | V1.5 on the same input |
|---|---|---|---|---|---|---|---|---|---|---|
| source_interior | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 1 / 1 |  |
| source_vertex_tile_corner | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 0 |  |
| source_edge_tile_boundary | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 2 / 2 |  |
| source_cell_diagonal | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 2 / 2 |  |
| source_last_cell | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 1 |  |
| source_first_cell | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 1 |  |
| source_interior_scale0.001 | 67x101 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 1 / 1 |  |
| source_interior_scale1000 | 67x101 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 1 / 1 |  |
| sink_interior | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 1 / 1 |  |
| sink_vertex_tile_corner | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 0 |  |
| sink_edge_tile_boundary | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 2 / 2 |  |
| sink_cell_diagonal | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 2 / 2 |  |
| sink_last_cell | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 1 |  |
| sink_first_cell | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 1 |  |
| sink_interior_scale0.001 | 67x101 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 1 / 1 |  |
| sink_interior_scale1000 | 67x101 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 1 / 1 |  |
| saddle_interior | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 1 / 1 |  |
| saddle_vertex_tile_corner | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 0 |  |
| saddle_edge_tile_boundary | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 2 / 2 |  |
| saddle_cell_diagonal | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 2 / 2 |  |
| saddle_last_cell | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 1 |  |
| saddle_first_cell | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 1 |  |
| saddle_interior_scale0.001 | 67x101 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 1 / 1 |  |
| saddle_interior_scale1000 | 67x101 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 1 / 1 |  |
| centre_interior | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 1 / 1 |  |
| centre_vertex_tile_corner | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 0 |  |
| centre_edge_tile_boundary | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 2 / 2 |  |
| centre_cell_diagonal | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 2 / 2 |  |
| centre_last_cell | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 1 |  |
| centre_first_cell | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 1 |  |
| centre_interior_scale0.001 | 67x101 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 1 / 1 |  |
| centre_interior_scale1000 | 67x101 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 1 / 1 |  |
| attracting_focus_interior | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 1 / 1 |  |
| attracting_focus_vertex_tile_corner | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 0 |  |
| attracting_focus_edge_tile_boundary | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 2 / 2 |  |
| attracting_focus_cell_diagonal | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 2 / 2 |  |
| attracting_focus_last_cell | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 1 |  |
| attracting_focus_first_cell | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 1 |  |
| attracting_focus_interior_scale0.001 | 67x101 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 1 / 1 |  |
| attracting_focus_interior_scale1000 | 67x101 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 1 / 1 |  |
| repelling_focus_interior | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 1 / 1 |  |
| repelling_focus_vertex_tile_corner | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 0 |  |
| repelling_focus_edge_tile_boundary | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 2 / 2 |  |
| repelling_focus_cell_diagonal | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 2 / 2 |  |
| repelling_focus_last_cell | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 1 |  |
| repelling_focus_first_cell | 64x64 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 1 |  |
| repelling_focus_interior_scale0.001 | 67x101 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 1 / 1 |  |
| repelling_focus_interior_scale1000 | 67x101 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 1 / 1 |  |

### Random noise (very many critical points)

| Case | Size | Bound | Tiles | Exit codes | Verbatim blocks | Bound check | FTK verifier | Exact check | Critical points (verifier / exact) | V1.5 on the same input |
|---|---|---|---|---|---|---|---|---|---|---|
| noise_uniform_amp0.001 | 130x200 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 12308 / 12620 |  |
| noise_uniform_amp1 | 130x200 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 12491 / 12809 |  |
| noise_uniform_amp1000 | 130x200 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 12374 / 12685 |  |
| noise_normal | 257x259 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 33029 / 33550 |  |
| noise_integer_valued | 130x200 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 13344 / 13732 |  |
| noise_plus_minus_one | 130x200 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 18852 / 19360 |  |

### Wide ranges of magnitude

| Case | Size | Bound | Tiles | Exit codes | Verbatim blocks | Bound check | FTK verifier | Exact check | Critical points (verifier / exact) | V1.5 on the same input |
|---|---|---|---|---|---|---|---|---|---|---|
| log_uniform_all_positive | 67x101 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | FAIL (FP 17, FN 7, type 0) / FAIL (FP 15, FN 8, type 0) / FAIL (FP 15, FN 8, type 0) | PASS | 70 / 0 | verifier FAIL (FP 19, FN 18, type 0); exact PASS |
| log_uniform_random_signs | 67x101 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | FAIL (FP 9, FN 8, type 0) / FAIL (FP 4, FN 7, type 0) / FAIL (FP 5, FN 7, type 0) | PASS | 3137 / 3294 | verifier FAIL (FP 7, FN 10, type 0); exact FAIL (FP 2, FN 0, type 0) |
| alternating_columns_1e-20_and_1e3 | 67x101 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 126 |  |
| denormals | 67x101 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 121 / 126 |  |
| negative_zeros | 67x101 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | FAIL (FP 1, FN 0, type 0) / PASS / PASS | PASS | 125 / 131 | verifier PASS; exact PASS |
| two_values_near_float_max | 67x101 | 0.1 | 8/16/32 | ok | 2/2/2 | PASS | PASS | PASS | 121 / 126 |  |
| smooth_scaled_1e30 | 67x101 | 0.1 | 8/16/32 | ok | 80/114/170 | PASS | FAIL (FP 1, FN 1, type 0) / PASS / PASS | FAIL (FP 1, FN 1, type 0) / PASS / PASS | 121 / 126 | verifier FAIL (FP 0, FN 84, type 0); exact FAIL (FP 0, FN 84, type 0) |
| smooth_scaled_1e15 | 67x101 | 0.1 | 8/16/32 | ok | 214/234/234 | PASS | PASS | PASS | 121 / 126 |  |

### NaN and infinity

| Case | Size | Bound | Tiles | Exit codes | Verbatim blocks | Bound check | FTK verifier | Exact check | Critical points (verifier / exact) | V1.5 on the same input |
|---|---|---|---|---|---|---|---|---|---|---|
| nan_patch_both | 64x64 | 0.1 | 8/16/32 | ok | 16/16/16 | PASS (200 non-finite values, 0 not restored bit for bit) | PASS | PASS | 90 / 94 |  |
| inf_patch_U | 64x64 | 0.1 | 8/16/32 | ok | 4/4/4 | PASS (100 non-finite values, 0 not restored bit for bit) | PASS | PASS | 92 / 96 |  |
| nan_and_inf_sprinkled | 64x64 | 0.1 | 8/16/32 | ok | 93/93/93 | PASS (173 non-finite values, 0 not restored bit for bit) | PASS | PASS | 84 / 87 |  |
| all_nan | 64x64 | 0.1 | 8/16/32 | ok | 128/128/128 | PASS (4096 non-finite values, 0 not restored bit for bit) | PASS | PASS | 0 / 0 |  |
| all_inf | 64x64 | 0.1 | 8/16/32 | ok | 128/128/128 | PASS (4096 non-finite values, 0 not restored bit for bit) | PASS | PASS | 0 / 0 |  |

### Very small and very large relative bounds

| Case | Size | Bound | Tiles | Exit codes | Verbatim blocks | Bound check | FTK verifier | Exact check | Critical points (verifier / exact) | V1.5 on the same input |
|---|---|---|---|---|---|---|---|---|---|---|
| smooth_bounds | 67x101 | 1e-06 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 113 / 118 |  |
| smooth_bounds | 67x101 | 0.001 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 113 / 118 |  |
| smooth_bounds | 67x101 | 0.999 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 113 / 118 |  |
| smooth_bounds | 67x101 | 1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 113 / 118 |  |
| smooth_bounds | 67x101 | 10 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 113 / 118 |  |

### Ocean (2400 x 3600)

| Case | Size | Bound | Tiles | Exit codes | Verbatim blocks | Bound check | FTK verifier | Exact check | Critical points (verifier / exact) | V1.5 on the same input |
|---|---|---|---|---|---|---|---|---|---|---|
| ocean | 2400x3600 | 0.001 | 16 | ok | 0 | PASS | PASS | PASS | 20929 / 20938 |  |
| ocean | 2400x3600 | 0.01 | 16 | ok | 0 | PASS | PASS | PASS | 20929 / 20938 |  |
| ocean | 2400x3600 | 0.05 | 16 | ok | 0 | PASS | PASS | PASS | 20929 / 20938 |  |
| ocean | 2400x3600 | 0.1 | 16 | ok | 0 | PASS | PASS | PASS | 20929 / 20938 |  |
| ocean | 2400x3600 | 0.2 | 16 | ok | 0 | PASS | PASS | PASS | 20929 / 20938 |  |
| ocean | 2400x3600 | 0.5 | 16 | ok | 0 | PASS | PASS | PASS | 20929 / 20938 |  |
| ocean | 2400x3600 | 1 | 16 | ok | 0 | PASS | PASS | PASS | 20929 / 20938 |  |
| ocean_tiles | 2400x3600 | 0.1 | 8/32 | ok | 0/0 | PASS | PASS | PASS | 20929 / 20938 |  |
| ocean_crop_2397x3595 | 2397x3595 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 20907 / 20922 |  |
| ocean_crop_1001x1203 | 1001x1203 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 2818 / 2826 |  |
| ocean_crop_37x53 | 37x53 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 0 / 0 |  |
| ocean_scaled_1e+06 | 2400x3600 | 0.1 | 16 | ok | 86 | PASS | PASS | PASS | 20929 / 20938 |  |
| ocean_scaled_1e-06 | 2400x3600 | 0.1 | 16 | ok | 0 | PASS | PASS | PASS | 20929 / 20938 |  |
| ocean_scaled_1e+30 | 2400x3600 | 0.1 | 16 | ok | 26322 | PASS | FAIL (FP 46, FN 40, type 33) | FAIL (FP 46, FN 40, type 44) | 20929 / 20938 | verifier FAIL (FP 0, FN 16354, type 0); exact FAIL (FP 0, FN 16354, type 0) |

### CESM-ATM TAUX / TAUY (1800 x 3600)

| Case | Size | Bound | Tiles | Exit codes | Verbatim blocks | Bound check | FTK verifier | Exact check | Critical points (verifier / exact) | V1.5 on the same input |
|---|---|---|---|---|---|---|---|---|---|---|
| taux_tauy_raw | 1800x3600 | 0.0001 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 376 / 376 |  |
| taux_tauy_raw | 1800x3600 | 0.001 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 376 / 376 |  |
| taux_tauy_raw | 1800x3600 | 0.01 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 376 / 376 |  |
| taux_tauy_raw | 1800x3600 | 0.1 | 8/16/32 | ok | 0/0/0 | PASS | PASS | PASS | 376 / 376 |  |
| taux_tauy_raw_more_bounds | 1800x3600 | 0.05 | 16 | ok | 0 | PASS | PASS | PASS | 376 / 376 |  |
| taux_tauy_raw_more_bounds | 1800x3600 | 0.5 | 16 | ok | 0 | PASS | PASS | PASS | 376 / 376 |  |
| taux_tauy_cleared | 1800x3600 | 0.01 | 16 | ok | 0 | PASS | PASS | PASS | 376 / 377 |  |
| taux_tauy_cleared | 1800x3600 | 0.1 | 16 | ok | 0 | PASS | PASS | PASS | 376 / 377 |  |

### Invalid arguments and damaged files

Damaged files are made from one valid 67 x 101 file (valid file: 31112 bytes, zero-bound points 776 / 775, land bitpack 846 bytes).

| Case | Expected | Exit code | Error message (last line of stderr, or of stdout if stderr is empty) | Verdict |
|---|---|---|---|---|
| size 3x3 (below the minimum of 4) | clear error | 1 | Invalid dimensions: 3 x 3 | ok |
| size 1x1 (below the minimum of 4) | clear error | 1 | Invalid dimensions: 1 x 1 | ok |
| size 2x8 (below the minimum of 4) | clear error | 1 | Invalid dimensions: 2 x 8 | ok |
| size 3x500 (below the minimum of 4) | clear error | 1 | Invalid dimensions: 3 x 500 | ok |
| size 500x3 (below the minimum of 4) | clear error | 1 | Invalid dimensions: 500 x 3 | ok |
| size 0x0 (below the minimum of 4) | clear error | 1 | Invalid dimensions: 0 x 0 | ok |
| bound 0 | clear error | 1 | Invalid error bound '0' | ok |
| bound -0.1 | clear error | 1 | Invalid error bound '-0.1' | ok |
| bound nan | clear error | 1 | Invalid error bound 'nan' | ok |
| bound inf | clear error | 1 | Invalid error bound 'inf' | ok |
| tile size 7 | clear error | 1 | Invalid tile dimension '7'; expected 8, 16 or 32 | ok |
| missing input file | clear error | 1 | Cannot open nothing.dat | ok |
| dimensions that do not match the file size | clear error | 1 | u.dat holds 27068 bytes; expected 6868 floats | ok |
| zero length file | clear error | 1 | Decompression failed: Cannot read .flcpsz header | ok |
| truncated to 10 bytes | clear error | 1 | Decompression failed: Cannot read .flcpsz header | ok |
| truncated to 95 bytes | clear error | 1 | Decompression failed: Cannot read .flcpsz header | ok |
| truncated to 96 bytes | clear error | 1 | Decompression failed: Truncated .flcpsz payload: U stream | ok |
| truncated to 144 bytes | clear error | 1 | Decompression failed: Truncated .flcpsz payload: U stream | ok |
| truncated to 22295 bytes | clear error | 1 | Decompression failed: Truncated .flcpsz payload: V stream | ok |
| truncated to 22369 bytes | clear error | 1 | Decompression failed: Truncated .flcpsz payload: land bitpack | ok |
| truncated to 31111 bytes | clear error | 1 | Decompression failed: Truncated .flcpsz payload: V zero-EB values | ok |
| four trailing bytes | clear error | 1 | Decompression failed: Unexpected data after the last .flcpsz segment | ok |
| header byte flipped in magic | clear error | 1 | Decompression failed: Invalid .flcpsz magic | ok |
| header byte flipped in rows | clear error | 1 | Decompression failed: Invalid tile level payload size | ok |
| header byte flipped in columns | clear error | 1 | Decompression failed: Invalid tile level payload size | ok |
| header byte flipped in tile size | clear error | 1 | Decompression failed: Unsupported tile dimension | ok |
| header byte flipped in zero bound count U | clear error | 1 | Decompression failed: Truncated .flcpsz payload: V zero-EB values | ok |
| header byte flipped in stream bytes U | clear error | 1 | Decompression failed: Unexpected data after the last .flcpsz segment | ok |
| header byte flipped in tile bytes | clear error | 1 | Decompression failed: Invalid tile level payload size | ok |
| header byte flipped in land bitpack bytes | clear error | 1 | Decompression failed: Invalid land bitpack size | ok |
| stream header magic flipped | clear error | 1 | Decompression failed: Invalid FLB stream header: U | ok |
| stream header columns flipped | clear error | 1 | Decompression failed: Invalid FLB stream header: U | ok |
| stream header total bytes flipped | clear error | 1 | Decompression failed: Invalid FLB stream header: U | ok |
| rate byte flipped | clear error | 1 | Decompression failed: FLB rate bytes do not match the stream size: U | ok |
| zero bound mask bit flipped | clear error | 1 | Decompression failed: Zero-EB mask does not match the stored value count: U | ok |
| payload byte flipped | no crash (undetectable without a checksum) | 0 | Written x_v.out | ok |
| tile level byte flipped | no crash (undetectable without a checksum) | 0 | Written x_v.out | ok |
| land bit flipped | no crash (undetectable without a checksum) | 0 | Written x_v.out | ok |
| zero bound value byte flipped | no crash (undetectable without a checksum) | 0 | Written x_v.out | ok |
| bound field in header flipped | no crash (undetectable without a checksum) | 0 | Written x_v.out | ok |

## Summary

- V1.6 round trips: 337; did not finish or crashed: 0.
- Round trips with a point over its bound or a non-finite value not restored: 0.
- Inputs on which the exact critical-point check reports a change: 2 (ocean_scaled_1e+30 at bound 0.1; smooth_scaled_1e30 at bound 0.1).
- Inputs on which only the FTK verifier reports a change (the exact check passes): 5 (U_zero_on_stripes_noise_amp1 at bound 0.1; U_zero_on_stripes_noise_amp100000 at bound 0.1; log_uniform_all_positive at bound 0.1; log_uniform_random_signs at bound 0.1; negative_zeros at bound 0.1).
- Invalid-argument and damaged-file cases: 40; crashed or wrongly accepted: 0.
