# V1.4 相对 V1.3 的性能与源码分析

测试时间：2026-09-08 UTC。

## 结论

本报告按照 V1.2/V1.1 与 V1.3/V1.2 的方法重新构建当前源码，先做 5 个 warm-up pair，再做 100 个正式 pair，并在奇偶 pair 中交换执行顺序。由于 V1.4 默认仍是 Huffman、真正新增的是可选 ANS，本轮分别完成 `V1.3-HF ↔ V1.4-HF` 控制比较和 `V1.3-HF ↔ V1.4-ANS` 功能比较；每个 pair 的两次运行都是独立新进程。

删除任一侧含固定 3σ 异常值的整个 pair 后，V1.4-HF 与 V1.3-HF 保留 98 对：V1.3/V1.4 共同样本均值为 `4.40231/4.34666 ms`，配对差 `V1.4-HF - V1.3 = -0.05564 ms`，描述性正态近似 95% 区间为 `[-0.29999,+0.18871] ms`。均值表面偏向 V1.4，但配对差中位数为 `+0.05750 ms`，V1.3/V1.4 胜场为 55/43，方向互相冲突；因此正确结论是当前测量没有检出 V1.4-HF 的总时间变化，两版在噪声内持平，不能把共同均值的 `-1.264%` 当成确定加速。

V1.4-ANS 与 V1.3-HF 保留 97 对，差异明确：

```text
V1.3-HF 平均 total       =  4.33714 ms
V1.4-ANS 平均 total      = 11.68299 ms
平均配对差               = +7.34585 ms
V1.4-ANS 耗时增加         = 169.371%
V1.4-ANS / V1.3-HF 耗时  = 2.694x
```

97/97 个保留 pair 都是 V1.3-HF 更快，配对差中位数为 `+7.085 ms`，描述性正态近似 95% 区间为 `[+6.97133,+7.72036] ms`。差额几乎全部来自 entropy codec：codec kernel 从 `0.95906 ms` 增至 `8.26031 ms`，耗时为 `8.613x`；包含 helper 内 setup、allocation、CPU 工作、D2H 和清理的 codec E2E 从 `12.47726 ms` 增至 `78.05587 ms`，耗时为 `6.256x`。

V1.4-ANS 文件为 `31,114,532 bytes`，比 HF 的 `30,429,372 bytes` 大 `685,160 bytes = 2.2516%`；整体压缩率从 `2.271490` 降至 `2.221470`，相对下降 `2.2021%`。special 数量、tile payload 和前端语义不变量完全相同，文件差额全部来自两个 entropy payload。

使用仅把通用解码器 `kRadius` 从 4096 改为 512 的诊断 binary 后，V1.4-ANS 相对 V1.4-HF 的 GPU-resident 解压 CUDA-event 时间从 `2.73959 ms` 降至 `2.12586 ms`，延迟降低 `22.402%`、等价加速 `1.289x`，97/97 个保留 pair 都是 ANS 更快。但这个收益只覆盖“压缩段已在 GPU 可用到恢复 U/V 在 GPU 可用”；把日志中的 file read、prepare 和 resident wall 分段相加，HF/ANS 为 `27.955/31.889 ms`，ANS 反而高 `14.1%`，所以不能声称当前 CLI 的端到端解压更快。

当前 HEAD 的通用解码器本身存在正确性缺陷：V1.3/V1.4 compressor 使用 `RADIUS=512`，而 `src/cuda/tools/decpszg_2d.cu` 写死 `kRadius=4096`。原样解码三种文件后 verifier 均 FAIL；诊断性改成 512 后，V1.3-HF、V1.4-HF 和 V1.4-ANS 三者恢复的 U/V 分别逐字节一致，critical-point verifier 均 PASS。因而最准确的总括是：**V1.4 的 HF 控制路径与 V1.3 在噪声内持平且产物语义相同；当前 one-shot ANS 压缩路径在 Ocean/RTX 3080 上稳定且明显更慢、文件略大，但其 GPU-resident 解码核心稳定快约 1.29x；该收益没有转化为含准备阶段的整体收益，而且必须先修复 stock decoder 的 radius mismatch 才具备正确 round-trip。**

## 测试条件与方法

- Git HEAD：`26b29101fde14f2ad83452c801e5a126a3165a2f`；测试期间 benchmark-critical 源码的 SHA-256 前后完全一致，环境记录中的 tracked 改动仅为先前生成的 V1.3 分析文档。
- GPU：NVIDIA GeForce RTX 3080，Compute Capability 8.6，驱动 610.88；未锁定 clocks。benchmark 脚本启动、首个 warm-up 前采样为 P8、29°C、SM 210 MHz、显存 405 MHz，完成 HF 控制批次后为 P0、39°C、1710/9501 MHz，完成 ANS 批次后为 P0、43°C、1710/9251 MHz。
- CUDA：12.6.85；CMake 3.28.3；全新隔离 build tree，Release，仅 `sm_86`；V1.3 与 V1.4 同时构建并链接相同 Huffman/Lorenzo library，V1.4 另链接同一 build 中的 nvCOMP ANS bridge。
- nvCOMP：`libnvcomp.so.5`，SHA-256 `3f1e969bb2a767fea4b5bd91169831e7b8b15742ff74d997b7ce357dbe986316`。
- 输入：`uf.dat`、`vf.dat`，float32，`2400 × 3600`，每个分量 8,640,000 个值，总原始大小 69,120,000 bytes；输入 SHA-256 分别为 `bf0a6452a49e4e8f172a9aafc1219cdd8a6db809b8876a26f8a22b9b20352fcb` 和 `553471b3edb3dfe096dfc18f97448eb6650a25b5301f5bbbf933818ec386cb15`。
- 参数：`max_relative_eb=0.1`、`RADIUS=512`、`16×16` Lorenzo tile；V1.4 的 codec 参数显式传入 `hf` 或 `ans`。
- 每个比较先运行 5 个 warm-up pair，再正式运行 100 个 pair；奇数 pair 为 V1.3→V1.4，偶数 pair 为 V1.4→V1.3，因此每个版本位于 position 1/2 各 50 次。
- 每次 compressor 调用都是新进程，设置 `CUDA_VISIBLE_DEVICES=0`、`CUDA_MODULE_LOADING=EAGER`、`LC_ALL=C`，各 variant 使用独立 work/output 目录。两个源码都没有进程内 compression warm-up，因此外部 warm-up 只能预热 GPU 状态、驱动/模块缓存和文件页缓存，不能复用 CUDA context 或 codec workspace。
- 先保留每个 variant 的全部 100 次结果，再以该 variant 初始 `total` 的算术均值和样本标准差定义一次性阈值 `|total - mean| > 3×sample_std`；不按单阶段选择样本，也不迭代删除。
- 单版本分布表只删除该版本自己的异常运行；版本差异、百分比和逐阶段主表删除任一侧异常的整个 pair，使用共同 pair。配对区间为 `mean_delta ± 1.96×SE` 的描述性正态近似，不作为严格显著性检验。
- 两个 compression 比较依次运行，先 `hf_vs_hf`、后 `hf_vs_ans`；每个比较内部顺序平衡，但不能把两个独立批次中的 V1.3 均值直接相减解释为时间趋势。
- compression 整个批次（含 warm-up 与正式测量）运行于 `2026-09-08T18:53:11Z` 至 `18:56:02Z`，共保存 20 次 warm-up 和 400 次正式日志；诊断性 decode 批次运行于 `19:00:53Z` 至 `19:02:26Z`，另保存 10 次 warm-up 和 200 次正式日志。

V1.3/V1.4 主文件 SHA-256 分别为 `d6005d906f780e6e85aa4348e6bb15a68b8c7725750f0c99681703f40d360008` 和 `2cb10700e02aac991d9d20d33c0eb7ff6c99fff673294792d0c17252a265c01c`，两份 fused helper 均为 `fb3f47191b5fffc4f14f28e71c58b8650374cd6968bf8a77abba4a800a0a0f34`，Huffman bridge 为 `c6117607bf29e167736d391eec3db1e6e5c8eacc79d898c94d96c8d70815d9ad`，ANS bridge 为 `4be740a016fcd0a6b28fc503f3a194b1e5f2cd3df29bcbeae078cf991f45b188`。正式 V1.3/V1.4 executable SHA-256 分别为 `dfbb88d6bff37a045ee981acf7053c9e36b6544c8fa78033271ffe52144b9aa0` 和 `ca9ab53a9c01a7a1d2cca90e94c5547aee806253936649ec6fc4d8c925f7b3b4`。

旧版 V1.4 文档只有一次 warm-up 和 5 次运行，而且对应旧的 `32×32` tile、`RADIUS=4096` 和 Huffman alphabet 配置，没有足够原始日志可复核；当前配置为 `16×16`、512 和 1024，因此本报告没有沿用旧结果或旧 NCU 数字。

完整文本证据保存在[100-pair 归档与复现说明](benchmark_v13_v14_100runs_20260908/README.md)：

- [一键复现 compression、正确性与辅助 decode](benchmark_v13_v14_100runs_20260908/reproduce_all.sh)
- [正式 compression 执行脚本](benchmark_v13_v14_100runs_20260908/run_100_executed.sh)与[分析脚本](benchmark_v13_v14_100runs_20260908/analyze.py)
- [HF 控制的共同 pair 统计](benchmark_v13_v14_100runs_20260908/hf_vs_hf/paired_comparison_filtered.csv)、[配对区间](benchmark_v13_v14_100runs_20260908/hf_vs_hf/paired_metrics_filtered.csv)与[完整日志](benchmark_v13_v14_100runs_20260908/hf_vs_hf/logs/)
- [ANS 比较的共同 pair 统计](benchmark_v13_v14_100runs_20260908/hf_vs_ans/paired_comparison_filtered.csv)、[配对区间](benchmark_v13_v14_100runs_20260908/hf_vs_ans/paired_metrics_filtered.csv)与[完整日志](benchmark_v13_v14_100runs_20260908/hf_vs_ans/logs/)
- [输出不变量](benchmark_v13_v14_100runs_20260908/hf_vs_ans/invariants.csv)、[环境记录](benchmark_v13_v14_100runs_20260908/environment_before.txt)、[源码 hash](benchmark_v13_v14_100runs_20260908/source_hashes_before.txt)与[正式 binary hash](benchmark_v13_v14_100runs_20260908/binary_hashes.txt)
- [辅助 decode 的共同 pair 统计](benchmark_v13_v14_100runs_20260908/decode_hf_vs_ans/paired_comparison_filtered.csv)、[配对区间](benchmark_v13_v14_100runs_20260908/decode_hf_vs_ans/paired_metrics_filtered.csv)与[完整日志](benchmark_v13_v14_100runs_20260908/decode_hf_vs_ans/logs/)
- [stock/patched 正确性日志与 hash](benchmark_v13_v14_100runs_20260908/correctness/)、[精确诊断补丁](benchmark_v13_v14_100runs_20260908/correctness/decoder_radius512.patch)与[压缩文件 hash/非确定性定位](benchmark_v13_v14_100runs_20260908/compressed_file_hashes.txt)
- [V1.3 静态 kernel resources](benchmark_v13_v14_100runs_20260908/v13_resource_usage.txt)与[V1.4 静态 kernel resources](benchmark_v13_v14_100runs_20260908/v14_resource_usage.txt)

## 计时边界

两版打印的 `total` 都不是 compressor 入口到文件落盘的 wall time，也不是一对首尾 CUDA event；它是独立阶段事件时间的代数和。V1.3 的公式见[总时间汇总](../V1.3/cpszg_2d_v1.3.cu#L1061-L1078)，V1.4 的公式见[总时间汇总](cpszg_2d_v1.4.cu#L1276-L1302)：

```text
total = derive_eb + special_cls + word_scan + zero_pack + row_eb + lorenzo + codec_kernel
```

这个 `total` 排除函数开头的 GPU allocation 和 U/V H2D、special 前的 mask/counter memset、count D2H 与按实际数量分配 zero-value buffer、tile EB D2H、outlier/zeroEB/land D2H、host buffer 管理和文件 I/O。V1.4 对应边界分别见[allocation/H2D](cpszg_2d_v1.4.cu#L920-L973)、[special 初始化与计数](cpszg_2d_v1.4.cu#L993-L1070)、[tile EB D2H](cpszg_2d_v1.4.cu#L1186-L1189)和[输出 D2H/写文件](cpszg_2d_v1.4.cu#L1305-L1368)。因此本文的 `total` 只回答当前程序打印的 GPU stage-event subtotal（阶段事件小计）如何变化。

HF 的 `codec_kernel` 精确定义为并行 U/V histogram 的较大值加串行 U、V encode event，即 `max(hist_U,hist_V)+encode_U+encode_V`；它排除 buffer/histogram allocation、histogram D2H、CPU codebook、blob D2H 和释放，见[Huffman helper](../gpu_huffman_bridge.cu#L670-L793)。`huffman-E2E` 从 helper 调用前计到返回，包含这些 helper 内工作，但仍排除外层 stream 创建/销毁和 tile EB D2H，见[V1.4 HF 调用边界](cpszg_2d_v1.4.cu#L1164-L1189)。

ANS 的 `codec_kernel` 是 byte split event 与 `manager.compress` event 之和，见[ANS 事件计时](../gpu_ans_bridge.cu#L832-L850)；manager/config 和最大输出 allocation 在 compress event 之前，输出长度 D2H、状态检查、blob D2H 和释放在之后，见[一次性 ANS helper](../gpu_ans_bridge.cu#L124-L166)和[调用完整生命周期](../gpu_ans_bridge.cu#L808-L893)。one-shot 路径没有像 persistent API 那样设置 scratch allocator，因此 `manager.compress` event 还可能包含 nvCOMP 首次内部 stream-ordered scratch allocation 的成本，见[persistent allocator 说明](../gpu_ans_bridge.cu#L297-L320)；`codec_kernel` 是日志字段名，不能保证只含 kernel execution。`ans-E2E` 覆盖这个一次性 helper 的整体，但同样排除外层 stream 与 tile EB copy。HF/ANS event 数可以比较当前程序计入的设备侧工作，却不是完全相同的算法边界；实际 codec 调用开销应同时看 E2E。

## 异常值与样本保留

HF 控制比较的初始分布与固定阈值为：

| Variant | 初始均值（ms） | 样本标准差（ms） | 3σ 范围（ms） | 异常运行 |
| --- | ---: | ---: | ---: | --- |
| V1.3-HF | 4.78026 | 3.95040 | -7.07094–16.63146 | pair 50, position 2, `42.289 ms` |
| V1.4-HF | 4.57164 | 2.25972 | -2.20752–11.35080 | pair 9, position 2, `26.498 ms` |

ANS 比较的初始分布与固定阈值为：

| Variant | 初始均值（ms） | 样本标准差（ms） | 3σ 范围（ms） | 异常运行 |
| --- | ---: | ---: | ---: | --- |
| V1.3-HF | 4.44485 | 1.19338 | 0.86472–8.02498 | pair 78, position 2, `15.378 ms` |
| V1.4-ANS | 11.79713 | 1.99904 | 5.80000–17.79426 | pair 27, position 2, `18.567 ms`; pair 52, position 1, `17.970 ms` |

因此 HF 控制的单版本分布各保留 99 次、共同 pair 保留 98 对；ANS 比较的单版本分布保留 99/98 次、共同 pair 保留 97 对。归档同时保留未过滤数据、各自过滤数据和共同 pair 数据；后续差值表都使用共同 pair，避免把不同样本集合的均值误作配对估计。

## V1.3-HF 与 V1.4-HF：没有可分辨的版本差异

差值定义为 `V1.4-HF - V1.3-HF`。下表是 98 个共同 pair 的算术均值与配对差区间；`codec E2E` 是辅助观察项，不计入 `total`。

| 逻辑阶段 | V1.3-HF（ms） | V1.4-HF（ms） | 平均配对差（ms） | 描述性正态近似 95% 区间（ms） |
| --- | ---: | ---: | ---: | ---: |
| derive_eb | 2.64255 | 2.57006 | -0.07249 | [-0.31789,+0.17291] |
| special pipeline | 0.55031 | 0.55463 | +0.00433 | [-0.01296,+0.02162] |
| row_eb fallback | 0.00000 | 0.00000 | 0.00000 | [0.00000,0.00000] |
| Lorenzo | 0.26515 | 0.26313 | -0.00202 | [-0.00784,+0.00379] |
| Huffman kernels | 0.94387 | 0.95837 | +0.01450 | [+0.00136,+0.02764] |
| Huffman E2E（不进入 total） | 12.42562 | 12.44561 | +0.01999 | [-0.31634,+0.35632] |
| **total** | **4.40231** | **4.34666** | **-0.05564** | **[-0.29999,+0.18871]** |

共同样本中 V1.3/V1.4 的 `total` 中位数为 `4.131/4.221 ms`，配对差中位数为 `+0.0575 ms`；V1.3 赢 55 对、V1.4 赢 43 对。按顺序分层的平均配对差为 V1.3→V1.4 `-0.08896 ms`、V1.4→V1.3 `-0.02233 ms`，但两组中位数都为正。均值、中位数与胜场没有给出一致方向，且总差区间跨 0，所以不能从 `-0.05564 ms` 推导版本加速。

唯一未跨 0 的小项是 Huffman kernel 的 `+0.01450 ms`。两版调用同一份 bridge、日志仅打印到 `0.001 ms`，又同时检查了多个阶段，而 helper E2E 与总时间都跨 0；因此这个约 15 μs 的名义差不应解释为 V1.4 的源码退化。

## V1.3-HF 与 V1.4-ANS：压缩差额集中在 codec

差值定义为 `V1.4-ANS - V1.3-HF`。下表使用 97 个共同 pair；`pre-codec` 是 derive、special pipeline、row fallback 和 Lorenzo 的合计，`codec E2E` 不进入 `total`。

| 逻辑阶段 | V1.3-HF（ms） | V1.4-ANS（ms） | 平均配对差（ms） | 描述性正态近似 95% 区间（ms） | ANS/HF 耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| pre-codec | 3.37776 | 3.42239 | +0.04463 | [-0.08369,+0.17294] | 1.013x |
| codec kernel | 0.95906 | 8.26031 | **+7.30125** | **[+6.95028,+7.65221]** | **8.613x** |
| codec E2E（不进入 total） | 12.47726 | 78.05587 | **+65.57861** | **[+63.82690,+67.33031]** | **6.256x** |
| **total** | **4.33714** | **11.68299** | **+7.34585** | **[+6.97133,+7.72036]** | **2.694x** |

pre-codec 的配对区间跨 0，而 codec kernel 与 total 的差额几乎相等，源码与测量共同表明性能变化来自 ANS 分支，不是 derive、融合 special 或 Lorenzo。V1.3→V1.4-ANS 顺序的平均配对差为 `+7.79633 ms`，反向顺序为 `+6.88598 ms`；position 会影响精确幅度，但两个顺序都同向且全部 97 对均为 HF 更快，因此“大幅增加压缩耗时”的结论稳健，`2.694x` 的具体倍数仅代表本机本轮。

`total` 只把 combined split+nvCOMP event 计入 ANS，已经从 `0.95906 ms` 增至 `8.26031 ms`；E2E 还要为每次调用重新创建 manager/config、分配 planes/最大输出、拷回 blobs 并释放，因而扩大到 `78.05587 ms`。本轮没有单独输出 split event，不能把 7.30 ms 的设备差额进一步定量拆成 split event 与 `manager.compress` event 两部分，后者还可能包含 nvCOMP 内部 scratch allocation；本轮也没有复用旧配置的 NCU 数字。

## 源码为何得到这些结果

### 1. V1.4-HF 的活动计算图没有变化

V1.4 的 CLI 在缺省时初始化为 `CucpszCodec::Huffman`，只有显式第七个参数 `ans` 才切换，见[CLI 解析](cpszg_2d_v1.4.cu#L1458-L1468)；Makefile 也默认 `CODEC ?= hf`，见[Makefile](Makefile#L13-L23)。运行时 codec 分支位于[entropy dispatch](cpszg_2d_v1.4.cu#L1143-L1189)，所以 V1.3-HF 与 V1.4-HF 是判断版本框架开销的控制组，而不是不同压缩算法。

V1.3 与 V1.4 的 `fused_ebzero_kernel.cuh` SHA-256 完全相同。两版活动路径都 launch `derive_eb_offline_v2`，见[V1.3 derive](../V1.3/cpszg_2d_v1.3.cu#L812-L821)和[V1.4 derive](cpszg_2d_v1.4.cu#L975-L985)；special classification、word scan、zero compaction 和 Lorenzo 的 grid、参数及 helper 也保持不变。V1.4 新定义的 `derive_eb_offline_v3` 位于[定义](cpszg_2d_v1.4.cu#L391-L509)，但没有任何调用点；实际 launch 后打印的 `compute V3 eb_gpu done` 与执行代码不符，不能把它当成 V3 优化已经启用的证据。

两版 HF 都调用同一份 `run_gpu_huffman_u2_arrays_timed`，见[V1.3 调用](../V1.3/cpszg_2d_v1.3.cu#L984-L996)和[V1.4 调用](cpszg_2d_v1.4.cu#L1164-L1175)。V1.4 的构建新增 `factz_ans/nvcomp` 链接，见[V1.3 CMake](../V1.3/CMakeLists.txt#L18-L25)和[V1.4 CMake](CMakeLists.txt#L10-L18)，但 HF 的打印 subtotal 不包含进程加载时间。有效 GPU 算法相同正好解释了 HF 控制组为何没有稳定方向。

当前 `sm_86` 二进制的静态资源也确认活动前端 kernel 一致：

| Kernel | V1.3 registers/thread | V1.4 registers/thread | V1.3/V1.4 static shared |
| --- | ---: | ---: | ---: |
| `derive_eb_offline_v2` | 33 | 33 | 10,560 / 10,560 B |
| fused classification | 34 | 34 | 64 / 64 B |
| mask word count | 20 | 20 | 0 / 0 B |
| paired zero compact | 18 | 18 | 0 / 0 B |
| ANS byte split | — | 20 | — / 0 B |

### 2. V1.4-ANS 做了什么

V1.4-ANS 对每个 16-bit quantization code 先减去 512、做 zigzag mapping，再拆成 U/V 的 low/high 四个 byte plane，见[split kernel](../gpu_ans_bridge.cu#L69-L90)。nvCOMP manager 使用 64 KiB chunk、`NVCOMP_TYPE_UCHAR`、`NoComputeNoVerify` 和 native bitstream，见[ANS 参数](../gpu_ans_bridge.cu#L24-L30)与[manager 构造](../gpu_ans_bridge.cu#L58-L66)。

对 `n=8,640,000`，四个对齐 plane 明确占 `4×ceil(n/256)×256 = 34,560,000 bytes = 32.959 MiB`；split 至少读取两个 u16 数组并写四个 u8 plane，显式流量约 `8n = 69,120,000 bytes`。每个 plane 有 `ceil(n/65,536)=132` 个 chunk，四路共 528 个 chunk。随后 nvCOMP 对四路 byte buffer 分别配置并压缩，见[四路输入](../gpu_ans_bridge.cu#L838-L850)。

源码其实提供 persistent ANS workspace API，能够把 plane、manager/config、output、scratch 和 events 移到重复调用之外，见[接口](../gpu_ans_bridge.hpp#L11-L33)和[实现](../gpu_ans_bridge.cu#L256-L366)。但 V1.4 executable 调用的是[one-shot helper](cpszg_2d_v1.4.cu#L1153-L1161)，其每次都执行完整的 allocate/config/compress/download/free 生命周期，见[one-shot 实现](../gpu_ans_bridge.cu#L808-L893)；不能把未接入的 persistent 优化算作当前 V1.4 性能。

### 3. GPU 工作区影响

V1.3 与 V1.4 的 entropy 前显式 device allocations 相同。对默认 float/u16/u8、tile 路径，其源码可见容量为 `30n + 20ceil(n/32) + 2×tile_count + 4(zU+zV) + 20` bytes：外层 U/V quant code 与 outlier arrays、内部 U/V data 与 EB IDs、word offsets、三份 masks、tile EB、实际 zero values 和 counters。Ocean 本轮代入 `n=8,640,000`、`tile_count=33,750`、`zU/zV=123,344/123,345` 后为 `265,654,276 bytes = 253.348 MiB`，不含 allocator metadata、Thrust/CUB 临时区和 entropy helper；对应 allocation 见[外层 buffers](cpszg_2d_v1.4.cu#L1503-L1511)、[前端 workspace](cpszg_2d_v1.4.cu#L920-L948)和[按实际 zero count 分配](cpszg_2d_v1.4.cu#L1051-L1063)。

ANS 在此基础上明确增加 32.959 MiB planes、四个由 `max_compressed_buffer_size` 决定的输出区和 nvCOMP 内部 scratch；one-shot 路径的这些生命周期都发生在每次 codec 调用中，见[ANS allocation](../gpu_ans_bridge.cu#L124-L165)和[plane allocation](../gpu_ans_bridge.cu#L814-L892)。Huffman 的 `phf::Buf` 也会分配自己的内部区，因此仅靠桥接源码不能严谨给出 HF/ANS 峰值显存差；本报告只陈述可见的 ANS 增量，不把它误写成实测 peak。

## 文件大小与输出语义

400 次正式 compression 日志中的语义不变量在各自 variant 内全部稳定，V1.3-HF、V1.4-HF 与 V1.4-ANS 的前端数量一致：

| 指标 | V1.3-HF | V1.4-HF | V1.4-ANS |
| --- | ---: | ---: | ---: |
| U outlier / zero-EB | 719,663 / 123,344 | 719,663 / 123,344 | 719,663 / 123,344 |
| V outlier / zero-EB | 788,103 / 123,345 | 788,103 / 123,345 | 788,103 / 123,345 |
| U entropy payload | 6,995,192 B | 6,995,192 B | 7,324,984 B |
| V entropy payload | 7,077,700 B | 7,077,700 B | 7,433,068 B |
| U/V tile EB payload | 33,750 / 33,750 B | 33,750 / 33,750 B | 33,750 / 33,750 B |
| land count / bitpack | 2,834,141 / 1,080,000 B | 2,834,141 / 1,080,000 B | 2,834,141 / 1,080,000 B |
| 完整文件 | 30,429,372 B | 30,429,372 B | 31,114,532 B |
| 压缩率 | 2.271490 | 2.271490 | 2.221470 |

V1.4 把 codec 写入 96-byte 文件头；该字段使用旧 header 的 ABI padding，所以 V1.3 的零初始化 header 自然表示 Huffman，见[共享格式](../cucpsz_2d_format.hpp#L8-L29)和[V1.4 写 header](cpszg_2d_v1.4.cu#L541-L563)。因此 HF 保持文件大小与格式兼容，ANS 的 `+685,160 bytes` 正好等于两个 entropy payload 的增量。

V1.3-HF 与 V1.4-HF 的最终文件大小和逻辑字段一致，但 SHA-256 不同；同一 V1.3 在两个批次中的最终文件 SHA-256 也不同。首个差异均位于 1-based byte `15,220,489`，此前 `15,220,488 = header + entropy/tile payloads + land bitpack` bytes 完全相同，差异从 U outlier index 开始。Tile Lorenzo kernel 用 `atomicAdd(out_cn,1)` 为不同 block 的 outlier 抢占槽位并在同一槽写 index/value，见[outlier append](../cusz/detail/lproto_c.cuhip.inl#L192-L207)；跨 block 的槽位顺序不确定，随后源码按该顺序 D2H/写盘，见[outlier D2H](cpszg_2d_v1.4.cu#L1326-L1336)。index/value 配对仍正确，解码按 index scatter，因此这种排列变化不改变数量、大小或恢复值；正确性应比较解压输出和 verifier，不能要求压缩文件逐字节相同。

## 辅助解压性能

这一节只比较 codec decode，不是 V1.3/V1.4 两个独立 decoder 版本：V1.4-HF 与 V1.4-ANS 文件都由同一个通用 decoder 解码，而该 decoder 为匹配 compressor 临时应用了归档中的单行 radius patch。每次新进程先执行一次不计时的 synthetic `256×256` 内部 warm-up，再构造实际文件的 codec workspace；CUDA event 只围住 codec decode、Lorenzo inverse、outlier/zeroEB/land 恢复，边界见[decoder 主流程](../tools/decpszg_2d.cu#L828-L879)和[GPU-resident 核心](../tools/decpszg_2d.cu#L560-L677)。

初始 HF/ANS CUDA-event 均值与样本标准差为 `2.74885±0.16327 ms` 和 `2.14573±0.17166 ms`。固定 3σ 标记 HF pair 72 position 2 的 `3.753 ms`，以及 ANS pair 39/85 position 2 的 `3.182/3.164 ms`；删除这 3 个完整 pair 后保留 97 对。

| 指标 | V1.4-HF | V1.4-ANS | ANS−HF | 相对变化或比值 |
| --- | ---: | ---: | ---: | ---: |
| GPU-resident CUDA event | 2.73959 ms | 2.12586 ms | -0.61373 ms | -22.402%，HF/ANS=1.289x |
| GPU-resident wall | 2.76730 ms | 2.14885 ms | -0.61845 ms | -22.349%，HF/ANS=1.288x |
| file read | 12.28411 ms | 13.78403 ms | +1.49992 ms | +12.210% |
| alloc + H2D + init/config | 12.90365 ms | 15.95610 ms | +3.05245 ms | +23.656% |
| recovered host alloc + D2H + file write | 61.30038 ms | 61.74709 ms | +0.44671 ms | +0.729% |

CUDA-event 配对差的中位数为 `-0.5870 ms`，描述性正态近似 95% 区间为 `[-0.64660,-0.58086] ms`，ANS 赢 97/97；按顺序分层为 HF→ANS `-0.60210 ms`、ANS→HF `-0.62512 ms`，方向和幅度稳定。源码上可确认的路径差异是 HF 运行两次 Huffman decode，而 ANS manager 解压四个 byte streams 后用一个 merge kernel 恢复两个 u16 数组，见[HF decode](../gpu_huffman_bridge.cu#L275-L299)和[ANS decode/merge](../gpu_ans_bridge.cu#L635-L664)；两者之后共享相同 Lorenzo 与 special restore。测量表明这些 codec 操作与共同后端的组合在本轮由 ANS 更快，但本轮没有进一步拆分计时或动态 profiling，不能把 `1.289x` 归因到其中某一个 kernel。

但 file read 与 workspace prepare 都在 CUDA event 外；ANS 文件更大，prepare 源码也包含额外 manager/config，本轮这两项均测得更高。共同 pair 的 `file read + prepare + resident wall` 分段和为 HF `27.955 ms`、ANS `31.889 ms`；再加 host output 分段后为 `89.255/93.636 ms`，ANS 分别高 `14.1%/4.9%`。这些是多个日志区间之和而不是单个入口到出口 timer，还排除了进程加载/参数解析、每进程约 `0.279/0.337 s` 的 synthetic warm-up，以及打印结束后的 workspace 析构/释放；它们只证明在已记录分段内 1.289x 核心节省已被其他开销抵消，不构成当前 CLI 端到端加速的证据，也不足以严格断言完整 CLI wall time 哪一侧更快。

## 当前通用解码器的 radius 正确性缺陷

V1.3 与 V1.4 compressor 都定义 `RADIUS=512` 并传给 U/V Lorenzo compression，见[V1.3 常量](../V1.3/cpszg_2d_v1.3.cu#L26)、[V1.4 常量](cpszg_2d_v1.4.cu#L24-L28)和[V1.4 调用](cpszg_2d_v1.4.cu#L1119-L1137)；ANS zigzag 也使用 512，见[ANS 常量](../gpu_ans_bridge.cu#L24-L30)。V1.3 专用 decoder 同样使用 512，见[专用 decoder](../V1.3/decpszg_2d_v1.3.cu#L22-L25)。

但 V1.4 依赖的通用 decoder 写死 `kRadius=4096`，见[常量](../tools/decpszg_2d.cu#L20-L23)，并把它传给 U/V tile inverse，见[U inverse](../tools/decpszg_2d.cu#L588-L611)和[V inverse](../tools/decpszg_2d.cu#L617-L639)。压缩核写入 `candidate=delta+radius`，见[forward Lorenzo](../cusz/detail/lproto_c.cuhip.inl#L196-L207)；inverse 计算 `outlier + eq - radius` 后做二维 prefix sum，见[inverse Lorenzo](../cusz/detail/lproto_x.cuhip.inl#L142-L181)。因此普通残差先产生 `512-4096=-3584` 的固定偏移，并在 tile 内累积为 `-3584×(x+1)×(y+1)×2EB_tile`，右下角最大系数为 `-1,835,008×EB_tile`，与本轮巨大误差直接吻合。

stock decoder 对 V1.3-HF、V1.4-HF 和 V1.4-ANS 得到完全相同但错误的结果：

| decoder | orig/decomp CP | matched / FP / FN / type mismatch | U normalized / max abs | V normalized / max abs | CP 结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| stock `kRadius=4096`，三种文件 | 20,929 / 45,663 | 20,929 / 24,734 / 0 / 0 | 5,312.5438 / 1,835,008.1167 | 1,295.0766 / 458,752.1810 | FAIL |
| diagnostic `kRadius=512`，三种文件 | 20,929 / 20,929 | 20,929 / 0 / 0 / 0 | 2.8659946e-03 / 0.9899445 | 7.0572814e-04 / 0.2499886 | PASS |

三种文件经诊断 decoder 得到的 U SHA-256 均为 `d018d1581dc2d3a1b0b2268e02345309183b2e3f90070e5cf94b82e4df960409`，V 均为 `b0a082b1cfc30faaee584c2ef30732ed613af4b074ff61bdabd2d6ad93a93149`。在本轮 Ocean 文件上，三路诊断恢复逐字节一致、critical-point verifier 均 PASS，表明本轮 codec 切换没有改变恢复结果；作为另一个全局值域归一化误差指标，`max absolute error / original range` 为 U `2.8659946e-3`、V `7.0572814e-4`，该指标与 compressor 参数 `max_relative_eb` 的局部误差定义不同，不作直接阈值比较。同时 stock 三路错误输出也彼此相等，说明“跨 codec 输出相等”不能替代对原始数据的 verifier。

本轮没有把 512 改动留在生产源码：诊断 binary 构建后已恢复 `kRadius=4096`，当前 decoder 源码 SHA-256 为 `8ad7b7d27ccad94f3e54c44bf6c68431ac3d3493cb7bac6f64f46b4ad2b23464`。简单把通用 decoder 永久改为 512 只能支持当前文件，可能破坏旧 4096 文件；而 96-byte header 目前记录 codec、维度、EB、payload 长度、Lorenzo variant/tile，却不记录 radius，见[header](../cucpsz_2d_format.hpp#L13-L29)。稳健修复应让 compressor 写入 format version/radius，并让 decoder 按 header 或显式兼容参数选择，而不是继续依赖两处独立硬编码。

## 限制

- 只测 Ocean 一组输入、RTX 3080 和一套 nvCOMP/CUDA 版本；ANS 对 byte 分布、chunk size、架构和库版本敏感，不能外推到所有数据集或 GPU。
- GPU clocks 未锁定，且观察到 derive 长尾；报告遵守预先固定的一次性 3σ 规则，并同时保留原始、共同 pair、中位数、胜场与顺序分层。正态近似区间是描述性工具，不是对重尾分布的正式显著性证明。
- 两个 compression 批次固定先 HF 控制、后 ANS，批次结束时显存时钟分别为 9501/9251 MHz；每个批次内部交替顺序足以支持各自方向，但精确倍数仍受当时状态影响。
- `COMPRESS_TIME total` 是多个 CUDA-event 的和，不含完整 allocation、CPU、D2H 和 I/O；codec E2E 也不含外层 stream 与 tile copy。本文没有把它们包装成应用端到端吞吐率。
- 辅助 decode 使用单行 radius patch，衡量的是统一正确 decoder 下的 codec 核心差异，不是 stock HEAD 的正确结果；当前 HEAD 的实际 round-trip 结论仍是 verifier FAIL。
- 本轮只保留静态 `cuobjdump` resources，没有对当前 16×16/radius-512 binary 采集动态 NCU，因此没有把旧报告的 occupancy/DRAM 数字用于瓶颈归因。

## 最终结论

- 默认 V1.4-HF 与 V1.3-HF 的活动前端/Huffman 路径相同；98 个共同 pair 的总差为 `-0.05564 ms`、区间跨 0，中位数与胜场反向，结论是噪声内持平。
- 显式 V1.4-ANS 的打印 `total` 为 V1.3-HF 的 `2.694x`，codec kernel 为 `8.613x`，codec helper E2E 为 `6.256x`；97/97 个保留 pair 都是 HF 更快，当前 one-shot ANS 没有压缩端性能收益。
- ANS 文件大 `2.2516%`，压缩率相对低 `2.2021%`；差额只在 entropy payload，前端 special/tile 数量和诊断恢复结果一致。
- 在 radius 一致的诊断 decoder 中，ANS 的 GPU-resident 解压核心延迟降低 `22.402%`、加速 `1.289x`，但含 read/prepare 的日志分段和反而更慢，不能称为 CLI 端到端解压加速。
- 当前通用 decoder 的 4096 与 compressor 的 512 不匹配，三种文件原样 round-trip 均 FAIL；应优先把 radius/version 纳入文件协议或兼容参数，再讨论在同一进程的多次压缩间接入并复用 persistent ANS workspace，以摊销 one-shot setup/allocation 开销。
