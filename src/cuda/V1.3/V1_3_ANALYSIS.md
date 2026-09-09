# V1.3 相对 V1.2 的性能与源码分析

测试时间：2026-09-08 UTC。

## 结论

按照 V1.2–V1.1 报告的测试方式，V1.2 和 V1.3 各预热 5 次、正式运行 100 次，奇偶 pair 交换运行顺序，并直接比较两个程序各自打印的 `COMPRESS_TIME (GPU kernels only)`。旧版 V1.3 文档只有一次预热和 5 次运行，而且数据来自旧的 `32×32` tile、`RADIUS=4096` 配置；当前配置已经是 `16×16` tile、`RADIUS=512`，因此本报告全部重新构建和测量，不沿用旧数据或旧 profiling 数字。

按预先规定的单次 3σ 规则删除长尾运行后，原样 HEAD 的 V1.2 平均 `total` 为 `4.20581 ms`，V1.3 为 `4.45669 ms`：

```text
V1.3 平均增加时间 = 4.45669 - 4.20581 = 0.25088 ms
V1.3 耗时增加     = 0.25088 / 4.20581 = 5.965%
V1.3 相对速度     = 4.20581 / 4.45669 = 0.94371x
```

删除任一版本含异常样本的 pair 后保留 98 个完整配对，原样 V1.3 在 35/98 个配对中更快，V1.2 在 63/98 个配对中更快。这个结果不能解释为 V1.3 的融合优化失败：V1.3 真正改写的 special-processing 子流水线从 `0.92484 ms` 降到 `0.57046 ms`，节省 `0.35437 ms`、加速 `1.621x`；总时间差主要来自两版相同的 derive kernel 在 V1.3 中平均多耗时 `0.59440 ms`，而当前 V1.2 在 derive 计时前额外执行一个不计时的 34,560,000-byte GPU `cudaMemsetAsync` warm-up，V1.3 没有同等 pre-derive GPU 活动。

为检查这一解释，本报告另做了一个不作为生产版本结果的辅助 A/B：只给 V1.3 加入与 V1.2 完全相同的计时外 pre-derive warm-up，其余源码和测试方法不变。同一辅助批次内，warm V1.3 平均 `total` 为 `3.98865 ms`，V1.2 为 `4.26789 ms`；前者比后者耗时低 `6.543%`，即 `V1.2/warm V1.3=1.070x`。保留 96 个 pair 后 V1.3 赢 74 次、V1.2 赢 21 次、1 次持平。配对 derive 差异从原样测试的 `+0.59289 ms` 降为 `+0.08485 ms`，后者的描述性近似 95% 区间包含 0，而 special 子流水线的配对收益稳定保持在约 `-0.356 ms`。

因此最准确的总结是：**原样 HEAD 的程序打印 kernel subtotal 中，V1.3 耗时比 V1.2 高 5.97%；在同批对称 warm-up 比较中，V1.3 比 V1.2 耗时低 6.543%，即加速 1.070x。V1.3 真正改写的 special 子流水线在两组实验中都稳定快约 1.63x。** 由于 V1.2 还把 CPU land 全扫和 land bitpack H2D 隐藏在 `total` 之外，而 V1.3 把 land mask 工作计入融合 kernel，这些数字不是端到端应用延迟。

## 测试条件与方法

- Git HEAD：`26b29101fde14f2ad83452c801e5a126a3165a2f`；原样批次开始和结束时 tracked worktree 均无改动。
- GPU：NVIDIA GeForce RTX 3080，Compute Capability 8.6，驱动 610.88；原样批次前后采样均为 P0、SM 1710 MHz、显存 9501 MHz，温度从 34°C 升到 40°C，未固定 clocks。
- CUDA：12.6.85；CMake 3.28.3；构建为 Release、仅 `sm_86`。
- 输入：`uf.dat`、`vf.dat`，float32，`2400 × 3600`，U/V 各 8,640,000 个值，总原始大小 69,120,000 bytes。
- 参数：`max_relative_eb=0.1`、`RADIUS=512`、`16×16` Lorenzo tile。
- V1.2/V1.3 从当前源码在同一个全新隔离 build tree 中构建，并链接同一份 `factz_optimized_huffman` 和 Lorenzo library；正式测试直接调用两个 compressor executable，不使用会额外运行 decoder 的 V1.3 `make run`。
- 每版先预热 5 次，随后正式运行 100 次；预热不计入结果。奇数 pair 使用 V1.2→V1.3，偶数 pair 使用 V1.3→V1.2，每版位于 position 1/2 各 50 次。
- 每次运行都是一个新进程，设置 `CUDA_VISIBLE_DEVICES=0` 和 `CUDA_MODULE_LOADING=EAGER`，两个版本使用独立 work/output 目录。
- 先保留全部 100 次原始输出，再分别计算 V1.2、V1.3 初始 `total` 的算术平均值与样本标准差。固定异常值规则为 `|total - 初始平均值| > 3 × 初始样本标准差`；只检查 `total`，不按单个阶段挑选样本，也不迭代删除。
- 阶段主表删除对应版本自己的异常运行；配对统计删除任一版本含异常运行的整个 pair。主表使用过滤后程序输出的算术平均值，并同时保留未过滤结果、中位数、样本标准差、位置拆分和配对差值。
- V1.2 的逻辑 special 子流水线定义为 `land_data + eb_zero + uniform_eb`；V1.3 定义为 `special_cls + word_scan + zero_pack`。这两个合计完成相同的 land 替换、zero-EB 分类与稳定打包、tile minimum 工作，单个子阶段不能直接一一对应。
- 原样批次运行于 `2026-09-08T17:49:35Z` 至 `17:50:59Z`；测试期间七个关键源码文件的 SHA-256 前后完全一致。

V1.2 主文件 SHA-256 为 `141d22e4e301d6ee5b2439af463e1f7988b1e3b0387f836672d0241a55c5eac5`，V1.3 主文件为 `d6005d906f780e6e85aa4348e6bb15a68b8c7725750f0c99681703f40d360008`，V1.3 fused helper 为 `fb3f47191b5fffc4f14f28e71c58b8650374cd6968bf8a77abba4a800a0a0f34`，共享 Huffman bridge 为 `c6117607bf29e167736d391eec3db1e6e5c8eacc79d898c94d96c8d70815d9ad`。正式运行的 V1.2/V1.3 二进制 SHA-256 分别为 `4d15e3679a3534eaf5e273ef8471c1965e16a8650748d0e2ae17fde04ca353ff` 和 `528c5b49f66eaa98e198edd3059a4bdcf9dbc00d4400cf9be3fa9cebe1b63888`。

原样 HEAD 批次已保存在仓库内归档目录中；[归档说明与一键重跑脚本](benchmark_v12_v13_100runs_20260908/README.md)包含精确的 CMake configure/build 参数，以下原始文本证据不会依赖被 `.gitignore` 排除的 build tree：

- [执行时测试脚本](benchmark_v12_v13_100runs_20260908/primary/run_100_executed.sh)
- [分析脚本](benchmark_v12_v13_100runs_20260908/primary/analyze.py)
- [运行顺序](benchmark_v12_v13_100runs_20260908/primary/schedule.csv)
- [原始 200 次结果](benchmark_v12_v13_100runs_20260908/primary/measured_results.csv)
- [过滤后结果](benchmark_v12_v13_100runs_20260908/primary/measured_results_filtered.csv)
- [异常值及阈值](benchmark_v12_v13_100runs_20260908/primary/outliers.csv)
- [过滤后统计量](benchmark_v12_v13_100runs_20260908/primary/averages_filtered.csv)
- [过滤后版本差值](benchmark_v12_v13_100runs_20260908/primary/comparison_filtered.csv)
- [过滤后配对结果](benchmark_v12_v13_100runs_20260908/primary/paired_summary_filtered.csv)
- [过滤后逐阶段配对结果](benchmark_v12_v13_100runs_20260908/primary/paired_metrics_filtered.csv)
- [执行顺序分层配对结果](benchmark_v12_v13_100runs_20260908/primary/order_paired_summary_filtered.csv)
- [输出不变量校验](benchmark_v12_v13_100runs_20260908/primary/invariants.csv)
- [环境与构建记录](benchmark_v12_v13_100runs_20260908/primary/environment_before.txt)
- [源码 hash](benchmark_v12_v13_100runs_20260908/primary/source_hashes_before.txt)
- [输入 hash](benchmark_v12_v13_100runs_20260908/primary/input_hashes.txt)
- [正式二进制 hash](benchmark_v12_v13_100runs_20260908/primary/binary_hashes.txt)
- [静态 kernel resource usage 及来源](benchmark_v12_v13_100runs_20260908/primary/resource_usage_provenance.txt)
- [V1.2 静态 kernel resource usage](benchmark_v12_v13_100runs_20260908/primary/v12_resource_usage.txt)
- [V1.3 静态 kernel resource usage](benchmark_v12_v13_100runs_20260908/primary/v13_resource_usage.txt)
- [完整日志](benchmark_v12_v13_100runs_20260908/primary/logs/)

V1.2/V1.3 各 100 份正式日志均包含一组完整计时，没有 CUDA 错误或运行失败；全部 200 次的特殊值数量、四个压缩 payload 长度、文件大小和压缩率完全一致。

## 计时边界

两版打印的 `total` 都是源码手工相加的若干 CUDA-event/kernel 时间，而不是从 compressor 入口到出口的墙钟时间。V1.2 的定义见[总时间汇总](../V1.2/cpszg_2d_v1.2.cu#L1066-L1078)，V1.3 的定义见[总时间汇总](cpszg_2d_v1.3.cu#L1061-L1078)。

这个口径有两个会直接影响结论的不对称点：

1. V1.2 在 derive event 前分配并清零一个 `4n=34,560,000-byte` warm-up buffer，清零时间不计入 `derive_eb` 或 `total`；V1.3 原样源码没有该 warm-up。[V1.2 allocation](../V1.2/cpszg_2d_v1.2.cu#L782-L802)，[V1.2 warm-up](../V1.2/cpszg_2d_v1.2.cu#L846-L857)，[V1.3 derive](cpszg_2d_v1.3.cu#L812-L821)。
2. V1.2 在任何 GPU `total` 计时之外由 CPU 全扫 U/V、生成 land bitpack 并 H2D；V1.3 删除该 host pass，把 land bitmask 生成和 land count 纳入计时内的 `special_cls/word_scan`。[V1.2 CPU land pass](../V1.2/cpszg_2d_v1.2.cu#L825-L843)，[V1.3 fused call](cpszg_2d_v1.3.cu#L829-L880)。

两版还有共同未计入 `total` 的工作，例如部分 `cudaMemset`、allocation、count D2H、Huffman 的 CPU codebook/copy 以及输出 D2H/I/O。V1.3 新打印的 `huffman-E2E` 只是辅助观察项，并明确排除在 `total` 外；不能拿它与 V1.2 的 kernel-only `huffman` 比较。因此本报告的主表只回答“程序当前打印的 GPU kernel subtotal 如何变化”，不据此声称任何端到端压缩器加速比。

## 原样 HEAD 的异常值判定

初始 100 次的 `total` 分布与 3σ 阈值如下：

| 版本 | 初始平均（ms） | 初始样本标准差（ms） | 允许范围（ms） |
| ---- | -------------: | -------------------: | -------------: |
| V1.2 | 4.22511 | 0.46036 | 2.84403–5.60619 |
| V1.3 | 4.62095 | 1.75966 | -0.65802–9.89992 |

共有 2 次运行超出对应版本的固定 3σ 范围：

| 版本 | pair | position | `total`（ms） | 主要波动阶段 |
| ---- | ---: | -------: | --------------: | ------------ |
| V1.2 | 62 | 2 | 6.136 | derive 4.017 ms |
| V1.3 | 36 | 1 | 20.883 | derive 19.157 ms |

因此阶段平均值使用 V1.2/V1.3 各 99 次保留样本。配对结果删除 pair 36、62，保留 98 个完整配对。未过滤时两版平均 `total` 为 `4.22511/4.62095 ms`，V1.3 高 `9.369%`；过滤后为 `4.20581/4.45669 ms`，V1.3 高 `5.965%`。

## 原样 HEAD 的过滤后性能

差值定义为 `V1.3 - V1.2`。负数表示 V1.3 更快，正数表示 V1.3 更慢；时间加速比定义为 `V1.2 / V1.3`。

| 逻辑阶段 | V1.2 平均（ms） | V1.3 平均（ms） | V1.3−V1.2（ms） | V1.3 耗时变化 | V1.2/V1.3 |
| -------- | ---------------: | ---------------: | -----------------: | --------------: | ----------: |
| derive_eb | 2.06488 | 2.65928 | **+0.59440** | **+28.786%** | 0.776x |
| special pipeline | 0.92484 | 0.57046 | **-0.35437** | **-38.317%** | **1.621x** |
| row_eb fallback | 0.00000 | 0.00000 | 0.00000 | — | — |
| Lorenzo | 0.26278 | 0.26303 | +0.00025 | +0.096% | 0.999x |
| Huffman kernels | 0.95315 | 0.96341 | +0.01026 | +1.077% | 0.989x |
| **total** | **4.20581** | **4.45669** | **+0.25088** | **+5.965%** | **0.944x** |

V1.2 的 special pipeline 细分平均值为 land `0.12351 ms`、zero-EB `0.67826 ms`、tile reduction `0.12307 ms`；V1.3 为 fused classification `0.31954 ms`、word count/scan `0.15443 ms`、paired zero pack `0.09649 ms`。这些子项的边界不同，只应比较两边的合计。

程序打印的平均吞吐率由 V1.2 的 `15.44384 GiB/s` 降到 V1.3 的 `14.65677 GiB/s`，减少 `0.78707 GiB/s`、下降 `5.096%`。各阶段平均差值之和为 `+0.25055 ms`，与 `total` 的实测差值 `+0.25088 ms` 相差约 `0.00033 ms`，来自每次日志只打印三位小数及不同字段分别求平均。

把两版算法相同、但计时前状态不同的 `derive_eb` 从 subtotal 中扣除后，原样 V1.2/V1.3 的其余打印阶段合计分别为 `2.14093/1.79740 ms`，V1.3 快 `16.046%`、加速 `1.191x`。这不是一个新的端到端指标；这个算术分解只说明 derive 阶段差异足以翻转 subtotal 方向，首阶段状态是该差异的解释则依赖后述辅助 A/B。

## 原样 HEAD 的样本分布与配对结果

| 版本 | 平均（ms） | 中位数（ms） | 样本标准差（ms） | 范围（ms） |
| ---- | ---------: | -----------: | ---------------: | ---------: |
| V1.2 | 4.20581 | 4.07700 | 0.42007 | 3.480–5.452 |
| V1.3 | 4.45669 | 4.25900 | 0.63421 | 3.725–8.657 |

98 个保留配对的 `V1.3 - V1.2` 平均值为 `+0.25061 ms`，中位数为 `+0.19350 ms`，V1.2/V1.3 胜场为 63/35。配对差值的样本标准差为 `0.78327 ms`，按 `mean ± 1.96×SE` 计算的描述性近似 95% 区间为 `[+0.09553,+0.40569] ms`。

按执行顺序分层的配对差值方向一致，因此固定先后顺序不足以解释版本方向：

| 顺序 | 保留 pair | `V1.3−V1.2` 平均（ms） | 中位数（ms） |
| ---- | --------: | ---------------------------: | -----------: |
| V1.2→V1.3 | 50 | +0.28358 | +0.18050 |
| V1.3→V1.2 | 48 | +0.21627 | +0.19350 |

## 对称 warm-up 辅助 A/B

辅助 A/B 只在 V1.3 derive event 前加入与 V1.2 相同的 `cudaMalloc(4n)` 和 `cudaMemsetAsync(4n)`，其余源码、编译参数、运行顺序、5 次预热、100 次正式运行和 3σ 规则不变。该变体不属于原样 HEAD，不应把它的数字写成当前 V1.3 executable 的直接表现；补丁、compile-time source hash 和二进制 hash 均单独留存。

辅助批次按固定规则删除 V1.2 的 1 个异常运行和 V1.3 的 3 个异常运行，阶段均值分别保留 99/97 个样本，配对统计删除对应 4 个 pair 后保留 96 对。结果如下：

| 逻辑阶段 | V1.2 平均（ms） | warm V1.3 平均（ms） | V1.3−V1.2（ms） | V1.3 耗时变化 | 加速比 |
| -------- | ---------------: | --------------------: | -----------------: | --------------: | -----: |
| derive_eb | 2.12509 | 2.22318 | +0.09808 | +4.616% | 0.956x |
| special pipeline | 0.91616 | 0.55713 | **-0.35903** | **-39.188%** | **1.644x** |
| Lorenzo | 0.26218 | 0.26055 | -0.00164 | -0.624% | 1.006x |
| Huffman kernels | 0.96453 | 0.94738 | -0.01714 | -1.777% | 1.018x |
| **total** | **4.26789** | **3.98865** | **-0.27924** | **-6.543%** | **1.070x** |

独立过滤均值会因两版删除数量不同而弱化配对关系，控制比较更适合看完整 pair。下表给出两个批次在各自保留 pair 上的差值及 `mean ± 1.96×SE` 描述性区间：

| 指标 | 原样 HEAD 配对差值（ms） | 对称 warm-up 配对差值（ms） |
| ---- | -------------------------: | ---------------------------: |
| derive_eb | +0.59289 `[+0.44555,+0.74023]` | +0.08485 `[-0.08162,+0.25132]` |
| special pipeline | -0.35351 `[-0.37934,-0.32768]` | -0.35597 `[-0.37883,-0.33310]` |
| total | +0.25061 `[+0.09553,+0.40569]` | -0.28978 `[-0.45571,-0.12385]` |

补齐 warm-up 后 derive 的描述性配对区间包含 0，special 收益几乎不变，总时间方向随之翻转；尽管两个批次先后独立运行，这个 A/B 仍强烈支持“原样总时间差主要来自不对称 pre-derive GPU 活动，而融合源码本身有效”的解释。

辅助批次文件位于：

- [辅助批次一键重跑脚本](benchmark_v12_v13_100runs_20260908/reproduce_symmetric_warmup_control.sh)
- [控制改动](benchmark_v12_v13_100runs_20260908/symmetric_warmup_control/control_patch.diff)
- [控制构建来源和 hash](benchmark_v12_v13_100runs_20260908/symmetric_warmup_control/control_provenance.txt)
- [执行时测试脚本](benchmark_v12_v13_100runs_20260908/symmetric_warmup_control/run_100_executed.sh)
- [原始结果](benchmark_v12_v13_100runs_20260908/symmetric_warmup_control/measured_results.csv)
- [过滤后统计量](benchmark_v12_v13_100runs_20260908/symmetric_warmup_control/averages_filtered.csv)
- [过滤后配对阶段结果](benchmark_v12_v13_100runs_20260908/symmetric_warmup_control/paired_metrics_filtered.csv)
- [异常值及阈值](benchmark_v12_v13_100runs_20260908/symmetric_warmup_control/outliers.csv)
- [完整日志](benchmark_v12_v13_100runs_20260908/symmetric_warmup_control/logs/)

## 各阶段性能差异与源码原因

### 1. derive_eb：算法未变，原样差异主要对应不对称首阶段状态

V1.2 和 V1.3 的活动 `derive_eb_offline_v2` 实现相同，输入、输出、grid/block 和调用参数也相同；`cuobjdump --dump-resource-usage` 显示两个 `sm_86` 实例均使用 33 registers/thread 和 10,560 bytes shared memory。V1.3 没有在这里引入新 derive 算法，因此原样测试的 `+28.786%` 不能归因于 V1.3 的计算逻辑。

真正的源码差异位于 event 之前。V1.2 分配一个 `num_elements*sizeof(T)` buffer 并在 event start 前清零：[V1.2 warm-up allocation](../V1.2/cpszg_2d_v1.2.cu#L782-L802)、[V1.2 event boundary](../V1.2/cpszg_2d_v1.2.cu#L846-L857)。这 34.56 MB 的额外 GPU 活动可能改善首个计算 kernel 的即时功耗/时钟状态，但具体微架构机制没有用当前配置做动态 profiling，它自身也不进入打印时间。V1.3 在 H2D 后直接记录 derive start event：[V1.3 event boundary](cpszg_2d_v1.3.cu#L809-L821)。对称 warm-up A/B 将配对 derive 差值从 `+0.59289 ms` 降至 `+0.08485 ms`，且后者的描述性近似区间包含 0；这强烈支持不对称 pre-derive GPU 活动是原样差值的主要来源，但不把简单正态近似当作正式显著性检验。

V1.2 的 `warmup_buf` 还没有进入 `release_compression_workspace`，同一进程重复调用压缩 API 时会每次泄漏 `4n` 显存：[V1.2 release lambda](../V1.2/cpszg_2d_v1.2.cu#L804-L823)。本报告每次运行都是只压缩一次的新进程，因此泄漏不跨样本累积，但它是当前 V1.2 的资源问题；V1.3 原样源码未分配该 buffer，因此不存在此泄漏。

### 2. special classification 与 tile minimum：五个 full-field 等价 pass 收缩为两个

V1.2 默认路径依次执行独立 land GPU pass、zero classification、U compact、V compact 和 tile reduction，另有两个长度为 `n` 的 scan：[V1.2 land](../V1.2/cpszg_2d_v1.2.cu#L865-L888)、[V1.2 zero/scan/compact](../V1.2/cpszg_2d_v1.2.cu#L890-L926)、[V1.2 tile reduction](../V1.2/cpszg_2d_v1.2.cu#L928-L943)。

V1.3 的 `kernel_classify_specials_and_tile_eb` 让一个 block 负责一个 Lorenzo tile，在同一次读取 U/V 和两个 EB-ID 的 tile sweep 中完成 land 检测与替换、zero-EB 分类与替换、land/U-zero/V-zero 三个 mask、U/V tile minimum：[融合 kernel](fused_ebzero_kernel.cuh#L24-L127)、[调用](cpszg_2d_v1.3.cu#L829-L853)。tile minimum 使用线程寄存器局部最小值、warp shuffle、每分量 8 个 shared warp minima 和一次 block 同步；V1.2 的独立 kernel 必须在前面 pass 完成后重新读取完整 U/V EB-ID 数组：[V1.2 tile kernel](../V1.2/tile_uniform_eb.cuh#L9-L52)。

每个 warp 用三次 `__ballot_sync` 把 32 个逐点判断合成三个 32-bit mask，再由 lane 0 写入线性 bitmask；辅助函数处理行首未对齐、跨 word 和相邻 tile 共享 word 的情况：[ballot](fused_ebzero_kernel.cuh#L86-L94)、[跨 word atomic OR](fused_ebzero_kernel.cuh#L8-L22)。相比 V1.2 对每个 zero 点执行 `atomicOr` 和全局计数器 `atomicAdd`，[V1.2 zero atomics](../V1.2/fused_ebzero_kernel.cuh#L24-L38)，V1.3 把 mask 写入争用从逐点降低到每个 tile-row ballot，并完全删除逐 zero 全局 count atomic。

### 3. word scan：逻辑长度缩小 32x

V1.2 的 zero kernel 为 U/V 各生成一个长度为 `n` 的 `uint32_t` flag 数组，随后各做一次长度为 `n` 的 `exclusive_scan`。V1.3 先对 bitmask 的每个 32-bit word 使用 `__popc` 生成 word count，再只扫描两个长度为 `ceil(n/32)` 的 offset 数组，最后由末 word 恢复精确总数：[word count](fused_ebzero_kernel.cuh#L129-L176)、[scan 调用](cpszg_2d_v1.3.cu#L855-L880)。

对本轮 `n=8,640,000`，`ceil(n/32)=270,000`。V1.2 两个 scan 数组共 69,120,000 bytes，按每元素至少一读一写计算的最低流量为 138,240,000 bytes；V1.3 两个数组共 2,160,000 bytes，最低流量为 4,320,000 bytes。实际并行 scan 有额外内部 pass，但逻辑元素数和这部分最低流量均缩小 32x。

### 4. zero-value compaction：paired word kernel 保持稳定顺序

V1.2 为 U/V 分别启动一个 `n`-thread compact kernel，并为每个分量预先分配 `n*sizeof(float)` 的最大容量 buffer：[V1.2 allocations](../V1.2/cpszg_2d_v1.2.cu#L792-L797)、[V1.2 compact calls](../V1.2/cpszg_2d_v1.2.cu#L912-L917)。V1.3 得到 count 后只按实际 `123,344/123,345` 个值分配空间，再由一个 paired kernel 让一个 warp 负责一个 mask word：[按实际 count 分配](cpszg_2d_v1.3.cu#L887-L915)。

V1.3 使用 `word exclusive offset + popc(mask & lower_bits)` 计算每个置位 lane 的稳定 rank，U/V 在同一个 kernel 中写出但仍保持 decompressor 需要的 row-major 顺序：[paired compact](fused_ebzero_kernel.cuh#L179-L212)。因此这项改动同时减少 kernel/pass 数、避免扫描非特殊点对应的大型 offset 数组，并显著缩小工作区。

### 5. 为什么融合阶段只有约 1.63x，而不是理论 32x

32x 只描述 scan 的逻辑长度变化，不代表整个 special pipeline 的加速比。当前全局 tile 实际是 16：[tile 配置](../lorenzo_tile_dim.h#L8-L12)，但 V1.3 classification 固定使用 `32×8` block。每个 warp 在逐点主体中只有 lane 0–15 有效，并循环处理两行，[线程映射](fused_ebzero_kernel.cuh#L44-L61)，因此该部分活跃 lane 利用率约为 50%。

融合 kernel 还会对每个有效点无条件写回两个 EB ID，即使值没有改变，并增加 land/zero 分支、三次 ballot、mask atomic 和更长的寄存器 live range：[分类与写回](fused_ebzero_kernel.cuh#L63-L97)。静态资源信息显示 V1.3 classification 使用 34 registers/thread、64 bytes shared memory，而 V1.2 的 zero 和 tile kernel 各使用约 20 registers/thread。较低的全局内存流量和 pass 数仍占优势；lane 浪费、额外控制逻辑和寄存器压力是可能限制实际收益的因素，但当前没有逐项消融或动态 profiling 来量化各自贡献，所以不能从 32x 的 scan 缩减直接推导整个子流水线的加速比。

### 6. Lorenzo 与 Huffman：源码路径未变，实测基本持平

两版都把相同的 compact tile EB 传给同一个 Tile-EB Lorenzo wrapper，调用分别见[V1.2 Lorenzo](../V1.2/cpszg_2d_v1.2.cu#L967-L976)和[V1.3 Lorenzo](cpszg_2d_v1.3.cu#L953-L972)。原样平均仅差 `+0.00025 ms`，对称 warm-up 批次仅差 `-0.00164 ms`，没有可归因于 V1.3 的算法变化。

两版 compressor 也链接并调用同一份 `factz_optimized_huffman`：[V1.2 CMake](../V1.2/CMakeLists.txt#L10-L17)、[V1.3 CMake](CMakeLists.txt#L18-L25)。原样 Huffman kernel 平均差 `+0.01026 ms`，对称 warm-up 批次差 `-0.01714 ms`；两组方向相反且量级很小，应解释为运行波动。V1.3 只是新增 host chrono 的 `huffman-E2E` 输出，没有改变 `hf_kernel_ms` 或 `total` 的算法定义：[V1.3 Huffman 观察项](cpszg_2d_v1.3.cu#L984-L996)。

## GPU 工作区变化

只计算两版特有的 special/warm-up device allocation，不计 host vector，也不重复计入两版共有的 GPU 输入、量化、outlier、tile payload 和 Huffman buffer。对本轮 `n=8,640,000` 和实际 zero-EB 数量：

| 工作区组成 | V1.2 | V1.3 |
| ---------- | ---: | ---: |
| 两个 zero flag/word-offset 数组 | `2 × 4n = 69,120,000 B` | `2 × 4ceil(n/32) = 2,160,000 B` |
| 两个 zero exact-value buffer | `2 × 4n = 69,120,000 B` | `(123,344+123,345) × 4 = 986,756 B` |
| U/V zero masks | `2,160,000 B` | `2,160,000 B` |
| land bitmask | `1,080,000 B` | `1,080,000 B` |
| counters | `8 B` | `12 B` |
| 测试用 warm-up buffer | `34,560,000 B` | `0 B` |
| **合计** | **176,040,008 B** | **6,386,768 B** |

V1.3 原样源码净减少 `169,653,240 bytes = 161.79 MiB` 的版本特有工作区。即使排除 V1.2 人为测试用的 warm-up buffer，算法数据结构本身仍净减少 `135,093,240 bytes = 128.83 MiB`。这个空间收益来自 word-level offset 和按实际 count 分配，而不是通过删除文件所需的 zero exact values 或 bitmask 获得。

## 输出与正确性

200 次原样正式输出中的关键逻辑量完全稳定且两版相同：

| 指标 | V1.2 | V1.3 |
| ---- | ---: | ---: |
| U outlier / zero-EB | 719,663 / 123,344 | 719,663 / 123,344 |
| V outlier / zero-EB | 788,103 / 123,345 | 788,103 / 123,345 |
| U/V Huffman payload | 6,995,192 / 7,077,700 bytes | 6,995,192 / 7,077,700 bytes |
| U/V Tile-EB payload | 33,750 / 33,750 bytes | 33,750 / 33,750 bytes |
| land count / bitpack | 2,834,141 / 1,080,000 bytes | 2,834,141 / 1,080,000 bytes |
| 完整文件 | 30,429,372 bytes | 30,429,372 bytes |
| 实际压缩率 | 2.271490 | 2.271490 |

V1.3 的融合 kernel 按 `land replacement → zero classification/replacement → tile minimum` 的顺序处理每个点，[顺序](fused_ebzero_kernel.cuh#L69-L83)，与 V1.2 三个独立阶段的语义一致；ballot mask 的 atomic OR 是可交换的，word offset 加 lower-bit popcount 保证 zero exact values 的稳定顺序。因此融合不会放宽 EB 或改变文件格式。

用当前 V1.3 自带的独立 Huffman decoder 分别解码两版最后一个压缩文件后，V1.2 和 V1.3 的 U 输出逐字节相同，V 输出也逐字节相同。公共 verifier 对两版都得到：原始/恢复 critical points 均为 20,929，matched=20,929，FP=0，FN=0，type mismatch=0，因此 verifier 的 critical-point 判定为 PASS；作为另一个全局值域归一化误差指标，`max absolute error / original range` 为 U `2.8659945552e-03`、V `7.0572813508e-04`，该指标与 compressor 参数 `max_relative_eb` 的局部误差定义不同，不作直接阈值比较。日志、执行命令及输入/输出/decoder/verifier hash 见[正确性归档](benchmark_v12_v13_100runs_20260908/primary/correctness/)。

V1.3 还将 `zero_eb_U_count/V_count` 显式初始化为 0，[V1.3 initialization](cpszg_2d_v1.3.cu#L741-L746)；V1.2 对应局部变量未初始化，[V1.2 declaration](../V1.2/cpszg_2d_v1.2.cu#L756-L761)。默认 `deal_with_ebzero=true` 时两版都会从 device count 覆盖它们，因此不影响本轮结果；关闭该选项时 V1.3 避免了 V1.2 的未定义值问题。

## 限制

- GPU clocks 没有锁定，且两个批次都观察到少量 derive 长尾；本报告严格沿用 V1.2 的一次性 3σ 规则，没有根据结果追加迭代删除。配对、顺序分层、中位数和完整原始日志同时给出，便于判断波动。
- 对称 warm-up 批次是辅助控制，不是原样 HEAD；它强烈支持首阶段状态会影响当前打印 subtotal，但两个批次先后独立运行且没有瞬时时钟/功耗 profiling。若要让生产 benchmark 天然公平，应在公共 harness 中对两个 executable 做同样的 GPU warm-up，或把 warm-up 本身纳入统一计时，而不是长期在单个版本源码中保留隐藏操作。
- `COMPRESS_TIME` 不覆盖完整 CPU/GPU/I/O 路径，而且 V1.2/V1.3 对 land 工作的归属不同。本报告没有用 kernel subtotal 推断端到端应用加速；如需该结论，应新增从统一入口到压缩文件完成的 paired wall-clock benchmark。
- 旧 V1.3 文档中的 5-run 和 NCU 数字来自旧 tile/radius 配置，仓库也没有对应原始日志或 `.ncu-rep` 可复核，因此本报告没有复用这些数字。静态资源数来自当前 `sm_86` binary；若需要 occupancy、DRAM throughput 等动态指标，应对当前 `16×16`/`RADIUS=512` 二进制重新采集 NCU。
- V1.3 的 compressor 优化不创建一个独立的“V1.2 decoder”和“V1.3 decoder”性能路径；两版输出使用相同 Huffman/tile 文件格式并由同一 decoder 正确恢复，所以本报告只比较压缩端，没有制造无意义的 decoder 版本加速比。

## 最终结论

在当前 RTX 3080、当前 HEAD 和程序原有输出口径下，V1.3 相对 V1.2：

- 原样打印 `total` 从 `4.20581 ms` 增至 `4.45669 ms`，慢 `5.965%`；保留的 98 个 pair 中 V1.3 赢 35 次。
- 真正改写的 special pipeline 从 `0.92484 ms` 降至 `0.57046 ms`，节省 `0.35437 ms`、加速 `1.621x`。
- derive 源码和 binary 资源相同，但 V1.2 独有计时外 warm-up；原样 derive 差 `+0.59440 ms` 覆盖了融合收益。
- 给 V1.3 补齐同等 warm-up 的辅助对照中，同批 V1.3 平均 `total` 为 `3.98865 ms`，相对同批 V1.2 加速 `1.070x`，V1.3 在 96 个 pair 中赢 74 次；derive 配对差异的描述性近似区间包含 0。
- 融合、ballot mask、word-level scan 和 paired compaction 把 special full-field pass 数和 scan 规模显著压缩；算法数据结构本身净减 `128.83 MiB`，计入 V1.2 独有的测试 warm-up buffer 后当前版本总差为 `161.79 MiB`。当前 16-wide tile 的半数 inactive lane、无条件 ID 写回和较高寄存器压力是可能的收益限制因素。
- 两版特殊值数量、payload、文件大小、压缩率和解压结果一致；critical-point verifier 为 PASS，没有通过改变误差界或结果语义换取性能。
