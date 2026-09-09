# V1.5 相对 V1.4 的性能与源码分析

测试时间：2026-09-08 UTC。

## 结论

本报告按 V1.2/V1.1、V1.3/V1.2 和 V1.4/V1.3 的方法，从 Git commit `26b29101fde14f2ad83452c801e5a126a3165a2f` 的隔离快照重新构建 V1.4/V1.5；HF、ANS 各做 5 个 warm-up pair 和 100 个正式 pair，奇偶 pair 交换执行顺序，每次调用都是独立新进程。由于 V1.5 每个进程会先强制执行一次 `64×64` synthetic compression，而 V1.4 没有同进程预热，本轮同时运行了只删除这次 V1.5 预热的隔离诊断版本，以区分实现变化与计时前状态变化。

不改源码的 stock executable 在打印的 `COMPRESS_TIME total` 上表现为明显加速：HF 从 `4.88373` 降至 `3.14205 ms`，低 `35.663%`、名义 speedup `1.554x`；ANS 从 `12.21092` 降至 `3.84713 ms`，低 `68.494%`、名义 speedup `3.174x`。但这个 `total` 只是若干阶段 CUDA-event 值的代数和，不是连续 E2E timer；而且 stock V1.5 的正式阶段已经被同一进程内的 synthetic run 预热，V1.4 的正式阶段没有等价预热，所以这两个倍数只能描述“两个当前 executable 各自默认 benchmark 路径”，不能解释为同口径的纯源码加速。

禁用 V1.5 内部预热后，结论发生关键分化：HF 的 pre-codec 在噪声内持平，但 HF 名义 codec subtotal 从 `0.95221` 增至 `1.93189 ms`，使 `total` 从 `4.31830` 增至 `5.25805 ms`，V1.5 高 `21.762%`；ANS 的 pre-codec 同样持平，而 ANS subtotal 从 `8.34874` 降至 `1.48246 ms`，使 `total` 从 `11.71978` 降至 `4.91760 ms`，低 `58.040%`、名义 speedup `2.383x`。因此数据与源码共同支持的核心结论是：**本测试没有发现 V1.5 HF 整体或真实 critical-path 加速证据，stock HF 的表面收益主要与不对称预热相符；ANS 的 split+`manager.compress` CUDA-event 小计即使不预热仍提供强且一致的收益证据，但它不等于整个 one-shot 生命周期、底层 ANS kernel 的同倍加速或 CLI 端到端收益。**

可比的整进程 wall time 没有显示 stock CLI 获得稳定端到端收益：HF 为 `436.409→431.892 ms`，配对差 `-4.517 ms` 的正态近似 95% 区间跨 0；ANS 为 `494.386→495.297 ms`，差 `+0.912 ms` 的区间也跨 0。禁用内部预热后，HF wall time 小幅但可分辨地增加 `6.358 ms = 1.606%`，ANS 差异仍跨 0。V1.5 所谓 persistent workspace 在当前 CLI 中只服务一次正式输入：synthetic run 的小 workspace 已先销毁，正式 Ocean workspace 重新创建并在一次压缩后销毁，所以预分配成本只是被移出 `GPU_RESIDENT_E2E`，并没有在多个真实输入之间摊销。

压缩输出的结构与计数不变量在两版之间一致；ANS 文件大小完全相同。HF 却因活动路径把 Huffman `bklen` 从 V1.4 one-shot 的 1024 换成 V1.5 workspace 的 8192，每个 U/V blob 固定增加 `14,336 bytes`，整文件增加 `28,672 bytes = 0.0942%`，压缩率从 `2.271490` 降至 `2.269351`。8192 对当前 `RADIUS=512` 的 0–1023 量化符号域过宽，是具有明确负向机制、且与 HF no-warm 名义 subtotal 增加一致的候选因素；其延迟贡献仍需只改 `bklen` 的单变量消融才能定量。

当前 stock round-trip 不能判为正确：V1.4/V1.5 compressor 都使用 radius 512，而 V1.5 decoder 与 V1.4 使用的 common decoder 逐字节相同并写死 4096。四种 stock 解码都返回 0，但 critical-point verifier 全部 FAIL；隔离地把 decoder radius 改为 512 后四种全部 PASS，恢复的 U/V 跨版本和 codec 逐字节一致。这个缺陷与 V1.5 性能重构无关，却是使用结果前必须修复的格式问题；96-byte container header 当前没有记录 radius/version。

## 测试条件与方法

- Git source commit：`26b29101fde14f2ad83452c801e5a126a3165a2f`；正式源码来自该 commit 的 tar 快照，快照 SHA-256 为 `6932f69840fb27b5c9e3c6a92ace9bb47fca6bba2326484c69e41560a7d23b2b`，benchmark-critical source hash 在运行前后完全一致。
- GPU：NVIDIA GeForce RTX 3080，Compute Capability 8.6，驱动 610.88；未锁定 clocks。首批运行前为 P8、31°C、SM 210 MHz、显存 405 MHz，从首个正式采样起基本保持 P0、SM 1710 MHz、显存 9251/9501 MHz，结束时 50°C。
- CUDA：12.6.85；CMake 3.28.3；两个全新隔离 build tree，Release，仅 `sm_86`。formal tree 同时构建原样 V1.4/V1.5，diagnostic tree 只构建应用归档补丁后的 V1.5。
- nvCOMP：`libnvcomp.so.5`，SHA-256 `3f1e969bb2a767fea4b5bd91169831e7b8b15742ff74d997b7ce357dbe986316`。
- 输入：`uf.dat`、`vf.dat`，float32，`2400×3600`，每个分量 8,640,000 个值，总原始大小 69,120,000 bytes；输入 SHA-256 分别为 `bf0a6452a49e4e8f172a9aafc1219cdd8a6db809b8876a26f8a22b9b20352fcb` 和 `553471b3edb3dfe096dfc18f97448eb6650a25b5301f5bbbf933818ec386cb15`。
- 参数：`max_relative_eb=0.1`、`RADIUS=512`、`16×16` Lorenzo tile；两版均显式传入 `hf` 或 `ans`，不依赖默认 codec。
- 每组先运行 5 个外部 warm-up pair，再运行 100 个正式 pair；奇数 pair 为 V1.4→V1.5，偶数为 V1.5→V1.4，所以每个版本位于 position 1/2 各 50 次。四组依次为 `stock_hf`、`stock_ans`、`nowarm_hf`、`nowarm_ans`，组间 V1.4 基线有漂移，因此只解释同组配对差。
- 每次调用都是新进程，设置 `CUDA_VISIBLE_DEVICES=0`、`CUDA_MODULE_LOADING=EAGER`、`LC_ALL=C`；各 variant 使用独立 work directory，运行前只删除该 variant 的精确输出文件，Python `perf_counter` 记录完整子进程 wall time。
- stock V1.5 日志含 synthetic 和 formal 两个 `COMPRESS_TIME` block；解析器要求恰有一个 formal `start Compression` marker，只解析其后的正式 block。V1.4 和 no-warm V1.5 日志各只有一个 block。
- 对每个比较、每种计时口径，先保留每个 variant 原始 100 次数据，再用该 variant 的初始均值和样本标准差做一次固定 `mean±3σ` 检测，不迭代；版本差异删除任一侧异常的完整 pair。配对区间为 `mean_delta±1.96×SE` 的描述性正态近似，不作为重尾分布上的严格显著性检验。
- `total` 和 process wall 分别检测异常值并形成不同共同样本集，文中不会混用两套过滤后的均值；V1.5 standalone resident 指标则明确使用未过滤的原始 100 次。

正式 V1.4/V1.5 compressor source SHA-256 分别为 `2cb10700e02aac991d9d20d33c0eb7ff6c99fff673294792d0c17252a265c01c` 和 `221bd71791951d5d09b251fdcfdeacf75ce9116c965b950add0f6bc56a01d9ab`；正式 executable 分别为 `aa72e2a5f152ebd2e18f7c0afe643a50bbd18867de73a369665132592783176e` 和 `3a4d2a34e0b678701dca8a5af4a35036d852a6dd228c49b9949b75af4e1b4315`。no-warm diagnostic source/binary 分别为 `9a4cca5eac344e78f216e874d683eac8aadc4d084025686d81b415c3bd616c27` 和 `c2eeffb59b9aab32a7e927e6243ff537f595372adc1fd08f3bfb19e158fe8f98`；补丁 SHA-256 为 `355b5b87bc9faf4b561cc187a0d2893b5e831b04840a6c2aaa84be9041f12d40`。

正式 compression 从 `2026-09-08T23:32:29Z` 运行至 `23:39:04Z`，保存 40 次外部 warm-up 调用和 800 次正式调用，共 840 份完整日志；正确性检查从 `23:44:23Z` 至 `23:44:30Z`。归档排除了约 762 MiB 的 compressed/reconstructed 大文件，只保留日志、CSV、hash、补丁、loader/build provenance 和静态 resource dump。

旧版 `V1_5_ANALYSIS.md` 依据的是 compressor SHA `12f058...`、radius 4096、5 次运行和旧文件大小；当前 compressor 已是 `221bd7...`、radius 512，`v1_5_result.txt` 也只有一次 current smoke，均不能替代本轮配对证据，因此旧数值和旧 PASS 结论没有沿用。

完整证据保存在[100-pair 归档与复现说明](benchmark_v14_v15_100runs_20260908/README.md)：

- [一键隔离复现](benchmark_v14_v15_100runs_20260908/reproduce_all.sh)、[正式运行记录](benchmark_v14_v15_100runs_20260908/run_100_executed.sh)、[可移植 replay](benchmark_v14_v15_100runs_20260908/run_100_replay.sh)与[分析脚本](benchmark_v14_v15_100runs_20260908/analyze.py)。
- [Stock HF 配对阶段统计](benchmark_v14_v15_100runs_20260908/results/stock_hf/paired_metrics_total_filtered.csv)、[Stock ANS 配对阶段统计](benchmark_v14_v15_100runs_20260908/results/stock_ans/paired_metrics_total_filtered.csv)及各自 210 份日志。
- [No-warm HF](benchmark_v14_v15_100runs_20260908/results/nowarm_hf/paired_metrics_total_filtered.csv)与[No-warm ANS](benchmark_v14_v15_100runs_20260908/results/nowarm_ans/paired_metrics_total_filtered.csv)诊断统计及各自 210 份日志。
- [正确性汇总](benchmark_v14_v15_100runs_20260908/correctness/summary.csv)、[跨版本/codec 字节比较](benchmark_v14_v15_100runs_20260908/correctness/cross_variant_comparisons.csv)、[stock negative control](benchmark_v14_v15_100runs_20260908/correctness/stock/)与[radius-512 诊断结果](benchmark_v14_v15_100runs_20260908/correctness/radius512/)。
- [环境记录](benchmark_v14_v15_100runs_20260908/environment_before.txt)、[源码 hash](benchmark_v14_v15_100runs_20260908/source_hashes_before.txt)、[binary hash](benchmark_v14_v15_100runs_20260908/binary_hashes.txt)、[post-run build cache provenance](benchmark_v14_v15_100runs_20260908/build_cache_provenance.txt)、[V1.4 静态 resource dump](benchmark_v14_v15_100runs_20260908/v14_resource_usage.txt)和[V1.5 静态 resource dump](benchmark_v14_v15_100runs_20260908/v15_resource_usage.txt)。

## 三种计时边界

### 1. `COMPRESS_TIME total`：阶段事件小计

V1.4 的 `total` 见[阶段汇总](../V1.4/cpszg_2d_v1.4.cu#L1276-L1302)，V1.5 见[阶段汇总](cpszg_2d.cu#L1865-L1898)，两版实际公式分别为：

```text
V1.4 total = derive_eb + special_cls + word_scan + zero_pack + row_eb + lorenzo + codec_kernel
V1.5 total = derive_eb + special_cls + word_scan + zero_pack + lorenzo + codec_kernel
```

默认 tile 路径中 V1.4 的 `row_eb=0`，所以本轮两式的数值项等价；V1.5 已移除这个未活动字段。这个小计排除文件读取、外层/正式 workspace allocation、输入 H2D、结果 D2H、host allocation、文件写入和析构；V1.4 还把 count D2H 与按实际 zeroEB 数量执行的 `cudaMalloc` 排除在各阶段之外，见[count/download/allocation](../V1.4/cpszg_2d_v1.4.cu#L1046-L1063)。它回答“程序打印的 stage-event subtotal 如何变化”，不回答 compressor 入口到输出文件完成的延迟。

V1.5 HF 的 `codec_kernel` 还有额外口径问题：U/V encode 在两个 host thread/stream 上并发提交，见[并发 encode](../gpu_huffman_bridge.cu#L428-L447)，但返回值仍计算 `max(hist_U,hist_V)+encode_U+encode_V`，见[求和](../gpu_huffman_bridge.cu#L455-L458)。两次 encode 重叠时，这个数会重复计入重叠区间，所以 V1.5 HF `total` 甚至不是 GPU critical path；V1.4 的 one-shot helper 则刻意串行执行两个 encode，见[串行 encode](../gpu_huffman_bridge.cu#L744-L754)。

### 2. V1.5 `GPU_RESIDENT_E2E`：只有新版本具备

V1.5 在正式 workspace 已构造、U/V 已 H2D 并同步后才记录首 event，见[workspace/H2D](cpszg_2d.cu#L2131-L2144)；结束 event 在 device compressed segments ready 后记录并同步，见[resident timer](cpszg_2d.cu#L2151-L2169)，结果 D2H/文件写入随后才发生。该边界会包含 CPU Huffman codebook 工作造成的 GPU idle，因为 stop event 在 helper 返回后才提交；它比 stage sum 更接近 device-ready 应用延迟，但 V1.4 没有相同边界，不能计算 V1.4→V1.5 resident speedup。

stock V1.5 原始 100 次 standalone 分布为：

| Codec | 内部 warm-up mean/median（ms） | Resident CUDA event mean/median（ms） | Resident wall mean/median（ms） | Codec helper wall mean/median（ms） |
| --- | ---: | ---: | ---: | ---: |
| HF | 329.597 / 303.667 | 4.22662 / 4.02650 | 4.24694 / 4.06950 | 2.57334 / 2.36650 |
| ANS | 376.249 / 361.870 | 4.10240 / 4.06400 | 4.14604 / 4.08700 | 2.39748 / 2.39400 |

这两行来自先后运行的独立批次，仅用于描述 V1.5 自身，不把约 `4.03/4.06 ms` 的中位数微差解释为 codec 胜负。HF 的 `huffman-E2E` 与 V1.4 同名却不同边界，ANS 的 `ans-call` 与 V1.4 `ans-E2E` 也不同边界，均不做跨版本数值比较。

### 3. Process wall：可比但包含所有 CLI 成本

外层 Python 从启动子进程前计到返回后，因而包括动态加载、CUDA context、参数处理、内部 synthetic warm-up、正式 allocation/H2D/compression/D2H/I/O 和析构。它最接近当前单文件 CLI 的用户等待时间，但不是 library API latency，也不能展示一个持久 workspace 在同一进程处理多个真实输入时可能获得的摊销收益。

## 异常值与样本保留

打印 `total` 的固定 3σ 检测与完整 pair 删除结果为：

| 比较 | V1.4 异常 pair | V1.5 异常 pair | 唯一删除 pair 数 | 保留共同 pair |
| --- | --- | --- | ---: | ---: |
| stock HF | 28, 35 | — | 2 | 98 |
| stock ANS | 73 | 97 | 2 | 98 |
| no-warm HF | 80, 82 | 41, 82 | 3 | 97 |
| no-warm ANS | 39, 76, 87 | 9, 13, 23, 25, 40 | 8 | 92 |

Process wall 的独立固定 3σ 检测删除 pair 集合分别为 stock HF `{4,35,36,68}`、stock ANS `{75,76,84}`、no-warm HF `{82}`、no-warm ANS `{9,17,20,39,53}`，故保留 96/97/99/95 对。完整阈值、运行值和日志路径在各目录的 `outliers_total.csv` 与 `outliers_wall.csv`；分析器还验证了 840 份日志集合、warm-up/formal pair 顺序、阶段求和、打印 I/O 求和、文件大小和所有结构/计数不变量。

## Stock executable：表面阶段结果

### HF

差值定义为 `V1.5−V1.4`；下表使用 98 个 total 共同 pair：

| 阶段 | V1.4（ms） | V1.5 stock（ms） | 平均配对差（ms） | 正态近似 95% 区间（ms） |
| --- | ---: | ---: | ---: | ---: |
| derive EB | 3.09533 | 0.75535 | -2.33998 | [-2.61247,-2.06749] |
| special classify | 0.32023 | 0.31856 | -0.00167 | [-0.01322,+0.00988] |
| word scan | 0.16273 | 0.03372 | -0.12901 | [-0.14084,-0.11718] |
| zero pack | 0.10093 | 0.07908 | -0.02185 | [-0.02858,-0.01512] |
| Lorenzo | 0.26342 | 0.27450 | +0.01108 | [-0.00333,+0.02549] |
| pre-codec 合计 | 3.94264 | 1.46121 | -2.48143 | [-2.75166,-2.21119] |
| Huffman 名义 kernel subtotal | 0.94070 | 1.68093 | **+0.74022** | **[+0.55675,+0.92370]** |
| **total** | **4.88373** | **3.14205** | **-1.74168** | **[-2.07145,-1.41192]** |

V1.5 赢 82/98 对，配对差中位数为 `-1.6625 ms`，两个执行顺序子组均同向。表面总收益完全来自 pre-codec，尤其 derive；Huffman subtotal 反而增加 `78.688%`。因为 derive kernel 和 launch geometry 没改，而 V1.5 已先做同进程预热，不能把 `3.095→0.755 ms` 写成 derive 源码获得 4.10x 优化。

### ANS

下表使用 98 个 total 共同 pair：

| 阶段 | V1.4（ms） | V1.5 stock（ms） | 平均配对差（ms） | 正态近似 95% 区间（ms） |
| --- | ---: | ---: | ---: | ---: |
| derive EB | 2.95278 | 0.78299 | -2.16979 | [-2.38203,-1.95754] |
| special classify | 0.31955 | 0.32577 | +0.00621 | [-0.00866,+0.02108] |
| word scan | 0.13876 | 0.03367 | -0.10508 | [-0.11297,-0.09720] |
| zero pack | 0.09987 | 0.07664 | -0.02322 | [-0.02605,-0.02040] |
| Lorenzo | 0.26913 | 0.27593 | +0.00680 | [-0.01345,+0.02704] |
| pre-codec 合计 | 3.78008 | 1.49500 | -2.28508 | [-2.49667,-2.07349] |
| ANS subtotal | 8.43051 | 2.35218 | **-6.07833** | **[-6.40289,-5.75377]** |
| **total** | **12.21092** | **3.84713** | **-8.36379** | **[-8.75877,-7.96881]** |

V1.5 赢 98/98 对，配对差中位数 `-8.0775 ms`，两个顺序子组也同向。与 HF 不同，ANS event subtotal 贡献约 6.08 ms 的稳定节省；但 stock pre-codec 的约 2.29 ms 仍受不对称预热影响，不能全部归为 V1.5 pipeline 重构。

## No-warm 诊断：剥离强制预热后

性能诊断所用的 compressor patch hunk 只把 V1.5 main 的三行 synthetic warm-up 调用替换为提示文字，活动 formal compression 函数和 kernel 没有改变；同一归档补丁另含只用于正确性对照的 decoder-radius hunk，不影响 compressor binary。下表按各自同期 V1.4 对照显示 total-filtered 结果：

| 比较 | 指标 | V1.4（ms） | V1.5 no-warm（ms） | V1.5−V1.4（ms） | 正态近似 95% 区间（ms） |
| --- | --- | ---: | ---: | ---: | ---: |
| HF，97 对 | pre-codec | 3.36574 | 3.32628 | -0.03946 | [-0.20688,+0.12795] |
| HF，97 对 | codec subtotal | 0.95221 | 1.93189 | **+0.97968** | **[+0.78025,+1.17912]** |
| HF，97 对 | **total** | **4.31830** | **5.25805** | **+0.93975** | **[+0.67675,+1.20276]** |
| ANS，92 对 | pre-codec | 3.37075 | 3.43527 | +0.06452 | [-0.09990,+0.22894] |
| ANS，92 对 | codec subtotal | 8.34874 | 1.48246 | **-6.86628** | **[-7.23220,-6.50036]** |
| ANS，92 对 | **total** | **11.71978** | **4.91760** | **-6.80218** | **[-7.17450,-6.42987]** |

HF 中 V1.5 只赢 26 对、V1.4 赢 70 对、1 对打印值相同，配对差中位数 `+0.558 ms`；ANS 则由 V1.5 赢 92/92，对应中位差 `-6.604 ms`。两种 codec 的 pre-codec 区间都跨 0，与“stock derive/pre-codec 大幅下降主要来自 warm-state”的解释强烈一致；由于 stock/no-warm 是先后独立批次且 V1.4 baseline 有漂移，这不是严格的随机交错 warm-up 消融。CUB word scan 仍从约 `0.13–0.14` 稳定降到 `0.034 ms`，但它的约 0.10 ms 节省不足以改变 HF 结论。

HF `total` 的 `+21.762%` 也不是严格的真实 GPU latency 回退比例，因为 V1.5 把两个并发 encode 的 event duration 相加；可靠表述是“没有发现 HF 加速，名义 codec subtotal 明确增加，完整 no-warm CLI wall 也小幅变慢”。ANS 两版都把 split event 与 `manager.compress` event 相加，且 92/92 同向，所以“该事件小计提供强且一致的 V1.5 收益证据”比具体 `2.383x` 倍数或更宽泛的 E2E 加速表述更稳健。

四组 process-wall 结果为：

| 比较 | 共同 pair | V1.4（ms） | V1.5（ms） | 配对差（ms） | 相对变化 | 正态近似 95% 区间（ms） | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| stock HF | 96 | 436.409 | 431.892 | -4.517 | -1.035% | [-19.415,+10.380] | 未见明确差异 |
| stock ANS | 97 | 494.386 | 495.297 | +0.912 | +0.184% | [-8.707,+10.530] | 未见明确差异 |
| no-warm HF | 99 | 395.980 | 402.339 | +6.358 | +1.606% | [+0.657,+12.059] | V1.5 小幅变慢 |
| no-warm ANS | 95 | 466.292 | 461.945 | -4.348 | -0.932% | [-10.904,+2.209] | 未见明确差异 |

stock HF 的 wall 配对均值略偏 V1.5，但配对差中位数为 `+7.287 ms`，胜场也为 V1.4/V1.5=`56/40`；方向冲突且区间跨 0。对 ANS 而言，正式 workspace/codec manager/output/scratch 每进程仍只构造和销毁一次，这些 timer 外成本与其他 CLI 固定成本都可能掩盖 6–8 ms 的事件小计差异，stock 批次还额外包含 synthetic warm-up；当前实验没有把各项单独消融，能下的结论仅是完整单文件 process wall 未检出收益。

## 输出大小与结构/计数不变量

| Codec | V1.4 文件 | V1.5 文件 | 字节变化 | V1.4 ratio | V1.5 ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| HF | 30,429,372 B | 30,458,044 B | +28,672 B（+0.094225%） | 2.271490 | 2.269351 |
| ANS | 31,114,532 B | 31,114,532 B | 0 | 2.221470 | 2.221470 |

所有 100 次中，两个版本的 `outlier_U/V=719,663/788,103`、`zeroEB_U/V=123,344/123,345`、`land_count=2,834,141`、tile 数 `33,750`、每个 tile-EB payload `33,750 bytes` 和 land bitpack `1,080,000 bytes` 都稳定且跨版本一致。ANS 的 U/V entropy blobs 也都保持 `7,324,984/7,433,068 bytes`。

HF 的 bitstream 数据位数保持 U/V=`54,621,652/55,285,919`，但 entropy blob 从 `6,995,192/7,077,700` 变为 `7,009,528/7,092,036 bytes`，恰好各增加 14,336 B。V1.4 调用的 one-shot helper 写死 `bklen=1024`，见[one-shot 常量](../gpu_huffman_bridge.cu#L670-L676)；V1.5 persistent workspace 写死 8192，见[workspace 常量](../gpu_huffman_bridge.cu#L301-L302)。reverse book 大小公式为 `BK_UNIT_BYTES×(2×CELL_BITWIDTH)+SYM_BYTES×bklen`，见[cuSZ reverse-book allocation](../../../external/cusz/codec/hf/src/hf_bk.seq.cc#L164-L172)，对 u16 symbol 每个 field 的增量就是 `2×(8192−1024)=14,336 bytes`。

最终 `.cucpsz` SHA-256 跨版本/codec 不同不代表恢复值不同：Lorenzo outlier 通过 [`atomicAdd` 追加 index/value](../cusz/detail/lproto_c.cuhip.inl#L203-L207)，跨 block 的槽位顺序可变，但 index/value 配对和[按 index scatter](decpszg_2d.cu#L588-L621)的结果不变。正确性因此比较 recovered arrays 和 verifier，而不要求压缩文件 hash 相同。

## 正确性与 decoder 结论

V1.5 专用 decoder 与 V1.4 使用的 `src/cuda/tools/decpszg_2d.cu` SHA-256 都是 `8ad7b7d27ccad94f3e54c44bf6c68431ac3d3493cb7bac6f64f46b4ad2b23464`，并且源文件逐字节相同。两个 executable 的整文件 SHA 因 RUNPATH，以及不同 target/源路径产生的 NVCC 匿名 translation-unit 标识、临时 FILE 名和 ELF 构建/符号元数据而不同，但[节级审计](benchmark_v14_v15_100runs_20260908/decoder_binary_code_equivalence.txt)确认宿主 `.text`、全部 cubin GPU `.text.*` 和归一化后的完整 SASS 均逐字节相同；解包后的 fatbin 载荷差异可归结为 PTX 符号名与 cubin ELF 字符串表中的匿名 TU 标识。因此没有可归因于 V1.4→V1.5 的 decoder 执行代码变化，本轮不重复做两个相同执行代码 target 的 100-pair “版本性能比较”；否则主要测到的是进程启动、动态加载与噪声，而非版本算法差异。

正确性结果对 V1.4-HF、V1.5-HF、V1.4-ANS、V1.5-ANS 四种文件完全一致：

| Decoder | decoder RC | orig/decomp CP | matched / FP / FN / type mismatch | U normalized / max abs | V normalized / max abs | Verifier |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| stock `kRadius=4096`，四种文件 | 0 | 20,929 / 45,663 | 20,929 / 24,734 / 0 / 0 | 5,312.5438 / 1,835,008.1167 | 1,295.0766 / 458,752.1810 | FAIL，RC=2 |
| diagnostic `kRadius=512`，四种文件 | 0 | 20,929 / 20,929 | 20,929 / 0 / 0 / 0 | 2.8659946e-3 / 0.9899445 | 7.0572814e-4 / 0.2499886 | PASS，RC=0 |

诊断 decoder 下四种 U 输出 SHA-256 都是 `d018d1581dc2d3a1b0b2268e02345309183b2e3f90070e5cf94b82e4df960409`，V 都是 `b0a082b1cfc30faaee584c2ef30732ed613af4b074ff61bdabd2d6ad93a93149`。这既证明 V1.5 重构和 codec 变化没有改变本轮恢复结果，也证明“跨版本输出相等”不能替代 verifier：stock 四种错误输出同样彼此相等。

## 源码为何得到这些结果

### 1. V1.5 改的是执行架构，不是活动数值算法

V1.5 完整保留了 V1.4 函数体并只把它改名为 `_legacy`，见[legacy body](cpszg_2d.cu#L880-L1459)；除函数名外，它与[V1.4 原函数](../V1.4/cpszg_2d_v1.4.cu#L876-L1455)逐字相同。main 实际调用的是新的[GPU-resident 函数](cpszg_2d.cu#L1667-L1899)，调用点见[正式 dispatch](cpszg_2d.cu#L2151-L2159)。

两版活动 derive 都 launch `derive_eb_offline_v2`，见[V1.4](../V1.4/cpszg_2d_v1.4.cu#L975-L984)和[V1.5](cpszg_2d.cu#L1713-L1718)；`derive_eb_offline_v3` 只有定义，没有调用。两版 fused helper SHA-256 同为 `fb3f47191b5fffc4f14f28e71c58b8650374cd6968bf8a77abba4a800a0a0f34`，special/zero pack/Lorenzo 的活动 kernel 与 launch geometry也保持一致。静态 `sm_86` resource dump 对两版共同活动 kernel 完全一致：derive v2 为 33 registers/thread、10,560 B static shared，fused classification 为 34 registers/64 B，word count 为 20 registers/0 B，paired zero compact 为 18 registers/0 B。

因此 no-warm pre-codec 持平符合源码；stock derive 从约 3 ms 降到 0.76 ms 不可能由未改变的 kernel body 直接解释。V1.5 的主要新工作是重新安排 allocation、同步、codec workspace 和结果 residency。

### 2. 预分配 CUB 与移除逐段 host 同步

V1.4 在 derive、classification、word scan 和 zero pack 后分别同步 event，见[derive](../V1.4/cpszg_2d_v1.4.cu#L979-L984)、[classification](../V1.4/cpszg_2d_v1.4.cu#L1005-L1017)、[scan](../V1.4/cpszg_2d_v1.4.cu#L1022-L1044)和[pack](../V1.4/cpszg_2d_v1.4.cu#L1071-L1080)。V1.5 为四段预建独立 event pair，见[event workspace](cpszg_2d.cu#L1495-L1508)，连续提交这些阶段，等 Lorenzo/codec 已排空 stream 后一次读取所有 elapsed time，见[延后读取](cpszg_2d.cu#L1826-L1833)。

V1.4 的两次 `thrust::exclusive_scan` 位于 stage event 之间，见[Thrust scan](../V1.4/cpszg_2d_v1.4.cu#L1028-L1040)；V1.5 在 workspace 构造时先查询并分配 CUB scratch，见[CUB workspace](cpszg_2d.cu#L1558-L1563)，正式阶段复用它做两次 `cub::DeviceScan::ExclusiveSum`，见[CUB scan](cpszg_2d.cu#L1750-L1773)。这能直接解释 no-warm word scan 仍稳定降低约 0.10 ms；它不能解释 stock derive/Lorenzo 的大幅变化。

### 3. 强制 synthetic warm-up 改变了默认比较

V1.5 在解析真实尺寸和读取真实文件之前，每个进程都运行一次完整 `64×64` synthetic compression，源码说明它用于吸收 context init、JIT 和 clock ramp，见[warm-up 实现](cpszg_2d.cu#L2019-L2063)与[无条件调用](cpszg_2d.cu#L2078-L2080)。warm-up workspace 在局部 scope 内创建并销毁；正式 Ocean workspace 是稍后在[main](cpszg_2d.cu#L2131)重新创建的另一个对象。

因此 stock V1.5 的 stage/resident 数字是 warmed measurement，但其 process wall 仍包含这次 warm-up；V1.4 没有等价的同进程 compression run 来吸收首次 kernel/module 和时钟状态效应。这个不对称状态可解释 stock `total` 看似大幅加速、no-warm pre-codec 又回到持平，并与 stock process wall 最终不具稳定收益的结果一致。

### 4. HF：过宽 alphabet、不同并发和不同计时边界

V1.4 活动路径调用 one-shot `run_gpu_huffman_u2_arrays_timed`，见[调用](../V1.4/cpszg_2d_v1.4.cu#L1164-L1175)，该 helper 每次构造 buffers/histograms/events，使用 `bklen=1024`，串行执行两个重 encode，下载 blobs 后再释放，见[helper 生命周期](../gpu_huffman_bridge.cu#L670-L794)。V1.5 在正式 timer 前创建 `GpuHuffmanU2Workspace`，见[workspace 选择](cpszg_2d.cu#L1574-L1576)，再调用 device-output API，见[活动调用](cpszg_2d.cu#L1811-L1815)；这个 workspace 使用 8192 并让 U/V encode 在两个 host thread/stream 上并发。

当前 radius 512 的量化符号只需要 0–1023，见[forward Lorenzo candidate](../cusz/detail/lproto_c.cuhip.inl#L196-L207)，所以 8192 不增加信息，却扩大 histogram、book 和 reverse-book。Histogram 的 shared-memory replica 数按 `(max_bytes/4)/(hist_len+1)` 计算，见[histogram 配置](../../../external/cusz/psz/src/kernel/detail/hist.cuhip.inl#L97-L133)，alphabet 放大 8 倍会减少 replica、增加清零/D2H/CPU book 遍历，并固定增大文件。no-warm HF codec subtotal 的共同样本均值约翻倍，与这些负向机制一致；但原始中位数仅从 `0.938` 增至 `1.273 ms`，说明长尾放大了均值，且没有 `bklen`-only 消融，所以既不能给 8192 分配确定的延迟贡献，也不能把名义 subtotal 倍数当成双流 critical-path 回退。

V1.4 `huffman-E2E` 包含 one-shot setup、hist D2H、CPU book、encode、blob D2H 和清理；V1.5 同名字段只覆盖已经存在的 persistent workspace device helper，不含 workspace 创建和最终 blob D2H。再加上前述 V1.5 encode duration 重复计重叠，两个 `huffman`/`huffman-E2E` 字段都不是严格同口径，不能用其比值声称并发 encode 获得加速。

### 5. ANS：预分配 scratch 改变了计时内 `manager.compress`

V1.4 从 compressor 调 one-shot ANS helper，见[V1.4 dispatch](../V1.4/cpszg_2d_v1.4.cu#L1153-L1161)和[one-shot 实现](../gpu_ans_bridge.cu#L808-L893)。完整 helper 每次都会分配四个 byte planes/events、创建 manager/config、分配最大输出，执行 compression，再取 sizes/status、下载 blobs 并释放；但打印到 `total` 的 `ans_kernel_ms` 只包含 split event 与 `manager.compress` event。manager/config、最大输出和 output-size array 在 compress event 开始前创建，sizes/status/blob D2H 在 stop 后执行，见[event 前后边界](../gpu_ans_bridge.cu#L124-L165)，因此这些 one-shot 生命周期成本被 `ans-E2E`/process wall 直接包含，却没有被 ANS subtotal 的 event 区间直接计入。one-shot 路径没有设置 scratch allocator，所以 timed `manager.compress` 仍可能包含 nvCOMP 首次 `cudaMallocAsync`。

V1.5 的 `GpuAnsU2Workspace` 在 resident timer 前分配 planes、manager、`6n+64 MiB` scratch、configs、四个最大输出和 events，给 manager 安装 scratch allocator 并完成同步，见[persistent workspace](../gpu_ans_bridge.cu#L256-L335)；formal device call 同样只把 split 与 `manager.compress` 的 event duration 相加，见[device call](../gpu_ans_bridge.cu#L674-L715)。compressed sizes/status 和两个 blobs 的 D2H 被推迟到 resident boundary 之后，见[download](../gpu_ans_bridge.cu#L717-L758)；这改变更宽的 resident/host 边界，却不改变这里比较的 ANS subtotal。

在可比的 split+`manager.compress` 事件小计口径下，no-warm V1.5 低 `82.243%` 且 92/92 个保留 pair 同向，收益证据强而一致；源码给出的直接候选机制是 V1.5 把 scratch allocation 移出 timed `manager.compress`，但没有 allocator-only 消融，不能把全部差值精确分摊给它，也不能据此断言底层 ANS kernel 同倍加速。V1.4 `ans-E2E` 包含完整 one-shot 生命周期，V1.5 `ans-call` 只含已构造 workspace 的 launch/GPU/sync，不能直接比较；当前 CLI 的正式 workspace 也只调用一次。要检验 persistent 设计的摊销价值，应由上层长期持有 workspace，并在同一进程连续压缩多帧/多 timestep 后重新测量同边界 amortized E2E。

### 6. 显存代价

令 `n=r1×r2`、`w=ceil(n/32)`、`t=ceil(r1/16)×ceil(r2/16)`、`z=zU+zV`。按源码显式 `cudaMalloc` 与默认 tile 路径，排除 entropy codec、V1.4 Thrust 临时量及 allocator/library overhead，并把 V1.5 显式 CUB scratch 记为 `S_CUB`，V1.4 活跃 device allocation 为 `B14=30n+20w+2t+4z+20`：来源包括[main 的 outlier/eq buffers](../V1.4/cpszg_2d_v1.4.cu#L1503-L1511)、[compression workspace](../V1.4/cpszg_2d_v1.4.cu#L920-L948)和[按实际数量分配 zero values](../V1.4/cpszg_2d_v1.4.cu#L1051-L1063)。V1.5 为 `B15=38n+20w+2t+20+S_CUB`，来源包括[main 的 outlier/eq buffers](cpszg_2d.cu#L2115-L2123)和[V1.5 workspace](cpszg_2d.cu#L1469-L1563)。

Ocean 中 `n=8,640,000`、`w=270,000`、`t=33,750`、`z=246,689`：V1.4 为 `265,654,276 B = 253.348 MiB`，V1.5 在还没计算 CUB scratch 前就是 `333,787,520 B = 318.325 MiB`，此时已多 `68,133,244 B = 64.977 MiB`，实际差额还要再加 `S_CUB`。差额来自 V1.5 把两个 zeroEB value arrays 都按完整 `n` 分配，以换掉正式阶段中的数据相关 allocation，见[full-capacity arrays](cpszg_2d.cu#L1547-L1551)。

对 ANS，令 `s=256×ceil(n/256)`、四个 config 的最大输出分别为 `M_i`；persistent workspace 的额外显式分配为 `4s+(6n+64 MiB)+ΣM_i+4×sizeof(size_t)`，再加 manager 内部 allocation。Ocean 的四个对齐 byte planes 为 `34,560,000 B`、固定 scratch 为 `118,948,864 B`、output-size array 为 `32 B`，所以在尚未计入 `ΣM_i` 与 manager 内部分配前，已增加 `153,508,896 B = 146.397 MiB`。因此“预分配消除计时内 allocation”是用更高 steady live memory 换延迟边界，本文给出的是源码可见下界，不是实测 peak VRAM。

### 7. Radius mismatch 是确定性错误，不是数值噪声

两个 compressor 都定义 `RADIUS=512`，见[V1.4 常量](../V1.4/cpszg_2d_v1.4.cu#L27)和[V1.5 常量](cpszg_2d.cu#L31)，并在[V1.4 活动调用](../V1.4/cpszg_2d_v1.4.cu#L1122-L1135)与[V1.5 活动调用](cpszg_2d.cu#L1799-L1808)传给 tile Lorenzo；decoder 却定义 `kRadius=4096`，见[decoder 常量](decpszg_2d.cu#L20-L23)，再把它传给 U/V inverse，见[U/V inverse](decpszg_2d.cu#L588-L639)。Forward 保存 `candidate=delta+R_s`，inverse 先计算 `outlier+eq−R_d` 再做二维 prefix sum，因此普通量化 residual 固定偏 `512−4096=-3584`；tile 内 0-based `(x,y)` 的最终偏移为 `-3584×(x+1)×(y+1)×2EB_tile`，16×16 右下角系数恰为 `-1,835,008×EB_tile`，与 verifier 的 U 最大绝对误差直接吻合。

96-byte header 只记录 magic、尺寸、EB、payload/counts、codec、Lorenzo variant/tile 和 blob lengths，见[container header](../cucpsz_2d_format.hpp#L13-L29)，没有 radius 或可用于兼容选择的 format version。因此 decoder 能在没有结构错误的情况下返回 0，却静默产生错误值。直接把全局常量永久改为 512 可能破坏旧 radius-4096 文件；稳健修复应版本化格式、写入 quant radius，并让 decoder 按文件选择，同时保留显式 legacy 兼容策略。

## 限制

- 只测试 Ocean 一组输入、RTX 3080 和一套 CUDA/nvCOMP；ANS 对 byte 分布、chunk size、GPU 和库版本敏感，具体倍数不能外推。
- GPU clocks 未锁定，四批固定串行执行；每批内部 AB/BA 平衡且两个顺序子组方向没有反转，但各批 V1.4 baseline 漂移，所以不能跨批直接相减 stock/no-warm 均值。
- `total` 只打印到 0.001 ms，且数据存在长尾；报告保留原始数据、异常日志、中位数、胜场、顺序分层和正态近似区间，不把 3σ 过滤当成普适统计模型。
- V1.5 HF 的名义 kernel subtotal 双计并发 encode 的重叠，V1.4/V1.5 codec helper wall 又有不同 setup/D2H 边界；HF 的真实 device critical-path 版本差异不能从这些字段精确求出。
- Process wall 使用独立新进程，只代表当前单文件 CLI；没有测量上层在同一进程复用一个正式 workspace 处理多输入的 steady-state throughput。
- 没有采集动态 NCU，因此静态 register/shared-memory 只能证明共同 kernel 编译资源相同，不能提供动态 occupancy、cache 或 DRAM 流量归因。
- 诊断补丁没有改动生产源码；stock round-trip 的结论仍是 FAIL。decoder 总以 [8192 workspace](../gpu_huffman_bridge.cu#L208-L235)读取 V1.4 的 bklen-1024 HF blob，而 cuSZ decode 按[文件 header 提供的布局](../../../external/cusz/codec/hf/src/hf_hl.cc#L187-L194)取 bitstream/reverse book；本轮 Ocean 大文件经 radius 修正后通过，但小 payload 的边界兼容性尚未专项测试。
- 原始 configure/build/patch 没有同期 command transcript；归档明确把 CMake cache 标为 post-run capture，并以 exact commit snapshot、source before/after hashes、binary hashes、patch dry-run 和 loader records 交叉约束，不把事后复现脚本冒充本轮执行记录。

## 最终结论

- Stock `total` 显示 HF `1.554x`、ANS `3.174x`，但 V1.5 独有同进程 synthetic warm-up，且 `total` 不是连续 E2E，因此不能把两个数当成纯 V1.5 算法 speedup。
- No-warm 诊断中 pre-codec 持平；HF 名义 total 高 `21.762%`、完整 process wall 高 `1.606%`，没有 HF 加速证据。下一步应做 `bklen=8192→1024` 单变量消融；测双 stream critical path 时需建立共同起点依赖，并让 timing stream 等待两侧 completion event 后再记录 stop，或使用同步后的统一边界 host wall。
- No-warm ANS subtotal 低 `82.243%`、名义 total 低 `58.040%`，92/92 个保留 pair 都由 V1.5 获胜，在 split+`manager.compress` 事件小计口径下提供强且一致的收益证据；但当前 CLI 每次重新构造 workspace，完整 process wall 仍未检出收益，应在多帧复用场景重新测同边界 amortized E2E。
- HF 文件因 bklen 过宽增加 28,672 B，ANS 文件不变；压缩容器的结构/计数不变量与 radius-512 诊断恢复结果均跨版本/codec 一致。
- 当前 stock decoder 的 radius 4096 与 compressor 512 不匹配，四种文件均 verifier FAIL；应优先把 radius/version 写入文件协议并修复 decoder，再讨论部署性能。
