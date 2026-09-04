# V1.2 相对 V1.1 的性能与源码分析

测试时间：2026-09-04 UTC。

## 结论

按照 V1.1–V1 报告的测试方式，V1.1 和 V1.2 各预热 5 次、正式运行100 次，奇偶 pair 交换运行顺序，并直接比较两个程序各自打印的压缩阶段时间。

按预先规定的 3σ 规则删除硬件波动样本后，V1.1 的平均 `total` 为`7.80696 ms`，V1.2 为 `3.45341 ms`：

```text
V1.2 平均节省时间 = 7.80696 - 3.45341 = 4.35355 ms
V1.2 耗时下降     = 4.35355 / 7.80696 = 55.765%
V1.2 相对加速     = 7.80696 / 3.45341 = 2.26065x
```

删除任一版本含异常样本的 pair 后保留 98 个完整配对，V1.2 总时间在98/98 个配对中更短。按照程序输出，V1.2 的主要收益依次来自 Huffman、Lorenzo、derive、Tile-EB reduction 和删除独立 tile pack。本轮 V1.2 在derive 前增加了不计时的显存 warm-up，因此 derive 不再是变慢阶段。

## 测试条件与方法

- Git HEAD：`409ddd8fb8857ecbf2fabe0a5c3ed1b8b4fa1d87`。
- GPU：NVIDIA GeForce RTX 3080，Compute Capability 8.6，驱动 610.88。
- CUDA：12.6.85。
- 构建：Release，`sm_86`；测试前从当前源码重新构建 V1.1/V1.2。
- 输入：`uf.dat`、`vf.dat`，float32，`2400 x 3600`，U/V 各 8,640,000 个值，总原始大小 69,120,000 bytes。
- 参数：`max_relative_eb=0.1`、`RADIUS=512`、`16x16` Lorenzo tile。
- 每版先预热 5 次，随后正式运行 100 次；预热不计入结果。
- 奇数 pair 使用 V1.1→V1.2，偶数 pair 使用 V1.2→V1.1；每版位于 position 1/2 各 50 次。
- 每次运行都是一个新进程。先保留全部 100 次原始输出，再分别计算 V1.1、V1.2 的初始 `total` 算术平均值与样本标准差。
- 固定异常值规则为 `|total - 初始平均值| > 3 × 初始样本标准差`。阶段主表删除对应版本的异常运行；配对统计则删除任一版本含异常运行的整个 pair。
- 该规则只检查 `total`，不按单个阶段挑选样本，也不迭代反复删除。
- 主表使用过滤后程序输出的算术平均值；未过滤结果和每个删除项同时保留。
- 以测试开始时的当前工作区源码为准，本轮测试执行期间不再修改任何 `.cu`、`.cuh` 或构建源码。测试前后四个关键文件的 SHA-256 保持不变。

本轮测试的 V1.2 已在 derive 开始 event 前分配并清零一个 `num_elements*sizeof(T)=34,560,000 bytes` 的 warm-up buffer。该 `cudaMalloc/cudaMemsetAsync` 不计入程序打印的 `derive_eb` 或 `total`。V1.2 主文件 SHA-256 为 `92c894b689cabdb7867f47c137b167663f339fdd7f317be46548d0a686d1f84b`。

最终测试批次中，当前源码的 V1.2 Huffman `bklen` 为 `1024`，V1.1 为 `8192`。测试使用的 `gpu_huffman_bridge.cu` SHA-256 为 `c6117607bf29e167736d391eec3db1e6e5c8eacc79d898c94d96c8d70815d9ad`。

原始日志和统计文件位于：

- [测试脚本](../../../build/benchmarks/v11-v12-warmup-100runs-20260904T125445Z/run_100.sh)
- [原始 100 次结果](../../../build/benchmarks/v11-v12-warmup-100runs-20260904T125445Z/measured_results.csv)
- [过滤后结果](../../../build/benchmarks/v11-v12-warmup-100runs-20260904T125445Z/measured_results_filtered.csv)
- [异常值及阈值](../../../build/benchmarks/v11-v12-warmup-100runs-20260904T125445Z/outliers.csv)
- [过滤后统计量](../../../build/benchmarks/v11-v12-warmup-100runs-20260904T125445Z/averages_filtered.csv)
- [过滤后版本差值](../../../build/benchmarks/v11-v12-warmup-100runs-20260904T125445Z/comparison_filtered.csv)
- [过滤后配对结果](../../../build/benchmarks/v11-v12-warmup-100runs-20260904T125445Z/paired_summary_filtered.csv)
- [完整日志](../../../build/benchmarks/v11-v12-warmup-100runs-20260904T125445Z/logs/)

V1.1/V1.2 各 100 份正式日志均包含一组完整计时，没有发现 CUDA 错误或运行失败。

## 异常值判定与删除结果

初始 100 次的 `total` 分布与 3σ 阈值如下：

| 版本 | 初始平均（ms） | 初始样本标准差（ms） |   允许范围（ms） |
| ---- | -------------: | -------------------: | ---------------: |
| V1.1 |        7.83616 |              0.54395 | 6.20430–9.46802 |
| V1.2 |        3.51907 |              0.77494 | 1.19426–5.84388 |

共有 2 次运行超出对应版本的 3σ 范围：

| 版本 | pair | position | `total`（ms） | 主要波动阶段                |
| ---- | ---: | -------: | --------------: | --------------------------- |
| V1.1 |   26 |        2 |          10.727 | derive 5.069 ms             |
| V1.2 |   45 |        2 |          10.019 | derive 3.927、land 4.080 ms |

因此阶段平均值使用 V1.1/V1.2 各 99 次正常样本。配对结果删除 pair 26、45，保留 98 个完整配对。未过滤时两版平均 `total` 为`7.83616/3.51907 ms`，加速比为 `2.22677x`；过滤后为`7.80696/3.45341 ms`，加速比提高到 `2.26065x`。

## 过滤后平均性能

差值定义为 `V1.2 - V1.1`。负数表示 V1.2 更快，正数表示 V1.2 更慢。加速比统一定义为 `V1.1 / V1.2`。

| 阶段            |   V1.1 平均（ms） |   V1.2 平均（ms） |   V1.2−V1.1（ms） |      V1.2 耗时变化 |           加速比 |
| --------------- | ----------------: | ----------------: | -----------------: | -----------------: | ---------------: |
| derive_eb       |           2.03346 |           1.31651 |           -0.71696 |           -35.258% |           1.545x |
| land_data       |           0.15827 |           0.12121 |           -0.03706 |           -23.416% |           1.306x |
| eb_zero         |           0.74952 |           0.67633 |           -0.07318 |            -9.764% |           1.108x |
| uniform_eb      |           0.29358 |           0.12739 |           -0.16618 |           -56.606% |           2.304x |
| Lorenzo         |           1.40859 |           0.26119 | **-1.14739** | **-81.457%** | **5.393x** |
| Huffman         |           3.07024 |           0.95065 | **-2.11960** | **-69.037%** | **3.230x** |
| tile_eb pack    |           0.09329 |           0.00000 |           -0.09329 |          -100.000% |           已消除 |
| **total** | **7.80696** | **3.45341** | **-4.35355** | **-55.765%** | **2.261x** |

程序打印的平均吞吐率由 `8.27293 GiB/s` 提高到 `18.86253 GiB/s`，增加`10.58960 GiB/s`，平均输出值提高 `128.003%`。

阶段平均值显示，V1.2 在 land、zero-EB、uniform、Lorenzo、Huffman 和tile pack 上合计减少约 `3.63671 ms`，derive 再减少 `0.71696 ms`，阶段差值之和为 `4.35367 ms`。它与 `total` 的实测差值 `4.35355 ms` 相差约`0.00012 ms`，来自每次日志只打印三位小数。

## 样本分布

| 版本 | 平均（ms） | 中位数（ms） | 样本标准差（ms） |   范围（ms） |
| ---- | ---------: | -----------: | ---------------: | -----------: |
| V1.1 |    7.80696 |      7.74200 |          0.46127 | 6.944–9.322 |
| V1.2 |    3.45341 |      3.35400 |          0.41375 | 2.762–5.039 |

98 个保留配对的 `V1.2 - V1.1` 平均值为 `-4.35338 ms`，中位数为 `-4.31200 ms`，V1.2 在 98/98 个配对中更快。位置拆分结果如下：

| 版本 | position 1 平均（ms） | position 2 平均（ms） |
| ---- | --------------------: | --------------------: |
| V1.1 |               7.83316 |               7.78022 |
| V1.2 |               3.45620 |               3.45057 |

## 各阶段性能差异与源码原因

### 1. derive_eb：V1.2 快 1.545x

V1.1 的 derive kernel 同时输出逐点 float EB 和 exponent ID：

```cpp
dEb_U[index] = temp;
eq_dEb_U[index] = id;
dEb_V[index] = temp;
eq_dEb_V[index] = id;
```

源码：[V1.1 derive 输出](../V1.1/cpszg_2d_v1.1.cu#L323-L365)。

V1.2 保留相同的临界点误差界计算，但只输出 U/V exponent ID：

```cpp
eq_dEb_U[index] = id;
eq_dEb_V[index] = id;
```

源码：[V1.2 derive 输出](cpszg_2d_v1.2.cu#L316-L349)。这从数据流上删除了两个长度为 `n` 的 float 输出，共 `2 × 8,640,000 × 4 = 69,120,000`bytes 的全局写入。

### 2. land_data：V1.2 快 1.306x

V1.1 对每个 land 点写两个 ID 和两个 float EB：

```cpp
eq_dEb[i]   = land_id;
eq_dEb_V[i] = land_id;
dEb_U[i]    = land_eb;
dEb_V[i]    = land_eb;
```

V1.2 已经不保存完整 float EB，只写两个 ID：

```cpp
eq_dEb[i]   = land_id;
eq_dEb_V[i] = land_id;
```

源码：[V1.1 land](../V1.1/cpszg_2d_v1.1.cu#L950-L972)，[V1.2 land](cpszg_2d_v1.2.cu#L865-L884)。在本数据的 2,834,141 个 land点上减少两次 float 写入，对应平均时间由 `0.15827 ms` 降到`0.12121 ms`。

### 3. eb_zero：V1.2 快 1.108x

两版都执行相同的主体流程：生成 U/V flag、bitmask 和 count，执行两个长度为`n` 的 `thrust::exclusive_scan`，再运行两个 compact kernel。调用链分别位于[V1.1 zero-EB](../V1.1/cpszg_2d_v1.1.cu#L978-L1013) 和[V1.2 zero-EB](cpszg_2d_v1.2.cu#L890-L920)。

差异是 V1.1 的融合 kernel 还接收 `eb_U/eb_V`，对每个位置读取 float EB，并在小于阈值时写回 replacement EB：

```cpp
if (eb_U[i] <= threshold) eb_U[i] = replacement_eb;
if (eb_V[i] <= threshold) eb_V[i] = replacement_eb;
```

源码：[V1.1 fused zero-EB](../V1.1/fused_ebzero_kernel.cuh#L7-L45)。V1.2删除了这两个完整 float 数组的访问，只处理 ID、flag、mask 和 count：[V1.2 fused zero-EB](fused_ebzero_kernel.cuh#L7-L38)。因此平均时间由`0.74952 ms` 降到 `0.67633 ms`。

### 4. uniform_eb：V1.2 快 2.304x

V1.1 对 U/V 分别启动一次 `kernel_uniformize_tile_eb`。每个 kernel 使用 `16×16=256` 个 32-bit shared-memory slot 做树形最小值归约，随后把 tile 最小 ID 和重建后的 float EB 广播写回每个有效点：

```cpp
eq_eb[i] = tile_id;
eb[i] = (1ULL << (2 * tile_id)) * threshold;
```

源码：[V1.1 reduction](../V1.1/tile_uniform_eb.cuh#L7-L43)，[两次调用](../V1.1/cpszg_2d_v1.1.cu#L1017-L1030)。

V1.2 用一个 paired kernel 同时归约 U/V，并将 shared-memory 树形归约改为两级 warp-shuffle 归约。每个 warp 先通过 `__shfl_down_sync` 直接交换寄存器中的 U/V 局部最小值，再由 lane 0 把每个 warp 的结果写入 shared memory。整个 block 只需一次 `__syncthreads()`，随后由 warp 0 再做一次 shuffle 归约。相比之下，V1.1 的每个 kernel 都需要一次初始同步和 8 轮 shared-memory 树形归约同步。

归约完成后，V1.2 只将两个最小 ID 写入 compact tile 数组：

```cpp
tile_eq_dEb_U[tile_id] = min_U;
tile_eq_dEb_V[tile_id] = min_V;
```

源码：[V1.2 paired reduction](tile_uniform_eb.cuh#L5-L52)，[调用](cpszg_2d_v1.2.cu#L928-L942)。对于 `2400×3600` 和 `16×16` tile，每个分量只输出：

```text
ceil(2400 / 16) × ceil(3600 / 16)
= 150 × 225
= 33,750 个 Eq2 元素
= 33,750 × sizeof(Eq2) bytes
```

本次测试的 `Eq2` 为 `uint8_t`，所以实际是每个分量 `33,750 bytes`，U/V 合计 `67,500 bytes`。

V1.2 的加速来自三项改动的叠加：U/V 两次 kernel 合并为一次 paired kernel；warp shuffle 减少 shared-memory 读写和 block 级同步；以及不再向 8,640,000 个位置广播 ID 和 float EB。这些改动共同使该阶段的时间从 `0.29358 ms` 降到 `0.12739 ms`，整体加速 `2.304x`。

该计时比较的是 V1.1 和 V1.2 的完整 `uniform_eb` 实现，因此不能从现有数据中分离 warp shuffle、kernel 合并和减少全局内存写入各自的单独贡献。若要量化 shuffle 本身的收益，需要保持输入、输出和 kernel 调用次数不变，只替换归约实现进行 A/B 测试。

### 5. Lorenzo：V1.2 快 5.393x

V1.1 的 Lorenzo kernel 为每个数据点读取一个 float EB，并逐点计算倒数：

```cpp
auto ebx2_r = 0.5 / eb_list[id];
data(0, 0) = round(in_data[id] * ebx2_r);
```

源码：[逐点 EB Lorenzo](../cusz/detail/lproto_c.cuhip.inl#L119-L162)，[V1.1 调用](../V1.1/cpszg_2d_v1.1.cu#L1048-L1071)。U/V 两个完整 EB 输入合计`69,120,000 bytes`。

V1.2 的每个 tile 只由 `(0,0)` 线程读取一个 `uint8_t` EB ID，重建一次 EB及其倒数，再由整个 tile 共享：

```cpp
unsigned int eb_id = tile_eb[tile_id];
T eb = (1ULL << (2 * eb_id)) * threshold;
ebx2_r = 0.5 / eb;
```

源码：[compact Tile-EB Lorenzo](../cusz/detail/lproto_c.cuhip.inl#L169-L208)，[V1.2 调用](cpszg_2d_v1.2.cu#L967-L986)。U/V Tile-EB 输入合计只有`67,500 bytes`，相对 V1.1 的完整 float EB 输入缩小 `1024x`；倒数计算也由近似每点一次变为每 `16×16` tile 一次。该变化对应最大的一项纯数据路径收益：`1.40859 ms → 0.26119 ms`。

### 6. Huffman：程序输出显示 V1.2 快 3.230x

两版使用相同的 GPU histogram kernel 和相同的 PHF encode phase kernel，没有重写 Huffman 编码算法。变化位于外围执行与输出时间的定义。

V1.1 使用一个 stream 和一个 PHF buffer，先完整处理 U，再完整处理 V：

```cpp
encode_decode_u2("eq_U", ...);
encode_decode_u2("eq_V", ...);
```

每个 `encode_ms_out` 使用 host `chrono` 从 histogram 开始计到 encode 完成，包含 histogram、histogram D2H 同步、CPU codebook 构建和完整 encode 调用；主程序再把 U/V 两项相加：

```cpp
hf_ms = hf_encode_ms[0] + hf_encode_ms[1];
```

源码：[V1.1 Huffman bridge](../V1/gpu_huffman_u2_bridge.cu#L23-L67)，[U/V 串行](../V1/gpu_huffman_u2_bridge.cu#L95-L114)，[主程序汇总](../V1.1/cpszg_2d_v1.1.cu#L1155-L1167)。

V1.2 创建 U/V 两个 stream 和两个 PHF buffer，并行运行两个 histogram，并发构建两个 CPU codebook；两个较重的 encode 仍然串行运行：

```cpp
huffman_kernel_time = max(hist_U, hist_V) + encode_U + encode_V;
```

源码：[双 stream histogram](../gpu_huffman_bridge.cu#L670-L730)，[并行 CPU codebook](../gpu_huffman_bridge.cu#L732-L742)，[串行 encode 和 kernel 汇总](../gpu_huffman_bridge.cu#L744-L763)，[V1.2 输出](cpszg_2d_v1.2.cu#L1066-L1078)。

因此按照本报告指定的“直接使用程序打印值”口径，Huffman 项由`3.07024 ms` 降到 `0.95065 ms`，减少 `2.11960 ms`。这个输出差异来自：

1. U/V histogram 从串行变为双 stream 并发；
2. U/V CPU codebook 从串行变为两个 CPU 线程并发；

其中 encode kernel 本身没有换算法。PHF 的 `encode()` 也只是调用同一个`encode_timed()` 实现并传入空计时指针：[PHF encode 实现](../../../external/cusz/codec/hf/src/hf_hl.cc#L31-L97)。

### 7. tile_eb pack：V1.2 删除 0.09329 ms

V1.1 在 uniform 和 Huffman 后再次为 U/V 各启动一次 pack kernel，从完整逐点ID 数组抽取每个 tile 的 ID，平均耗时 `0.09329 ms`：[V1.1 pack](../V1.1/cpszg_2d_v1.1.cu#L447-L487)。

V1.2 的 paired reduction 已经直接生成 compact tile 数组，写文件时只复制这两个数组，不再需要 pack kernel：[V1.2 copy](cpszg_2d_v1.2.cu#L368-L382)。因此 V1.2 输出中没有独立`tile_eb` 阶段，本表按实际 kernel 工作记为 `0 ms`。这不表示 Tile-EB 完全没有时间成本；其 reduction 成本已经计入 `uniform_eb=0.12739 ms`。

## 时间收益与空间代价

### GPU 工作区

V1.1 压缩路径额外分配以下长度为 `n` 的数组：

- `eb_gpu`：`4n` bytes；
- `dEb_U/dEb_V`：`8n` bytes；
- `decomp_buf_U/decomp_buf_V`：`8n` bytes；
- `data_indices`：`4n` bytes。

合计 `24n = 207,360,000 bytes`。源码：[V1.1 allocations](../V1.1/cpszg_2d_v1.1.cu#L885-L905)。

V1.2 删除这些数组，在 Tile-EB 路径中增加两个 33,750-byte compact tile数组：[V1.2 allocations](cpszg_2d_v1.2.cu#L775-L817)。本轮当前源码还在derive 前分配一个 `4n=34,560,000-byte` 测试用 warm-up buffer：[V1.2 warm-up allocation](cpszg_2d_v1.2.cu#L847-L851)。将该 buffer 也作为当前工作区代价计入后，V1.2 相对 V1.1 的理论压缩工作区净减少：

```text
207,360,000 - (67,500 + 34,560,000)
= 172,732,500 bytes
≈ 164.73 MiB
```

这些 allocation 本身不在程序打印的 kernel `total` 中，但较小的工作集直接服务于 uniform 和 Lorenzo 的数据访问优化。当前 `warmup_buf` 是 derive 分支内的局部指针，没有进入`release_compression_workspace`；本测试每次只压缩一次并退出进程，所以不会影响后续样本，但如果同一进程重复调用压缩函数，这块显存会持续累积。该情况属于 kernel 输出口径之外的工作区代价。

### 输出 payload 与文件大小

100 次输出中的 outlier、zero-EB、Tile-EB 和 land 数量完全稳定。当前两版的文件差异只来自 Huffman `bklen`：

| 指标                |             V1.1 |             V1.2 |                  V1.2 变化 |
| ------------------- | ---------------: | ---------------: | -------------------------: |
| U/V outlier 总数    |        1,507,766 |        1,507,766 |                       相同 |
| U/V zero-EB 总数    |          246,689 |          246,689 |                       相同 |
| U/V Huffman payload | 14,101,564 bytes | 14,072,892 bytes |              -28,672 bytes |
| Tile-EB payload     |     67,500 bytes |     67,500 bytes |                       相同 |
| land bitpack        |  1,080,000 bytes |  1,080,000 bytes |                       相同 |
| 特殊值 payload      | 15,208,884 bytes | 15,208,884 bytes |                       相同 |
| 完整文件            | 30,458,044 bytes | 30,429,372 bytes | -28,672 bytes（-0.09414%） |
| 实际文件压缩率      |         2.269351 |         2.271490 |                  +0.09426% |

特殊值 payload 的组成在两版中相同：

```text
outlier index + value
= (719,663 + 788,103) × (4 + 4)
= 12,062,128 bytes

U/V zero-EB bitmask
= 1,080,000 × 2
= 2,160,000 bytes

zero-EB exact value
= (123,344 + 123,345) × 4
= 986,756 bytes

特殊值总计
= 12,062,128 + 2,160,000 + 986,756
= 15,208,884 bytes
```

完整文件分别为：

```text
V1.1 = 96-byte header
     + 14,101,564 Huffman
     + 67,500 Tile-EB
     + 1,080,000 land
     + 15,208,884 special
     = 30,458,044 bytes

V1.2 = 96-byte header
     + 14,072,892 Huffman
     + 67,500 Tile-EB
     + 1,080,000 land
     + 15,208,884 special
     = 30,429,372 bytes
```

源码：[V1.1 book length](../V1/gpu_huffman_u2_bridge.cu#L23-L32)，[当前 V1.2 book length](../gpu_huffman_bridge.cu#L670-L692)，[PHF reverse-book 大小公式](../../../external/cusz/codec/hf/include/hf_impl.hh#L147-L160)。

## 重建结果为什么不应因 V1.2 的这些优化变差

V1.1 先把 tile 最小 EB ID 广播到 tile 内所有位置，再由 Lorenzo 逐点读取；V1.2 直接保存同一个 tile 最小 ID，并在 Lorenzo tile 内共享。两者使用的仍是同一个最小 EB、同一个 `RADIUS=512` 和同一个 Lorenzo 差分公式。Huffman 的stream、codebook 构建顺序和 `bklen` 只改变无损编码表示，不改变解码后的量化符号。

本轮所有性能输出也给出完全相同的计数：

```text
U outlier / zero-EB = 719,663 / 123,344
V outlier / zero-EB = 788,103 / 123,345
Tile-EB              = 33,750 bytes/field
```

因此 V1.2 的本轮性能提升来自 EB 表示、内存访问和执行调度，并不是通过放宽误差界、减少特殊值或改变 Lorenzo/Huffman 数学结果获得的。

## 最终结论

在当前 RTX 3080、当前工作区源码和指定输出比较口径下，V1.2 相对 V1.1：

- 过滤后平均 `total` 从 `7.80696 ms` 降到 `3.45341 ms`；
- 平均减少 `4.35355 ms`，加速 `2.26065x`；
- 保留的 98 个完整配对中赢 98 次；
- 当前相同量级的前置显存 warm-up 条件下，derive 减少 `0.71696 ms`；
- Lorenzo 的 compact Tile-EB 数据路径贡献 `1.14739 ms` 的阶段差值；
- Huffman 打印项贡献 `2.11960 ms` 的阶段差值，来源包括 histogram 并发和两版字段的实际计时定义；Huffman encode kernel 本身没有改写；
- 独立 tile pack 被删除，uniform reduction 加速 `2.304x`；
- 计入当前测试用 warm-up buffer 后，理论压缩工作区仍净减少约 `164.73 MiB`；
- 当前 `bklen=1024` 使完整文件比 V1.1 小 28,672 bytes；其他 payload 数量保持一致。
