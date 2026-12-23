# 第二轮图片预处理实测 · 2026-12-23

[三轮中位数、范围、延迟和内存明细](vision-2026-12-23-round2.csv) · [样本来源、许可和处理方法](vision-2026-12-23.md)

Intel 单线程上，224×224 的 RGB 和 RGBA 等比缩放、补边、归一化、写入 NCHW 合计分别从 3,019 和 2,042 图/s 提升到 10,254 和 7,342 图/s。输入为已解码的像素。四线程从 JPEG 解码到 640×640 NCHW 的吞吐在 Intel 上下降 4.0%，AMD 上增加 0.4%。

## 基线和环境

以第二轮开始时的 `artifacts/round2/frozen/src/Maomi.LLM.Image` 为基线，包含第一轮所有本地改动。每个平台使用相同的基准程序、解码后端及依赖，仅切换通用图片库。下表中的构建标识为图片库 DLL 的 SHA-256 前 16 位。原始目录相对于 `artifacts/round2/image`。

| 平台 | 进程可用逻辑 CPU | 基线 | 候选 | 目录 |
|---|---|---|---|---|
| i5-13600KF，Windows 11，.NET 11.0.0，AVX2，试验 A | 0、2、4、6 | 69fed34480968f77 | b83d3e2ec9bb8a1c | intel-4p |
| 同机，最终 B | 0、2、4、6 | 69fed34480968f77 | 909af495b2cd9576 | intel-4p-b |
| Ryzen 7 8745H，Linux x64，.NET 10.0.3，AVX-512 | 0–3 | 2fadf96396358f40 | 61f77841fb8a9de9 | linux/amd |
| 同机，关闭 AVX-512 | 0–3 | 2fadf96396358f40 | 61f77841fb8a9de9 | linux/amd-avx2 |

每个组合以独立的 Release JIT 进程运行 3 轮，第二轮逆序测试。首调后预热 24 次。输入取 TensorFlow flower_photos 留出集，每轮打乱时使用 20261223 加轮次作为种子。单线程像素组预先解码 512 张 JPEG，四线程完整链路组读取 1,024 张内存 JPEG。Windows 将工作线程逐个绑定到性能核，单线程使用逻辑 CPU 0。Linux 使用进程亲和性，操作系统在指定四核内调度线程。AMD 关闭 AVX-512 的补充实验每组取前 128 张，仅比较同组的基线和候选。

## 正式结果

![512 张照片在单线程下生成 RGB NCHW 的三轮中位吞吐与极值范围](vision-2026-12-23-round2.svg)

各列为基线 → 最终 B 的每秒图片数，取三轮中位数并四舍五入。单项转换按原始尺寸执行。双线性缩放直接输出 640×640 RGB24，补边按原比例缩放后居中填充 114。融合路径输出 RGB FP32 三平面。

| 操作 | Intel AVX2 | AMD AVX-512 | AMD AVX2，128 张 |
|---|---:|---:|---:|
| 224 RGB 融合 | 3,019 → 10,254 | 9,582 → 9,312 | 2,750 → 7,251 |
| 224 RGBA 融合 | 2,042 → 7,342 | 5,087 → 7,760 | 2,181 → 6,646 |
| 320 RGB 融合 | 3,072 → 6,233 | 6,644 → 6,590 | 2,753 → 4,804 |
| 320 RGBA 融合 | 2,611 → 7,399 | 5,730 → 8,076 | 2,541 → 5,880 |
| 640 RGB 融合 | 2,583 → 2,624 | 2,173 → 2,172 | 2,008 → 2,041 |
| 640 RGBA 融合 | 1,829 → 2,328 | 2,140 → 2,413 | 1,674 → 1,958 |
| 不透明 RGBA → RGB | 28,882 → 43,337 | 39,878 → 67,175 | 35,989 → 54,724 |
| RGB 双线性 | 1,396 → 1,377 | 484 → 511 | 437 → 434 |
| RGB 补边 | 1,538 → 1,562 | 616 → 616 | 470 → 466 |
| JPEG → 640 NCHW，4 线程 | 4,119 → 3,953 | 3,890 → 3,908 | 2,750 → 2,775 |

- Intel 224 RGB 的 P95 从 0.409 降至 0.110 ms，RGBA 从 0.617 降至 0.183 ms。两项托管分配由 62 和 74 增至 87 B/图，包含工作线程首次租用的数组。640 RGB、RGBA 分配均为 283 B/图。去 Alpha 的 P95 从 0.060 降至 0.039 ms。
- Intel 四线程 JPEG 全链路三轮基线分别为 3,703、4,119、4,268 图/s，候选为 3,957、3,953、3,906 图/s。P95 从 1.724 升至 1.811 ms，P99 从 2.067 升至 2.863 ms，分配量均约 9,611 B/图。每轮区间有重叠，长批次复测见下文。AMD 默认四线程 P95 为 1.787 → 1.785 ms。
- AMD 默认指令集已有 VBMI 缩小路径，RGB 224 和 320 的吞吐分别下降 2.8% 和 0.8%。RGBA 224、320 和 640 分别提高 52.5%、40.9% 和 12.7%。

## Intel 四线程长批次复核

保持相同二进制、核绑定和输入清单，使用全部 3,539 张留出照片，10 轮各跑两个版本，奇数轮先运行基线、偶数轮先运行候选。每轮进程重新启动并预热。候选 6 轮更快、4 轮更慢，逐轮比值变化范围 −4.86% 至 +4.37%。吞吐中位数由 4,074.84 提升到 4,095.99 图/秒，P95 从 1.7690 到 1.7699 ms，P99 从 3.1046 到 3.2213 ms。进程 CPU 中位数由 3,390.63 增至 3,398.44 ms。35,390 对输入顺序与逐图抽样值一致。短批次的吞吐下降未能稳定复现，P99 在两组中均增加。

[20 个进程的记录](../VisionCpu/round2-results/image-bulk.csv)对应归档内的 `artifacts/round2/image/intel-bulk`。在仓库根目录执行 `python -B artifacts/round2/image/recheck_full.py`，使用同一矩阵脚本的四线程 photo 组合。已有结果时使用新的输出目录名。

## 代码与撤回的试验

1. AVX2 原先在源图宽于目标时退回逐像素横向插值。现在用两个独立的 16 字节窗口，每个窗口选择相邻两个目标像素对应的左右端点，按通道交织后执行原有双精度插值。RGB24 最多支持 3 倍横向缩小，RGBA32 最多 2 倍。更大倍率继续走原路径，保留 2、3、4、6 倍等整数缩小的优先处理。其余混合通道写回循环启用 JIT 优化。
2. 不透明四通道转三通道时，每批同时检测 32 个 Alpha 值。四个 24 字节有效输出用重叠写入，行末至少保留三个像素，尾段严格在有效区域内结束。出现透明像素时按背景色重新合成。行透明度扫描也改为每次检测 128 字节。
3. RGB 等比缩放补边仅填充内容矩形外部和行间距。试验 A 还把独立 RGB 放大改为按四像素预排通道和权重，Intel 双线性从 1,410 降至 1,177 图/s，补边从 1,535 降至 1,293 图/s，分配量分别增加约 97、145 B/图。最终 B 已撤回这个分支。试验 A 的源码和测量保存在 `intel-4p`。

## 正确性与复现

Windows 对 512 张留出照片和全部 192 张混合格式变体，分别按 224、320、640 校验 2,112 个输入尺寸组合。每张校验 SkiaSharp 与默认解码的 RGBA 像素、RGB 分步补边后 ToNchw 与通用直接解码到张量的所有元素、坐标和 CSV 哈希。三对 CSV 均逐字节相同。另对 3,859 张输入校验 RGB、灰度、最近邻完整哈希，结果与上轮一致，CSV SHA-256 为 `2152ef58d9789d611e331c227871c4f735a8b3e0b76e0a55e2163e2b063566c1`。两台机器四个矩阵共 54,528 对逐图计时记录的顺序和抽样值相同，Linux 本轮采用抽样校验。

Windows 上通用库 .NET 8、9、10、11 Release 编译通过。独立测试工程链接仓库的 ImageConversionTests、ImagePreprocessingTests 和测试框架，默认、关闭 AVX2、关闭全部硬件加速三种模式各通过 23 项。覆盖带行间距和首尾保护字节的写入、四通道顺序、末段透明、非整数缩小、取消及预热后分配。

以下命令在仓库根目录执行。使用上轮的清单和基准依赖，基线与候选的库源码分别在 `artifacts/round2/image/baseline` 和 `library` 中。重测时选择新的目录名，保留已收集的原始数据。

```powershell
$bench = 'benchmarks/Maomi.LLM.Image.Benchmarks'
$data = 'artifacts/round2/image'
python "$bench/vision_matrix.py" verify $data --profile image-round2 --cpus 12,13,14,15
python "$bench/vision_matrix.py" run $data --profile image-round2 --cpus 0,2,4,6 --rounds 3 --name intel-replay
& "$data/opt/Maomi.LLM.Image.Benchmarks.exe" --vision artifacts/image/hybrid/all.tsv verify-operations 1 640 "$data/replay-operations.csv"
Get-FileHash "$data/replay-operations.csv",artifacts/image/hybrid/opt-operations.csv
```

Linux 在 `~/vision-image-round2` 运行，源图片沿用 `/tmp/vision-image-20261223`。使用 .NET 10 的基准宿主和相同的解码依赖，基线、候选分别载入对应的 net10.0 图片库。

```bash
python3 vision_matrix.py run . --profile image-round2 --cpus 0,1,2,3 --rounds 3 --name amd-replay
DOTNET_EnableAVX512=0 python3 vision_matrix.py run . --profile image-round2 --cpus 0,1,2,3 --count 128 --rounds 3 --name amd-avx2-replay
```

在 Windows 仓库根目录执行 `python benchmarks/Maomi.LLM.Image.Benchmarks/vision_plots.py artifacts/round2/image benchmarks/Maomi.LLM.Image.Benchmarks --round2` 可从四个原始目录重新生成图表和 CSV。

每个结果目录的 `environment.json` 记录构建和输入清单哈希，`runs.csv` 保存每轮指标，`summary.csv` 为三轮汇总。每批的 TSV、CSV、JSON 依次保留输入顺序、逐图时延与校验值、批次的 CPU、内存及 GC 信息。
