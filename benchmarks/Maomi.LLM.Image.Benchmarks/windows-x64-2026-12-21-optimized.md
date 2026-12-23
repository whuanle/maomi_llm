# 图像解码与缩放优化对照测试

2026-12-21 · Windows 11 x64 · Intel i5-13600KF · .NET 11.0.0 · Release win-x64 · SkiaSharp 4.159.0

本次以修改前保存的 DLL 为基线，重新交替测量三个版本。[上一轮报告](windows-x64-2026-12-21.md) 的吞吐仅作历史参考。

## 如何选择接口

- 需要长期保存解码结果或排队异步处理时继续用 `Decode`。现有调用自动获得缩放优化，单并发吞吐从 550 提升到 631 张/秒。
- 同步处理连续图片时，每个工作线程准备一块独立的像素缓冲区，使用 [DecodeInto](../../src/Maomi.LLM.Image.SkiaSharp/SkiaImageDecoder.cs)。本机 8 并发吞吐达到 3,364 张/秒，采样峰值工作集为 110 MiB。14 并发吞吐中位数更高，波动也更大。

```csharp
// 已知输入最多 1920 × 1080 像素，目标为 RGB24。
byte[] pixels = new byte[1920 * 1080 * 3];
byte[] resized = new byte[640 * 640 * 3];
float[] tensor = new float[640 * 640 * 3];
foreach (string path in paths)
{
    using var stream = File.OpenRead(path);
    ImageView source = SkiaImageDecoder.DecodeInto(stream, pixels);
    ImageProcessor.Letterbox(in source, resized, 640 * 3, 640, 640, 114);
    var input = new ImageView(resized, 640, 640, 640 * 3, ImagePixelFormat.Rgb24);
    ImageTensorConverter.ToNchw(in input, tensor);
    // 在下一轮覆盖缓冲区之前消费本次结果。
}
```

`DecodeInto` 也接受压缩图片的 `ReadOnlySpan<byte>`。返回的 `ImageView` 借用目标缓冲区，仅覆盖有效像素。像素缓冲区按源图尺寸和目标像素格式计算，长度不足或与输入重叠会抛出 `ArgumentException`。解码失败后应丢弃目标内容。

## 同机交替对照

TensorFlow flower_photos 共 3,670 张 JPEG，输入共 382,129,582 像素。每轮从文件流解码为 RGB24，双线性等比缩放和填充至 640×640，按 1/255 转为 NCHW float32。计入文件访问和预处理，未运行模型推理。各版本均复用缩放和张量缓冲区，`DecodeInto` 额外为每个并行工作分区从数组池租用 1 MiB 解码缓冲区，数据集中最大 RGB24 图像为 663,000 字节。

两个构建各预跑一轮。正式测试每组 5 个独立进程，轮换版本顺序，共 45 轮。吞吐括号内为最小值和最大值，其余指标均为中位数。每组增幅相对于相同并发的旧版。机器上另有视频基准进程，约占一个逻辑核。

| 并发 | 版本 | 张/秒（范围） | 吞吐增幅 | 托管分配 B/图 | 峰值工作集 MiB | Gen 2 GC 次数 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 旧版 | 549.7（548–550） | — | 317,565 | 81.7 | 99 |
| 1 | 新版 Decode | 630.7（629–634） | 14.7% | 317,401 | 78.7 | 98 |
| 1 | 新版 DecodeInto | 640.7（637–647） | 16.6% | 5,229 | 56.8 | 1 |
| 8 | 旧版 | 2,723.9（2,561–2,841） | — | 341,780 | 422.2 | 9 |
| 8 | 新版 Decode | 2,827.0（2,679–3,121） | 3.8% | 341,895 | 428.2 | 9 |
| 8 | 新版 DecodeInto | 3,364.2（2,880–3,464） | 23.5% | 32,155 | 110.4 | 3 |
| 14 | 旧版 | 3,126.0（2,902–3,410） | — | 365,438 | 689.6 | 6 |
| 14 | 新版 Decode | 3,272.5（2,873–3,633） | 4.7% | 364,150 | 708.6 | 5 |
| 14 | 新版 DecodeInto | 3,583.4（2,860–3,962） | 14.6% | 54,382 | 161.5 | 3 |

原接口仍为每张图片分配独立像素数组。8 并发下采用 `DecodeInto`，相对旧版每图托管分配下降 90.6%，相对新版 `Decode` 吞吐增加 19.0%。托管分配统计包含缓冲池初次租用、流和运行时开销，不含原生 Skia 分配。工作集约每 20 ms 采样一次，可能遗漏瞬时峰值。

## 缩放与正确性

- [ImageResizer](../../src/Maomi.LLM.Image/ImageResizer.cs) 在检查 `X86Base.IsSupported` 后才读取 CPU 厂商。无法读取时走标量路径。保留 AMD 原有分支。本轮没有在 AMD 或 ARM 主机上测速。
- 非 AMD x86/x64 上的 AVX2 和 SSE4.1 路径并行处理 RGB24/BGR24 三通道，保留双精度插值和舍入规则。行尾切换标量，灰度 gather 也检查较短的底行。
- 原接口单并发下，3,670 张图的 Letterbox 累计耗时从 2,141 ms 降至 1,298 ms（−39.4%）。8 并发从 4,073 ms 降至 3,440 ms。14 并发从 6,382 ms 增至 6,617 ms（+3.7%）。多线程累计时间包含调度等待，高并发下原接口的吞吐范围有重叠。
- 分别对 3,670 张图的 RGB24、Letterbox 和 NCHW 完整字节计算 SHA-256。三个版本逐张相同。11 个 JPEG/PNG 小样本在关闭硬件指令后也与原始基线一致。
- 关闭 `DOTNET_EnableHWIntrinsic` 和 `DOTNET_TieredCompilation` 后，旧版预处理测试有 3 项失败。修复后默认、关闭 AVX2、关闭全部 .NET 硬件指令与分层编译三种配置各通过 21 项图像测试。两个库均通过 .NET 8、9、10、11 的 Release 构建。

## 复测

数据准备见 [README](README.md)。在仓库根目录执行，输出到独立时间戳目录。历史二进制、逐图哈希、45 份原始 JSON、`summary.py` 与 `summary.csv` 保存在本机 `artifacts/image-benchmark/opt-20261221-1404/`。

```powershell
$b = 'benchmarks/Maomi.LLM.Image.Benchmarks'
$data = 'artifacts/image-benchmark/datasets/tensorflow-flowers/flower_photos'
$out = "artifacts/image-benchmark/compare-$(Get-Date -Format yyyyMMdd-HHmmss)"
dotnet build $b -c Release -r win-x64
if ($LASTEXITCODE) { throw 'Build failed' }
$exe = "$b/bin/Release/net11.0/win-x64/Maomi.LLM.Image.Benchmarks.exe"
& $exe --dataset $data "$out/warmup.json" 8 file model-input
foreach ($i in 1..5) {
    foreach ($dop in 8,14,1) {
        $modes = if ($i % 2) { 'model-input','model-input-reuse' } else { 'model-input-reuse','model-input' }
        foreach ($mode in $modes) {
            & $exe --dataset $data "$out/$mode-$dop-$i.json" $dop file $mode
            if ($LASTEXITCODE) { throw "Failed $mode $dop $i" }
        }
    }
}
```
