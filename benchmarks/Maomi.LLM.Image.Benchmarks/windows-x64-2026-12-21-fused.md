# 从图像解码到 RGB NCHW 的融合预处理

2026-12-21 · Windows 11 x64 · Intel i5-13600KF · .NET 11.0.0 Release · SkiaSharp 4.159.0

在 3,670 张 JPEG 上，把 RGB24 转换、Letterbox 和生成张量合并后，14 并发的吞吐中位数由 3,600 张/秒提高到 4,482 张/秒，采样峰值工作集由 163.1 MiB 降到 130.3 MiB。两条路径都复用缓冲区。

## 接入

```csharp
using Maomi.LLM.Image;

// 假定每张源图最多 1920 × 1080 像素。每个并行工作线程独立复用这两个数组。
byte[] rgba = new byte[1920 * 1080 * 4];
float[] tensor = new float[3 * 640 * 640];
foreach (string path in paths)
{
    using var stream = File.OpenRead(path);
    ImageLetterboxLayout layout = SkiaImageDecoder.DecodeToNchw(stream, rgba, tensor, 640, 640);
    // 推理完成后再覆盖 tensor。使用 layout 的 Left、Top、ScaleX 和 ScaleY 还原坐标。
}
```

[DecodeToNchw](../../src/Maomi.LLM.Image.SkiaSharp/SkiaImageDecoder.cs) 也支持压缩字节。已有 RGB24、BGR24、RGBA32 或 BGRA32 像素时，直接调用 [ImageTensorConverter.LetterboxToNchw](../../src/Maomi.LLM.Image/ImageTensorConverter.cs)。

默认等比双线性缩放，允许放大，填充 114。透明度按背景色先合成，再插值，按原流程舍入到字节精度并乘以 `1f / 255f`。输出为 RGB 顺序的三平面 float32。需要其他归一化参数、插值方式或单独的缩放图时，继续使用分步 API。

Skia 仍会解码整张 RGBA32 图像，调用方需要每源像素 4 字节的独立缓冲区。解码大小限制也按 RGBA32 计算。融合路径省去完整的源 RGB24 和缩放图，缩放过程中缓存两行水平插值结果。对于 640×640 目标，每个工作线程省去一张 1,228,800 字节的缩放图。输入尺寸变化时，应按源图最大像素数设置缓冲区。

## 同一构建的交替对照

TensorFlow flower_photos，3,670 张，382,129,582 源像素。热文件缓存，两个模式各预跑一次。正式计时按并发轮换、交替先后顺序，每轮独立进程。单并发每种模式 4 轮，8 和 14 并发各 6 轮，共 32 轮。包括文件读取与预处理，不含模型推理。后台另有视频基准进程。表中为各列中位数，括号内为实测范围。

| 并发 | 分步（张/秒） | 融合（张/秒） | 提升 | 托管分配 B/图，分步 → 融合 | 峰值 MiB，分步 → 融合 |
|---:|---:|---:|---:|---:|---:|
| 1 | 637（636–638） | 740（725–745） | 16.1% | 5,233 → 4,140 | 56.9 → 54.5 |
| 8 | 3,241（2,812–3,419） | 3,869（3,689–4,163） | 19.4% | 31,583 → 23,292 | 109.4 → 92.4 |
| 14 | 3,600（3,145–3,758） | 4,482（3,974–4,935） | 24.5% | 55,040 → 39,811 | 163.1 → 130.3 |

- `model-input-reuse` 使用 DecodeInto 输出 RGB24，再做 Letterbox、ToNchw。
- `model-input-fused` 使用 DecodeInto 输出 RGBA32，再调用 LetterboxToNchw，便于分别计时。两组每个工作分区均租用 1 MiB 解码缓冲区，本数据集最大的 RGBA32 图为 884,000 字节。应用可直接调用上面的一步接口。
- 托管分配包含数组池初始租用、流与运行时开销，不含原生内存。进程工作集约每 20 ms 采样一次，可能低估短时峰值。复用输出时，预热后的融合转换在单元测试中为 0 B 托管分配。

## 单独验证 SIMD

额外 9 轮只测融合路径，8 并发，每种配置 3 轮，轮换顺序。默认 AVX2 为 3,928 张/秒，仅关闭 AVX2 为 2,535 张/秒，关闭全部 .NET 硬件指令为 2,513 张/秒。开启 AVX2 的吞吐是仅关闭 AVX2 时的 1.55 倍。原生 Skia 的指令选择独立于这些开关。当前仅在这台 Intel 主机上实测。

## 正确性

- 在默认、关闭 AVX2、关闭 .NET 硬件指令三种模式下，直接调用 DecodeToNchw，核对全部 3,670 张源图的宽、高与最终张量的完整 SHA-256。三组逐张匹配之前独立保存的分步结果。
- 三种配置各通过 24 项图像测试。全关硬件指令的测试还关闭了分层编译。覆盖非连续行、奇数宽高、透明度合成、EXIF、动画帧、禁止放大、边界、取消和复用分配。
- 两个库的 .NET 8、9、10、11 Release 构建通过，零警告。

## 复测

从仓库根目录执行。样本准备方法见 [README](README.md)。将最后的 `8` 改为 `1` 或 `14` 即可测其他并发度。完整结果与校验文件位于本机 `artifacts/image-benchmark/fused-20261221-1420/`。

```powershell
$b = 'benchmarks/Maomi.LLM.Image.Benchmarks'
$data = 'artifacts/image-benchmark/datasets/tensorflow-flowers/flower_photos'
$out = "artifacts/image-benchmark/fused-$(Get-Date -Format yyyyMMdd-HHmmss)"
dotnet build $b -c Release -r win-x64
if ($LASTEXITCODE) { throw 'Build failed' }
$exe = "$b/bin/Release/net11.0/win-x64/Maomi.LLM.Image.Benchmarks.exe"
foreach ($mode in 'reuse','fused') {
    & $exe --dataset $data "$out/$mode.json" 8 file "model-input-$mode"
    if ($LASTEXITCODE) { throw $mode }
}
```
