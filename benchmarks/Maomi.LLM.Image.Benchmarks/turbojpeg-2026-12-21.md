# TurboJPEG 和 SkiaSharp 解码基准

2026-12-21 · Windows 11 / Ubuntu 26.04 LTS · x64 Release · SkiaSharp 4.159.0 · libjpeg-turbo 3.2.2

**建议以 JPEG 为主的批处理任务显式使用 [TurboJpegImageDecoder](../../src/Maomi.LLM.Image.TurboJpeg/README.md)。** 当前项目按需引用，保留原有 SkiaSharp 默认路径。两版采用相同的[按通道缩放实现](jpeg-planar-2026-12-21.md)。

## 从文件到 640×640 RGB NCHW

| CPU 和运行时 | SkiaSharp，张/秒 | TurboJPEG 含回退，张/秒 | 增幅 |
|---|---:|---:|---:|
| Intel i5-13600KF · .NET 11.0.0 | 4,943（4,449–5,079） | 5,931（5,730–6,344） | **19.99%** |
| AMD Ryzen 7 8745H · .NET 10.0.3 | 4,223（4,071–4,258） | 5,294（4,733–5,417） | **25.36%** |
| AMD Ryzen 7 8745H · .NET 11.0.0 | 4,122（3,926–4,217） | 5,386（5,117–5,469） | **30.65%** |

包括文件访问、解码、双线性缩放、填充、归一化和 NCHW 排列，不含推理。Intel 自动选择 AVX2，AMD 自动选择 AVX-512。数值为 8 轮中位数和最小至最大值。百分比用未舍入数据计算。

## 从文件到 RGBA32

| CPU 和运行时 | SkiaSharp，张/秒 | TurboJPEG 含回退，张/秒 | 增幅 |
|---|---:|---:|---:|
| Intel · .NET 11 | 7,954（7,865–8,265） | 12,102（11,463–12,469） | **52.14%** |
| AMD · .NET 10 | 6,673（6,049–6,836） | 13,541（12,765–13,757） | **102.92%** |
| AMD · .NET 11 | 6,869（6,001–6,975） | 13,697（13,526–13,849） | **99.40%** |

此项保留打开和读取文件、解码到可复用缓冲区、轻量校验，不做缩放。不能将这里的提升直接用于估算模型推理吞吐。

## 分配和工作集

| 平台 | RGBA32 每图分配 B | RGBA32 峰值 MiB | 完整预处理每图分配 B | 完整预处理峰值 MiB |
|---|---:|---:|---:|---:|
| Intel .NET 11 | 4,960 → 4,576 | 51.96 → 50.73 | 23,440 → 23,190 | 93.04 → 91.88 |
| AMD .NET 10 | 5,138 → 4,800 | 63.12 → 61.79 | 23,661 → 23,487 | 104.39 → 103.58 |
| AMD .NET 11 | 5,121 → 4,783 | 62.02 → 59.93 | 23,714 → 23,462 | 103.38 → 102.29 |

箭头左侧为 SkiaSharp，右侧为 TurboJPEG 含回退。每图分配为进程托管分配总量除以图像数，包含池的初始租用，不包含原生堆分配。工作集按约 20 ms 间隔采样，差值较小。AMD .NET 11 完整流程中，解码累计线程耗时从 4,337 ms 降到 2,305 ms，融合转换从 2,559 ms 增至 3,002 ms。解码加速后，融合转换已占更多时间。阶段累计线程耗时与墙钟计时不同。

## 测试口径与正确性

- 每轮 3,670 张 flower_photos JPEG，382,129,582 个像素，文件模式，8 并发。Windows 使用本地文件缓存，Linux 使用 tmpfs。每组先预热两个后端各一次，再用独立进程交替先后顺序测量各 8 次。两个阶段、三种平台配置共 96 轮正式计时。TurboJPEG 在 48 组配对中均更快。没有修改主机或应用的分层编译配置。
- 每轮实际使用 TurboJPEG 3,658 张，另有 12 张检测到 EXIF 标记，由 SkiaSharp 处理。未启用快速 IDCT 或快速色度上采样。仅使用默认颜色处理的这批 JPEG 做了全量比对，不能据此推断所有色彩配置、渐进式或异常 JPEG 都一致。
- 单独执行逐字节 RGBA32 比较，三组共 11,010 次均一致。完整 NCHW 的 SHA-256 均与 Windows 上保存的分步参考结果一致。原始数据包中的 `verify-*.csv` 按序号、宽、高、是否使用 TurboJPEG、Skia RGBA 哈希、实际 RGBA 哈希、实际张量哈希排列。
- Windows .NET 11 和 Linux .NET 10、11 每组通过 29 项图像测试。覆盖不同像素格式、EXIF、透明 PNG、GIF 帧、不可定位流、缓冲区、截断输入、容量限制和取消。Linux 使用单独编译的同一组图像测试。三个库均通过 .NET 8–11 Release 构建。

## 复测

按[数据集说明](README.md#large-dataset)准备样本。在仓库根目录运行以下 .NET 11 示例。每个工作线程复用 1 MiB 缓冲区，其他数据集若含更大图片需要相应扩容。

```powershell
$project = 'benchmarks/Maomi.LLM.Image.Benchmarks'
$inputDir = 'artifacts/image-benchmark/datasets/tensorflow-flowers/flower_photos'
$outputDir = 'artifacts/image-benchmark/turbo-check'
dotnet build $project -c Release
foreach ($stage in 'decode-reuse','model-input-fused') {
    foreach ($decoder in 'skia','turbo') {
        dotnet run --no-build --project $project -c Release -- --dataset $inputDir `
            "$outputDir/$stage-$decoder.json" 8 file $stage $decoder
    }
}
dotnet run --no-build --project $project -c Release -- --verify-turbo $inputDir "$outputDir/verify.csv"
```

正式测量使用发布目录下的可执行程序。原始数据包中保留了 `measure.py` 的轮次顺序。解压后运行 `python results.py` 即可复算 CSV 并核对完整张量哈希。文件名末尾的 `--1.json` 是预热轮，不计入中位数。

原生依赖采用 [Windows x64](https://www.nuget.org/packages/TurboJpeg.Wrapper.Native.win-x64/3.2.2.1) 和 [Linux x64](https://www.nuget.org/packages/TurboJpeg.Wrapper.Native.linux-x64/3.2.2.1) 原生包。绑定对应 [libjpeg-turbo 3.2.2 的 C 接口](https://github.com/libjpeg-turbo/libjpeg-turbo/blob/3.2.2/src/turbojpeg.h)。
