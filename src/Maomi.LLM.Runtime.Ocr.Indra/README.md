# Maomi.LLM.Runtime.Ocr.Indra

用纯 C# CPU 读取正向横排的中英文图片。单行识别实现 `IOcrRecognitionSession`，整页识别返回每行文字、位置和置信度。运行时不需要 Python、OpenCV 或原生 ONNX Runtime。

## 下载和识别

引用本仓库同一版本的 `Maomi.LLM.Models`、`Maomi.LLM.Runtime.Ocr.Indra` 和 `Maomi.LLM.Runtime.Ocr.StbImageSharp`。已有 Gray8 或 RGB24 像素的调用方可直接使用 `ImageView`，省去图片解码包。

```csharp
using Maomi.LLM.Models;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.Indra;

using var downloader = new ModelDownloader();
var model = await downloader.DownloadAsync("indra-ocr", "models");
using var reader = IndraRuntime.Load(model.EntryPath);

var page = OcrImage.Load("page.png");
foreach (var (box, result) in reader.RecognizePage(page.AsView()))
    Console.WriteLine($"({box.X}, {box.Y}) {result.MeanConfidence:P1} {result.Text}");

// 只需要定位时使用 Detect。已裁好的单行可直接调用 Recognize。
var boxes = reader.Detect(page.AsView());
var line = reader.Recognize("line.png");
Console.WriteLine(line.Text);
```

离线加载可直接传 `IndraRuntime.Load("models/indra-ocr")`。下载清单固定为 [Datalab Indra OCR v1.2.0](https://huggingface.co/datalab-to/indra-ocr/tree/a04fa100e778192aa54d040a983983c6d3ee4ce5) 中的五个文件，合计 16,009,145 字节。加载器核对长度和 SHA-256。权重另行下载，使用前请阅读[上游模型许可证](https://huggingface.co/datalab-to/indra-ocr/blob/a04fa100e778192aa54d040a983983c6d3ee4ce5/LICENSE)。

| 文件 | 用途 |
| --- | --- |
| `det.onnx` | 按长边 1024 像素缩放，检测水平文字行 |
| `script.onnx` | 在基础识别器和中日韩识别器之间选择 |
| `rec.onnx` | 基础识别，输入含上下文的 96 像素高窗口 |
| `rec_cjk.onnx` | 中日韩横排识别，输入高 32 像素 |
| `meta.json` | 两个识别器各自的词表 |

## 输出与边界

- `Detect` 的框使用原图像素，左上角为原点。框的 `Score` 是检测区域的平均前景概率。`RecognizePage` 以框顶边从上到下排序，顶边相同按左边排序。只保留有文字的行，每页最多 512 个候选框。
- `Run` 或 `Recognize` 接受单行图片，自动去除空白边缘。行图支持深底浅字。CTC 贪心解码保留每段非空白重复项的第一帧。`MeanConfidence` 是保留帧最高类别概率的平均值，低于 0.5 时返回空文字。字符 ID 属于所选识别器的词表。
- 适用范围是正向横排图片。未接入 PDF 文本层、自动旋转、竖排、复杂版面阅读顺序、表格和公式专用模型、手写及其他文字专用分支、语言模型重排或 Markdown 生成。多栏或密集小字页面可先分栏裁剪。
- Web 中启用 `indra-ocr` 后可调用 `/v1/ocr/line`、`/v1/ocr/detect` 和 `/v1/ocr/document`。整页返回以换行符分隔的文本，`termination` 为 `Completed`，不使用 `maxNewTokens`。

## 回归验证

在仓库根目录运行以下命令。省略最后的模型目录时只执行离线单元测试。传入权重时会读取测试项目中的中英文混排样图，核对四张裁图的字符 ID、置信度和页面检测框。参考值来自 [indra-ocr 1.3.1](https://pypi.org/project/indra-ocr/1.3.1/) 的裁剪和解码规则以及相同 ONNX 权重的 CPU 输出，关闭语言模型重排。

```powershell
dotnet run --project tests/Maomi.LLM.Indra.Tests -c Release -- models/indra-ocr
```
