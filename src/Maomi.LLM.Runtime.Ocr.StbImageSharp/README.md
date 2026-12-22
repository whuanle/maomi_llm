# Maomi.LLM.Runtime.Ocr.StbImageSharp

The package ID is retained for compatibility and forwards its public API to
`Maomi.LLM.Runtime.Ocr.Helper`. New applications should install the Helper package directly.
Image loading uses the Skia-backed `Maomi.LLM.Image` decoder; StbImageSharp is no longer a dependency.

安装本扩展包和对应的模型包，例如 `Maomi.LLM.Runtime.Ocr.PpOcrV6`。准备好 PP-OCRv6 Tiny 的 GGUF 模型和一张单行文字图片。

```csharp
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

using var ocr = PpOcrV6Runtime.Load("models/ppocrv6-tiny.gguf");
var result = ocr.Recognize("line-0.png");
Console.WriteLine(result.Text);
```

同一个 `ocr` 可以逐张识别多张图片。`Recognize` 也接受 PNG、JPEG 等图片的编码字节数组。结果的 `MeanConfidence` 提供平均置信度。

读取上传的图片时可以直接传入可读流，调用方负责关闭流。需要裁剪或旋转时，先用 `OcrImage.Load` 解码一次。

```csharp
var image = OcrImage.Load("line-0.png");
var line = image.Crop(4, 4, image.Width - 8, image.Height - 8);
Console.WriteLine(ocr.Recognize(line).Text);
```

`Crop(x, y, width, height)` 以左上角为原点。用 `image.Rotate(90)` 顺时针旋转 90 度，用 `image.Rotate(-90)` 逆时针旋转 90 度。

扩展方法适用于实现 `IOcrRecognitionSession` 的同步会话。一次传入一行已裁好的文字，图片解码为 RGB24。需要并发、队列或超时时，请使用模型包的 `InferenceRuntime` 接口。
