using System.Diagnostics;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

if (args.Length < 2)
    throw new ArgumentException("Expected PP-OCRv6 recognition weight and one or more short line images.");
using var session = PpOcrV6Runtime.Load(args[0]);
foreach (var path in args.Skip(1))
{
    var image = OcrImage.Load(path);
    if (image.Width * 48 > image.Height * 320)
        throw new ArgumentException("Line exceeds the 320 × 48 input. Use the region route.");
    var timer = Stopwatch.StartNew();
    var result = session.Run(image.AsView());
    timer.Stop();
    Console.WriteLine(JsonSerializer.Serialize(new
    {
        text = result.Text, confidence = result.MeanConfidence, ms = timer.Elapsed.TotalMilliseconds
    }));
}
