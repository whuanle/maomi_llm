using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV3;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV5;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

if (args.Length != 4)
    throw new ArgumentException("Usage: v3|v4|v5|v6 model.gguf line.png expected-text");

Func<string, CancellationToken, IOcrRecognitionSession> load = args[0] switch
{
    "v3" => PpOcrV3Runtime.Load,
    "v4" => PpOcrV4Runtime.Load,
    "v5" => PpOcrV5Runtime.Load,
    "v6" => PpOcrV6Runtime.Load,
    _ => throw new ArgumentException("Unknown OCR version.")
};
var cancelled = new CancellationToken(canceled: true);
Expect<OperationCanceledException>(() => load(args[1], cancelled).Dispose());
Expect<EngineException>(() => load(args[2], default).Dispose());

var bytes = File.ReadAllBytes(args[2]);
var ocr = load(args[1], default);
OcrRecResult result;
using (ocr)
{
    Expect<FileNotFoundException>(() => ocr.Recognize(args[2] + ".missing"));
    Expect<InvalidDataException>(() => ocr.Recognize(new byte[64]));
    Expect<OperationCanceledException>(() => ocr.Recognize(bytes, cancelled));
    result = ocr.Recognize(args[2]);
    using var stream = new MemoryStream(bytes);
    if (ocr.Recognize(stream).Text != result.Text || !stream.CanRead)
        throw new InvalidDataException("Stream ownership or recognition changed.");
    var image = OcrImage.Load(bytes);
    Expect<ArgumentOutOfRangeException>(() => image.Crop(1, 0, image.Width, image.Height));
    Expect<ArgumentOutOfRangeException>(() => image.Rotate(45));
    var crop = image.Crop(1, 1, image.Width - 2, image.Height - 2);
    var restored = crop.Rotate(90).Rotate(-90).Rotate(180).Rotate(180);
    if (!restored.AsView().CopyPackedPixels().SequenceEqual(crop.AsView().CopyPackedPixels()) ||
        ocr.Recognize(image.Rotate(90).Rotate(-90)).Text != result.Text)
        throw new InvalidDataException("Image geometry changed.");
    var repeated = ocr.Recognize(bytes);
    if (result.Text != args[3] || repeated.Text != result.Text ||
        !result.Probabilities.SequenceEqual(repeated.Probabilities))
        throw new InvalidDataException($"Unexpected text or confidence: {result.Text} / {repeated.Text}");
}
ocr.Dispose();
try { ocr.Recognize(bytes); throw new Exception("Disposed session accepted an image."); }
catch (EngineException e) when (e.Code == EngineError.Disposed) { }

Console.WriteLine($"PASS {args[0]} {result.Text} ({result.MeanConfidence:F4})");

static void Expect<T>(Action action) where T : Exception
{
    try { action(); }
    catch (T) { return; }
    throw new Exception($"Expected {typeof(T).Name}.");
}
