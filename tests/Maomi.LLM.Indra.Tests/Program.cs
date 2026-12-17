using Maomi.LLM.Models;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.Indra;

static void Check(bool ok, string message)
{
    if (!ok) throw new InvalidOperationException(message);
}

static void Throws<T>(Action action) where T : Exception
{
    try { action(); }
    catch (T) { return; }
    throw new InvalidOperationException($"Expected {typeof(T).Name}.");
}

var model = ModelCatalog.Get("indra-ocr");
Check(model.Kind == ModelKind.Ready && model.Entry == "rec.onnx" && model.Files.Count == 5, "Catalog");
var decoded = Recognizer.Decode([0, 1, 1, 0, 1, 2], [.1f, .95f, .8f, .1f, .9f, .85f], ["猫", "咪"], true);
Check(decoded.Text == "猫猫咪" && decoded.CharacterIds.SequenceEqual([1, 1, 2])
    && decoded.Probabilities.SequenceEqual([.95f, .9f, .85f]) && Math.Abs(decoded.MeanConfidence - .9) < 1e-6, "CTC");
Check(Recognizer.Decode([1], [.49f], ["A"], false).Text == "", "Confidence floor");
Check(Recognizer.Decode([0], [.8f], ["A"], false).Text == "", "Blank");
Check(Recognizer.Decode([1, 2], [.9f, .9f], [@"\alpha", "x"], false).Text == @"\alpha x", "Command");
Check(Recognizer.Decode([1, 2], [.95f, .95f], ["ᄀ", "ᅡ"], true).Text == "가", "Hangul composition");

var cancelled = new CancellationToken(true);
Throws<OperationCanceledException>(() => IndraRuntime.Load("rec.onnx", cancelled));
var temp = Directory.CreateTempSubdirectory("indra-");
try
{
    Throws<FileNotFoundException>(() => IndraRuntime.Load(temp.FullName));
    string path = Path.Combine(temp.FullName, "meta.json");
    File.WriteAllBytes(path, [1]);
    Throws<InvalidDataException>(() => IndraRuntime.Load(temp.FullName));
    File.WriteAllBytes(path, new byte[model.Files.Single(f => f.Path == "meta.json").Bytes]);
    Throws<InvalidDataException>(() => IndraRuntime.Load(temp.FullName));
}
finally { temp.Delete(true); }

Console.WriteLine("PASS Indra catalog, CTC, cancellation, missing and corrupt files.");
if (args.Length == 0)
{
    Console.WriteLine("SKIP real weights. Pass a local Indra directory or rec.onnx to run image tests.");
    return;
}

using var reader = IndraRuntime.Load(args[0]);
var page = OcrImage.Load(Path.Combine(AppContext.BaseDirectory, "page.png"));
// Reference: individual crops with indra_ocr 1.3.1 crop_line, v1.2.0 ONNX CPU logits,
// greedy CTC without LM. The same page passed once through det.onnx at long side 1024.
string[] expected = ["Hello Maomi 2026", "中文识别测试", "CPU OCR 123", "你好世界"];
float[] confidence = [.9906001f, .99911565f, .99939597f, .9999702f];
int[][] ids = [
    [41,70,77,77,80,1,46,66,80,78,74,1,19,17,19,23], [4751,3987,3597,1305,1385,3627],
    [36,49,54,1,48,36,51,1,18,19,20], [3078,2106,3607,2424]
];
IndraBox[] boxes = [
    new(74,68,322,29,.95748f), new(74,164,244,38,.93949f),
    new(74,258,265,29,.95070f), new(69,355,168,38,.94483f)
];
Throws<ArgumentOutOfRangeException>(() => reader.Run(default));
Throws<OperationCanceledException>(() => reader.RecognizePage(page.AsView(), cancelled));
Check(reader.Run(new ImageView(new byte[16], 4, 4, 4, ImagePixelFormat.Gray8)).Text == "", "Empty line");
for (int i = 0; i < expected.Length; i++)
{
    var line = page.Crop(60, 50 + i * 95, 460, 80);
    var result = reader.Recognize(line);
    Check(result.Text == expected[i] && result.CharacterIds.SequenceEqual(ids[i])
        && Math.Abs(result.MeanConfidence - confidence[i]) < .0001, $"Crop {i}: {result.Text} {result.MeanConfidence}");
    var rgb = line.AsView();
    byte[] inverted = new byte[467 * 80];
    for (int y = 0; y < 80; y++)
    for (int x = 0; x < 460; x++)
        inverted[y * 467 + x] = (byte)(255 - rgb.Pixels[y * rgb.StrideBytes + 3*x]);
    Check(reader.Run(new ImageView(inverted, 460, 80, 467, ImagePixelFormat.Gray8)).Text == expected[i], "Inverted");
}
var detected = reader.Detect(page.AsView());
var lines = reader.RecognizePage(page.AsView());
Check(lines.Count == 4 && detected.Count == 4, $"Line count {lines.Count}, box count {detected.Count}");
for (int i = 0; i < lines.Count; i++)
{
    var b = lines[i].Box;
    var target = boxes[i];
    Check(b == detected[i] && Math.Abs(b.X-target.X) <= 1 && Math.Abs(b.Y-target.Y) <= 1
        && Math.Abs(b.Width-target.Width) <= 1 && Math.Abs(b.Height-target.Height) <= 1
        && Math.Abs(b.Score-target.Score) < .002, $"Box {i}: {b}");
    Check(lines[i].Result.Text == expected[i], $"Page line {i}: {lines[i].Result.Text}");
}
reader.Dispose();
Throws<ObjectDisposedException>(() => reader.Recognize(page));
Check(lines[0].Result.Text == expected[0], "Result ownership");
Console.WriteLine("PASS Indra real weights, RGB crops, inverted padded Gray8 lines, detector, page and lifetime.");
