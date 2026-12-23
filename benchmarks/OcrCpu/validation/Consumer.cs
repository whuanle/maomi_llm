// Compiled six times. Each consumer has exactly one direct NuGet package reference.
using System.Runtime.Intrinsics.X86;
using System.Text;
using Maomi.LLM.Runtime.Models.Ocr;
#if PpOcrV3
using Reader = Maomi.LLM.Runtime.Models.Ocr.PpOcrV3.PpOcrV3Runtime;
#elif PpOcrV4
using Reader = Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.PpOcrV4Runtime;
#elif PpOcrV5
using Reader = Maomi.LLM.Runtime.Models.Ocr.PpOcrV5.PpOcrV5Runtime;
#elif PpOcrV6
using Reader = Maomi.LLM.Runtime.Models.Ocr.PpOcrV6.PpOcrV6Runtime;
#elif Indra
using Reader = Maomi.LLM.Runtime.Models.Ocr.Indra.IndraRuntime;
#elif Pleias
using Reader = Maomi.LLM.Runtime.Models.Ocr.Pleias.PleiasRuntime;
#else
#error A package name is required.
#endif

if (args.Length != 7) throw new ArgumentException("id model pixels page python repeats mode");
var (name, model, pixels, pagePath, python, repeats, mode) =
    (args[0], args[1], args[2], args[3], args[4], int.Parse(args[5]), args[6]);
if (repeats <= 0) throw new ArgumentOutOfRangeException(nameof(repeats));
if ((mode == "scalar" && (Sse.IsSupported || Avx2.IsSupported)) ||
    (mode == "noavx2" && Avx2.IsSupported) || (mode == "nofma" && Fma.IsSupported))
    throw new InvalidOperationException("Requested ISA restriction not effective.");

bool english = name == "v3-en";
var raw = File.ReadAllBytes(Path.Combine(pixels, english ? "line-2.gray8" : "line-0.gray8"));
var line = new ImageView(raw, english ? 220 : 236, 64, english ? 223 : 239, ImagePixelFormat.Gray8);
var page = new ImageView(File.ReadAllBytes(pagePath), 820, 520, 820 * 3, ImagePixelFormat.Rgb24);
string? first = null;
float? firstScore = null;
for (int i = 0; i < repeats; i++)
{
    string text;
    float score;
#if Pleias
    using var document = Reader.Load(model, new() { PythonExecutable = python, Threads = 1 });
    var value = document.Recognize(page);
    text = value.Markdown;
    if (!text.Contains("Maomi", StringComparison.Ordinal))
        throw new InvalidDataException($"Unexpected Pleias markdown for {name}.");
    score = 0; // No document confidence in this adapter.
#else
#if PpOcrV6
    if (name.Contains("-det-", StringComparison.Ordinal))
    {
        using var detector = Reader.LoadDetector(model);
        try
        {
            detector.Detect(page, new CancellationToken(true));
            throw new InvalidOperationException("Detector ignored cancellation.");
        }
        catch (OperationCanceledException) { }
        var boxes = detector.Detect(page);
        if (boxes.Count == 0) throw new InvalidDataException("Unexpected empty detection.");
        text = string.Join('|', boxes.Select(b => $"{b.X},{b.Y},{b.Width},{b.Height}"));
        score = boxes.Average(b => b.Score);
    }
    else
#endif
    {
#if PpOcrV4
        using var session = name == "v4-fp32" ? Reader.LoadFp32(model) : Reader.Load(model);
#else
        using var session = Reader.Load(model);
#endif
        try
        {
            session.Run(line, new CancellationToken(true));
            throw new InvalidOperationException("Recognition ignored cancellation.");
        }
        catch (OperationCanceledException) { }
        var value = session.Run(line);
        text = value.Text;
        score = value.MeanConfidence;
        if (value.CharacterIds.Count != value.Probabilities.Count ||
            value.Probabilities.Any(x => !float.IsFinite(x)))
            throw new InvalidDataException("Corrupt CTC output.");
#if PpOcrV4
        if (i == 0)
        {
            string ids = string.Join(",", value.CharacterIds);
            string scores = string.Join(",", value.Probabilities.Select(
                x => x.ToString("R", System.Globalization.CultureInfo.InvariantCulture)));
            Console.WriteLine($"CTC|{ids}|{scores}");
        }
        if (text != "猫咪智能助手") throw new InvalidDataException("V4 frozen text changed.");
#endif
    }
#endif
    if (string.IsNullOrWhiteSpace(text) || !float.IsFinite(score) ||
        (i != 0 && (text != first || score != firstScore)))
        throw new InvalidDataException($"Unstable or empty output for {name}.");
    first = text;
    firstScore = score;
}
string encoded = Convert.ToBase64String(Encoding.UTF8.GetBytes(first!));
Console.WriteLine(FormattableString.Invariant(
    $"PASS|{name}|{Environment.Version}|{mode}|{Avx2.IsSupported}|{Fma.IsSupported}|{repeats}|{firstScore:R}|{encoded}"));
