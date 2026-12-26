using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using Base = Maomi.LLM.Runtime.Models.Embedding.JevEmbed.OriginalMath;
using Candidate = Maomi.LLM.Runtime.Models.Embedding.JevEmbed.JevEmbedMath;

var random = new Random(1226);
using var file = new StreamWriter(args[0]);
file.WriteLine("op,rows,width,vectorWidth,hardware,rep,baseUs,mathUs");
float[] Values(int length)
{
    var x = new float[length];
    for (int i = 0; i < x.Length; i++)
        x[i] = (i % 89) switch
        {
            0 => -0f, 1 => 0f, 2 => float.Epsilon, 3 => -1e-15f,
            _ => 2 * random.NextSingle() - 1
        };
    return x;
}

int checks = 0;
foreach (int rows in new[] { 1, 2, 3, 4, 5, 12, 64, 177, 393, 645, 1024 })
foreach (int width in new[] { 14, 18, 64, 128, 896, 1024 })
{
    var x = Values(rows * width);
    var w = Values(width);
    var cos = Values(x.Length);
    var sin = Values(x.Length);
    var old = new float[x.Length];
    var next = new float[x.Length];
    void Check(string op, Action<float[], CancellationToken> a, Action<float[], CancellationToken> b)
    {
        double Time(float[] dst, Action<float[], CancellationToken> f)
        {
            x.CopyTo(dst, 0);
            long start = Stopwatch.GetTimestamp();
            f(dst, default);
            return Stopwatch.GetElapsedTime(start).TotalMicroseconds;
        }
        try
        {
            b(next, new CancellationToken(true));
            throw new InvalidOperationException($"Cancellation ignored for {op} {rows}x{width}");
        }
        catch (OperationCanceledException) { }
        for (int rep = -1; rep < 5; rep++)
        {
            double us0, us1;
            if ((rep & 1) == 0) { us0 = Time(old, a); us1 = Time(next, b); }
            else { us1 = Time(next, b); us0 = Time(old, a); }
            if (!MemoryMarshal.AsBytes(old.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(next.AsSpan())))
                throw new InvalidDataException($"Mismatch {op} {rows}x{width}");
            if (rep >= 0)
                file.WriteLine($"{op},{rows},{width},{Vector<float>.Count},{Vector.IsHardwareAccelerated},{rep},{us0},{us1}");
        }
        checks++;
    }
    Check("rms", (y, ct) => Base.RmsNorm(x, w, y, rows, width, ct),
        (y, ct) => Candidate.RmsNorm(x, w, y, rows, width, ct));
    Check("rmsAlias", (y, ct) => Base.RmsNorm(y, w, y, rows, width, ct),
        (y, ct) => Candidate.RmsNorm(y, w, y, rows, width, ct));
    Check("rope", (y, ct) => Base.Rope(y, cos, sin, rows, 1, width, ct),
        (y, ct) => Candidate.Rope(y, cos, sin, rows, 1, width, ct));
    Check("add", (y, ct) => Base.AddInPlace(y, sin, ct),
        (y, ct) => Candidate.AddInPlace(y, sin, ct));
    foreach (bool last in new[] { false, true })
        Check(last ? "last" : "mean", (y, ct) => Base.Pool(x, y.AsSpan(0, width), rows, width, last, ct),
            (y, ct) => Candidate.Pool(x, y.AsSpan(0, width), rows, width, last, ct));
}
Console.WriteLine($"PASS {checks} cases, Vector<float> width {Vector<float>.Count}, accelerated {Vector.IsHardwareAccelerated}");
