using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

if (args[0] == "tokens")
{
    using var tokenizer = new QwenTokenizer(File.ReadAllBytes(args[1]), default);
    int[] ids = new int[1024];
    foreach (string path in args.Skip(2))
    foreach (string line in File.ReadLines(path))
    {
        var fields = line.Split('\t');
        if (fields[0] == "warm") continue;
        string text = System.Text.Encoding.UTF8.GetString(Convert.FromBase64String(fields[1]));
        int n = tokenizer.Encode(text, ids, true, out bool truncated, out int original, default);
        if (truncated || n != original || ids[n - 1] != 151643) throw new InvalidDataException();
        Console.WriteLine($"{fields[0]}\t{string.Join(',', ids.Take(n))}");
    }
    return;
}

using var scheduler = new CpuScheduler(1, 0);
var projection = new JevEmbedProjection(scheduler, CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true }));
var random = new Random(1226);
using var log = new StreamWriter(args[0]);
log.WriteLine("width,rows,cols,fold,rep,ms,sha256");
foreach (int rows in new[] { 128, 177, 393, 645, 74, 217, 289 })
foreach (int width in new[] { 896, 1024, 2048, 3072, 4864 })
foreach (bool fold in width < 2048 ? new[] { true, false } : new[] { false })
{
    int cols = width <= 1024 ? 512 : 128;
    var x = Data(rows * width, 0);
    var original = Data(rows * cols, 0);
    var w = Data(width * cols, width is 896 or 4864 ? 2 : 6);
    var y = Data(rows * cols, 0);
    for (int rep = -1; rep < 5; rep++)
    {
        original.Span.CopyTo(y.Span);
        var start = Stopwatch.GetTimestamp();
        projection.Project(MemoryMarshal.AsBytes(w.Span), x.Span, y.Span, rows, width, cols, fold, default);
        var ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        if (rep >= 0)
            log.WriteLine($"{width},{rows},{cols},{fold},{rep},{ms},{Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(y.Span)))}");
    }
}

unsafe Memory<float> Data(int length, int offset)
{
    float[] values = GC.AllocateUninitializedArray<float>(length + 32, pinned: true);
    for (int k = 0; k < length; k++) values[k] = random.NextSingle() - .5f;
    int start;
    fixed (float* p = values) start = (int)((64 - ((nuint)p & 63)) / 4) + offset;
    Array.Copy(values, 0, values, start, length);
    return values.AsMemory(start, length);
}
