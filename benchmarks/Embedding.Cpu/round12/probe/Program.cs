using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

var cpu = CpuKernelDispatch.Prepare(new()
{
    Mode = CpuKernelMode.Avx2,
    Fma = FmaMode.Required,
    AllowFp32Accumulation = true
});
using var scheduler = new CpuScheduler(1, 0);
var projection = new JevEmbedProjection(scheduler, cpu);
Console.WriteLine("width,columns,fold,rows,offset,iterations,ms_per_call,sha256,rounds");
if (args is ["--medium"])
{
    // Cover each six-row remainder and the longer layer-profile samples.
    foreach (int n in new[] { 128, 129, 130, 131, 132, 133, 262, 386, 499 })
    {
        Measure(4864, 896, false, 8, n);
        Measure(3072, 1024, false, 24, n);
        Measure(1024, 3072, false, 24, n);
        Measure(2048, 1024, false, 24, n);
    }
    return;
}
if (args is ["--down"] or ["--long"])
{
    foreach (int n in args[0] == "--down" ? new[] { 128, 256, 512, 1024 } : new[] { 645, 768, 896, 1024 })
    {
        Measure(4864, 896, false, 8, n);
        Measure(3072, 1024, false, 24, n);
    }
    return;
}
Measure(896, 4864, false, 8);
Measure(896, 4864, true, 8);
Measure(1024, 2048, false, 24);
Measure(1024, 3072, true, 24);

static unsafe Memory<float> BufferAt(int length, int offset = 0)
{
    // The pinned backing array keeps the requested byte residue across collections.
    var array = GC.AllocateUninitializedArray<float>(length + 15, pinned: true);
    fixed (float* p = array)
    {
        int skip = ((offset + 64 - (int)((nuint)p % 64)) % 64) / sizeof(float);
        if ((int)((nuint)(p + skip) % 64) != offset)
            throw new InvalidOperationException($"Cannot place buffer at byte offset {offset} mod 64.");
        return array.AsMemory(skip, length);
    }
}

void Measure(int width, int columns, bool fold, int modelOffset, int rows = 256)
{
    const int rounds = 5;
    var random = new Random(173 + width + columns + rows);
    void Fill(Span<float> values)
    {
        for (int i = 0; i < values.Length; i++) values[i] = random.NextSingle() - .5f;
    }

    bool medium = args is ["--medium"];
    int[] offsets = medium || width >= 3072 ? [modelOffset] : [0, modelOffset];
    var weights = offsets.Select(offset => BufferAt(width * columns, offset)).ToArray();
    var input = BufferAt(rows * width);
    var output = BufferAt(rows * columns);
    var gate = fold ? new float[output.Length] : Array.Empty<float>();
    Fill(weights[0].Span);
    if (offsets.Length == 2) weights[0].CopyTo(weights[1]);
    Fill(input.Span);
    Fill(gate);

    long Call(int side)
    {
        var bytes = MemoryMarshal.AsBytes(weights[side].Span);
        var source = input.Span;
        var target = output.Span;
        if (fold) gate.AsSpan().CopyTo(target);
        long start = Stopwatch.GetTimestamp();
        projection.Project(bytes, source, target, rows, width, columns, fold, default);
        return Stopwatch.GetTimestamp() - start;
    }

    string? hash = null;
    void Check(int side)
    {
        foreach (float value in output.Span)
            if (!float.IsFinite(value))
                throw new InvalidOperationException($"Non-finite output at {width}x{columns}, fold={fold}, offset={offsets[side]}.");
        var digest = Convert.ToHexStringLower(SHA256.HashData(MemoryMarshal.AsBytes(output.Span)));
        hash ??= digest;
        if (digest != hash)
            throw new InvalidOperationException($"Output changed at {width}x{columns}, fold={fold}, offset={offsets[side]}.");
    }

    long warmupTicks = 0;
    for (int side = 0; side < offsets.Length; side++)
    {
        output.Span.Fill(float.NaN);
        Call(side);
        Check(side);
        warmupTicks += Call(side);
    }

    // Use the same number of calls on both sides and alternate which runs first.
    double seconds = medium ? .030 : .080;
    int iterations = Math.Clamp((int)Math.Round(seconds * Stopwatch.Frequency / Math.Max(1, warmupTicks / offsets.Length)), 1, 512);
    var times = new[] { new double[rounds], new double[rounds] };
    for (int round = 0; round < rounds; round++)
    {
        for (int position = 0; position < offsets.Length; position++)
        {
            int side = (round + position) % offsets.Length;
            long ticks = 0;
            for (int i = 0; i < iterations; i++) ticks += Call(side);
            times[side][round] = ticks * 1000.0 / Stopwatch.Frequency / iterations;
            if (round == rounds - 1) Check(side);
        }
    }
    for (int side = 0; side < offsets.Length; side++)
    {
        Array.Sort(times[side]);
        Console.WriteLine(FormattableString.Invariant(
            $"{width},{columns},{(fold ? 1 : 0)},{rows},{offsets[side]},{iterations},{times[side][rounds / 2]:F6},{hash},{rounds}"));
    }
}
