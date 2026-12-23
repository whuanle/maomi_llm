using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Models.Decision.WattFlash;
using Maomi.LLM.Runtime.Models.Decision.VerdictSmall;

const int hidden = 384;
var random = new Random(8192);
float[] Input(int length) => Enumerable.Range(0, length).Select(_ => 2f * random.NextSingle() - 1).ToArray();
int passed = 0, fallback = 0;
foreach (var cpu in new[] { CpuKernelDispatch.Prepare(), CpuKernelDispatch.Prepare(new() { Fma = FmaMode.Disabled }),
                             CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar }) })
foreach (bool local in new[] { false, true })
foreach (int[] lengths in new int[][] { [2, 13], [2, 1, 13], [3, 15, 2], [16], [64, 1, 2, 3], [65, 66, 67],
    [66, 17, 9, 5], [127, 129], [129, 64, 65], [257, 1, 2, 3, 4, 5, 6, 7, 8], [512, 1] })
{
    int n = lengths.Sum(), size = n * hidden;
    int[] positions = new int[n], segments = new int[n];
    for (int seg = 0, at = 0; seg < lengths.Length; seg++)
        for (int i = 0; i < lengths[seg]; i++, at++)
        {
            segments[at] = seg;
            positions[at] = (seg == 0 ? 0 : lengths[0]) + i;
        }
    var q = Input(size);
    var k = Input(size);
    var v = Input(3 * size - 2 * hidden);
    var expected = new float[size];
    var actual = Enumerable.Repeat(-137f, size).ToArray();
    var scratch = new float[n];
    var work = Enumerable.Repeat(float.NaN, size).ToArray();
    bool Run(CancellationToken ct) => WattAttention.TryRun(cpu, q, k, v, actual, work, positions, segments, local, ct);
    bool used = Run(default);
    if (!used)
    {
        if ((cpu.Mode == CpuKernelMode.Avx2 && n >= 16) || actual.Any(x => x != -137f) || !work.All(float.IsNaN))
            throw new InvalidDataException("Unexpected fallback or partial write.");
        fallback++;
        continue;
    }
    SegmentAttention.Execute(q, hidden, k, hidden, v, 3 * hidden, expected, scratch, n, 6, 64,
        positions, segments, local, default, cpu);
    long allocation = GC.GetAllocatedBytesForCurrentThread();
    Run(default);
    long allocated = GC.GetAllocatedBytesForCurrentThread() - allocation;
    if (allocated != 0) throw new InvalidDataException($"Warm allocation of {allocated} bytes at n={n}, FMA={cpu.UsesFma}, local={local}.");
    if (!MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())))
        throw new InvalidDataException($"Parity failed at {n} tokens, local={local}, fma={cpu.UsesFma}.");
    if (n >= 128)
    {
        // Long-input workers split a head across two query ranges. Each
        // range must retain all keys but write only its own output rows.
        Array.Fill(actual, float.NaN);
        for (int half = 0; half < 2; half++)
        {
            WattAttention.RunHeads(cpu, q, k, v, 3 * hidden, actual, work.AsSpan(0, 288 * n),
                segments, lengths[0], 0, 6, local, default, queryHalf: half);
            if (half == 0)
            {
                int start = 0;
                foreach (int length in lengths)
                {
                    for (int i = length / 6 * 3; i < length; i++)
                        if (!float.IsNaN(actual[(start + i) * hidden]))
                            throw new InvalidDataException("First Watt query range wrote into the second.");
                    start += length;
                }
            }
        }
        if (!MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())))
            throw new InvalidDataException($"Split Watt attention differs at {n}, local={local}, fma={cpu.UsesFma}.");
    }
    try { Run(new(true)); throw new InvalidDataException("Cancellation ignored."); }
    catch (OperationCanceledException) { }
    try
    {
        WattAttention.TryRun(cpu, q, k, v, actual, q, positions, segments, local, default);
        throw new InvalidDataException("Alias accepted.");
    }
    catch (ArgumentException) { }
    Array.Fill(actual, -137f);
    positions[^1]++;
    if (Run(default) || actual.Any(x => x != -137f)) throw new InvalidDataException("Irregular position accepted.");
    positions[^1]--;
    segments[^1] = -1;
    if (Run(default) || actual.Any(x => x != -137f)) throw new InvalidDataException("Irregular segment accepted.");
    passed++;
}
Console.WriteLine($"PASS {passed} exact attention cases, {fallback} fallback cases, dynamic={System.Runtime.CompilerServices.RuntimeFeature.IsDynamicCodeSupported}");

passed = fallback = 0;
foreach (var cpu in new[] { CpuKernelDispatch.Prepare(), CpuKernelDispatch.Prepare(new() { Fma = FmaMode.Disabled }),
                             CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar }) })
foreach (int n in new[] { 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 23, 24, 65, 509, 512, 513 })
{
    int size = n * hidden;
    var q = Input(size); var k = Input(size); var v = Input(size);
    var expected = new float[size];
    var actual = Enumerable.Repeat(-137f, size).ToArray();
    var work = Enumerable.Repeat(float.NaN, size).ToArray();
    bool Run(CancellationToken ct) => VerdictAttention.TryRun(cpu, q, k, v, actual, work, n, ct);
    if (!Run(default))
    {
        if ((cpu.Mode == CpuKernelMode.Avx2 && n is >= 4 and <= 512) ||
            actual.Any(x => x != -137f) || !work.All(float.IsNaN))
            throw new InvalidDataException("Unexpected Verdict fallback or partial write.");
        fallback++;
        continue;
    }
    SegmentAttention.Execute(q, hidden, k, hidden, v, hidden, expected, new float[n], n, 12, 32,
        default, default, false, default, cpu);
    long allocation = GC.GetAllocatedBytesForCurrentThread();
    Run(default);
    if (GC.GetAllocatedBytesForCurrentThread() != allocation) throw new InvalidDataException("Warm Verdict allocation.");
    if (!MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())))
        throw new InvalidDataException($"Verdict parity failed at {n} tokens, fma={cpu.UsesFma}.");
    if (n is 4 or 23 or 65 or 509)
    {
        for (int partitions = 2; partitions <= 4; partitions++)
        {
            int heads = 12 / partitions, slice = work.Length / partitions;
            Array.Fill(actual, float.NaN);
            Array.Fill(work, float.NaN);
            Parallel.For(0, partitions, index =>
                VerdictAttention.RunHeads(cpu, q, k, v, actual, work.AsSpan(index * slice, slice),
                    n, index * heads, heads, default));
            if (!MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())))
                throw new InvalidDataException($"Verdict parity failed at {n} tokens, {partitions} partitions, fma={cpu.UsesFma}.");
        }
    }
    try { Run(new(true)); throw new InvalidDataException("Verdict cancellation ignored."); }
    catch (OperationCanceledException) { }
    try
    {
        VerdictAttention.TryRun(cpu, q, k, v, actual, q, n, default);
        throw new InvalidDataException("Verdict alias accepted.");
    }
    catch (ArgumentException) { }
    passed++;
}
Console.WriteLine($"PASS {passed} exact Verdict attention cases, {fallback} fallback cases.");

if (CpuKernelDispatch.Prepare().Mode == CpuKernelMode.Avx2)
{
    var finite = Enumerable.Repeat(-float.MaxValue, 1032).ToArray();
    WattElementwise.Finite(finite, default);
    foreach (int index in new[] { 0, 8, 511, 512, 1023, 1031 })
    foreach (float invalid in new[] { float.NaN, float.NegativeInfinity, float.PositiveInfinity })
    {
        finite[index] = invalid;
        try
        {
            WattElementwise.Finite(finite, default);
            throw new InvalidDataException($"Missed nonfinite Watt input at {index}.");
        }
        catch (Maomi.LLM.Runtime.EngineException error) when (error.Code == Maomi.LLM.Runtime.EngineError.InvalidModelSchema) { }
        finite[index] = -float.MaxValue;
    }
    foreach (int rows in new[] { 1, 2, 3, 4, 5, 26, 65 })
    {
        var x = Input(rows * hidden);
        var gamma = Input(hidden);
        var expected = new float[x.Length];
        var actual = new float[x.Length];
        TransformerKernels.LayerNorm(x, gamma, new float[hidden], expected, rows, hidden, 1e-5f);
        WattElementwise.Norm(x, actual, gamma, default);
        if (!MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())))
            throw new InvalidDataException($"Watt norm differs at {rows} rows.");

        // Wo shares its residual buffer with the next attention norm.
        var residual = Input(x.Length);
        var combined = new float[x.Length];
        for (int i = 0; i < combined.Length; i++) combined[i] = x[i] + residual[i];
        TransformerKernels.LayerNorm(combined, gamma, new float[hidden], expected, rows, hidden, 1e-5f);
        WattElementwise.Norm(x, residual, gamma, default, residual);
        if (!MemoryMarshal.AsBytes(combined.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(x.AsSpan())) ||
            !MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(residual.AsSpan())))
            throw new InvalidDataException($"Watt fused residual norm differs at {rows} rows.");
    }
    var activations = Input(1152);
    for (int i = 0; i < activations.Length; i++) activations[i] *= 20;
    new float[] { 0f, -0f, float.MaxValue, -float.MaxValue, float.Epsilon, -float.Epsilon, -100f, 100f }
        .CopyTo(activations, 0);
    var reference = new float[activations.Length];
    TransformerKernels.GeluErf(activations, reference);
    WattElementwise.Gelu(activations);
    if (!MemoryMarshal.AsBytes(reference.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(activations.AsSpan())))
        throw new InvalidDataException("Watt GELU differs from the scalar reference.");
    Console.WriteLine("PASS Watt layer norm and GELU bitwise parity.");
}
