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
    // State queries after row zero are dead in the final layer. All other
    // rows must still see the complete state keys and values.
    Array.Fill(actual, float.NaN);
    if (!WattAttention.TryRun(cpu, q, k, v, actual, work, positions, segments, local, default, lastLayer: true))
        throw new InvalidDataException("Unexpected fallback for final-layer attention.");
    for (int i = 0; i < size; i++)
    {
        bool skipped = i >= hidden && i < hidden * lengths[0];
        if (skipped ? !float.IsNaN(actual[i]) : BitConverter.SingleToInt32Bits(actual[i]) != BitConverter.SingleToInt32Bits(expected[i]))
            throw new InvalidDataException($"Incorrect final-layer attention at {i} (n={n}).");
    }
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

var verdictFast = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true });
if (verdictFast.UsesFp32Fma)
{
    // Exercise overlapping final query/key panels and the smallest workspace
    // available to one head when four workers are busy.
    foreach (int n in new[] { 4, 7, 13, 31, 32, 33, 37, 49, 63, 97, 257, 511, 512 })
    {
        int size = n * hidden;
        var q = Input(size);
        var k = Input(size);
        var v = Input(size);
        var expected = new float[size];
        var actual = new float[size];
        var work = new float[size];
        if (!VerdictAttention.TryRun(CpuKernelDispatch.Prepare(), q, k, v, expected, work, n, default) ||
            !VerdictAttention.TryRun(verdictFast, q, k, v, actual, work, n, default))
            throw new InvalidDataException("Expected Verdict attention dispatch.");
        for (int i = 0; i < size; i++)
            if (!float.IsFinite(actual[i]) || MathF.Abs(actual[i] - expected[i]) > 2e-6f)
                throw new InvalidDataException($"Verdict FP32 attention differs at n={n}, i={i}.");
        Array.Fill(expected, float.NaN);
        Parallel.For(0, 4, part => VerdictAttention.RunHeads(verdictFast, q, k, v, expected,
            work.AsSpan(part * size / 4, size / 4), n, part * 3, 3, default));
        if (!actual.AsSpan().SequenceEqual(expected))
            throw new InvalidDataException($"Verdict FP32 attention partition differs at {n}.");
        q[0] = float.NaN;
        try
        {
            VerdictAttention.TryRun(verdictFast, q, k, v, actual, work, n, default);
            throw new InvalidDataException("Verdict FP32 missed nonfinite scores.");
        }
        catch (Maomi.LLM.Runtime.EngineException ex) when (ex.Code == Maomi.LLM.Runtime.EngineError.InvalidModelSchema) { }
    }

    foreach (int width in new[] { 384, 1536 })
    {
        const int rows = 13, columns = 32, stride = 384;
        var matrix = Input(columns * width);
        var panel = new float[matrix.Length];
        var input = Input(rows * width);
        var output = Enumerable.Repeat(float.NaN, rows * stride).ToArray();
        VerdictPanels.Pack(matrix, panel, width, width, columns, default);
        VerdictPanels.Multiply(panel, input, output.AsSpan(stride - columns), rows, width, stride, default);
        for (int row = 0; row < rows; row++)
        {
            for (int col = 0; col < stride - columns; col++)
                if (!float.IsNaN(output[row * stride + col]))
                    throw new InvalidDataException("Verdict panel crossed column boundary.");
            for (int col = 0; col < columns; col++)
            {
                float value = 0;
                for (int k = 0; k < width; k++)
                    value = MathF.FusedMultiplyAdd(matrix[col * width + k], input[row * width + k], value);
                if (output[(row + 1) * stride - columns + col] != value)
                    throw new InvalidDataException("Verdict panel dot product mismatch.");
            }
        }
    }
    Console.WriteLine("PASS Verdict FP32 attention, partial panels, partitions and projection.");
}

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

var wattFp32 = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true });
if (wattFp32.UsesFp32Fma)
{
    static void CheckWattClose(float[] expected, float[] actual, string stage)
    {
        for (int i = 0; i < expected.Length; i++)
            if (!float.IsFinite(actual[i]) || Math.Abs(expected[i] - actual[i]) > 2e-6f)
                throw new InvalidDataException($"Watt FP32 {stage} mismatch at {i}: {expected[i]} vs {actual[i]}.");
    }

    // Include a tail, two local-window boundaries and separate question segments.
    const int state = 131, n = state + 7 + 11;
    int size = n * hidden;
    var positions = Enumerable.Range(0, state + 7).Concat(Enumerable.Range(state, 11)).ToArray();
    var segments = new int[n];
    segments.AsSpan(state, 7).Fill(1);
    segments.AsSpan(state + 7).Fill(2);
    var q = Input(size);
    var k = Input(size);
    var v = Input(3 * size - 2 * hidden);
    var work = new float[size];
    foreach (bool local in new[] { true, false })
    {
        var expected = new float[size];
        var actual = new float[size];
        if (!WattAttention.TryRun(CpuKernelDispatch.Prepare(), q, k, v, expected, work, positions, segments, local, default) ||
            !WattAttention.TryRun(wattFp32, q, k, v, actual, work, positions, segments, local, default))
            throw new InvalidDataException("Expected Watt attention dispatch.");
        CheckWattClose(expected, actual, "attention");
        Array.Fill(expected, float.NaN);
        for (int half = 0; half < 2; half++)
            WattAttention.RunHeads(wattFp32, q, k, v, 3 * hidden, expected, work, segments, state, 0, 6, local, default, half);
        if (!actual.AsSpan().SequenceEqual(expected))
            throw new InvalidDataException("Watt FP32 partition changed attention output.");
    }

    var gamma = Input(hidden);
    foreach (bool fused in new[] { false, true })
    {
        var x = Input(5 * hidden);
        x[hidden] = float.MaxValue;
        x[hidden + 1] = -float.MaxValue;
        var actual = Input(x.Length);
        var combined = (float[])x.Clone();
        if (fused)
            for (int i = 0; i < combined.Length; i++) combined[i] += actual[i];
        var expected = new float[x.Length];
        WattElementwise.Norm(combined, expected, gamma, default);
        WattElementwise.Norm(x, actual, gamma, default, fused ? actual : default, fp32: true);
        CheckWattClose(expected, actual, "normalization");
        if (!combined.AsSpan().SequenceEqual(x))
            throw new InvalidDataException("Watt FP32 residual changed.");
    }

    var values = Input(1152);
    for (int i = 0; i < values.Length; i++) values[i] *= 20;
    values[0] = float.MaxValue;
    values[1] = -float.MaxValue;
    var gelu = new float[values.Length];
    TransformerKernels.GeluErf(values, gelu);
    WattElementwise.GeluFloat(values);
    CheckWattClose(gelu, values, "GELU");
    q[0] = float.NaN;
    try
    {
        WattAttention.TryRun(wattFp32, q, k, v, new float[size], work, positions, segments, false, default);
        throw new InvalidDataException("Watt FP32 ignored a NaN attention score.");
    }
    catch (Maomi.LLM.Runtime.EngineException error) when (error.Code == Maomi.LLM.Runtime.EngineError.InvalidModelSchema) { }
    Console.WriteLine("PASS Watt FP32 global/local attention, partitions, normalization and GELU.");
}
