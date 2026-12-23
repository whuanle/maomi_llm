using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Models;

static partial class Suite
{
    internal static void CheckPackedProjection()
    {
        var cpu = CpuKernelDispatch.Prepare();
        if (cpu.Mode != CpuKernelMode.Avx2 || !cpu.UsesFma)
        {
            Console.WriteLine("SKIP AVX2/FMA compact decoder");
            return;
        }
        using var scheduler = new CpuScheduler(2, 0);
        var projection = new CompactDecoderProjection(scheduler, 2);
        foreach (int width in new[] { 1024, 4096 })
        {
            const int rows = 1028;
            var random = new Random(20261223);
            var matrix = new float[rows * width];
            for (int i = 0; i < matrix.Length; i++)
                matrix[i] = (float)(Half)(random.NextSingle() - 0.5f);
            matrix[0] = -0f;
            matrix[1] = 0f;
            matrix[^1] = (float)Half.Epsilon;
            var raw = MemoryMarshal.Cast<float, int>(matrix);
            var packed = new ushort[matrix.Length + rows];
            Check.Equal(true, CompactDecoderProjection.TryPack(raw, packed, rows, default), "lossless compact storage");
            var input = Enumerable.Range(0, width).Select(_ => random.NextSingle() - 0.5f).ToArray();
            var expected = new float[rows];
            var guarded = Enumerable.Repeat(float.NaN, rows + 2).ToArray();
            Check.Equal(true, MappedLinear.TryFloat32(cpu, MemoryMarshal.AsBytes(matrix.AsSpan()), input, expected, 1), "mapped reference");
            scheduler.Execute(ct => projection.Project(packed, input, guarded.AsSpan(1, rows), ct));
            Check.Equal(true, MemoryMarshal.AsBytes(guarded.AsSpan(1, rows)).SequenceEqual(
                MemoryMarshal.AsBytes(expected.AsSpan())), "compact vs mapped bits");
            Check.Equal(true, float.IsNaN(guarded[0]) && float.IsNaN(guarded[^1]), "output guard words");
            Check.Throws<OperationCanceledException>(() => projection.Project(packed, input,
                guarded.AsSpan(1, rows), new(true)), "cancelled compact projection");
            foreach (float invalid in new[] { float.Epsilon, float.PositiveInfinity, float.NaN, float.MaxValue, MathF.BitIncrement(1f) })
            {
                matrix[^1] = invalid;
                Check.Equal(false, CompactDecoderProjection.TryPack(raw, packed, rows, default), "reject lossy weight");
            }
            Check.Equal(0, scheduler.ActiveCompute, "no borrowed permit");
        }
        Console.WriteLine("PASS compact decoder bit parity, signed zeros, tails, lossy fallback and cancellation");
    }
}
