using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Models.Translation.M2M100;

static partial class Suite
{
    internal static void CheckEncoderProjection()
    {
        const int hidden = M2M100Profile.HiddenSize, wide = M2M100Profile.FeedForwardSize;
        var matrix = new float[hidden * wide + 1];
        var input = new float[26 * wide];
        var guarded = Enumerable.Repeat(float.NaN, 26 * wide + 2).ToArray();
        var expected = new float[26 * wide];
        var cpu = CpuKernelDispatch.Prepare();
        var disabled = CpuKernelDispatch.Prepare(new() { Fma = FmaMode.Disabled });
        Check.Equal(false, M2M100EncoderProjection.TryProject(disabled, MemoryMarshal.AsBytes(matrix.AsSpan(1)),
            input, guarded.AsSpan(1, 26 * hidden), 26, default), "encoder FMA disabled");
        Check.Equal(false, M2M100EncoderProjection.TryProject(cpu, MemoryMarshal.AsBytes(matrix.AsSpan(1)),
            input.AsSpan(0, wide), guarded.AsSpan(1, hidden), 1, default), "single row bypass");
        Check.Equal(true, guarded.All(float.IsNaN), "fallback leaves output untouched");
        if (cpu.Mode != CpuKernelMode.Avx2 || !cpu.UsesFma)
        {
            Console.WriteLine("SKIP AVX2/FMA encoder projection");
            return;
        }
        Check.Throws<OperationCanceledException>(() => M2M100EncoderProjection.TryProject(cpu,
            MemoryMarshal.AsBytes(matrix.AsSpan(1)), input, guarded.AsSpan(1, 26 * hidden), 26, new(true)),
            "cancelled encoder projection");
        Check.Throws<ArgumentException>(() => M2M100EncoderProjection.TryProject(cpu,
            MemoryMarshal.AsBytes(matrix.AsSpan(1)), input, input.AsSpan(0, 26 * hidden), 26, default),
            "encoder input overlap");
        Check.Throws<ArgumentException>(() => M2M100EncoderProjection.TryProject(cpu,
            MemoryMarshal.AsBytes(matrix.AsSpan(2)), input, guarded.AsSpan(1, 26 * hidden), 26, default),
            "incomplete encoder weight row");
        var random = new Random(20261226);
        for (int i = 0; i < matrix.Length; i++) matrix[i] = random.NextSingle() - 0.5f;
        for (int i = 0; i < input.Length; i++) input[i] = random.NextSingle() - 0.5f;
        matrix[1] = -0f;
        matrix[wide] = float.Epsilon;
        foreach (var (width, columns) in new[] { (hidden, hidden), (hidden, wide), (wide, hidden) })
        {
            var weights = MemoryMarshal.AsBytes(matrix.AsSpan(1, width * columns));
            foreach (int rows in new[] { 2, 3, 25, 26 })
            {
                var source = input.AsSpan(0, rows * width);
                var reference = expected.AsSpan(0, rows * columns);
                var actual = guarded.AsSpan(1, reference.Length);
                Array.Fill(guarded, float.NaN);
                Check.Equal(true, MappedLinear.TryFloat32(cpu, weights, source, reference, rows), "mapped encoder");
                Check.Equal(true, M2M100EncoderProjection.TryProject(cpu, weights, source, actual, rows, default),
                    "specialized encoder");
                Check.Equal(true, MemoryMarshal.AsBytes(actual).SequenceEqual(MemoryMarshal.AsBytes(reference)),
                    $"encoder bit parity {rows} x {width} x {columns}");
                Check.Equal(true, float.IsNaN(guarded[0]) && float.IsNaN(guarded[reference.Length + 1]),
                    "encoder guard words");
            }
        }
        Console.WriteLine("PASS encoder F32 bit parity, row tails, block boundaries, guards, fallback and cancellation");
    }
}
