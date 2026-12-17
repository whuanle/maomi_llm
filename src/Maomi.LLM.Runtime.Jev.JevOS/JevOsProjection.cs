using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Kernels.Scalar;

#if JEVOS_V5
namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;
#else
namespace Maomi.LLM.Runtime.Models.Jev.JevOS;
#endif

internal static class JevOsProjection
{
    internal static void Run(CpuKernelDispatch cpu, uint type, ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, Span<float> scratch, int rows, int stride, int count, bool foldGate, CancellationToken ct)
    {
        int width = input.Length / rows;
        int rowBytes = JevOsQuant.RowBytes(type, width);
        var panel = scratch[..(4 * width)];
        if (!foldGate)
        {
            Columns(cpu, type, weights, input, output, panel, rows, stride, count, rowBytes, ct);
            return;
        }

        // One scheduler dispatch covers all 4608 columns. Each worker folds a
        // cache line of up values per token into its own disjoint gate slice.
        const int chunk = 16;
        if (rows is < 1 or > JevOsRuntime.MaximumPromptTokens || stride != JevOsProfile.FeedForward ||
            count % chunk != 0 || output.Length < (rows - 1) * stride + count)
            throw new ArgumentException("Invalid JevOS gate slice.");
        Span<float> up = stackalloc float[rows * chunk];
        for (int col = 0; col < count; col += chunk)
        {
            Columns(cpu, type, weights.Slice(col * rowBytes, chunk * rowBytes), input, up, panel,
                rows, chunk, chunk, rowBytes, ct);
            for (int row = 0; row < rows; row++)
            {
                if ((row & 15) == 0) ct.ThrowIfCancellationRequested();
                var gate = output.Slice(row * stride + col, chunk);
                var values = up.Slice(row * chunk, chunk);
                for (int i = 0; i < chunk; i++)
                {
                    if (!float.IsFinite(values[i]))
                        throw new EngineException(EngineError.InvalidModelSchema, "Nonfinite model computation.", "weights");
                    double x = gate[i], exp = Math.Exp(-Math.Abs(x));
                    gate[i] = (float)(x >= 0 ? x / (1 + exp) : x * exp / (1 + exp)) * values[i];
                }
            }
        }
    }

    private static void Columns(CpuKernelDispatch cpu, uint type, ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, Span<float> panel, int rows, int stride, int count, int rowBytes, CancellationToken ct)
    {
        if (rows == 1 && JevOsQuant.TrySingle(cpu, type, weights, input, output, count, ct)) return;
        int width = input.Length / rows;
        for (int col = 0; col < count; col += 4)
        {
            JevOsQuant.Decode(cpu, type, weights.Slice(col * rowBytes, 4 * rowBytes), panel, ct);
            var target = output[col..];
            if (JevPanel.TryProject(cpu, panel, input, target, rows, stride, ct)) continue;
            if (MappedLinear.TryFloat32(cpu, MemoryMarshal.AsBytes(panel), input, target, rows, stride, ct)) continue;
            cpu.Gemm(new ReadOnlyMatrixView(panel, 4, width, width), new ReadOnlyMatrixView(input, rows, width, width),
                new MatrixView(target, rows, 4, stride), ct);
        }
    }
}
