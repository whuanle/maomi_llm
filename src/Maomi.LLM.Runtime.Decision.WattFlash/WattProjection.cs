using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Decision.WattFlash;

internal readonly ref struct WattProjection(InferenceContext context, CpuKernelDispatch kernels, CpuScheduler? scheduler)
{
    private readonly InferenceContext _context = context;
    private readonly CpuDecisionMath _fallback = new(context, kernels, kernels.UsesFma ? null : scheduler);
    private readonly Workers? _workers = scheduler is { MaxConcurrency: > 1 } && kernels.UsesFma
        ? new Workers(scheduler, kernels.UsesFp32Fma) : null;

    internal bool FusesGelu => kernels.UsesFma && Fma.IsSupported && Avx2.IsSupported;

    internal void Project(int slot, ReadOnlySpan<float> input, Span<float> output, int rows,
        int width, int columns, CancellationToken ct)
    {
        if (!FusesGelu)
        {
            _fallback.Project(slot, input, output, rows, width, columns, default, ct);
            return;
        }
        if (width is not (384 or 1152) || columns is not (384 or 1152 or 2304) || rows is < 3 or > 8192 ||
            input.Length != rows * width || output.Length != rows * columns || input.Overlaps(output))
            throw new ArgumentException("Invalid Watt projection.");
        int rowBytes = width * (_context.Profile.Tensors[slot].Type == 65536 ? 2 : 4);
        _context.WithTensorBytes(slot, 0, rowBytes * columns, static (weights, request) =>
        {
            if (weights.Length != request.RowBytes * request.Columns ||
                weights.Overlaps(MemoryMarshal.AsBytes(request.Output)))
                throw new ArgumentException("Invalid Watt projection weights.");
            if (request.Parallel?.Run(weights, request) == true) return;
            ProjectColumns(weights, request.Input, request.Output, request.Rows, request.Columns,
                request.Columns, request.Token, request.Fp32);
        }, new Request(input, output, rows, columns, rowBytes, ct, _workers, kernels.UsesFp32Fma));
        WattElementwise.Finite(output, ct);
    }

    internal readonly ref struct Request(ReadOnlySpan<float> input, Span<float> output, int rows, int columns,
        int rowBytes, CancellationToken ct, Workers? workers, bool fp32)
    {
        internal readonly ReadOnlySpan<float> Input = input;
        internal readonly Span<float> Output = output;
        internal readonly int Rows = rows, Columns = columns, RowBytes = rowBytes;
        internal readonly CancellationToken Token = ct;
        internal readonly Workers? Parallel = workers;
        internal readonly bool Fp32 = fp32;
    }

    internal sealed class Workers(CpuScheduler scheduler, bool fp32) : ParallelProjection(scheduler, Math.Min(4, scheduler.MaxConcurrency))
    {
        internal bool Run(ReadOnlySpan<byte> weights, Request request)
            => TryRun(weights, request.Input, request.Output, request.Rows, request.RowBytes, request.Token);

        protected override void Drain()
        {
            using var placement = new PerformanceCoreScope();
            base.Drain();
        }

        protected override void ProjectColumns(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
            Span<float> output, int rows, int stride, int count, CancellationToken ct)
            => WattProjection.ProjectColumns(weights, input, output, rows, stride, count, ct, fp32);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ProjectColumns(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input, Span<float> output,
        int rows, int stride, int columns, CancellationToken ct, bool fp32)
    {
        int width = input.Length / rows;
        // ParallelProjection passes a suffix starting at the first owned column.
        // A shard contains whole 16-column groups, including its share of Wi's GELU.
        int start = rows * stride - output.Length;
        if (start < 0 || columns <= 0 || start + columns > stride || (columns | start) % 16 != 0 ||
            weights.Length != columns * width * 2 && weights.Length != columns * width * 4)
            throw new ArgumentException("Invalid Watt projection shard.");
        int panelColumns = width == 384 ? 16 : 8;
        int panelBytes = weights.Length / columns * panelColumns;
        bool bf16 = panelBytes == 2 * panelColumns * width;
        // Reuse three input rows over several four-column tiles. The decoded
        // BF16 panel is 24 KiB for width 384 and 36 KiB for width 1152.
        Span<float> buffer = stackalloc float[bf16 ? panelColumns * width + 15 : 0];
        Span<float> decoded = buffer;
        if (bf16)
        {
            unsafe
            {
                nuint address = (nuint)Unsafe.AsPointer(ref MemoryMarshal.GetReference(buffer));
                decoded = buffer.Slice((int)((64 - (address & 63)) & 63) / 4, panelColumns * width);
            }
        }
        for (int col = 0; col < columns; col += panelColumns)
        {
            ct.ThrowIfCancellationRequested();
            var panel = weights.Slice(col / panelColumns * panelBytes, panelBytes);
            scoped ReadOnlySpan<float> floats = MemoryMarshal.Cast<byte, float>(panel);
            if (bf16)
            {
                ref ushort source = ref MemoryMarshal.GetReference(MemoryMarshal.Cast<byte, ushort>(panel));
                ref float dest = ref MemoryMarshal.GetReference(decoded);
                for (nuint i = 0; i < (nuint)decoded.Length; i += 32)
                {
                    Expand(ref source, ref dest, i);
                    Expand(ref source, ref dest, i + 8);
                    Expand(ref source, ref dest, i + 16);
                    Expand(ref source, ref dest, i + 24);
                }
                floats = decoded;
            }
            // Recompute at most two rows in the final tile. Column owners are disjoint.
            for (int row = 0; row < rows;)
            {
                row = Math.Min(row, rows - 3);
                if ((row & 63) < 3) ct.ThrowIfCancellationRequested();
                for (int j = 0; j < panelColumns; j += 4)
                    WattDot.Tile(in floats[j * width], in input[row * width], ref output[row * stride + col + j], width, stride);
                row += 3;
            }
        }
        // Only Wi has 2 * 1152 outputs. Its first half is the GELU branch.
        if (stride == 2304)
        {
            int count = Math.Min(columns, 1152 - start);
            if (count <= 0) return;
            for (int row = 0; row < rows; row++)
            {
                ct.ThrowIfCancellationRequested();
                var values = output.Slice(row * stride, count);
                WattElementwise.Finite(values, ct);
                if (fp32) WattElementwise.GeluFloat(values);
                else WattElementwise.Gelu(values);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Expand(ref ushort source, ref float dest, nuint index)
    {
        var words = Avx2.ConvertToVector256Int32(Vector128.LoadUnsafe(ref source, index));
        Avx2.ShiftLeftLogical(words, 16).AsSingle().StoreUnsafe(ref dest, index);
    }
}
