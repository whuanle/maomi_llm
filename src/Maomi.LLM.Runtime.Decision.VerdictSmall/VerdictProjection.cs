using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Models.Decision.VerdictSmall;

internal readonly ref struct VerdictProjection(InferenceContext context, CpuKernelDispatch cpu, CpuScheduler? scheduler, DecisionModelConstants constants)
{
    private readonly InferenceContext _context = context;
    private readonly Columns? _parallel = cpu.Mode == CpuKernelMode.Avx2 && scheduler is { MaxConcurrency: > 1 }
        ? new(scheduler, cpu)
        : null;

    internal void Project(int slot, ReadOnlySpan<float> input, Span<float> output, int rows, int width,
        int columns, ReadOnlySpan<float> bias, CancellationToken ct, bool activate = false)
    {
        if (cpu.Mode != CpuKernelMode.Avx2 || !Avx2.IsSupported)
        {
            new CpuDecisionMath(_context, cpu).Project(slot, input, output, rows, width, columns, bias, ct);
            if (activate)
            {
                Span<float> activated = stackalloc float[1536];
                for (int i = 0; i < output.Length; i += activated.Length)
                {
                    var row = output.Slice(i, activated.Length);
                    TransformerKernels.GeluErf(row, activated, ct);
                    activated.CopyTo(row);
                }
            }
            return;
        }

        if (rows is < 1 or > 512 || width is not (384 or 1536) || columns is not (384 or 1536) ||
            input.Length != rows * width || output.Length != rows * columns || bias.Length != columns ||
            input.Overlaps(output) || (activate && columns != 1536))
            throw new ArgumentException("Invalid Verdict projection buffers.");

        _context.WithTensorBytes(slot, 0, checked(width * columns * sizeof(float)), static (weights, state) =>
        {
            if (weights.Overlaps(MemoryMarshal.AsBytes(state.Output)))
                throw new ArgumentException("Aliased Verdict projection weights.");
            if (state.Panels is not null)
                weights = state.Panels.Get(state.Slot, weights, state.Input.Length / state.Rows, state.Token);
            if (state.Parallel?.TryProject(weights, state.Input, state.Output, state.Rows, state.Bias, state.Activate, state.Token) == true) return;
            Multiply(state.Cpu, weights, state.Input, state.Output, state.Rows, state.Output.Length / state.Rows, state.Token);
            Finish(state.Output, state.Bias, state.Rows, state.Bias.Length, state.Activate, state.Cpu, state.Token);
        }, new State(slot, rows >= 6 && cpu.UsesFp32Fma ? VerdictPanels.For(constants) : null, cpu, _parallel, input, output, bias, rows, activate, ct));
    }

    private static void Finish(Span<float> output, ReadOnlySpan<float> bias, int rows, int stride,
        bool activate, CpuKernelDispatch cpu, CancellationToken ct)
    {
        int columns = bias.Length;
        for (int start = 0; start < rows * stride; start += stride)
        {
            ct.ThrowIfCancellationRequested();
            var row = output.Slice(start, columns);
            for (int i = 0; i < columns; i += 8)
            {
                var result = Vector256.Create(row.Slice(i, 8)) + Vector256.Create(bias.Slice(i, 8));
                if (!Vector256.LessThanAll(Vector256.Abs(result), Vector256.Create(float.PositiveInfinity)))
                    throw new EngineException(EngineError.InvalidModelSchema, "Nonfinite model computation.", "weights");
                result.CopyTo(row[i..]);
            }
            if (!activate) continue;
            if (cpu.UsesFp32Fma) VerdictActivation.GeluFloat(row, ct);
            else VerdictActivation.Gelu(row, cpu.UsesFma, ct);
        }
    }

    internal sealed class Columns(CpuScheduler scheduler, CpuKernelDispatch cpu)
        : ParallelProjection(scheduler, Math.Min(4, scheduler.MaxConcurrency))
    {
        private nint _bias;
        private bool _activate;

        internal unsafe bool TryProject(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
            Span<float> output, int rows, ReadOnlySpan<float> bias, bool activate, CancellationToken ct)
        {
            // TryRun joins all column owners before the bias pin expires.
            fixed (float* b = bias)
            {
                _bias = (nint)b;
                _activate = activate;
                try { return TryRun(weights, input, output, rows, input.Length / rows * sizeof(float), ct); }
                finally { _bias = 0; }
            }
        }

        protected override void Drain()
        {
            using var placement = new PerformanceCoreScope();
            base.Drain();
        }

        protected override unsafe void ProjectColumns(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
            Span<float> output, int rows, int stride, int count, CancellationToken ct)
        {
            Multiply(cpu, weights, input, output, rows, stride, ct);
            // ParallelProjection passes the destination suffix beginning at
            // this owner's first column, with the original row stride.
            int column = rows * stride - output.Length;
            var bias = new ReadOnlySpan<float>((float*)_bias, stride).Slice(column, count);
            Finish(output, bias, rows, stride, _activate, cpu, ct);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Multiply(CpuKernelDispatch cpu, ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, CancellationToken ct)
    {
        if (rows < 3 || !cpu.UsesFma || !Fma.IsSupported)
        {
            if (!MappedLinear.TryFloat32(cpu, weights, input, output, rows, stride, ct))
                throw new InvalidOperationException("Unsupported Verdict projection.");
            return;
        }

        int width = input.Length / rows;
        int columns = weights.Length / (width * sizeof(float));
        if (columns < 4 || columns % 4 != 0 || columns > stride ||
            weights.Length != columns * width * sizeof(float) || output.Length < (rows - 1) * stride + columns)
            throw new ArgumentException("Invalid Verdict projection partition.");
        var matrix = MemoryMarshal.Cast<byte, float>(weights);
        if (rows >= 6 && cpu.UsesFp32Fma)
        {
            VerdictPanels.Multiply(matrix, input, output, rows, width, stride, ct);
            return;
        }
        // A 512-row FFN input spans 3 MiB. Reuse a 720 KiB block across
        // the worker's columns before reading the next part of the sequence.
        int block = width == 1536 ? 120 : rows;
        for (int start = 0; start < rows; start += block)
        {
            int end = Math.Min(start + block, rows);
            for (int column = 0; column < columns; column += 4)
            {
                ct.ThrowIfCancellationRequested();
                // A tail shorter than three rows overlaps only this worker's own output.
                for (int row = start; row < end;)
                {
                    row = Math.Min(row, end - 3);
                    VerdictDot.Tile(in matrix[column * width], in input[row * width],
                        ref output[row * stride + column], width, stride);
                    row += 3;
                }
            }
        }
    }

    internal readonly ref struct State(int slot, VerdictPanels? panels, CpuKernelDispatch cpu, Columns? parallel, ReadOnlySpan<float> input,
        Span<float> output, ReadOnlySpan<float> bias, int rows, bool activate, CancellationToken ct)
    {
        internal readonly int Slot = slot;
        internal readonly VerdictPanels? Panels = panels;
        internal readonly ReadOnlySpan<float> Bias = bias;
        internal readonly bool Activate = activate;
        internal readonly CpuKernelDispatch Cpu = cpu;
        internal readonly Columns? Parallel = parallel;
        internal readonly ReadOnlySpan<float> Input = input;
        internal readonly Span<float> Output = output;
        internal readonly int Rows = rows;
        internal readonly CancellationToken Token = ct;
    }
}
