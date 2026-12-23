using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32;

/// <summary>Exclusive synchronous access to the frozen recognizer's full softmax output.</summary>
public sealed class PpOcrV4ProbabilitySession : ModelSession
{
    public const int InputElements = 3 * 48 * 320;
    public const int Steps = 40;
    public const int Classes = 6625;
    public const int OutputElements = Steps * Classes;

    private readonly LoadedModel _model;
    private readonly ModelLease<FixedGraphPlanProfile, FixedGraphConstants> _lease;
    private readonly WorkspaceArena _arena;

    internal PpOcrV4ProbabilitySession(LoadedModel model, ModelLease<FixedGraphPlanProfile, FixedGraphConstants> lease,
        CancellationToken ct) : base(lease)
    {
        _model = model;
        _lease = lease;
        _arena = lease.CreateWorkspace(lease.Profile.WorkspaceCapacity, 64, ct);
    }

    /// <summary>Converts one normalized BGR [1,3,48,320] tensor to row-major [40,6625]
    /// probabilities. Column zero is CTC blank. Supply distinct, stable buffers until return.
    /// Only consume the output after a successful call, as it temporarily holds logits.</summary>
    public void Run(ReadOnlyMemory<float> input, Memory<float> probabilities, CancellationToken cancellationToken = default)
    {
        EnterOperation();
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (input.Length != InputElements)
                throw new ArgumentException("Expected a [1,3,48,320] tensor.", nameof(input));
            if (probabilities.Length != OutputElements)
                throw new ArgumentException("Expected a [40,6625] output.", nameof(probabilities));

            var state = new Request(this, input, probabilities, cancellationToken);
            _model.CpuScheduler.Execute(state, static (request, _) =>
                request.Session._lease.WithConstants(static (constants, run) =>
                    run.Session.WithWorkspaceBytes(run.Session._arena, 0, run.Session._arena.CapacityBytes,
                        static (arena, args) => args.run.Session.Compute(args.constants, arena,
                            args.run.Input.Span, args.run.Output.Span, args.run.Token),
                        (constants, run)), request), cancellationToken);
            cancellationToken.ThrowIfCancellationRequested();
        }
        finally { ExitOperation(); }
    }

    private readonly record struct Request(PpOcrV4ProbabilitySession Session, ReadOnlyMemory<float> Input,
        Memory<float> Output, CancellationToken Token);

    private void Compute(FixedGraphConstants constants, Span<byte> arena, ReadOnlySpan<float> input,
        Span<float> probabilities, CancellationToken ct)
    {
        if (input.Overlaps(probabilities)) throw new ArgumentException("Input and output must be distinct.");
        CheckFinite(input, ct);
        var executor = new FixedGraphExecutor(constants.Graph, _model.Kernels, _lease, constants.Region);
        input.CopyTo(executor.Input(arena));
        if (executor.Kernels.UsesFp32Fma && constants.Projection is { } projection &&
            projection.TryProject(executor, arena[.._lease.Profile.FastWorkspaceCapacity], probabilities, ct))
        {
            // All graph buffers are now dead. Keep the one-row scratch inside the admitted workspace.
#if NET9_0_OR_GREATER
            Normalize(probabilities, arena, ct);
#else
            executor.Kernels.Softmax(probabilities, [1, Steps, Classes], probabilities, 2, ct);
#endif
            return;
        }

        executor.Execute(arena, ct);
        executor.Output(arena).CopyTo(probabilities);
    }

    private static void CheckFinite(ReadOnlySpan<float> input, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        int i = 0;
        if (Vector256.IsHardwareAccelerated)
        {
            var limit = Vector256.Create(float.MaxValue);
            for (; i <= input.Length - 8; i += 8)
                if (!Vector256.LessThanOrEqualAll(Vector256.Abs(Vector256.Create(input.Slice(i, 8))), limit))
                    throw new ArgumentException("Expected a finite input tensor.", nameof(input));
        }
        for (; i < input.Length; i++)
            if (!float.IsFinite(input[i])) throw new ArgumentException("Expected a finite input tensor.", nameof(input));
    }

#if NET9_0_OR_GREATER
    // Match RowSoftmax.Normalize bit for bit. Reuse the first 6,624 FP64 exponentials
    // without changing lane reduction order, division rounding or the scalar remainder.
    internal static void Normalize(Span<float> logits, Span<byte> scratch, CancellationToken ct)
    {
        const int tail = Classes - 1;
        var exponents = MemoryMarshal.Cast<byte, Vector256<double>>(scratch[..(tail * sizeof(double))]);
        for (int offset = 0; offset < OutputElements; offset += Classes)
        {
            var row = logits.Slice(offset, Classes);
            float max = CtcProjection.Maximum(row, ct); // Also rejects nonfinite logits.
            var peak = Vector256.Create((double)max);
            var totals = Vector256<double>.Zero;
            for (int j = 0; j < exponents.Length; j++)
            {
                if ((j & 255) == 0) ct.ThrowIfCancellationRequested();
                var x = Avx.ConvertToVector256Double(Vector128.Create<float>(row.Slice(j * 4, 4)));
                var value = Vector256.Exp(x - peak);
                exponents[j] = value;
                totals += value;
            }

            // The reference widens before subtracting for the denominator, but
            // subtracts in float for the last numerator. The two can differ by an ulp.
            double sum = Vector256.Sum(totals) + Math.Exp((double)row[tail] - max);
            var scale = Vector256.Create(sum);
            for (int j = 0; j < exponents.Length; j++)
            {
                if ((j & 255) == 0) ct.ThrowIfCancellationRequested();
                Avx.ConvertToVector128Single(exponents[j] / scale).CopyTo(row[(j * 4)..]);
            }
            row[tail] = (float)(Math.Exp(row[tail] - max) / sum);
        }
        ct.ThrowIfCancellationRequested();
    }
#endif
}
