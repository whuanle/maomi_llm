using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Kernels.Scalar;

/// <summary>
/// Span element addition used after the existing P2/P3 projections. All operands must be
/// finite. Output is exactly sized and disjoint from every input (including partial overlap).
/// Read-only operands may alias. No operation is in-place. Cancellation may leave a prefix
/// written; callers publish a result only after the entire operation succeeds.
/// </summary>
public static class TensorOps
{
    /// <summary>Add a width-sized bias to each contiguous row of [rows,width]. Empty axes are valid.</summary>
    public static void AddBiasRows(ReadOnlySpan<float> input, ReadOnlySpan<float> bias,
        Span<float> output, int rows, int width, CancellationToken cancellationToken = default)
    {
        int count = ElementCount(rows, width);
        if (input.Length != count || output.Length != count || bias.Length != width)
            throw new ArgumentException("Bias-add shape mismatch.");
        RequireDistinct(input, output); RequireDistinct(bias, output);
        RequireFinite(input, cancellationToken); RequireFinite(bias, cancellationToken);
        if (count == 0) return;
        for (int r = 0; r < rows; r++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            for (int c = 0; c < width; c++)
            {
                float result = FiniteResult((double)input[r * width + c] + bias[c]);
                cancellationToken.ThrowIfCancellationRequested();
                output[r * width + c] = result;
            }
        }
        cancellationToken.ThrowIfCancellationRequested();
    }

    /// <summary>Elementwise sum of two equally sized spans, with a distinct equally sized output.</summary>
    public static void AddResidual(ReadOnlySpan<float> left, ReadOnlySpan<float> right,
        Span<float> output, CancellationToken cancellationToken = default)
    {
        if (left.Length != right.Length || left.Length != output.Length)
            throw new ArgumentException("Residual shape mismatch.");
        RequireDistinct(left, output); RequireDistinct(right, output);
        RequireFinite(left, cancellationToken); RequireFinite(right, cancellationToken);
        for (int i = 0; i < output.Length; i++)
        {
            float result = FiniteResult((double)left[i] + right[i]);
            cancellationToken.ThrowIfCancellationRequested(); output[i] = result;
        }
        cancellationToken.ThrowIfCancellationRequested();
    }

    internal static int ElementCount(int rows, int width)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(rows); ArgumentOutOfRangeException.ThrowIfNegative(width);
        return checked(rows * width);
    }

    public static void RequireDistinct(ReadOnlySpan<float> input, Span<float> output)
    {
        if (input.Overlaps(output)) throw new ArgumentException("Writable storage must not overlap an input or another writable span.");
    }

    internal static void RequireSameOrDistinct(ReadOnlySpan<float> input, Span<float> output)
    {
        if (input.Length == output.Length && (input.IsEmpty ||
            Unsafe.AreSame(ref MemoryMarshal.GetReference(input), ref MemoryMarshal.GetReference(output)))) return;
        RequireDistinct(input, output);
    }

    internal static void RequireFinite(ReadOnlySpan<float> input, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        for (int i = 0; i < input.Length; i++)
        {
            if ((i & 255) == 0) cancellationToken.ThrowIfCancellationRequested();
            if (!float.IsFinite(input[i])) throw new ArgumentException("Kernel input must contain only finite values.");
        }
        cancellationToken.ThrowIfCancellationRequested();
    }

    internal static float FiniteResult(double value)
    {
        float result = (float)value;
        if (!float.IsFinite(result)) throw new ArithmeticException("Kernel result exceeds finite F32 range.");
        return result;
    }
}
