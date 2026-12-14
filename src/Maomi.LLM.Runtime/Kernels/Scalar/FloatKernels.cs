namespace Maomi.LLM.Runtime.Kernels.Scalar;

/// <summary>Scalar FP32 accumulation. Output must not overlap either input; input-input aliasing is allowed.</summary>
public static class FloatKernels
{
    public static void Gemv(ReadOnlyMatrixView weights, ReadOnlySpan<float> input, Span<float> output, CancellationToken cancellationToken = default)
    {
        if (input.Length != weights.Columns || output.Length != weights.Rows) throw new ArgumentException("GEMV shape mismatch.");
        if (weights.Data.Overlaps(output) || input.Overlaps(output)) throw new ArgumentException("Output must not alias input storage.");
        cancellationToken.ThrowIfCancellationRequested();
        for (int r = 0; r < weights.Rows; r++) { cancellationToken.ThrowIfCancellationRequested(); float sum = 0; ReadOnlySpan<float> row = weights.Row(r); for (int k = 0; k < row.Length; k++) sum += row[k] * input[k]; output[r] = sum; }
    }
    /// <summary>Weights [out,in], activation [batch,in], destination [batch,out]. 4x4 output tiles and 32-element K tiles.</summary>
    public static void Gemm(ReadOnlyMatrixView weights, ReadOnlyMatrixView activation, MatrixView destination, CancellationToken cancellationToken = default)
    {
        if (activation.Columns != weights.Columns || destination.Rows != activation.Rows || destination.Columns != weights.Rows) throw new ArgumentException("GEMM shape mismatch.");
        if (weights.Data.Overlaps(destination.Data) || activation.Data.Overlaps(destination.Data)) throw new ArgumentException("Output must not alias input storage.");
        cancellationToken.ThrowIfCancellationRequested(); if (destination.Rows == 0 || destination.Columns == 0) return; Span<float> sums = stackalloc float[16];
        for (int b = 0; b < activation.Rows; b += Math.Min(4, activation.Rows - b)) for (int o = 0; o < weights.Rows; o += Math.Min(4, weights.Rows - o))
        {
            cancellationToken.ThrowIfCancellationRequested(); sums.Clear(); int nb = Math.Min(4, activation.Rows - b), no = Math.Min(4, weights.Rows - o);
            for (int start = 0; start < weights.Columns; start += Math.Min(32, weights.Columns - start))
            { int end = start + Math.Min(32, weights.Columns - start); for (int j = 0; j < no; j++) for (int k = start; k < end; k++) { float w = weights.Row(o + j)[k]; for (int i = 0; i < nb; i++) sums[i * 4 + j] += w * activation.Row(b + i)[k]; } }
            for (int i = 0; i < nb; i++) for (int j = 0; j < no; j++) destination.Row(b + i)[o + j] = sums[i * 4 + j];
        }
    }
}

