using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Kernels.Scalar;

/// <summary>
/// Scalar F32 transformer math with double reductions and no allocations. All supplied numeric
/// inputs must be finite, even masked keys. All outputs and scratch must be disjoint from all
/// inputs and each other; read-only inputs may alias. Lengths are exact except scratch capacity.
/// Zero axes are valid. No in-place operation is supported. Cancellation may leave partial
/// output/scratch; a caller must only publish a result after successful completion.
/// </summary>
public static class TransformerKernels
{
    /// <summary>Population variance on [rows,width]. For a constant row and epsilon=0, normalized values are zero, so output is beta.</summary>
    public static void LayerNorm(ReadOnlySpan<float> input, ReadOnlySpan<float> gamma,
        ReadOnlySpan<float> beta, Span<float> output, int rows, int width, float epsilon,
        CancellationToken cancellationToken = default)
    {
        int count = TensorOps.ElementCount(rows, width);
        if (!float.IsFinite(epsilon) || epsilon < 0) throw new ArgumentOutOfRangeException(nameof(epsilon));
        if (input.Length != count || output.Length != count || gamma.Length != width || beta.Length != width)
            throw new ArgumentException("LayerNorm shape mismatch.");
        TensorOps.RequireDistinct(input, output); TensorOps.RequireDistinct(gamma, output); TensorOps.RequireDistinct(beta, output);
        TensorOps.RequireFinite(input, cancellationToken); TensorOps.RequireFinite(gamma, cancellationToken); TensorOps.RequireFinite(beta, cancellationToken);
        if (count == 0) return;
        for (int r = 0; r < rows; r++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ReadOnlySpan<float> row = input.Slice(r * width, width);
            double sum = 0;
            for (int c = 0; c < width; c++) { CheckChunk(c, cancellationToken); sum += row[c]; }
            double mean = sum / width, variance = 0;
            for (int c = 0; c < width; c++) { CheckChunk(c, cancellationToken); double delta = row[c] - mean; variance += delta * delta; }
            double denominator = Math.Sqrt(variance / width + epsilon);
            for (int c = 0; c < width; c++)
            {
                double normalized = denominator == 0 ? 0 : (row[c] - mean) / denominator;
                float result = TensorOps.FiniteResult(normalized * gamma[c] + beta[c]);
                cancellationToken.ThrowIfCancellationRequested(); output[r * width + c] = result;
            }
        }
        cancellationToken.ThrowIfCancellationRequested();
    }

    /// <summary>Stable row softmax. A zero-width row has no output elements.</summary>
    public static void SoftmaxRows(ReadOnlySpan<float> input, Span<float> output,
        int rows, int columns, CancellationToken cancellationToken = default)
        => SoftmaxRowsCore(input, output, rows, columns, false, cancellationToken);

    internal static void SoftmaxRowsInPlace(ReadOnlySpan<float> input, Span<float> output,
        int rows, int columns, CancellationToken cancellationToken = default)
        => SoftmaxRowsCore(input, output, rows, columns, true, cancellationToken);

    private static void SoftmaxRowsCore(ReadOnlySpan<float> input, Span<float> output,
        int rows, int columns, bool allowInPlace, CancellationToken cancellationToken)
    {
        int count = TensorOps.ElementCount(rows, columns);
        if (input.Length != count || output.Length != count) throw new ArgumentException("Softmax shape mismatch.");
        if (allowInPlace) TensorOps.RequireSameOrDistinct(input, output);
        else TensorOps.RequireDistinct(input, output);
        TensorOps.RequireFinite(input, cancellationToken);
        if (count == 0) return;
        for (int r = 0; r < rows; r++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ReadOnlySpan<float> row = input.Slice(r * columns, columns);
            double max = row[0], sum = 0;
            for (int c = 1; c < columns; c++) { CheckChunk(c, cancellationToken); max = Math.Max(max, row[c]); }
            for (int c = 0; c < columns; c++) { CheckChunk(c, cancellationToken); sum += Math.Exp(row[c] - max); }
            for (int c = 0; c < columns; c++)
            {
                float result = (float)(Math.Exp(row[c] - max) / sum);
                cancellationToken.ThrowIfCancellationRequested(); output[r * columns + c] = result;
            }
        }
        cancellationToken.ThrowIfCancellationRequested();
    }

    /// <summary>
    /// GELU(x)=x/2*(1+erf(x/sqrt(2))). Uses Abramowitz and Stegun 7.1.26,
    /// erf absolute approximation error &lt;=1.5e-7 (before F32 rounding), not tanh GELU.
    /// On [-12,12], the independent Gaussian-integration gate bounds F32 GELU absolute
    /// error by 9e-7. This is a scalar approximation gate, not a real-model quality claim.
    /// </summary>
    public static void GeluErf(ReadOnlySpan<float> input, Span<float> output, CancellationToken cancellationToken = default)
    {
        ValidateElementwise(input, output, cancellationToken);
        for (int i = 0; i < input.Length; i++)
        {
            double x = input[i], z = Math.Abs(x) / Math.Sqrt(2), t = 1 / (1 + .3275911 * z);
            double erfc = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - .284496736) * t + .254829592) * t * Math.Exp(-z * z);
            // Compute the negative tail directly, avoiding cancellation in 1-erf(abs(x)).
            float result = (float)(x == 0 ? 0 : x * .5 * (x < 0 ? erfc : 2 - erfc));
            cancellationToken.ThrowIfCancellationRequested(); output[i] = result;
        }
        cancellationToken.ThrowIfCancellationRequested();
    }

    /// <summary>x*sigmoid(x), evaluating the exponential on the nonpositive side for stability.</summary>
    public static void Swish(ReadOnlySpan<float> input, Span<float> output, CancellationToken cancellationToken = default)
    {
        ValidateElementwise(input, output, cancellationToken);
        for (int i = 0; i < input.Length; i++)
        {
            double x = input[i], exp = Math.Exp(-Math.Abs(x));
            float result = (float)(x >= 0 ? x / (1 + exp) : x * exp / (1 + exp));
            cancellationToken.ThrowIfCancellationRequested(); output[i] = result;
        }
        cancellationToken.ThrowIfCancellationRequested();
    }

    /// <summary>
    /// Q/K/V and output are head-major contiguous [heads,time,headWidth]. A mask is either
    /// empty (all valid) or exactly keyCount bytes (zero invalid, nonzero valid).
    /// Causal keys satisfy j &lt;= (long)queryPositionOffset+i; negative offsets are allowed.
    /// queryScale multiplies each dot product once. The first keyCount scratch elements
    /// store row exponentials; extra scratch remains untouched. Empty/all-masked rows output
    /// zero. Two dot passes keep even extreme finite F32 inputs stable without F32 logits
    /// overflow or a full attention matrix. All axes/products/aliases validate before writes.
    /// </summary>
    public static void Attention(ReadOnlySpan<float> query, ReadOnlySpan<float> key,
        ReadOnlySpan<float> value, ReadOnlySpan<byte> validKeys, Span<float> output,
        Span<float> scoreScratch, int heads, int queryCount, int keyCount, int headWidth,
        int queryPositionOffset, bool causal, float queryScale, CancellationToken cancellationToken = default)
    {
        int qRows = TensorOps.ElementCount(heads, queryCount), kRows = TensorOps.ElementCount(heads, keyCount);
        int qElements = TensorOps.ElementCount(qRows, headWidth), kElements = TensorOps.ElementCount(kRows, headWidth);
        if (!float.IsFinite(queryScale)) throw new ArgumentOutOfRangeException(nameof(queryScale));
        if (query.Length != qElements || output.Length != qElements || key.Length != kElements || value.Length != kElements ||
            (!validKeys.IsEmpty && validKeys.Length != keyCount) || scoreScratch.Length < keyCount)
            throw new ArgumentException("Attention shape, mask or scratch capacity mismatch.");
        TensorOps.RequireDistinct(query, output); TensorOps.RequireDistinct(key, output); TensorOps.RequireDistinct(value, output);
        TensorOps.RequireDistinct(query, scoreScratch); TensorOps.RequireDistinct(key, scoreScratch); TensorOps.RequireDistinct(value, scoreScratch);
        TensorOps.RequireDistinct(output, scoreScratch);
        if (!validKeys.IsEmpty && (MaskOverlaps(validKeys, output, cancellationToken) || MaskOverlaps(validKeys, scoreScratch, cancellationToken)))
            throw new ArgumentException("Attention writable storage must not overlap the key mask.");
        TensorOps.RequireFinite(query, cancellationToken); TensorOps.RequireFinite(key, cancellationToken); TensorOps.RequireFinite(value, cancellationToken);
        if (qElements == 0) return;
        for (int h = 0; h < heads; h++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            for (int i = 0; i < queryCount; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                ReadOnlySpan<float> q = query.Slice((h * queryCount + i) * headWidth, headWidth);
                double max = double.NegativeInfinity;
                for (int j = 0; j < keyCount; j++)
                {
                    CheckChunk(j, cancellationToken);
                    if (IsValid(validKeys, j, queryPositionOffset, i, causal))
                        max = Math.Max(max, Dot(q, key.Slice((h * keyCount + j) * headWidth, headWidth), cancellationToken) * queryScale);
                }
                double sum = 0;
                for (int j = 0; j < keyCount; j++)
                {
                    double exp = IsValid(validKeys, j, queryPositionOffset, i, causal)
                        ? Math.Exp(Dot(q, key.Slice((h * keyCount + j) * headWidth, headWidth), cancellationToken) * queryScale - max) : 0;
                    // Sum the stored F32 exponentials so normalization matches the actual scratch.
                    cancellationToken.ThrowIfCancellationRequested(); scoreScratch[j] = (float)exp; sum += scoreScratch[j];
                }
                for (int d = 0; d < headWidth; d++)
                {
                    double weighted = 0;
                    if (sum != 0)
                        for (int j = 0; j < keyCount; j++) { CheckChunk(j, cancellationToken); weighted += scoreScratch[j] * (double)value[(h * keyCount + j) * headWidth + d]; }
                    float result = (float)(sum == 0 ? 0 : weighted / sum);
                    cancellationToken.ThrowIfCancellationRequested(); output[(h * queryCount + i) * headWidth + d] = result;
                }
            }
        }
        cancellationToken.ThrowIfCancellationRequested();
    }

    private static bool MaskOverlaps(ReadOnlySpan<byte> mask, Span<float> writable, CancellationToken cancellationToken)
    {
        // AsBytes requires its byte length to fit int, even when Overlaps only compares
        // addresses. Keep each cast bounded, without reading the writable storage. This
        // also covers large caller-owned scratch capacity when the active shape is empty.
        const int chunkFloats = 65_536;
        for (int offset = 0; offset < writable.Length;)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int count = Math.Min(chunkFloats, writable.Length - offset);
            if (mask.Overlaps(MemoryMarshal.AsBytes(writable.Slice(offset, count)))) return true;
            offset = checked(offset + count); // count <= Length-offset, including the final tail.
        }
        return false;
    }

    private static bool IsValid(ReadOnlySpan<byte> mask, int key, int offset, int query, bool causal)
        => (mask.IsEmpty || mask[key] != 0) && (!causal || key <= (long)offset + query);

    private static double Dot(ReadOnlySpan<float> left, ReadOnlySpan<float> right, CancellationToken cancellationToken)
    {
        double sum = 0;
        for (int i = 0; i < left.Length; i++) { CheckChunk(i, cancellationToken); sum += left[i] * (double)right[i]; }
        return sum;
    }

    private static void CheckChunk(int index, CancellationToken cancellationToken)
    {
        if ((index & 255) == 0) cancellationToken.ThrowIfCancellationRequested();
    }

    private static void ValidateElementwise(ReadOnlySpan<float> input, Span<float> output, CancellationToken cancellationToken)
    {
        if (input.Length != output.Length) throw new ArgumentException("Elementwise shape mismatch.");
        TensorOps.RequireDistinct(input, output); TensorOps.RequireFinite(input, cancellationToken);
    }
}
