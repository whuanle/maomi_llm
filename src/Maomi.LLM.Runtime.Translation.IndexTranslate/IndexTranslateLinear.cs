using System.Runtime.Intrinsics.X86;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

internal readonly ref partial struct IndexTranslateModel
{
    private void ReadWeights(int slot, Span<float> output) =>
        context.WithTensorBytes(slot, 0, output.Length * (quant is null ? 2 : 4), static (bytes, state) =>
        {
            state.Token.ThrowIfCancellationRequested();
            if (bytes.Length == state.Output.Length * sizeof(float)) MemoryMarshal.Cast<byte, float>(bytes).CopyTo(state.Output);
            else CpuWeightTiles.DecodeBFloat16(state.Cpu, bytes, state.Output, state.Token);
        }, new DecodeState(kernels, output, ct));

    private void LinearAttention(IndexTranslateWeights.Layer w, ReadOnlySpan<float> input, Span<float> output,
        int rows, int past, int linearIndex, int sourceLayer, string? name, string? phase,
        scoped ReadOnlySpan<BatchRow> batch, IndexTranslateLinearState[]? states, TemplateSnapshot? template)
    {
        int prefix = template is null ? 0 : past;
        int projectedRows = rows;
        rows += prefix;
        var raw = buffers.WideA(rows); var convolved = buffers.WideB(rows); var z = buffers.Z(projectedRows);
        var a = buffers.A(rows); var beta = buffers.B(rows); var mixed = buffers.Attended(rows);
        Project(w.Qkv, input, raw[(prefix * 6144)..], projectedRows);
        Project(w.Z, input, z, projectedRows);
        Project(w.A, input, a[(prefix * 16)..], projectedRows);
        Project(w.B, input, beta[(prefix * 16)..], projectedRows);
        template?.TransferLinear(linearIndex, raw, a, beta);
        var history = linear.Conv(linearIndex); var state = linear.Recurrent(linearIndex);
        var convWeights = buffers.Tile[..(6144 * 4)];
        string? full = name is null ? null : name + "linear_attn.";
        int convRows = phase == "prefill" && name is not null ? rows + 3 : rows;
        var convOutput = buffers.WideB(convRows);
        if (!batch.IsEmpty || past > prefix)
        {
            ReadWeights(w.Conv, convWeights);
            for (int r = 0; r < rows; r++)
            {
                ct.ThrowIfCancellationRequested();
                var prev = batch.IsEmpty ? history : states![batch[r].Index].Conv(linearIndex);
                IndexTranslateConvolution.Advance(raw.Slice(r * 6144, 6144), convWeights, prev,
                    convOutput.Slice(r * 6144, 6144));
            }
        }
        else
        {
            if (phase == "prefill") CaptureHeads(full, "conv1d.input", raw, rows, 6144, 1);
            if (kernels.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported)
            {
                if (quant is null)
                    context.WithTensorBytes(w.Conv, 0, convWeights.Length * 2,
                        static (bytes, s) => IndexTranslateConvolution.Unpack(bytes, s.Output, s.Token),
                        new DecodeState(kernels, convWeights, ct));
                else
                    context.WithTensorBytes(w.Conv, 0, convWeights.Length * sizeof(float), static (bytes, s) =>
                    {
                        var rawWeights = MemoryMarshal.Cast<byte, float>(bytes);
                        for (int ch = 0; ch < 6144; ch++)
                        {
                            if ((ch & 255) == 0) s.Token.ThrowIfCancellationRequested();
                            for (int tap = 0; tap < 4; tap++) s.Output[tap * 6144 + ch] = rawWeights[ch * 4 + tap];
                        }
                    }, new DecodeState(kernels, convWeights, ct));
                IndexTranslateConvolution.Prefill(raw, convWeights, convOutput, ct);
            }
            else
            {
                ReadWeights(w.Conv, convWeights);
                for (int r = 0; r < convRows; r++)
                {
                    ct.ThrowIfCancellationRequested();
                    for (int channel = 0; channel < 6144; channel++)
                    {
                        float sum = 0;
                        for (int tap = 0; tap < 4; tap++)
                        {
                            int token = r - 3 + tap;
                            float x = (uint)token < (uint)rows ? raw[token * 6144 + channel] : 0;
                            sum += x * convWeights[channel * 4 + tap];
                        }
                        convOutput[r * 6144 + channel] = sum;
                    }
                }
            }
            if (phase == "prefill") CaptureHeads(full, "conv1d.output", convOutput, convRows, 6144, 1);
            for (int channel = 0; channel < 6144; channel++)
                for (int tap = 0; tap < 4; tap++)
                {
                    int token = rows - 4 + tap;
                    history[channel * 4 + tap] = token < 0 ? 0 : raw[token * 6144 + channel];
                }
        }
        for (int i = 0; i < convolved.Length; i++) convolved[i] = Silu(convolved[i]);
        Span<float> aLog = stackalloc float[16], dt = stackalloc float[16]; ReadWeights(w.ALog, aLog); ReadWeights(w.DtBias, dt);
        for (int r = 0; r < rows; r++) for (int h = 0; h < 16; h++)
        {
            ct.ThrowIfCancellationRequested(); int scalar = r * 16 + h;
            beta[scalar] = Sigmoid(beta[scalar]);
            float time = a[scalar] + dt[h];
            // LogP1 preserves the contribution of very negative time steps.
            float softplus = time > 20f ? time : float.LogP1(MathF.Exp(time));
            a[scalar] = -MathF.Exp(aLog[h]) * softplus;
            L2Normalize(convolved.Slice(r * 6144 + h * 128, 128));
            L2Normalize(convolved.Slice(r * 6144 + 2048 + h * 128, 128));
        }
        if (!batch.IsEmpty)
        {
            for (int r = 0; r < rows; r++)
                Recurrent(convolved.Slice(r * 6144, 6144), a.Slice(r * 16, 16), beta.Slice(r * 16, 16),
                    mixed.Slice(r * 2048, 2048), states![batch[r].Index].Recurrent(linearIndex));
        }
        else if (past == prefix) Chunk(convolved, a, beta, mixed, state, rows);
        else Recurrent(convolved, a, beta, mixed, state);
        mixed = mixed[(prefix * 2048)..];
        trace?.ForwardOutput(past, sourceLayer, "mixed", mixed);
        Capture(full, "norm.input", mixed); Capture(full, "norm.gate", z);
        Normalize(w.LinearNorm, mixed, mixed, 128, 0f);
        for (int i = 0; i < mixed.Length; i++) mixed[i] *= Silu(z[i]);
        Capture(full, "norm.output", mixed); Capture(full, "out_proj.input", mixed);
        Project(w.Output, mixed, output, projectedRows); Capture(full, "out_proj.output", output);
        Capture(phase, $"cache.{sourceLayer}.conv_states", history); Capture(phase, $"cache.{sourceLayer}.recurrent_states", state);
        if (trace is not null)
        {
            trace.ForwardState(past, rows, sourceLayer, "conv_states", history, false);
            trace.ForwardState(past, rows, sourceLayer, "recurrent_states", state, false);
        }
    }
    private static void L2Normalize(Span<float> value)
    {
        double sum = 0; for (int d = 0; d < 128; d++) sum += (double)value[d] * value[d];
        float scale = 1f / MathF.Sqrt((float)sum + 1e-6f);
        for (int d = 0; d < 128; d++) value[d] *= scale;
    }
    private void Recurrent(ReadOnlySpan<float> mixed, ReadOnlySpan<float> g, ReadOnlySpan<float> beta,
        Span<float> output, Span<float> states)
    {
        if (parallelHeads?.TryRecurrent(mixed, g, beta, output, states, ct) == true) return;
        RecurrentHeads(kernels, mixed, g, beta, output, states, 0, 16, ct);
    }

    internal static void RecurrentHeads(CpuKernelDispatch kernels, ReadOnlySpan<float> mixed, ReadOnlySpan<float> g,
        ReadOnlySpan<float> beta, Span<float> output, Span<float> states, int first, int end, CancellationToken ct)
    {
        const float qScale = .08838834764831845f;
        Span<float> delta = stackalloc float[128];
        for (int h = first; h < end; h++)
        {
            ct.ThrowIfCancellationRequested(); var state = states.Slice(h * 128 * 128, 128 * 128);
            var q = mixed.Slice(h * 128, 128); var k = mixed.Slice(2048 + h * 128, 128); var v = mixed.Slice(4096 + h * 128, 128);
            if (kernels.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported)
            {
                IndexTranslateRows.Step(state, q, k, v, MathF.Exp(g[h]), beta[h], output.Slice(h * 128, 128));
                continue;
            }
            IndexTranslateRows.Decay(kernels, state, MathF.Exp(g[h]));
            IndexTranslateRows.Reduce(kernels, k, state, delta, floatProduct: true);
            for (int d = 0; d < 128; d++) delta[d] = (v[d] - delta[d]) * beta[h];
            IndexTranslateRows.Update(kernels, state, k, delta);
            for (int j = 0; j < 128; j++) delta[j] = q[j] * qScale;
            IndexTranslateRows.Reduce(kernels, delta, state, output.Slice(h * 128, 128), floatProduct: true);
        }
    }

    // Original torch chunk64 path, including the valid prefix of the final chunk, copied A row,
    // transformed lower triangle, incoming recurrence and cumulative decay.
    private void Chunk(ReadOnlySpan<float> mixed, ReadOnlySpan<float> decay, ReadOnlySpan<float> beta,
        Span<float> output, Span<float> states, int rows)
    {
        if (parallelHeads?.TryChunk(mixed, decay, beta, output, states, buffers.Chunk, rows, ct) == true) return;
        ChunkHeads(kernels, mixed, decay, beta, output, states, buffers.Chunk, rows, 0, 16, ct);
    }

    internal static void ChunkHeads(CpuKernelDispatch kernels, ReadOnlySpan<float> mixed, ReadOnlySpan<float> decay,
        ReadOnlySpan<float> beta, Span<float> output, Span<float> states, Span<float> scratch,
        int rows, int firstHead, int endHead, CancellationToken ct)
    {
        const int C = 64, D = 128, M = C * D;
        Span<float> factors = stackalloc float[D], contribution = stackalloc float[D];
        bool vector = kernels.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported;
        var q = scratch[..M]; var k = scratch.Slice(M, M); var packed = scratch.Slice(2 * M, M);
        var kb = scratch.Slice(3 * M, M); var vb = scratch.Slice(4 * M, M);
        var transformedV = scratch.Slice(5 * M, M); var kCum = scratch.Slice(6 * M, M); var vNew = scratch.Slice(7 * M, M);
        var matrix = scratch.Slice(8 * M, C * C);
        var attention = scratch.Slice(8 * M + C * C, C * C);
        var tail = scratch[(8 * M + 2 * C * C)..];
        var g = tail[..C]; var expG = tail.Slice(C, C); var copiedRow = tail.Slice(2 * C, C);
        const float qScale = .08838834764831845f;
        for (int h = firstHead; h < endHead; h++)
        {
            var state = states.Slice(h * D * D, D * D);
            for (int start = 0; start < rows; start += C)
            {
                ct.ThrowIfCancellationRequested(); int length = Math.Min(C, rows - start);
                // The prefix is causal. Padded keys are zero and cannot update state.
                // Keep the original 64-row stride. The upper triangle must start at zero.
                matrix[..(length * C)].Clear();
                double cumulative = 0;
                for (int i = 0; i < length; i++)
                {
                    cumulative += decay[(start + i) * 16 + h];
                    g[i] = (float)cumulative; expG[i] = MathF.Exp(g[i]);
                    int at = (start + i) * 6144 + h * D; float b = beta[(start + i) * 16 + h];
                    for (int d = 0; d < D; d++)
                    {
                        q[i * D + d] = mixed[at + d] * qScale; k[i * D + d] = mixed[at + 2048 + d];
                        kb[i * D + d] = k[i * D + d] * b; vb[i * D + d] = mixed[at + 4096 + d] * b;
                    }
                }
                if (vector)
                    IndexTranslateTriangle.Compute(q, k, kb, g, matrix, attention, packed, length);
                else
                {
                    for (int i = 0; i < length; i++)
                    for (int j = 0; j <= i; j++)
                    {
                        float factor = MathF.Exp(g[i] - g[j]);
                        double lower = 0, score = 0;
                        for (int d = 0; d < D; d++)
                        {
                            lower += (double)kb[i * D + d] * k[j * D + d];
                            score += (double)q[i * D + d] * k[j * D + d];
                        }
                        if (j < i) matrix[i * C + j] = -(float)lower * factor;
                        attention[i * C + j] = (float)score * factor;
                    }
                }
                for (int i = 1; i < length; i++)
                {
                    matrix.Slice(i * C, C).CopyTo(copiedRow);
                    if (vector)
                    {
                        IndexTranslateTriangle.Transform(matrix, copiedRow, i);
                        continue;
                    }
                    for (int j = 0; j < i; j++)
                    {
                        double sum = 0; for (int t = 0; t < i; t++) sum += copiedRow[t] * matrix[t * C + j];
                        matrix[i * C + j] = copiedRow[j] + (float)sum;
                    }
                }
                for (int i = 0; i < length; i++) matrix[i * C + i] += 1;
                for (int i = 0; i < length; i++)
                {
                    ct.ThrowIfCancellationRequested();
                    // The unscaled kb matrix has already served the lower triangle.
                    // Only later chunks need its contribution from previous tokens.
                    var factorsV = matrix.Slice(i * C, i + 1);
                    IndexTranslateRows.Reduce(kernels, factorsV, vb, transformedV.Slice(i * D, D));
                    if (start != 0)
                    {
                        for (int d = 0; d < D; d++) kb[i * D + d] *= expG[i];
                        IndexTranslateRows.Reduce(kernels, factorsV, kb, kCum.Slice(i * D, D));
                    }
                }
                for (int i = 0; i < length; i++)
                {
                    ct.ThrowIfCancellationRequested();
                    var current = vNew.Slice(i * D, D);
                    var result = output.Slice((start + i) * 2048 + h * D, D);
                    // Chunk is entered only for past == 0. Each head starts with
                    // zero state; later chunks must consume the previous state.
                    if (start == 0)
                    {
                        transformedV.Slice(i * D, D).CopyTo(current);
                        result.Clear();
                    }
                    else
                    {
                        for (int d = 0; d < D; d++) factors[d] = q[i * D + d] * expG[i];
                        var keyFactors = kCum.Slice(i * D, D);
                        if (vector)
                            IndexTranslateRows.ReducePair(keyFactors, factors, state, current, result);
                        else
                        {
                            IndexTranslateRows.Reduce(kernels, keyFactors, state, current);
                            IndexTranslateRows.Reduce(kernels, factors, state, result);
                        }
                        for (int d = 0; d < D; d++) current[d] = transformedV[i * D + d] - current[d];
                    }
                    IndexTranslateRows.Reduce(kernels, attention.Slice(i * C, i + 1), vNew, contribution);
                    for (int d = 0; d < D; d++) result[d] += contribution[d];
                }
                for (int i = 0; i < length; i++) copiedRow[i] = MathF.Exp(g[length - 1] - g[i]);
                // The transformed V tile has expired. Reuse one row to
                // compute two neighboring state rows from the same V block.
                var other = transformedV[..D];
                for (int j = 0; j < D; j += vector ? 2 : 1)
                {
                    ct.ThrowIfCancellationRequested();
                    for (int i = 0; i < length; i++) factors[i] = k[i * D + j] * copiedRow[i];
                    if (vector)
                    {
                        for (int i = 0; i < length; i++) factors[C + i] = k[i * D + j + 1] * copiedRow[i];
                        IndexTranslateRows.ReducePair(factors[..length], factors.Slice(C, length), vNew, contribution, other);
                        for (int d = 0; d < D; d++)
                            state[(j + 1) * D + d] = state[(j + 1) * D + d] * expG[length - 1] + other[d];
                    }
                    else IndexTranslateRows.Reduce(kernels, factors[..length], vNew, contribution);
                    for (int d = 0; d < D; d++)
                        state[j * D + d] = state[j * D + d] * expG[length - 1] + contribution[d];
                }
            }
        }
    }
}
