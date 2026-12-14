using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Jev;

internal static class JevScalarKernel
{
    // Per-call stack payload: input64 + hidden64 + biases256 + logits4 + scores4 = 392 bytes.
    // Uses at most 256 bytes of bounded I32 bias stack scratch, reused for b2.
    // No whole-model or dense I8 matrix copy, FP32 model copy, or heap scratch.
    internal static JevResult Forward(JevModel model, ReadOnlySpan<sbyte> input, ReadOnlySpan<sbyte> previousState,
        CancellationToken ct = default)
    {
        if (input.Length != 32) throw new ArgumentException("Expected input[32].", nameof(input));
        if (previousState.Length != 32) throw new ArgumentException("Expected previousState[32].", nameof(previousState));
        ct.ThrowIfCancellationRequested();
        Span<sbyte> combined = stackalloc sbyte[64];
        input.CopyTo(combined);
        previousState.CopyTo(combined[32..]);
        Span<sbyte> hidden = stackalloc sbyte[64];
        Span<int> biases = stackalloc int[64];
        ReadBias(model, 2, biases);
        model.Lease.WithTensorBytes(1, 0, 4096, static (weights, state) => Dense(weights, state),
            new DenseRead(combined, hidden, biases, (int)model.Profile.Shift1, 0, ct, model.Kernels));
        Span<sbyte> logits = stackalloc sbyte[4];
        ReadBias(model, 4, biases[..4]);
        model.Lease.WithTensorBytes(3, 0, 256, static (weights, state) => Dense(weights, state),
            new DenseRead(hidden, logits, biases[..4], (int)model.Profile.Shift2, -128, ct, model.Kernels));
        Span<byte> scores = stackalloc byte[4];
        for (int i = 0; i < 4; i++) scores[i] = model.Profile.SigmoidLut[logits[i] + 128];
        ct.ThrowIfCancellationRequested();
        return new JevResult(logits, scores, hidden[..32]);
    }

    private static void ReadBias(JevModel model, int index, Span<int> destination) =>
        model.Lease.WithTensorBytes(index, 0, destination.Length * 4, static (bytes, values) =>
        {
            if (BitConverter.IsLittleEndian)
            {
                MemoryMarshal.Cast<byte, int>(bytes).CopyTo(values);
                return;
            }
            for (int j = 0; j < values.Length; j++) values[j] = BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice(j * 4, 4));
        }, destination);

    private static void Dense(ReadOnlySpan<byte> weights, DenseRead state)
    {
        // Each row reads the same signed 64-byte activation. Widen it once
        // for the whole layer. Signed 16-bit pairs handle -128 without saturation.
        if (state.Kernels.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported)
        {
            var x0 = Avx2.ConvertToVector256Int16(Vector128.Create(state.Input[..16]));
            var x1 = Avx2.ConvertToVector256Int16(Vector128.Create(state.Input.Slice(16, 16)));
            var x2 = Avx2.ConvertToVector256Int16(Vector128.Create(state.Input.Slice(32, 16)));
            var x3 = Avx2.ConvertToVector256Int16(Vector128.Create(state.Input.Slice(48, 16)));
            for (int row = 0; row < state.Output.Length; row++)
            {
                state.Token.ThrowIfCancellationRequested();
                var w = MemoryMarshal.Cast<byte, sbyte>(weights.Slice(row * 64, 64));
                var a = Avx2.MultiplyAddAdjacent(x0, Avx2.ConvertToVector256Int16(Vector128.Create(w[..16])));
                var b = Avx2.MultiplyAddAdjacent(x1, Avx2.ConvertToVector256Int16(Vector128.Create(w.Slice(16, 16))));
                var c = Avx2.MultiplyAddAdjacent(x2, Avx2.ConvertToVector256Int16(Vector128.Create(w.Slice(32, 16))));
                var d = Avx2.MultiplyAddAdjacent(x3, Avx2.ConvertToVector256Int16(Vector128.Create(w[48..])));
                int sum = unchecked(state.Bias[row] + Vector256.Sum((a + b) + (c + d)));
                state.Output[row] = (sbyte)Math.Clamp(sum >> state.Shift, state.Minimum, 127);
            }
            return;
        }
        for (int row = 0; row < state.Output.Length; row++)
        {
            state.Token.ThrowIfCancellationRequested();
            int sum = state.Bias[row];
            sum = unchecked(sum + state.Kernels.DotI8(state.Input, MemoryMarshal.Cast<byte, sbyte>(weights.Slice(row * 64, 64))));
            state.Output[row] = (sbyte)Math.Clamp(sum >> state.Shift, state.Minimum, 127);
        }
    }

    internal readonly ref struct DenseRead(ReadOnlySpan<sbyte> input, Span<sbyte> output, ReadOnlySpan<int> bias,
        int shift, int minimum, CancellationToken token, CpuKernelDispatch kernels)
    {
        internal readonly ReadOnlySpan<sbyte> Input = input;
        internal readonly Span<sbyte> Output = output;
        internal readonly ReadOnlySpan<int> Bias = bias;
        internal readonly int Shift = shift;
        internal readonly int Minimum = minimum;
        internal readonly CancellationToken Token = token;
        internal readonly CpuKernelDispatch Kernels = kernels;
    }
}

