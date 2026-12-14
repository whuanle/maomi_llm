using System.Text;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Jev;

internal static class JevFeatureEncoder
{
    internal static void Encode(JevModel model, ReadOnlySpan<sbyte> structured, string fileName,
        Span<sbyte> input, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(fileName);
        ct.ThrowIfCancellationRequested();
        // 65 UTF-16 units cover any surrogate pair starting before byte 64. A truncated final
        // surrogate can only affect bytes beyond the retained prefix. UTF8 default replacement matches GetBytes.
        Span<byte> prefix = stackalloc byte[195];
        int written = Encoding.UTF8.GetBytes(fileName.AsSpan(0, Math.Min(fileName.Length, 65)), prefix);
        Encode(model, structured, prefix[..Math.Min(64, written)], input, ct);
    }

    internal static void Encode(JevModel model, ReadOnlySpan<sbyte> structured, ReadOnlySpan<byte> fileName,
        Span<sbyte> input, CancellationToken ct = default)
    {
        if (structured.Length != 16) throw new ArgumentException("Expected structured features[16].", nameof(structured));
        if (input.Length != 32) throw new ArgumentException("Expected output input[32].", nameof(input));
        ct.ThrowIfCancellationRequested();
        ReadOnlySpan<byte> prefix = fileName[..Math.Min(64, fileName.Length)];
        int nul = prefix.IndexOf((byte)0);
        if (nul >= 0) prefix = prefix[..nul];
        Span<int> sums = stackalloc int[16];
        sums.Clear();
        model.Lease.WithTensorBytes(0, 0, 16384, static (emb, state) =>
        {
            // A 64-byte prefix has at most 62 trigrams; the signed sums fit
            // in 16 bits even when every embedding lane is -128.
            var vector = Vector256<short>.Zero;
            for (int gram = 0; gram + 2 < state.Name.Length; gram++)
            {
                state.Token.ThrowIfCancellationRequested();
                uint hash = 2166136261;
                for (int k = 0; k < 3; k++) hash = unchecked((hash ^ state.Name[gram + k]) * 16777619);
                int offset = (int)(hash & 1023) * 16;
                if (state.Avx && Avx2.IsSupported)
                    vector = Avx2.Add(vector, Avx2.ConvertToVector256Int16(Vector128.Create(emb.Slice(offset, 16)).AsSByte()));
                else
                    for (int j = 0; j < 16; j++) state.Sums[j] = unchecked(state.Sums[j] + (sbyte)emb[offset + j]);
            }
            if (state.Avx && Avx2.IsSupported)
            {
                Avx2.ConvertToVector256Int32(vector.GetLower()).CopyTo(state.Sums);
                Avx2.ConvertToVector256Int32(vector.GetUpper()).CopyTo(state.Sums[8..]);
            }
        }, new EmbeddingRead(prefix, sums, ct, model.Kernels.Mode == CpuKernelMode.Avx2));
        ct.ThrowIfCancellationRequested();
        // Finish all source reads first: even overlapping structured/output spans are safe.
        structured.CopyTo(input);
        for (int j = 0; j < 16; j++) input[j + 16] = (sbyte)Math.Clamp(sums[j] >> (int)model.Profile.EmbeddingShift, -128, 127);
    }

    internal readonly ref struct EmbeddingRead(ReadOnlySpan<byte> name, Span<int> sums, CancellationToken token, bool avx)
    {
        internal readonly bool Avx = avx;
        internal readonly ReadOnlySpan<byte> Name = name;
        internal readonly Span<int> Sums = sums;
        internal readonly CancellationToken Token = token;
    }
}
