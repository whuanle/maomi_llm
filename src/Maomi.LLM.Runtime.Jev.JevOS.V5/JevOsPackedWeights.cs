using Maomi.LLM.Runtime.Extensibility;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

internal sealed class JevOsPackedWeights
{
    // A group has 32 codes per column followed by one FP32 scale per column.
    internal const int BytesPerColumn = 36;
    internal const int GroupBytes = 16 * BytesPerColumn;
    private const int Hidden = JevOsProfile.Hidden;
    private const int Query = JevOsProfile.Heads * JevOsProfile.HeadWidth;
    private const int ValuesPerLayer = Hidden * (2 * Query + 3 * JevOsProfile.FeedForward);
    // Account for the jagged array, matrix headers and alignment as well as the packed data.
    internal const ulong Reservation = (JevOsProfile.Layers - 1UL) * ValuesPerLayer / 32 * BytesPerColumn + 16 * 1024;

    // Only the five quantized projections of each of the first 16 layers are cached.
    private readonly byte[]?[]? _matrices;
    internal byte[]? this[int slot] => _matrices?[slot];

    internal JevOsPackedWeights(JevOsProfile profile, ModelLoadContext context, CancellationToken ct)
    {
        if (profile.Adapter.Mode != ProjectionMode.PackedInt8) return;
        _matrices = new byte[profile.Tensors.Count][];
        ReadOnlySpan<int> projections = [1, 4, 6, 7, 8];
        for (int layer = 0; layer < JevOsProfile.Layers - 1; layer++)
        {
            foreach (int offset in projections)
            {
                ct.ThrowIfCancellationRequested();
                int slot = 3 + layer * 9 + offset;
                var tensor = profile.Tensors[slot];
                int width = (int)tensor.Dimensions[0], columns = (int)tensor.Dimensions[1];
                var packed = GC.AllocateUninitializedArray<byte>(checked(width / 32 * columns * BytesPerColumn));
                context.WithTensorBytes(slot, 0, checked((int)tensor.ByteLength!.Value),
                    static (bytes, args) => Pack(bytes, args.packed, args.width, args.ct), (packed, width, ct));
                _matrices[slot] = packed;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static unsafe void Pack(ReadOnlySpan<byte> weights, Span<byte> packed, int width, CancellationToken ct)
    {
        if (!Avx2.IsSupported) throw new PlatformNotSupportedException();
        int stride = JevOsQuant.RowBytes(width);
        if (width is not (1536 or 2048 or 4608) || weights.Length % (16 * stride) != 0 ||
            packed.Length != weights.Length / 34 * BytesPerColumn || packed.Overlaps(weights))
            throw new ArgumentException("Invalid Q8_0 panel dimensions.");

        fixed (byte* source = weights, target = packed)
        {
            byte* output = target;
            for (int col = 0; col < weights.Length / stride; col += 16)
            {
                ct.ThrowIfCancellationRequested();
                for (int group = 0; group < width / 32; group++, output += GroupBytes)
                {
                    int start = col * stride + group * 34;
                    byte* input = source + start + 2;
                    PackCodes(input, stride, output);
                    PackCodes(input + 8 * stride, stride, output + 256);
                    for (int i = 0; i < 16; i++)
                    {
                        float scale = JevOsQuant.Scale(weights[(start + i * stride)..]);
                        if (!float.IsFinite(scale))
                            throw new EngineException(EngineError.InvalidModelSchema, "Nonfinite Q8_0 scale.", "weights");
                        ((float*)(output + 512))[i] = scale;
                    }
                }
            }
        }
    }

    // Transpose 8 x 8 words. VNNI consumes unsigned bytes on the weight side.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void PackCodes(byte* input, int stride, byte* output)
    {
        var a = Avx.LoadVector256(input).AsUInt32();
        var b = Avx.LoadVector256(input + stride).AsUInt32();
        var c = Avx.LoadVector256(input + 2 * stride).AsUInt32();
        var d = Avx.LoadVector256(input + 3 * stride).AsUInt32();
        var e = Avx.LoadVector256(input + 4 * stride).AsUInt32();
        var f = Avx.LoadVector256(input + 5 * stride).AsUInt32();
        var g = Avx.LoadVector256(input + 6 * stride).AsUInt32();
        var h = Avx.LoadVector256(input + 7 * stride).AsUInt32();
        TransposePairs(output, Avx2.UnpackLow(a, b), Avx2.UnpackLow(c, d), Avx2.UnpackLow(e, f), Avx2.UnpackLow(g, h));
        TransposePairs(output + 64, Avx2.UnpackHigh(a, b), Avx2.UnpackHigh(c, d), Avx2.UnpackHigh(e, f), Avx2.UnpackHigh(g, h));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void TransposePairs(byte* dest, Vector256<uint> ab, Vector256<uint> cd,
        Vector256<uint> ef, Vector256<uint> gh)
    {
        var left = Avx2.UnpackLow(ab.AsUInt64(), cd.AsUInt64());
        var right = Avx2.UnpackLow(ef.AsUInt64(), gh.AsUInt64());
        StoreCodes(dest, Avx2.Permute2x128(left, right, 0x20).AsByte());
        StoreCodes(dest + 128, Avx2.Permute2x128(left, right, 0x31).AsByte());
        left = Avx2.UnpackHigh(ab.AsUInt64(), cd.AsUInt64());
        right = Avx2.UnpackHigh(ef.AsUInt64(), gh.AsUInt64());
        StoreCodes(dest + 32, Avx2.Permute2x128(left, right, 0x20).AsByte());
        StoreCodes(dest + 160, Avx2.Permute2x128(left, right, 0x31).AsByte());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void StoreCodes(byte* dest, Vector256<byte> codes)
    {
        Avx.Store(dest, codes ^ Vector256.Create((byte)128));
    }
}
