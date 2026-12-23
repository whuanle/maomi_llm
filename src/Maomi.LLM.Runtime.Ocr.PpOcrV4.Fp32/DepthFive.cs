using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32;

// Full width 80 or an even compact width, NHWC, 5x5 depthwise, two pixels of padding on all sides.
// Each vector covers eight channels. The plan owns the immutable bias.
internal sealed class DepthFive
{
    private const int Width = 80;
    private readonly float[] _weights;
    private readonly float[] _bias;

    internal DepthFive(int channels, ReadOnlySpan<float> weights, float[] bias)
    {
        if (channels is not (240 or 480) || weights.Length != channels * 25 || bias.Length != channels)
            throw new ArgumentException("Expected 240 or 480 depthwise 5x5 filters and one bias per channel.");

        // OIHW -> [C/8, ky, kx, C%8]. Each group reads five adjacent YMM
        // weights per valid row, without increasing the packed storage size.
        _bias = bias;
        _weights = new float[weights.Length];
        for (int c = 0; c < channels; c += 8)
        for (int tap = 0; tap < 25; tap++)
        for (int lane = 0; lane < 8; lane++)
            _weights[c * 25 + tap * 8 + lane] = weights[(c + lane) * 25 + tap];
    }

    internal void Run(ReadOnlySpan<float> x, Span<float> y, int height, int strideY, CancellationToken ct)
    {
        if (!Fma.IsSupported) throw new PlatformNotSupportedException("DepthFive requires FMA.");
        if (height <= 0 || strideY is not (1 or 2))
            throw new ArgumentException("Expected positive height and vertical stride 1 or 2.");
        int rows = (height - 1) / strideY + 1;
        int width = x.Length / height / _bias.Length;
        if (width < 10 || width > Width || (width & 1) != 0)
            throw new ArgumentException("Expected an even width between 10 and 80.");
        int pitch = width * _bias.Length;
        if (x.Length != checked(height * pitch) || y.Length != rows * pitch ||
            x.Overlaps(y) || y.Overlaps(_bias))
            throw new ArgumentException("Invalid depthwise convolution buffers.");

        ct.ThrowIfCancellationRequested();
        if (_bias.Length == 240) Compute<C240>(x, y, height, rows, strideY, width, ct);
        else Compute<C480>(x, y, height, rows, strideY, width, ct);
        ct.ThrowIfCancellationRequested();
    }

    // Separate value-type instantiations let the JIT fold every horizontal
    // displacement into an immediate, including the two negative offsets.
    private readonly struct C240 { }
    private readonly struct C480 { }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Load(ref float source, int offset) =>
        Vector256.LoadUnsafe(ref Unsafe.Add(ref source, offset));

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Compute<T>(ReadOnlySpan<float> x, Span<float> y, int height, int rows,
        int strideY, int width, CancellationToken ct) where T : struct
    {
        int channels = typeof(T) == typeof(C240) ? 240 : 480;
        int pitch = width * channels;
        ref float input = ref MemoryMarshal.GetReference(x);
        ref float output = ref MemoryMarshal.GetReference(y);
        ref float packed = ref MemoryMarshal.GetArrayDataReference(_weights);
        ref float bias = ref MemoryMarshal.GetArrayDataReference(_bias);
        for (int row = 0; row < rows; row++)
        {
            int top = row * strideY - 2;
            int first = Math.Max(0, -top);
            int count = Math.Min(5, height - top) - first;
            // Overlap the last tile. With an even width every interior
            // tile has at least two valid neighbours on both sides.
            for (int step = 0; step < width; step += 8)
            {
                int col = Math.Min(step, width - 8);
                ct.ThrowIfCancellationRequested();
                int src = (top + first) * pitch + col * channels;
                int dst = row * pitch + col * channels;
                for (int c = 0; c < channels; c += 8)
                {
                    var a0 = Load(ref bias, c);
                    var a1 = a0; var a2 = a0; var a3 = a0;
                    var a4 = a0; var a5 = a0; var a6 = a0; var a7 = a0;
                    int tap = c * 25 + first * 40;
                    for (int r = 0; r < count; r++, tap += 40)
                    {
                        ref float line = ref Unsafe.Add(ref input, src + c + r * pitch);
                        ref float filter = ref Unsafe.Add(ref packed, tap);
                        var w0 = Load(ref filter, 0);
                        var w1 = Load(ref filter, 8);
                        var w2 = Load(ref filter, 16);
                        var w3 = Load(ref filter, 24);
                        var w4 = Load(ref filter, 32);

                        // Walk 12 source columns once, fanning each out to all
                        // overlapping windows. Every sum still visits ky then kx
                        // in increasing order. Omit invalid taps even for NaN/Inf.
                        Vector256<float> v;
                        if (col != 0)
                        {
                            v = Load(ref line, -2 * channels);
                            a0 = Fma.MultiplyAdd(v, w0, a0);
                            v = Load(ref line, -channels);
                            a0 = Fma.MultiplyAdd(v, w1, a0);
                            a1 = Fma.MultiplyAdd(v, w0, a1);
                        }
                        v = Load(ref line, 0);
                        a0 = Fma.MultiplyAdd(v, w2, a0);
                        a1 = Fma.MultiplyAdd(v, w1, a1);
                        a2 = Fma.MultiplyAdd(v, w0, a2);

                        v = Load(ref line, channels);
                        a0 = Fma.MultiplyAdd(v, w3, a0);
                        a1 = Fma.MultiplyAdd(v, w2, a1);
                        a2 = Fma.MultiplyAdd(v, w1, a2);
                        a3 = Fma.MultiplyAdd(v, w0, a3);

                        v = Load(ref line, 2 * channels);
                        a0 = Fma.MultiplyAdd(v, w4, a0);
                        a1 = Fma.MultiplyAdd(v, w3, a1);
                        a2 = Fma.MultiplyAdd(v, w2, a2);
                        a3 = Fma.MultiplyAdd(v, w1, a3);
                        a4 = Fma.MultiplyAdd(v, w0, a4);

                        v = Load(ref line, 3 * channels);
                        a1 = Fma.MultiplyAdd(v, w4, a1);
                        a2 = Fma.MultiplyAdd(v, w3, a2);
                        a3 = Fma.MultiplyAdd(v, w2, a3);
                        a4 = Fma.MultiplyAdd(v, w1, a4);
                        a5 = Fma.MultiplyAdd(v, w0, a5);

                        v = Load(ref line, 4 * channels);
                        a2 = Fma.MultiplyAdd(v, w4, a2);
                        a3 = Fma.MultiplyAdd(v, w3, a3);
                        a4 = Fma.MultiplyAdd(v, w2, a4);
                        a5 = Fma.MultiplyAdd(v, w1, a5);
                        a6 = Fma.MultiplyAdd(v, w0, a6);

                        v = Load(ref line, 5 * channels);
                        a3 = Fma.MultiplyAdd(v, w4, a3);
                        a4 = Fma.MultiplyAdd(v, w3, a4);
                        a5 = Fma.MultiplyAdd(v, w2, a5);
                        a6 = Fma.MultiplyAdd(v, w1, a6);
                        a7 = Fma.MultiplyAdd(v, w0, a7);

                        v = Load(ref line, 6 * channels);
                        a4 = Fma.MultiplyAdd(v, w4, a4);
                        a5 = Fma.MultiplyAdd(v, w3, a5);
                        a6 = Fma.MultiplyAdd(v, w2, a6);
                        a7 = Fma.MultiplyAdd(v, w1, a7);

                        v = Load(ref line, 7 * channels);
                        a5 = Fma.MultiplyAdd(v, w4, a5);
                        a6 = Fma.MultiplyAdd(v, w3, a6);
                        a7 = Fma.MultiplyAdd(v, w2, a7);

                        if (col + 8 < width)
                        {
                            v = Load(ref line, 8 * channels);
                            a6 = Fma.MultiplyAdd(v, w4, a6);
                            a7 = Fma.MultiplyAdd(v, w3, a7);
                            v = Load(ref line, 9 * channels);
                            a7 = Fma.MultiplyAdd(v, w4, a7);
                        }
                    }
                    ref float dest = ref Unsafe.Add(ref output, dst + c);
                    a0.StoreUnsafe(ref dest);
                    a1.StoreUnsafe(ref dest, (nuint)channels);
                    a2.StoreUnsafe(ref dest, (nuint)(2 * channels));
                    a3.StoreUnsafe(ref dest, (nuint)(3 * channels));
                    a4.StoreUnsafe(ref dest, (nuint)(4 * channels));
                    a5.StoreUnsafe(ref dest, (nuint)(5 * channels));
                    a6.StoreUnsafe(ref dest, (nuint)(6 * channels));
                    a7.StoreUnsafe(ref dest, (nuint)(7 * channels));
                }
            }
        }
    }
}
