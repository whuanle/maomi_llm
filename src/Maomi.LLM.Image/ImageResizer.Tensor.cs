using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Image;

public static partial class ImageResizer
{
    private const float TensorScale = 1f / 255f;

    internal static void ResizeToTensor(in ImageView source, Span<float> destination,
        ImageLetterboxLayout layout, byte paddingValue, ImageConversionOptions background,
        CancellationToken cancellationToken, bool knownOpaque = false)
    {
        if (source.BytesPerPixel == 3 && layout.Width == source.Width && layout.Height == source.Height)
        {
            ImageTensorConverter.ToNchw(in source, destination, cancellationToken);
            return;
        }
        var tensor = new TensorOutput(destination, layout, paddingValue,
            source.Format is ImagePixelFormat.Bgr24 or ImagePixelFormat.Bgra32, background,
            cancellationToken, knownOpaque);
        if (Avx2.IsSupported && layout.ContentWidth >= 8 &&
            source.Width % layout.ContentWidth == 0 && source.Height % layout.ContentHeight == 0 &&
            source.Width / layout.ContentWidth >= 2 &&
            source.Width / layout.ContentWidth == source.Height / layout.ContentHeight &&
            tensor.TryWriteIntegerReduction(in source, layout.ContentHeight, cancellationToken))
            return;
        // Native JPEG downscaling can already match the content rectangle.
        // Keep the padding and unpack directly. On alpha, rewrite the entire content.
        if (Avx2.IsSupported && source.BytesPerPixel == 4 && source.Width >= 8 &&
            layout.ContentWidth == source.Width && layout.ContentHeight == source.Height &&
            tensor.TryWriteOpaqueTensor(in source, cancellationToken))
            return;

        ResizeBilinear(in source, default, 0, layout.ContentWidth, layout.ContentHeight,
            cancellationToken, tensor);
    }

    // Match conversion to RGB24 before resize, including rounding of partially transparent pixels.
    private static void InterpolateWithAlpha(ReadOnlySpan<byte> input,
        ReadOnlySpan<BilinearSample> horizontal, Span<double> output, ImageConversionOptions background)
    {
        ReadOnlySpan<byte> colors = [background.BackgroundRed, background.BackgroundGreen,
            background.BackgroundBlue];
        for (int x = 0; x < horizontal.Length; x++)
        {
            ref readonly BilinearSample sample = ref horizontal[x];
            int left = sample.Left;
            int right = sample.Right;
            for (int c = 0; c < 3; c++)
            {
                int a = ImageConverter.Composite(input[left + c], colors[c], input[left + 3]);
                int b = ImageConverter.Composite(input[right + c], colors[c], input[right + 3]);
                output[x * 3 + c] = a + (b - a) * sample.Weight;
            }
        }
    }

    private readonly ref struct TensorOutput
    {
        private readonly Span<float> _first;
        private readonly Span<float> _green;
        private readonly Span<float> _last;
        private readonly int _stride;
        private readonly int _width;
        internal readonly ImageConversionOptions Background;
        internal readonly bool KnownOpaque;
        internal bool Enabled => _width != 0;

        internal TensorOutput(Span<float> values, ImageLetterboxLayout layout, byte paddingValue,
            bool bgr, ImageConversionOptions background, CancellationToken cancellationToken,
            bool knownOpaque)
        {
            KnownOpaque = knownOpaque;
            _stride = layout.Width;
            _width = layout.ContentWidth;
            int plane = layout.Width * layout.Height;
            float fill = paddingValue * TensorScale;
            for (int c = 0; c < 3; c++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Span<float> channel = values.Slice(c * plane, plane);
                channel[..(layout.Top * _stride)].Fill(fill);
                channel[((layout.Top + layout.ContentHeight) * _stride)..].Fill(fill);
                if (_width != _stride)
                {
                    for (int y = layout.Top; y < layout.Top + layout.ContentHeight; y++)
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        Span<float> row = channel.Slice(y * _stride, _stride);
                        row[..layout.Left].Fill(fill);
                        row[(layout.Left + _width)..].Fill(fill);
                    }
                }
            }
            int offset = layout.Top * _stride + layout.Left;
            _first = values.Slice(bgr ? plane * 2 : 0, plane)[offset..];
            _green = values.Slice(plane, plane)[offset..];
            _last = values.Slice(bgr ? 0 : plane * 2, plane)[offset..];
            Background = bgr ? new(background.BackgroundBlue, background.BackgroundGreen,
                background.BackgroundRed) : background;
        }

        // With half-pixel coordinates an odd integer scale samples a single pixel.
        // An even scale averages the central 2x2 group, rounding once after both axes.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal unsafe bool TryWriteIntegerReduction(in ImageView source, int height,
            CancellationToken cancellationToken)
        {
            int ratio = source.Width / _width;
            int step = source.BytesPerPixel;
            int margin = (ratio - 1) / 2;
            var offsets = Vector256.Create(0, 1, 2, 3, 4, 5, 6, 7) * Vector256.Create(ratio * step);
            var mask = Vector256.Create(255);
            var factor = Vector256.Create(TensorScale);
            fixed (byte* pixels = source.Pixels)
            {
                for (int y = 0; y < height; y++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    byte* row = pixels + (y * ratio + margin) * source.StrideBytes + margin * step;
                    for (int block = 0; block < _width; block += 8)
                    {
                        int x = Math.Min(block, _width - 8);
                        byte* top = row + x * ratio * step;
                        var colors = Avx2.GatherVector256((int*)top, offsets, 1);
                        if ((ratio & 1) == 0)
                        {
                            byte* bottom = top + source.StrideBytes;
                            var lower = Avx2.GatherVector256((int*)bottom, offsets, 1);
                            // RGB24 reads overlap by one byte to avoid reading past the final pixel.
                            var right = step == 4 ? Avx2.GatherVector256((int*)(top + 4), offsets, 1)
                                : Avx2.GatherVector256((int*)(top + 2), offsets, 1) >>> 8;
                            var diagonal = step == 4 ? Avx2.GatherVector256((int*)(bottom + 4), offsets, 1)
                                : Avx2.GatherVector256((int*)(bottom + 2), offsets, 1) >>> 8;
                            if (step == 4 && !KnownOpaque &&
                                ((colors & lower & right & diagonal) >>> 24) != mask)
                                return false;
                            var rb = AveragePairs(colors, lower, right, diagonal);
                            var g = AveragePairs(colors >>> 8, lower >>> 8, right >>> 8, diagonal >>> 8);
                            colors = rb | ((g & mask) << 8);
                        }
                        else if (step == 4 && !KnownOpaque && (colors >>> 24) != mask)
                            return false;

                        int index = y * _stride + x;
                        (Avx.ConvertToVector256Single(colors & mask) * factor).CopyTo(_first[index..]);
                        (Avx.ConvertToVector256Single((colors >>> 8) & mask) * factor).CopyTo(_green[index..]);
                        (Avx.ConvertToVector256Single((colors >>> 16) & mask) * factor).CopyTo(_last[index..]);
                    }
                }
            }
            cancellationToken.ThrowIfCancellationRequested();
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<int> AveragePairs(Vector256<int> a, Vector256<int> b,
            Vector256<int> c, Vector256<int> d)
        {
            var mask = Vector256.Create(0x00ff00ff);
            var sum = (a & mask) + (b & mask) + (c & mask) + (d & mask);
            return ((sum + Vector256.Create(0x00020002)) >>> 2) & mask;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal bool TryWriteOpaqueTensor(in ImageView source,
            CancellationToken cancellationToken)
        {
            int width = source.Width;
            Vector512<int> mask = Vector512.Create(255);
            Vector512<float> scale = Vector512.Create(TensorScale);
            for (int y = 0; y < source.Height; y++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var row = source.Pixels.Slice(y * source.StrideBytes, width * 4);
                int x = 0;
                if (!Avx512F.IsSupported || width < 16)
                {
                    var alpha = mask.GetLower();
                    var factor = scale.GetLower();
                    while (true)
                    {
                        var pixels = MemoryMarshal.Read<Vector256<int>>(row[(x * 4)..]);
                        if (!KnownOpaque && (pixels >>> 24) != alpha)
                            return false;
                        int i = y * _stride + x;
                        (Avx.ConvertToVector256Single(pixels & alpha) * factor).CopyTo(_first[i..]);
                        (Avx.ConvertToVector256Single((pixels >>> 8) & alpha) * factor).CopyTo(_green[i..]);
                        (Avx.ConvertToVector256Single((pixels >>> 16) & alpha) * factor).CopyTo(_last[i..]);
                        if (x == width - 8)
                            break;
                        x = Math.Min(x + 8, width - 8);
                    }
                    continue;
                }

                while (true)
                {
                    var pixels = MemoryMarshal.Read<Vector512<int>>(row[(x * 4)..]);
                    if (!KnownOpaque && (pixels >>> 24) != mask)
                        return false;
                    int i = y * _stride + x;
                    (Avx512F.ConvertToVector512Single(pixels & mask) * scale).CopyTo(_first[i..]);
                    (Avx512F.ConvertToVector512Single((pixels >>> 8) & mask) * scale).CopyTo(_green[i..]);
                    (Avx512F.ConvertToVector512Single((pixels >>> 16) & mask) * scale).CopyTo(_last[i..]);
                    if (x == width - 16)
                        break;
                    x = Math.Min(x + 16, width - 16);
                }
            }
            cancellationToken.ThrowIfCancellationRequested();
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal unsafe void WritePlanar(ReadOnlySpan<double> top, ReadOnlySpan<double> bottom,
            int y, double weight)
        {
            var vertical = Vector512.Create(weight);
            fixed (double* a = top)
            fixed (double* b = bottom)
            fixed (float* first = _first)
            fixed (float* green = _green)
            fixed (float* last = _last)
            {
                for (int i = 0; i < _width; i += 8)
                {
                    int x = Math.Min(i, _width - 8);
                    int dst = y * _stride + x;
                    Avx.Store(first + dst, MergePlanar(a + x, b + x, vertical));
                    x += _width;
                    Avx.Store(green + dst, MergePlanar(a + x, b + x, vertical));
                    x += _width;
                    Avx.Store(last + dst, MergePlanar(a + x, b + x, vertical));
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe Vector256<float> MergePlanar(double* a, double* b, Vector512<double> weight)
        {
            var values = Avx512F.IsSupported
                ? InterpolateAvx512(a, b, weight)
                : Avx2.ConvertToVector256Int32(InterpolateEight(a, b, weight.GetLower()));
            return Avx.ConvertToVector256Single(values) * Vector256.Create(TensorScale);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal unsafe void WriteRow(ReadOnlySpan<double> top, ReadOnlySpan<double> bottom,
            int y, double weight)
        {
            Span<float> first = _first.Slice(y * _stride, _width);
            Span<float> green = _green.Slice(y * _stride, _width);
            Span<float> last = _last.Slice(y * _stride, _width);
            int x = 0;
            if (Avx512F.IsSupported && _width >= 8)
            {
                x = WriteRowAvx512(top, bottom, first, green, last, weight);
            }
            else if (UseAvx2Tensor)
            {
                Vector256<double> vertical = Vector256.Create(weight);
                fixed (double* a = top)
                fixed (double* b = bottom)
                {
                    for (; x <= _width - 8; x += 8)
                    {
                        int i = 3 * x;
                        Vector128<short> lo = InterpolateEight(a + i, b + i, vertical);
                        Vector128<short> mid = InterpolateEight(a + i + 8, b + i + 8, vertical);
                        Vector128<short> hi = InterpolateEight(a + i + 16, b + i + 16, vertical);
                        // The two windows cover bytes 0..15 and 8..23 of eight packed pixels.
                        Vector128<byte> left = Sse2.PackUnsignedSaturate(lo, mid);
                        Vector128<byte> right = Sse2.PackUnsignedSaturate(mid, hi);
                        Channel(left, right, 0).CopyTo(first[x..]);
                        Channel(left, right, 1).CopyTo(green[x..]);
                        Channel(left, right, 2).CopyTo(last[x..]);
                    }
                }
            }
            for (; x < _width; x++)
            {
                int i = 3 * x;
                first[x] = Interpolate(top[i], bottom[i], weight);
                green[x] = Interpolate(top[i + 1], bottom[i + 1], weight);
                last[x] = Interpolate(top[i + 2], bottom[i + 2], weight);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe int WriteRowAvx512(ReadOnlySpan<double> top,
            ReadOnlySpan<double> bottom, Span<float> first, Span<float> green, Span<float> last,
            double weight)
        {
            // Three vectors contain eight interleaved pixels. Select the first two
            // channels together, then the third channel from the same 24 values.
            Vector512<int> rg = Vector512.Create(0, 3, 6, 9, 12, 15, 18, 21,
                1, 4, 7, 10, 13, 16, 19, 22);
            Vector512<int> blue = Vector512.Create(2, 5, 8, 11, 14, 17, 20, 23,
                0, 0, 0, 0, 0, 0, 0, 0);
            Vector512<double> vertical = Vector512.Create(weight);
            int x = 0;
            fixed (double* a = top)
            fixed (double* b = bottom)
            {
                for (; x <= first.Length - 8; x += 8)
                {
                    int i = 3 * x;
                    Vector512<int> lo = Vector512.Create(
                        InterpolateAvx512(a + i, b + i, vertical),
                        InterpolateAvx512(a + i + 8, b + i + 8, vertical));
                    Vector512<int> hi = InterpolateAvx512(a + i + 16, b + i + 16, vertical)
                        .ToVector512Unsafe();
                    var two = Avx512F.ConvertToVector512Single(
                        Avx512F.PermuteVar16x32x2(lo, rg, hi)) * Vector512.Create(TensorScale);
                    var third = Avx.ConvertToVector256Single(
                        Avx512F.PermuteVar16x32x2(lo, blue, hi).GetLower()) * Vector256.Create(TensorScale);
                    two.GetLower().CopyTo(first[x..]);
                    two.GetUpper().CopyTo(green[x..]);
                    third.CopyTo(last[x..]);
                }
            }
            return x;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe Vector256<int> InterpolateAvx512(double* top, double* bottom,
            Vector512<double> weight)
        {
            Vector512<double> a = Avx512F.LoadVector512(top);
            Vector512<double> b = Avx512F.LoadVector512(bottom);
            return Avx512F.ConvertToVector256Int32WithTruncation(
                a + (b - a) * weight + Vector512.Create(0.5d));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<float> Channel(Vector128<byte> left, Vector128<byte> right, byte c)
        {
            return ImageTensorConverter.UnpackRgb(left, right, c) * Vector256.Create(TensorScale);
        }

        private static float Interpolate(double top, double bottom, double weight) =>
            (int)(top + (bottom - top) * weight + 0.5d) * TensorScale;
    }
}
