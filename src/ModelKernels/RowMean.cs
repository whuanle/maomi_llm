using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models;

// For graphs with validated shapes. The last axis is contiguous. Keep each
// lane's additions in scalar order, including conversion to double before adding.
internal static class RowMean
{
    internal static bool TryReduce(CpuKernelDispatch cpu, ReadOnlySpan<float> input,
        ReadOnlySpan<int> shape, Span<float> output, ReadOnlySpan<int> axes, CancellationToken ct)
    {
        if (cpu.Mode != CpuKernelMode.Avx2 || !Avx2.IsSupported || shape.IsEmpty ||
            axes.Length != 1 || (axes[0] != -1 && axes[0] != shape.Length - 1) ||
            shape[^1] < 32 || output.Length < 4 || (long)output.Length * shape[^1] != input.Length ||
            input.Overlaps(output)) return false;

        int width = shape[^1], row = 0;
        var divisor = Vector256.Create((double)width);
        for (; row <= output.Length - 4; row += 4)
        {
            var a = input.Slice(row * width, width);
            var b = input.Slice((row + 1) * width, width);
            var c = input.Slice((row + 2) * width, width);
            var d = input.Slice((row + 3) * width, width);
            var sum = Vector256<double>.Zero;
            int j = 0;
            for (; j <= width - 4; j += 4)
            {
                if ((j & 255) == 0) ct.ThrowIfCancellationRequested();
                var x = Vector128.Create(a.Slice(j, 4));
                var y = Vector128.Create(b.Slice(j, 4));
                var z = Vector128.Create(c.Slice(j, 4));
                var w = Vector128.Create(d.Slice(j, 4));
                var xy0 = Sse.UnpackLow(x, y);
                var zw0 = Sse.UnpackLow(z, w);
                var xy1 = Sse.UnpackHigh(x, y);
                var zw1 = Sse.UnpackHigh(z, w);
                sum += Avx.ConvertToVector256Double(Sse.Shuffle(xy0, zw0, 0x44));
                sum += Avx.ConvertToVector256Double(Sse.Shuffle(xy0, zw0, 0xee));
                sum += Avx.ConvertToVector256Double(Sse.Shuffle(xy1, zw1, 0x44));
                sum += Avx.ConvertToVector256Double(Sse.Shuffle(xy1, zw1, 0xee));
            }
            for (; j < width; j++)
                sum += Avx.ConvertToVector256Double(Vector128.Create(a[j], b[j], c[j], d[j]));
            Avx.ConvertToVector128Single(sum / divisor).CopyTo(output[row..]);
        }
        for (; row < output.Length; row++)
        {
            double sum = 0;
            var tail = input.Slice(row * width, width);
            for (int j = 0; j < width; j++)
            {
                if ((j & 1023) == 0) ct.ThrowIfCancellationRequested();
                sum += tail[j];
            }
            output[row] = (float)(sum / width);
        }
        ct.ThrowIfCancellationRequested();
        return true;
    }
}
