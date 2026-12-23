using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Kernels.X86;

namespace Maomi.LLM.Runtime.Kernels;

internal static class ConvolutionKernels
{
    private static void Distinct(ReadOnlySpan<int> shape, Span<float> output)
        => TensorOps.RequireDistinct(MemoryMarshal.Cast<int, float>(shape), output);

    private static void Validate(ReadOnlySpan<float> input, ReadOnlySpan<int> inputShape, Span<float> output, ReadOnlySpan<int> outputShape)
    {
        if (input.Length != TensorTransformKernels.Count(inputShape) || output.Length != TensorTransformKernels.Count(outputShape))
            throw new ArgumentException("Tensor length mismatch.");
        TensorOps.RequireDistinct(input, output);
        Distinct(inputShape, output);
        Distinct(outputShape, output);
    }

    private static void Rank4(ReadOnlySpan<int> shape) { TensorTransformKernels.Count(shape); if (shape.Length != 4) throw new ArgumentException("NCHW requires rank four."); }
    internal static int ConvSize(int input, int kernel, int stride, int before, int after, int dilation)
    {
        if (input < 0 || kernel <= 0 || stride <= 0 || before < 0 || after < 0 || dilation <= 0) throw new ArgumentException("Invalid convolution geometry.");
        long numerator = checked((long)input + before + after - ((long)dilation * (kernel - 1) + 1));
        return numerator < 0 ? 0 : checked((int)(numerator / stride + 1));
    }
    internal static void Conv(ReadOnlySpan<float> x, ReadOnlySpan<int> sx, ReadOnlySpan<float> w, ReadOnlySpan<int> sw,
        ReadOnlySpan<float> bias, Span<float> y, ReadOnlySpan<int> sy, ReadOnlySpan<int> strides, ReadOnlySpan<int> pads, ReadOnlySpan<int> dilations, int groups, CancellationToken ct = default, CpuKernelMode mode = CpuKernelMode.Scalar, bool useFma = true, bool useFp32 = false,
        bool allowWidePointwise = false)
    {
        Rank4(sx); Rank4(sw); Rank4(sy); Validate(x, sx, y, sy);
        Distinct(sw,y); Distinct(strides,y); Distinct(pads,y); Distinct(dilations,y);
        if (w.Length != TensorTransformKernels.Count(sw)) throw new ArgumentException("Convolution weight length."); TensorOps.RequireDistinct(w, y); TensorOps.RequireDistinct(bias, y);
        if (strides.Length != 2 || pads.Length != 4 || dilations.Length != 2 || groups <= 0 || sx[1] % groups != 0 || sw[0] % groups != 0 || sw[1] != sx[1] / groups || bias.Length != 0 && bias.Length != sw[0]) throw new ArgumentException("Convolution groups/attributes/bias.");
        int oh = ConvSize(sx[2], sw[2], strides[0], pads[0], pads[2], dilations[0]), ow = ConvSize(sx[3], sw[3], strides[1], pads[1], pads[3], dilations[1]);
        if (sy[0] != sx[0] || sy[1] != sw[0] || sy[2] != oh || sy[3] != ow) throw new ArgumentException("Convolution output geometry.");
        int n = sx[0], channels = sx[1], h = sx[2], width = sx[3], outputs = sw[0], inputsPerGroup = sw[1], outputsPerGroup = outputs / groups;
        ct.ThrowIfCancellationRequested();
        if (y.IsEmpty) return;
        bool pointwise = sw[2] == 1 && sw[3] == 1 && strides[0] == 1 && strides[1] == 1 && oh == h && ow == width;
        bool spatial = sw[2] is 1 or 2 or 3 or 5 or 7 && sw[3] is 2 or 3 or 5 or 7 &&
            strides[0] <= 2 && strides[1] <= 2 && dilations[0] == 1 && dilations[1] == 1 &&
            width >= sw[3] + 15 * strides[1] && ow >= 16;
        if (mode == CpuKernelMode.Avx2 && Avx2.IsSupported && !x.IsEmpty && !w.IsEmpty && (pointwise || spatial))
        {
            if (n == 1 && inputsPerGroup == 1 && outputsPerGroup == 1 && width == 80 && ow == 80 &&
                sw[2] == 5 && sw[3] == 5 && pads[0] == 2 && pads[1] == 2 && strides[1] == 1 &&
                useFma && Fma.IsSupported)
            {
                Avx2Convolution.Depthwise5x5(x, w, bias, y, h, oh, strides[0], ct);
                return;
            }
            bool sequence = useFp32 && useFma && Fma.IsSupported && h == 1 && oh == 1 &&
                width == 40 && ow == 40 && (pointwise || sw[2] == 1 && sw[3] == 3 &&
                strides[0] == 1 && strides[1] == 1 && pads[1] == 1);
            int inputCount = inputsPerGroup * h * width;
            int outputCount = outputsPerGroup * oh * ow;
            int weightCount = outputsPerGroup * inputsPerGroup * sw[2] * sw[3];
            for (int batch = 0; batch < n; batch++)
            for (int group = 0; group < groups; group++)
            {
                int block = batch * groups + group;
                var input = x.Slice(block * inputCount, inputCount);
                var weights = w.Slice(group * weightCount, weightCount);
                var initial = bias.IsEmpty ? default : bias.Slice(group * outputsPerGroup, outputsPerGroup);
                var output = y.Slice(block * outputCount, outputCount);
                if (sequence)
                    Avx2Convolution.Sequence40(input, weights, initial, output, sw[3], ct);
                else if (pointwise && useFp32 && useFma && Fma.IsSupported &&
                    inputsPerGroup >= 32 && outputsPerGroup % 4 == 0 && h * width % 16 == 0)
                    Avx2Convolution.PointwiseFp32(input, weights, initial, output, h * width, ct);
                else if (pointwise)
                    Avx2Convolution.Pointwise(input, weights, initial, output, h * width, ct, useFma, allowWidePointwise);
                else
                    Avx2Convolution.Spatial(input, weights, initial, output, h, width, oh, ow,
                        sw[2], sw[3], strides[0], strides[1], pads[0], pads[1], ct, useFma);
            }
            return;
        }
        for (int batch = 0; batch < n; batch++) for (int o = 0; o < outputs; o++) for (int row = 0; row < oh; row++)
        {
            ct.ThrowIfCancellationRequested(); int groupInput = o / outputsPerGroup * inputsPerGroup;
            for (int col = 0; col < ow; col++)
            {
                double sum = bias.IsEmpty ? 0 : bias[o];
                for (int i = 0; i < inputsPerGroup; i++)
                {
                    if ((i & 31) == 0) ct.ThrowIfCancellationRequested();
                    for (int ky = 0; ky < sw[2]; ky++)
                    {
                        long iy = (long)row * strides[0] - pads[0] + (long)ky * dilations[0];
                        if ((ulong)iy >= (uint)h) continue;
                        int inputRow = ((batch * channels + groupInput + i) * h + (int)iy) * width;
                        int kernelRow = ((o * inputsPerGroup + i) * sw[2] + ky) * sw[3];
                        for (int kx = 0; kx < sw[3]; kx++)
                        {
                            long ix = (long)col * strides[1] - pads[1] + (long)kx * dilations[1];
                            if ((ulong)ix < (uint)width) sum += (double)x[inputRow + (int)ix] * w[kernelRow + kx];
                        }
                    }
                }
                y[((batch * outputs + o) * oh + row) * ow + col] = (float)sum;
            }
        }
        ct.ThrowIfCancellationRequested();
    }
}
