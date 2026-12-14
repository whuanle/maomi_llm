using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

internal static class NchwKernels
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
    public static void ConvTranspose2(ReadOnlySpan<float> x, ReadOnlySpan<int> sx, ReadOnlySpan<float> w, ReadOnlySpan<int> sw, ReadOnlySpan<float> bias, Span<float> y, ReadOnlySpan<int> sy, CancellationToken ct = default)
    {
        Rank4(sx); Rank4(sw); Rank4(sy); Validate(x, sx, y, sy); Distinct(sw,y); TensorOps.RequireDistinct(w, y); TensorOps.RequireDistinct(bias, y);
        if (w.Length != TensorTransformKernels.Count(sw) || sw[0] != sx[1] || sw[2] != 2 || sw[3] != 2 || sy[0] != sx[0] || sy[1] != sw[1] || sy[2] != checked(sx[2] * 2) || sy[3] != checked(sx[3] * 2) || bias.Length != 0 && bias.Length != sy[1]) throw new ArgumentException("Transpose convolution geometry.");
        ct.ThrowIfCancellationRequested();
        // Each 2x2 scatter tile is disjoint spatially. Accumulate across input channels in
        // double before one F32 store, equivalent to scatter but avoiding F32 accumulation drift.
        for (int b = 0; b < sx[0]; b++) for (int o = 0; o < sy[1]; o++) for (int row = 0; row < sx[2]; row++)
        { ct.ThrowIfCancellationRequested(); for (int col = 0; col < sx[3]; col++) for (int ky = 0; ky < 2; ky++) for (int kx = 0; kx < 2; kx++) { double sum = bias.IsEmpty ? 0 : bias[o]; for (int i = 0; i < sx[1]; i++) { if ((i & 255) == 0) ct.ThrowIfCancellationRequested(); sum += (double)x[((b * sx[1] + i) * sx[2] + row) * sx[3] + col] * w[((i * sy[1] + o) * 2 + ky) * 2 + kx]; } y[((b * sy[1] + o) * sy[2] + row * 2 + ky) * sy[3] + col * 2 + kx] = (float)sum; } }
        ct.ThrowIfCancellationRequested();
    }
    public static void AveragePool(ReadOnlySpan<float> x, ReadOnlySpan<int> sx, Span<float> y, ReadOnlySpan<int> sy, ReadOnlySpan<int> kernel, ReadOnlySpan<int> strides, ReadOnlySpan<int> pads, bool includePad, CancellationToken ct = default)
    {
        Rank4(sx); Rank4(sy); Validate(x, sx, y, sy);
        Distinct(kernel,y); Distinct(strides,y); Distinct(pads,y);
        if (kernel.Length != 2 || strides.Length != 2 || pads.Length != 4 || sx[0] != sy[0] || sx[1] != sy[1] || sy[2] != CpuKernelDispatch.ConvolutionExtent(sx[2], kernel[0], strides[0], pads[0], pads[2], 1) || sy[3] != CpuKernelDispatch.ConvolutionExtent(sx[3], kernel[1], strides[1], pads[1], pads[3], 1)) throw new ArgumentException("Pooling geometry.");
        int fullCount = checked(kernel[0] * kernel[1]); ct.ThrowIfCancellationRequested();
        // Reject empty windows before touching output.
        for (int r = 0; r < sy[2]; r++) if ((long)r * strides[0] - pads[0] >= sx[2] || (long)r * strides[0] - pads[0] + kernel[0] <= 0) throw new ArgumentException("Empty pooling window.");
        for (int c = 0; c < sy[3]; c++) if ((long)c * strides[1] - pads[1] >= sx[3] || (long)c * strides[1] - pads[1] + kernel[1] <= 0) throw new ArgumentException("Empty pooling window.");
        for (int b = 0; b < sx[0]; b++) for (int channel = 0; channel < sx[1]; channel++) for (int r = 0; r < sy[2]; r++) { ct.ThrowIfCancellationRequested(); for (int c = 0; c < sy[3]; c++) { double sum = 0; int count = 0; for (int ky = 0; ky < kernel[0]; ky++) for (int kx = 0; kx < kernel[1]; kx++) { long iy = (long)r * strides[0] - pads[0] + ky, ix = (long)c * strides[1] - pads[1] + kx; if ((ulong)iy < (uint)sx[2] && (ulong)ix < (uint)sx[3]) { sum += x[((b * sx[1] + channel) * sx[2] + (int)iy) * sx[3] + (int)ix]; count++; } } y[((b * sy[1] + channel) * sy[2] + r) * sy[3] + c] = (float)(sum / (includePad ? fullCount : count)); } }
        ct.ThrowIfCancellationRequested();
    }
    public static void GlobalAveragePool(ReadOnlySpan<float> x, ReadOnlySpan<int> sx, Span<float> y, ReadOnlySpan<int> sy, CancellationToken ct = default)
    {
        Rank4(sx); Rank4(sy); Validate(x, sx, y, sy);
        if (sy[0] != sx[0] || sy[1] != sx[1] || sy[2] != 1 || sy[3] != 1 || (sx[2] == 0 || sx[3] == 0) && y.Length != 0) throw new ArgumentException("Global pooling geometry.");
        int width = checked(sx[2] * sx[3]); ct.ThrowIfCancellationRequested();
        // The frozen F32 network's spatial reduction rounds after each addition.
        // Promoting this reduction to double changes the detector's squeeze gates enough
        // to exceed its independently frozen probability tolerance (see E evidence).
        for (int i = 0; i < y.Length; i++) { float sum = 0; for (int j = 0; j < width; j++) { if ((j & 255) == 0) ct.ThrowIfCancellationRequested(); sum += x[i * width + j]; } y[i] = sum / width; } ct.ThrowIfCancellationRequested();
    }
    public static void ResizeNearest(ReadOnlySpan<float> x, ReadOnlySpan<int> sx, Span<float> y, ReadOnlySpan<int> sy, ReadOnlySpan<float> scales, CancellationToken ct = default)
    {
        Rank4(sx); Rank4(sy); Validate(x, sx, y, sy);
        TensorOps.RequireDistinct(scales,y);
        if (scales.Length != 4 || scales[0] != 1 || scales[1] != 1) throw new ArgumentException("Resize batch/channel scale.");
        for (int i = 0; i < 4; i++) if (!float.IsFinite(scales[i]) || scales[i] <= 0 || Math.Floor((double)sx[i] * scales[i]) != sy[i]) throw new ArgumentException("Resize scale/output geometry.");
        ct.ThrowIfCancellationRequested(); for (int b = 0; b < sy[0]; b++) for (int c = 0; c < sy[1]; c++) for (int r = 0; r < sy[2]; r++) { ct.ThrowIfCancellationRequested(); int iy = Math.Min((int)Math.Floor(r / (double)scales[2]), sx[2] - 1); for (int col = 0; col < sy[3]; col++) { int ix = Math.Min((int)Math.Floor(col / (double)scales[3]), sx[3] - 1); y[((b * sy[1] + c) * sy[2] + r) * sy[3] + col] = x[((b * sx[1] + c) * sx[2] + iy) * sx[3] + ix]; } } ct.ThrowIfCancellationRequested();
    }
}
