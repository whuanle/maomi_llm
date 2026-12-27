using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using Maomi.LLM.Runtime.Onnx;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6.Tiny.Det.Fp32;

/// <summary>Fixed 640 × 640 NCHW FP32 network. The caller owns the loader and its CPU budget.</summary>
public static class TinyDetectorFp32
{
    private const string Digest = "193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8";

    /// <summary>Load one verified model. Create one session per concurrent caller.</summary>
    public static OnnxModel Load(ModelLoader loader, string path, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(loader);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        cancellationToken.ThrowIfCancellationRequested();
        using var parse = loader.Budget.Reserve(16 << 20);
        var (bytes, resident) = OnnxLoaderExtensions.ReadImage(loader, path, cancellationToken);
        OnnxModel? model = null;
        try
        {
            if (bytes.Length != 1780590 || !SHA256.HashData(bytes).AsSpan().SequenceEqual(Convert.FromHexString(Digest)))
                throw new EngineException(EngineError.UnsupportedProfile, "Expected the Tiny FP32 detection ONNX model.");
            model = OnnxLoaderExtensions.CompileImage(loader, bytes, [1, 3, 640, 640],
                resident, parse.Bytes, null, cancellationToken);
            if (loader.Kernels.UsesFp32Fma && Avx2.IsSupported && Fma.IsSupported &&
                model.Graph.Steps.Count == 242)
            {
                // 1,487,712 bytes of immutable FP32 panels, plus descriptors and delegates.
                model.Specialize(1536 << 10, Bind);
            }
            cancellationToken.ThrowIfCancellationRequested();
            return model;
        }
        catch
        {
            if (model != null) model.Dispose();
            else resident.Dispose();
            throw;
        }
    }

    private static void Bind(CompiledGraph plan)
    {
        // Limit competition between images without pinning threads. Recheck
        // at every layer so a single remaining image can reclaim all four lanes.
        // Round up for uneven splits (e.g. two images on three cores).
        // The scheduler decides which image actually gets the spare permit.
        plan.ImageWorkerLimit = static (capacity, active) => Math.Min(4, 1 + (capacity - 1) / active);
        ReadOnlySpan<float> Weight(int node, int arg = 1) => plan.Constant(plan.At(node).Inputs[arg]);
        plan.BindRange(0, 1, 320, new Spatial(3, Weight(0), Weight(0, 2)).Run);
        var stem = new Stem(Weight(2), Weight(2, 2), Weight(4), Weight(4, 2),
            new Spatial(32, Weight(8), Weight(8, 2)));
        plan.BindImageStripe(2, 9, Stem.Stripes, Stem.Scratch, stem.Run);
        plan.BindRange(234, 235, 160, new Sliding(Weight(234), Weight(234, 2)).Run);
        plan.BindRange(212, 212, 64, new Depthwise5(80, Weight(212), Weight(212, 2)).Run);
        plan.BindRange(221, 221, 64, new Depthwise5(160, Weight(221), Weight(221, 2)).Run);
        foreach (int i in new[] { 12, 27, 44, 59, 76, 91, 100, 115 })
        {
            var shape = plan.At(i).Shape;
            plan.BindRange(i, i, shape[1], (x, y, start, end, ct) =>
                Depthwise3.Run(x, y, Weight(i), Weight(i, 2), shape[3], start, end, ct));
        }
        foreach (int i in new[] { 10, 172, 180, 213, 222 })
        {
            var n = plan.At(i);
            var kernel = new Pointwise(n.Inputs[0].Shape[1], n.Shape[1], n.Shape[3], Weight(i),
                n.Inputs.Length == 3 ? Weight(i, 2) : default, i == 10);
            plan.BindRange(i, i == 10 ? 11 : i, n.Shape[2], kernel.Run);
        }
        foreach (int i in new[] { 19, 28, 37, 51, 60, 69, 83, 92, 107, 116, 125, 139, 148 })
        {
            var first = plan.At(i);
            int plane = first.Shape[2] * first.Shape[3];
            var pair = new GatedProjection(first.Inputs[0].Shape[1], first.Shape[1], plan.At(i + 6).Shape[1], plane,
                Weight(i), Weight(i, 2), Weight(i + 6), Weight(i + 6, 2),
                Weight(i + 1)[0], Weight(i + 3)[0], Weight(i + 5)[0]);
            int units = (plane + 23) / 24;
            // These ten projections add their original input after the second
            // convolution. Only consume the Add when the full range can bind.
            if (i is not (37 or 69 or 125) &&
                plan.BindRange(i, i + 7, units, pair.RunResidual)) continue;
            plan.BindRange(i, i + 6, units, pair.Run);
        }
        foreach (int node in new[] { 13, 45, 77, 101, 133 })
            plan.BindRange(node, node, plan.At(node).Shape[1] / 8, ChannelMean.Run);
        foreach (int node in new[] { 173, 181, 214, 223 })
            plan.BindRange(node, node, plan.At(node).Shape[1] / 8, ChannelMean.Average);
        var up = new Upsample(Weight(236), Weight(237), Weight(239), Weight(240)[0]);
        plan.BindRange(236, 240, 160, up.Run);
#if NET11_0
        // A newer host can load the net11 assembly with a different Vector256.Exp.
        if (Environment.Version.Major == 11)
            plan.BindRange(241, 241, 640, Probability.Run);
#endif
        plan.BindInPlaceResiduals(186, 192, 221);
        plan.CompactImageWorkspace();
    }
}
