using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Models.Translation.Marian;

internal static class MarianPackedWeights
{
    // Cross K and V run once per source and benefit from the multi-row encoder kernel.
    private static bool Candidate(GgufTensorInfo tensor) =>
        tensor.Name == "model.shared.weight" ||
        (tensor.Dimensions.Count == 2 && tensor.Name.StartsWith("model.decoder.layers.", StringComparison.Ordinal) &&
            !tensor.Name.EndsWith(".encoder_attn.k_proj.weight", StringComparison.Ordinal) &&
            !tensor.Name.EndsWith(".encoder_attn.v_proj.weight", StringComparison.Ordinal));

    internal static ulong Reservation(IReadOnlyList<GgufTensorInfo> tensors)
    {
        ulong bytes = 64 + 8UL * (ulong)tensors.Count;
        foreach (var tensor in tensors)
            if (Candidate(tensor))
                bytes += tensor.ByteLength!.Value + tensor.Dimensions[1] * sizeof(ushort) + 64;
        return bytes;
    }

    internal static ushort[]?[] Pack(MarianProfile profile, ModelLoadContext context, CancellationToken ct)
    {
        var result = new ushort[]?[profile.Tensors.Count];
        for (int slot = 0; slot < result.Length; slot++)
        {
            var tensor = profile.Tensors[slot];
            if (!Candidate(tensor)) continue;
            ct.ThrowIfCancellationRequested();
            // The 65001st row is the padding logit. Recompute the last four mapped rows
            // on the owner to preserve nonfinite validation including that final row.
            int rows = (int)tensor.Dimensions[1] & ~3;
            int width = (int)tensor.Dimensions[0];
            context.WithTensorBytes(slot, 0, rows * width * sizeof(ushort), static (data, state) =>
            {
                var weights = MemoryMarshal.Cast<byte, ushort>(data);
                int width = state.Width;
                var packed = GC.AllocateUninitializedArray<ushort>(weights.Length + weights.Length / width);
                Span<float> panel = stackalloc float[4 * width];
                for (int row = 0; row < weights.Length / width; row += 4)
                {
                    MarianF16.ExpandPanel(weights.Slice(row * width, 4 * width), panel);
                    var tile = packed.AsSpan(row * (width + 1), 4 * (width + 1));
                    if (!CompactDecoderProjection.TryPack(MemoryMarshal.Cast<float, int>(panel), tile, 4, state.Token))
                        return;
                }
                state.Result[state.Index] = packed;
            }, (Result: result, Index: slot, Width: width, Token: ct));
        }
        return result;
    }
}
