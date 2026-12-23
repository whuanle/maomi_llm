using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Models.Translation.M2M100;

internal static class M2M100PackedProjection
{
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
                bytes += tensor.ByteLength!.Value / 2 + tensor.Dimensions[1] * sizeof(ushort) + 64;
        return bytes;
    }

    internal static ushort[]?[] Pack(M2M100Profile profile, ModelLoadContext context, CancellationToken ct)
    {
        var result = new ushort[]?[profile.Tensors.Count];
        for (int i = 0; i < result.Length; i++)
        {
            var tensor = profile.Tensors[i];
            if (!Candidate(tensor)) continue;
            ct.ThrowIfCancellationRequested();
            int bytes = checked((int)tensor.ByteLength!.Value);
            context.WithTensorBytes(i, 0, bytes, static (data, state) =>
            {
                var target = GC.AllocateUninitializedArray<ushort>(data.Length / sizeof(float) + state.Rows);
                if (CompactDecoderProjection.TryPack(MemoryMarshal.Cast<byte, int>(data), target, state.Rows, state.Token))
                    state.Result[state.Index] = target;
            }, (Result: result, Index: i, Rows: checked((int)tensor.Dimensions[1]), Token: ct));
        }
        return result;
    }
}
