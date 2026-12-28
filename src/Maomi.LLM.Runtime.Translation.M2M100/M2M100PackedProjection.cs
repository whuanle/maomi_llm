using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Models.Translation.M2M100;

internal static class M2M100PackedProjection
{
    // Filtered search reads exact candidates and individual retries from mapped FP32.
    // Only the unfiltered path needs a second, interleaved copy of the shared matrix.
    private static bool Candidate(GgufTensorInfo tensor, bool filterVocabulary) =>
        (!filterVocabulary && tensor.Name == "model.shared.weight") ||
        (tensor.Dimensions.Count == 2 && tensor.Name.StartsWith("model.decoder.layers.", StringComparison.Ordinal) &&
            !tensor.Name.EndsWith(".encoder_attn.k_proj.weight", StringComparison.Ordinal) &&
            !tensor.Name.EndsWith(".encoder_attn.v_proj.weight", StringComparison.Ordinal));

    internal static ulong Reservation(IReadOnlyList<GgufTensorInfo> tensors, bool filterVocabulary)
    {
        ulong bytes = 64 + 8UL * (ulong)tensors.Count;
        foreach (var tensor in tensors)
            if (Candidate(tensor, filterVocabulary))
                bytes += tensor.ByteLength!.Value / 2 + tensor.Dimensions[1] * sizeof(ushort) + 64;
        return bytes;
    }

    internal static ushort[]?[] Pack(M2M100Profile profile, ModelLoadContext context, CancellationToken ct)
    {
        var result = new ushort[]?[profile.Tensors.Count];
        for (int i = 0; i < result.Length; i++)
        {
            var tensor = profile.Tensors[i];
            if (!Candidate(tensor, profile.FilterVocabulary)) continue;
            ct.ThrowIfCancellationRequested();
            int bytes = checked((int)tensor.ByteLength!.Value);
            var state = (Result: result, Index: i, Rows: checked((int)tensor.Dimensions[1]), Token: ct);
            // Embeddings still read shared FP32 rows. Decoder matrices only need them on fallback.
            if (tensor.Name == "model.shared.weight")
                context.WithTensorBytes(i, 0, bytes, PackMatrix, state);
            else
                context.WithTransientTensorBytes(i, 0, bytes, PackMatrix, state);
        }
        return result;
    }

    private static void PackMatrix(ReadOnlySpan<byte> data, (ushort[]?[] Result, int Index, int Rows, CancellationToken Token) state)
    {
        var target = GC.AllocateUninitializedArray<ushort>(data.Length / sizeof(float) + state.Rows);
        if (CompactDecoderProjection.TryPack(MemoryMarshal.Cast<byte, int>(data), target, state.Rows, state.Token))
            state.Result[state.Index] = target;
    }
}
