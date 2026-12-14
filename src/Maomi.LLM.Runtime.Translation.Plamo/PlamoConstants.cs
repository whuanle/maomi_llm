using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime.Models.Translation.Plamo;

internal sealed class PlamoConstants : LoadedModelConstants
{
    private PlamoTokenizer? _tokenizer;
    private Dictionary<string, float[]>? _position;
    internal PlamoTokenizer Tokenizer => _tokenizer ?? throw new ObjectDisposedException(nameof(PlamoConstants));
    internal ReadOnlySpan<float> Position(string name) => (_position ?? throw new ObjectDisposedException(nameof(PlamoConstants)))[name];

    internal PlamoConstants(PlamoProfile profile, ModelLoadContext context, CancellationToken ct)
    {
        var position = new Dictionary<string, float[]>(StringComparer.Ordinal);
        byte[]? vocab = null, costs = null, prompt = null;
        for (int i = 0; i < PlamoProfile.Auxiliary.Length; i++)
        {
            ct.ThrowIfCancellationRequested();
            string name = PlamoProfile.Auxiliary[i].Name;
            int slot = profile.Slot(name);
            byte[] bytes = new byte[checked((int)profile.Tensors[slot].ByteLength!.Value)];
            context.WithTensorBytes(slot, 0, bytes.Length, static (data, state) =>
            {
                VerifyMappedAuxiliary(data, state.Index, state.Token);
                data.CopyTo(state.Output);
            }, (Index: i, Token: ct, Output: bytes));
            if (name.StartsWith("maomi.rope.", StringComparison.Ordinal)) position.Add(name, MemoryMarshal.Cast<byte, float>(bytes).ToArray());
            else if (name == "maomi.tokenizer.vocab_jsonl") vocab = bytes;
            else if (name == "maomi.tokenizer.costs_i32") costs = bytes;
            else if (name == "maomi.prompt_profile_json") prompt = bytes;
        }
        _tokenizer = new(vocab!, costs!, prompt!, ct);
        _position = position;
        ct.ThrowIfCancellationRequested();
    }

    internal static void VerifyMappedAuxiliary(ReadOnlySpan<byte> bytes, int index, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        var auxiliary = PlamoProfile.Auxiliary[index];
        if (PlamoProfile.Digest(bytes) != auxiliary.Digest) throw PlamoProfile.SchemaError(auxiliary.Name, "Mapped auxiliary SHA-256 mismatch after admission.");
        ct.ThrowIfCancellationRequested();
    }

    public override void Dispose() { _tokenizer = null; _position = null; }
}
