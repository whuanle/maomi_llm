using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

internal sealed class IndexTranslateConstants : LoadedModelConstants
{
    private IndexTranslateTokenizer? _tokenizer;
    internal IndexTranslateStatePool? StatePool { get; private set; } = new();
    private Dictionary<string,byte[]>? _auxiliary;
    internal IndexTranslateTokenizer Tokenizer => _tokenizer ?? throw new ObjectDisposedException(nameof(IndexTranslateConstants));
    internal ReadOnlySpan<float> PositionFloats(string name) => MemoryMarshal.Cast<byte,float>(Auxiliary(name));
    internal ReadOnlySpan<long> PositionIds => MemoryMarshal.Cast<byte,long>(Auxiliary("maomi.rope.position_ids"));
    private ReadOnlySpan<byte> Auxiliary(string name) => (_auxiliary ?? throw new ObjectDisposedException(nameof(IndexTranslateConstants)))[name];

    internal IndexTranslateConstants(IndexTranslateProfile profile, ModelLoadContext context, CancellationToken ct)
    {
        var auxiliary = new Dictionary<string,byte[]>(12,StringComparer.Ordinal);
        try
        {
            using var expected = IndexTranslateProfile.Expected();
            foreach(var spec in expected.RootElement.GetProperty("maomi_indextranslate").GetProperty("auxiliarySchema").EnumerateObject())
            {
                ct.ThrowIfCancellationRequested();
                int slot=profile.Slot(spec.Name);
                byte[] bytes=new byte[checked((int)profile.Tensors[slot].ByteLength!.Value)];
                context.WithTensorBytes(slot,0,bytes.Length,static(data,state)=>
                {
                    state.Token.ThrowIfCancellationRequested();
                    if(IndexTranslateProfile.Digest(data)!=state.Hash) throw IndexTranslateProfile.Error(state.Name,"Mapped auxiliary changed after admission.");
                    data.CopyTo(state.Output);
                    state.Token.ThrowIfCancellationRequested();
                },(Output:bytes,Hash:spec.Value.GetProperty("sha256").GetString(),Name:spec.Name,Token:ct));
                auxiliary.Add(spec.Name,bytes);
            }
            _tokenizer=new(auxiliary,ct);
            // Keep all source side data model-owned; it is never retained in a descriptor/profile.
            // Retaining the authenticated 20 MB backend also avoids reliance on external files later.
            _auxiliary=auxiliary;
            ct.ThrowIfCancellationRequested();
        }
        catch { _tokenizer=null; _auxiliary=null; auxiliary.Clear(); throw; }
    }
    public override void Dispose()
    {
        StatePool?.Dispose();
        StatePool = null;
        _tokenizer = null;
        _auxiliary = null;
    }
}
