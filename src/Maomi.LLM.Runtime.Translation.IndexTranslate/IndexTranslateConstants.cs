using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

internal sealed class IndexTranslateConstants : LoadedModelConstants
{
    internal TemplateCache Templates { get; } = new(6, 512, 18);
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
            var contract = expected.RootElement.GetProperty("maomi_indextranslate");
            if (profile.IsOriginal)
            {
                _tokenizer = LoadOriginal(context, contract, auxiliary, ct);
                _auxiliary = auxiliary;
                ct.ThrowIfCancellationRequested();
                return;
            }
            foreach(var spec in contract.GetProperty("auxiliarySchema").EnumerateObject())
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
    private static IndexTranslateTokenizer LoadOriginal(ModelLoadContext context, System.Text.Json.JsonElement contract,
        Dictionary<string, byte[]> auxiliary, CancellationToken ct)
    {
        using var config = System.Text.Json.JsonDocument.Parse(context.ReadCompanion(IndexTranslateProfile.TokenizerConfig, ct));
        var tokenizer = config.RootElement;
        const int rows = IndexTranslateProfile.MaximumPromptTokens + IndexTranslateProfile.MaximumNewTokens;
        var (cos, sin) = RotaryTables.Create(rows, RotaryFrequencies.Default, ct);
        auxiliary.Add("maomi.rope.cos", MemoryMarshal.AsBytes(cos.AsSpan()).ToArray());
        auxiliary.Add("maomi.rope.sin", MemoryMarshal.AsBytes(sin.AsSpan()).ToArray());
        auxiliary.Add("maomi.rope.inv_freq", MemoryMarshal.AsBytes(RotaryFrequencies.Default).ToArray());
        var ids = new long[3 * rows];
        for (int i = 0; i < ids.Length; i++) ids[i] = i % rows;
        auxiliary.Add("maomi.rope.position_ids", MemoryMarshal.AsBytes(ids.AsSpan()).ToArray());
        ReadOnlySpan<int> whitespace = [9, 10, 11, 12, 13, 28, 29, 30, 31, 32, 133, 160, 5760,
            8192, 8193, 8194, 8195, 8196, 8197, 8198, 8199, 8200, 8201, 8202, 8232, 8233, 8239, 8287, 12288];
        auxiliary.Add("maomi.python_whitespace_i32", MemoryMarshal.AsBytes(whitespace).ToArray());
        auxiliary.Add("maomi.languages_json", System.Text.Encoding.UTF8.GetBytes(
            contract.GetProperty("requestProfile").GetProperty("languages").GetRawText()));
        auxiliary.Add("maomi.prompt_template_utf8", System.Text.Encoding.UTF8.GetBytes(tokenizer.GetProperty("chat_template").GetString()!));
        auxiliary.Add("maomi.tokenizer.scalar_categories_json", NativeResources.Read("categories"));
        auxiliary.Add("maomi.tokenizer.scalar_case_maps_json", NativeResources.Read("case"));
        auxiliary.Add("maomi.tokenizer.nfc_tables_json", NativeResources.Read("nfc"));
        auxiliary.Add("maomi.tokenizer.effective_tokenizer_json", context.ReadCompanion(IndexTranslateProfile.TokenizerFile, ct));
        return new(auxiliary, ct, tokenizer.GetProperty("added_tokens_decoder"));
    }

    public override void Dispose()
    {
        Templates.Clear();
        StatePool?.Dispose();
        StatePool = null;
        _tokenizer = null;
        _auxiliary = null;
    }
}
