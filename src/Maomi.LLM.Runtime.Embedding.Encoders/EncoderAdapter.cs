using System.Security.Cryptography;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Models.Embedding.Encoders;

/// <summary>Closed, pinned native checkpoint adapter. Model files never supply executable semantics.</summary>
public sealed class EncoderAdapter : ModelAdapter<EncoderProfile, EncoderConstants>
{
    public EncoderDefinition Definition { get; }
    public EncoderAdapter(string family) : base("maomi"+family,384L*1024*1024,512)
        => Definition=EncoderCatalog.Get(family);
    public override string? SafetensorsModelType => Definition.ModelType;
    protected override EncoderProfile? Validate(ModelValidationContext context,CancellationToken ct)
    {
        if(context.Document.FileFormat!=ModelFileFormat.Safetensors || !BitConverter.IsLittleEndian)
        { context.Diagnostics.Add(EngineError.UnsupportedProfile,"format",null,"Expected little-endian native safetensors."); return null; }
        var config=context.ReadCompanionFile("config.json",65536,ct);
        if(Hash(config)!=Definition.ConfigHash)
        { context.Diagnostics.Add(EngineError.UnsupportedProfile,"config.json",null,"Config differs from this frozen checkpoint."); return null; }
        var tokenizer=context.ReadCompanionFile("tokenizer.json",20*1024*1024,ct);
        if(Hash(tokenizer)!=Definition.TokenizerHash)
        { context.Diagnostics.Add(EngineError.UnsupportedProfile,"tokenizer.json",null,"Tokenizer differs from the pinned source."); return null; }
        var lookup=context.Document.Tensors.ToDictionary(t=>t.Name,StringComparer.Ordinal);
        int before=context.Diagnostics.Count;
        GgufTensorInfo[] bindings=new GgufTensorInfo[Definition.Specs.Length];
        for(int i=0;i<bindings.Length;i++)
        {
            ct.ThrowIfCancellationRequested(); var s=Definition.Specs[i];
            if(!lookup.TryGetValue(s.Name,out var t) || t.SourceDtype!=s.Dtype ||
                !t.Dimensions.SequenceEqual(s.Shape.AsEnumerable().Reverse().Select(x=>(ulong)x)))
                context.Diagnostics.Add(EngineError.InvalidModelSchema,s.Name,null,"Pinned native tensor name/shape/dtype mismatch.");
            else bindings[i]=t;
        }
        if(lookup.Count!=bindings.Length) context.Diagnostics.Add(EngineError.InvalidModelSchema,"tensors",null,"Unexpected tensor count.");
        return context.Diagnostics.Count==before ? new(Definition,bindings,tokenizer,EncoderBuffers.Plan(Definition)) : null;
    }
    private static string Hash(ReadOnlyMemory<byte> data)=>Convert.ToHexStringLower(SHA256.HashData(data.Span));
    protected override EncoderConstants BuildConstants(EncoderProfile profile,ModelLoadContext context,CancellationToken ct)
        => new(profile,ct);
}
public sealed class EncoderProfile : ValidatedModelProfile
{
    internal EncoderProfile(EncoderDefinition definition,GgufTensorInfo[] tensors,ReadOnlyMemory<byte> tokenizer,ExecutionPlan plan)
        : base(tensors,384UL*1024*1024,checked((ulong)plan.PeakWorkspaceBytes+32UL*1024*1024))
    {
        Definition = definition;
        TokenizerJson = tokenizer;
        Plan = plan;
        Slots = tensors.Select((t,i)=>(t.Name,i)).ToDictionary(x=>x.Name,x=>x.i,StringComparer.Ordinal);
        InputNorm = Resolve(definition.Family switch
        {
            "granite" => "embeddings.norm",
            "nomic" => "emb_ln",
            _ => "embeddings.LayerNorm"
        });
        if (definition.Family == "granite") FinalNorm = Resolve("final_norm");
        for (int layer = 0; layer < Layers.Length; layer++)
            Layers[layer] = EncoderLayerSlots.Bind(this, layer);
    }
    internal EncoderWeights Resolve(string name) =>
        new(Slots[name + ".weight"], Slots.GetValueOrDefault(name + ".bias", -1));
    internal EncoderWeights InputNorm { get; }
    internal EncoderWeights FinalNorm { get; }
    internal EncoderLayerSlots[] Layers { get; } = new EncoderLayerSlots[12];
    public EncoderDefinition Definition { get; }
    internal ExecutionPlan Plan { get; }
    internal ReadOnlyMemory<byte> TokenizerJson { get; }
    internal Dictionary<string,int> Slots { get; }
    public override string? ProfileName=>"maomi."+Definition.Id+".native.v1";
}
public sealed class EncoderConstants : LoadedModelConstants
{
    internal EncoderConstants(EncoderProfile profile,CancellationToken ct)
    {
        Tokenizer=new(profile.TokenizerJson,profile.Definition,ct);
        Plan=profile.Plan;
        Panels = new EncoderPanels(profile);
    }
    internal EncoderPanels Panels { get; }
    internal EncoderTokenizer Tokenizer { get; }
    internal ExecutionPlan Plan { get; }
    public override void Dispose() { Panels.Clear(); Tokenizer.Dispose(); }
}
internal static class EncoderBuffers
{
    internal const int BFloatPanel = 4;
    internal static ExecutionPlan Plan(EncoderDefinition d, int? tokens = null, bool fusedGelu = false)
    {
        int n = tokens ?? d.MaxTokens, h = n * d.HiddenSize, f = n * d.IntermediateSize;
        int gate = d.Family is "granite" or "nomic" ? f : 0;
        int tile = d.Family == "granite" ? BFloatPanel * d.IntermediateSize : 0;
        // The fused BERT path writes GELU into ff. Only its bias-add panel
        // needs scratch. Granite already stages GELU in the BF16 decode tile.
        int activation = fusedGelu ? BertWorkspace.Panel * d.IntermediateSize : f;
        if (d.Family == "granite") activation = 0;
        static BufferLifetime Slot(string name, int elements, int first, int last)
            => new(name, checked(elements * sizeof(float)), 64, first, last);
        // Layer back edge carries only hidden. Granite additionally uses tmp for final_norm.
        return BufferLifetimePlanner.Plan(
            ["tokenize", "embedding", "qkv", "split", "attention", "merge", "projection", "mlp", "pool"],
            [
                Slot("hidden", h, 1, 8), Slot("tmp", h, 1, d.Family == "granite" ? 8 : 1), Slot("residual", h, 1, 7),
                Slot("q", h, 2, 3), Slot("k", h, 2, 3), Slot("v", h, 2, 3),
                Slot("qh", h, 3, 4), Slot("kh", h, 3, 4), Slot("vh", h, 3, 4),
                Slot("ah", h, 4, 5), Slot("merged", h, 5, 6), Slot("projection", h, 6, 7),
                Slot("ff", f, 7, 7), Slot("gate", gate, 7, 7), Slot("activation", activation, 7, 7),
                Slot("scores", n, 4, 4), Slot("tokens", d.MaxTokens, 0, 1), Slot("pooled", d.HiddenSize, 8, 8),
                Slot("bf16", tile, 2, 7)
            ]);
    }
}
