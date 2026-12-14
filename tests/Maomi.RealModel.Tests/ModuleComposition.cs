using Maomi.Runtime;
using Maomi.Runtime.Formats.Gguf;
using Maomi.Runtime.Extensibility;
using Maomi.Runtime.Memory;
using Maomi.Runtime.Models.Jev;
using Maomi.Runtime.Models.Embedding;
using Maomi.Runtime.Models.Embedding.MiniLM;
using Maomi.Runtime.Models.Ocr;
using Maomi.Runtime.Models.Ocr.PpOcrV4;
using Maomi.Runtime.Models.Translation.Marian;
namespace Maomi.RealModel.Tests;
internal static class ModuleComposition
{
    internal static ModelAdapterRegistry Adapters { get; } = new(JevRuntime.Adapter,MiniLmEmbeddingRuntime.Adapter,PpOcrV4Runtime.Adapter,MarianTranslationRuntime.Adapter);
    internal static ModelLoader CreateLoader(EngineOptions? options=null,MemoryBudget? sharedBudget=null) => new(options,sharedBudget,Adapters);

    internal static ModelLoader CreateLoader(EngineOptions? options, MemoryBudget? sharedBudget, Func<FileStream,WeightMapping> createMapping, Func<ValidatedModelProfile,WeightMapping,CancellationToken,LoadedModelConstants>? buildConstants=null) => new(options,sharedBudget,createMapping,buildConstants,Adapters);

    internal static FixedGraphPlanProfile? ValidateOcr(GgufDocument document,Stream stream,List<CapabilityIssue> issues,CancellationToken ct) {
        AdapterScope scope=new(); try { return FixedGraphPlanProfile.Validate(new(document,stream,new(issues,scope,512),scope),new(issues,scope,512),ct); } finally { scope.Active=false; }
    }
    internal static BertProfile? ValidateBert(GgufDocument document,List<CapabilityIssue> issues,CancellationToken ct) {
        AdapterScope scope=new(); try { return BertProfile.Validate(document,new(issues,scope,512),ct); } finally { scope.Active=false; }
    }
    internal static void InjectWorkspace(Action action,Func<int,byte[]> allocate) {
        var previous=ModelLease.TestWorkspaceAllocator.Value;
        try { ModelLease.TestWorkspaceAllocator.Value=allocate; action(); } finally { ModelLease.TestWorkspaceAllocator.Value=previous; }
    }
}
