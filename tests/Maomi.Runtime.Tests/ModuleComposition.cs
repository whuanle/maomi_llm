using Maomi.Runtime;
using Maomi.Runtime.Extensibility;
using Maomi.Runtime.Memory;
using Maomi.Runtime.Models.Jev;
using Maomi.Runtime.Models.Embedding;
using Maomi.Runtime.Models.Embedding.MiniLM;
using Maomi.Runtime.Models.Ocr;
using Maomi.Runtime.Models.Ocr.PpOcrV4;
using Maomi.Runtime.Models.Translation.Marian;
namespace Maomi.Runtime.Tests;
internal static class ModuleComposition
{
    internal static ModelAdapterRegistry Adapters { get; } = new(JevRuntime.Adapter,MiniLmEmbeddingRuntime.Adapter,PpOcrV4Runtime.Adapter,MarianTranslationRuntime.Adapter);
    internal static ModelLoader CreateLoader(EngineOptions? options=null,MemoryBudget? sharedBudget=null) => new(options,sharedBudget,Adapters);

    internal static ModelLoader CreateLoader(EngineOptions? options, MemoryBudget? sharedBudget, Func<FileStream,WeightMapping> createMapping, Func<ValidatedModelProfile,WeightMapping,CancellationToken,LoadedModelConstants>? buildConstants=null) => new(options,sharedBudget,createMapping,buildConstants,Adapters);
}
