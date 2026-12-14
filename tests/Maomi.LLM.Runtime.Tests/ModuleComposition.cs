using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Models.Jev;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using Maomi.LLM.Runtime.Models.Translation.Marian;
namespace Maomi.LLM.Runtime.Tests;
internal static class ModuleComposition
{
    internal static ModelAdapterRegistry Adapters { get; } = new(JevRuntime.Adapter,MiniLmEmbeddingRuntime.Adapter,PpOcrV4Runtime.Adapter,MarianTranslationRuntime.Adapter);
    internal static ModelLoader CreateLoader(EngineOptions? options=null,MemoryBudget? sharedBudget=null) => new(options,sharedBudget,Adapters);

    internal static ModelLoader CreateLoader(EngineOptions? options, MemoryBudget? sharedBudget, Func<FileStream,WeightMapping> createMapping, Func<ValidatedModelProfile,WeightMapping,CancellationToken,LoadedModelConstants>? buildConstants=null) => new(options,sharedBudget,createMapping,buildConstants,Adapters);
}
