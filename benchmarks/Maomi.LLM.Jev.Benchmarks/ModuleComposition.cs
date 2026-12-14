using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Models.Jev;

namespace Maomi.LLM.Benchmarks;

internal static class ModuleComposition
{
    internal static ModelLoader CreateLoader(EngineOptions? options = null, MemoryBudget? sharedBudget = null) =>
        new(options, sharedBudget, new ModelAdapterRegistry(JevRuntime.Adapter));
}
