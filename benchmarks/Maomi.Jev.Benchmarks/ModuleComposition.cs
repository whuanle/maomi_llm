using Maomi.Runtime;
using Maomi.Runtime.Extensibility;
using Maomi.Runtime.Memory;
using Maomi.Runtime.Models.Jev;

namespace Maomi.Benchmarks;

internal static class ModuleComposition
{
    internal static ModelLoader CreateLoader(EngineOptions? options = null, MemoryBudget? sharedBudget = null) =>
        new(options, sharedBudget, new ModelAdapterRegistry(JevRuntime.Adapter));
}
