using Maomi.LLM.Benchmarks;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Translation.Marian;

try { return TranslationBenchmark.Run(args); }
catch (Exception e) when (e is ArgumentException or IOException or UnauthorizedAccessException or System.Text.Json.JsonException or EngineException or OperationCanceledException)
{ Console.Error.WriteLine(e.Message); return 2; }

namespace Maomi.LLM.Benchmarks
{
    internal static class ModuleComposition
    {
        internal static ModelLoader CreateLoader(EngineOptions? options = null) => new(options, adapters: new ModelAdapterRegistry(MarianTranslationRuntime.Adapter));
    }
}
