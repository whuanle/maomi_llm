using Maomi.Benchmarks;
using Maomi.Runtime;
using Maomi.Runtime.Extensibility;
using Maomi.Runtime.Models.Translation.Marian;

try { return TranslationBenchmark.Run(args); }
catch (Exception e) when (e is ArgumentException or IOException or UnauthorizedAccessException or System.Text.Json.JsonException or EngineException or OperationCanceledException)
{ Console.Error.WriteLine(e.Message); return 2; }

namespace Maomi.Benchmarks
{
    internal static class ModuleComposition
    {
        internal static ModelLoader CreateLoader(EngineOptions? options = null) => new(options, adapters: new ModelAdapterRegistry(MarianTranslationRuntime.Adapter));
    }
}
