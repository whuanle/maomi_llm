using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
namespace Maomi.LLM.RealModel.Tests;

internal static class SuiteRegistry
{
    // Add only implemented suites here; requested future suites must remain failures.
    private static readonly (string Name, Action<RealAssetContext> Run)[] Suites =
    [
        ("assets", AssetManifestTests.Run),
        ("embedding", EmbeddingTests.Run),
        ("safetensors-embedding", SafetensorsEmbeddingTests.Run),
        ("translation", TranslationTests.Run),
        ("ocr-plans", OcrPlanTests.Run),
        ("ocr-graphs", OcrGraphTests.Run),
        ("ocr-rec", OcrRecTests.Run)
    ];

    internal static bool IsRegistered(string name)
    {
        foreach (var entry in Suites) if (entry.Name == name) return true;
        return false;
    }

    internal static void Run(string suite, RealAssetContext context)
    {
        if (suite == "embedding-bench") { EmbeddingBenchmarks.Run(context); return; }
        if (suite == "ocr-trace") { OcrGraphTests.Trace(context); return; }
        bool found = false;
        foreach (var entry in Suites)
            if (suite == "all" || suite == entry.Name)
            {
                found = true;
                entry.Run(context);
            }
        if (!found) throw new ArgumentException($"Unknown or unimplemented suite '{suite}'; assets={context.AssetsRoot}; models={context.ModelsRoot}");
    }
}

