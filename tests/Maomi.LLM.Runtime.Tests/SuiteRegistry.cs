using Maomi.LLM.Runtime.Models.Jev;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
namespace Maomi.LLM.Runtime.Tests;

internal static class SuiteRegistry
{
    // Add each suite here explicitly; no assembly scanning or reflection is used.
    internal static IReadOnlyList<TestSuite> All { get; } =
    [
        new("harness", HarnessTests.All),
        new("profile-adapters", Models.ProfileAdapterTests.All),
        new("translation", Models.TranslationTests.All),
        new("embedding-tokenizer", Models.EmbeddingTokenizerTests.All.Concat(Models.EmbeddingPackedTests.All).ToArray()),
        new("dispatch", Execution.DispatchTests.All),
        new("cpu-scheduler", Execution.CpuSchedulerTests.All),
        new("arena", Memory.ArenaTests.All.Concat(Memory.LeaseArenaTests.All).ToArray()),
        new("scalar-kernels", Kernels.ScalarKernelTests.All.Concat(Kernels.ScalarBoundaryTests.All).ToArray()),
        new("transformer-kernels", Kernels.TransformerKernelTests.All),
        new("ocr-kernels", Kernels.OcrKernelTests.All),
        new("tensor-transforms", Kernels.TensorTransformTests.All),
        new("image-conversion", Models.ImageConversionTests.All),
        new("image-preprocessing", Models.ImagePreprocessingTests.All),
        new("image-decode", Models.ImageDecodeTests.All),
        new("ocr-input", Models.OcrInputTests.All),
        new("jev-parity", Models.JevParityTests.All.Concat(Models.JevMathBoundaryTests.All).ToArray()),
        new("jev-session", Models.JevSequenceTests.All.Concat(Models.JevCancellationTests.All).ToArray()),
        new("fixture-manifest", FixtureManifestTests.All),
        new("gguf", Formats.GgufReaderTests.All),
        new("safetensors", Formats.SafetensorsTests.All.Concat(Formats.SafetensorsAdapterTests.All).ToArray()),
        new("capability", Formats.CapabilityTests.All),
        new("memory", Memory.BudgetTests.All.Concat(Memory.LifetimeTests.All).ToArray()),
        // Keep the pre-existing allocation probes before the new shared dictionary's cold initialization.
        new("bm25", BM25.Bm25Tests.All.Concat(BM25.Bm25DictionaryTests.All).Concat(BM25.Bm25MultilingualTests.All).ToArray()),
    ];
}





