using Maomi.LLM.Runtime.Tests;
internal static class CoreSuiteRegistry
{
    internal static IReadOnlyList<TestSuite> All { get; } =
    [
        new("harness", HarnessTests.All),
        new("dispatch", Maomi.LLM.Runtime.Tests.Execution.DispatchTests.Core),
        new("cpu-scheduler", Maomi.LLM.Runtime.Tests.Execution.CpuSchedulerTests.Core),
        new("arena", Maomi.LLM.Runtime.Tests.Memory.ArenaTests.All),
        new("scalar-kernels", Maomi.LLM.Runtime.Tests.Kernels.ScalarKernelTests.All.Concat(Maomi.LLM.Runtime.Tests.Kernels.ScalarBoundaryTests.All).ToArray()),
        new("transformer-kernels", Maomi.LLM.Runtime.Tests.Kernels.TransformerKernelTests.All),
        new("tensor-transforms", Maomi.LLM.Runtime.Tests.Kernels.TensorTransformTests.All),
        new("fixture-manifest", FixtureManifestTests.All),
        new("gguf", Maomi.LLM.Runtime.Tests.Formats.GgufReaderTests.All),
        new("safetensors", Maomi.LLM.Runtime.Tests.Formats.SafetensorsTests.All.Concat(Maomi.LLM.Runtime.Tests.Formats.SafetensorsAdapterTests.All).ToArray()),
        new("memory", Maomi.LLM.Runtime.Tests.Memory.BudgetTests.Core),
        new("kv-cache", KvCacheTests.All),
        new("inference-runtime", InferenceRuntimeTests.All),
        new("community-primitives", CommunityPrimitiveTests.All.Concat(ModelIntegrityTests.All).ToArray()),
        new("core-only", CoreProtocolTests.All),
    ];
}
