using Maomi.Runtime.Tests;
internal static class CoreSuiteRegistry
{
    internal static IReadOnlyList<TestSuite> All { get; } =
    [
        new("harness", HarnessTests.All),
        new("dispatch", Maomi.Runtime.Tests.Execution.DispatchTests.Core),
        new("cpu-scheduler", Maomi.Runtime.Tests.Execution.CpuSchedulerTests.Core),
        new("arena", Maomi.Runtime.Tests.Memory.ArenaTests.All),
        new("scalar-kernels", Maomi.Runtime.Tests.Kernels.ScalarKernelTests.All.Concat(Maomi.Runtime.Tests.Kernels.ScalarBoundaryTests.All).ToArray()),
        new("transformer-kernels", Maomi.Runtime.Tests.Kernels.TransformerKernelTests.All),
        new("tensor-transforms", Maomi.Runtime.Tests.Kernels.TensorTransformTests.All),
        new("fixture-manifest", FixtureManifestTests.All),
        new("gguf", Maomi.Runtime.Tests.Formats.GgufReaderTests.All),
        new("safetensors", Maomi.Runtime.Tests.Formats.SafetensorsTests.All.Concat(Maomi.Runtime.Tests.Formats.SafetensorsAdapterTests.All).ToArray()),
        new("memory", Maomi.Runtime.Tests.Memory.BudgetTests.Core),
        new("kv-cache", KvCacheTests.All),
        new("inference-runtime", InferenceRuntimeTests.All),
        new("community-primitives", CommunityPrimitiveTests.All),
        new("core-only", CoreProtocolTests.All),
    ];
}
