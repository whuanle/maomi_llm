using Maomi.LLM.Runtime.Models.Translation.Marian;
using Maomi.LLM.Runtime.Tests.Formats;

namespace Maomi.LLM.Runtime.Tests.Models;

internal static class TranslationTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("wrong-model-and-options-do-not-admit-translation-session", WrongModel),
        new("unsupported-precision-and-incomplete-marian-rejected", InvalidProfile),
        new("bf16-translation-projection-parity-and-guards", Bf16TranslationTests.Project),
        new("indextranslate-state-products-and-strides", Bf16TranslationTests.State),
        new("marian-f32-tiles", MarianF32Tests.Run),
        new("marian-parallel-projection-stride-tail-and-cancellation", MarianParallelTests.Run),
        new("marian-batched-vocabulary-isolation-replay-ties-and-padding", MarianParallelTests.Vocabulary),
        new("marian-filtered-vocabulary-probe-ties-and-padding", MarianParallelTests.FilteredVocabulary),
        new("centered-vocabulary-signed-codes-and-range-fallback", MarianParallelTests.CenteredVocabulary),
        new("mapped-projections-exact-rows-formats-and-reductions", MappedLinearTests.Parity),
        new("mapped-projections-all-finite-half-values", MappedLinearTests.HalfValues),
        new("mapped-projections-cancellation-guards-and-no-heap", MappedLinearTests.Guards)
    ];
    private static void WrongModel(TestContext context)
    {
        var loader = ModuleComposition.CreateLoader();
        using (var model = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf")))
        {
            long bytes = loader.Budget.ReservedBytes;
            AssertEx.Equal(0, new MarianTranslationSessionOptions().RetainedKvBlocks);
            AssertEx.Throws<ArgumentOutOfRangeException>(() => model.CreateMarianTranslationSession(new() { MaxProjectionThreads = 0 }));
            AssertEx.Throws<ArgumentOutOfRangeException>(() => model.CreateMarianTranslationSession(new() { RetainedKvBlocks = -1 }));
            foreach (int max in new[] { 0, 161 }) AssertEx.Throws<ArgumentOutOfRangeException>(() => model.CreateMarianTranslationSession(new() { MaxNewTokens = max }));
            AssertEx.ThrowsWithCode<EngineException, EngineError>(() => model.CreateMarianTranslationSession(), e => e.Code, EngineError.UnsupportedProfile);
            AssertEx.ThrowsWithCode<EngineException, EngineError>(() => new MarianTranslationProgram(model), e => e.Code, EngineError.UnsupportedProfile);
            AssertEx.Equal(0, loader.Budget.ActiveSessions); AssertEx.Equal(bytes, loader.Budget.ReservedBytes);
        }
        AssertEx.Equal(0L, loader.Budget.ReservedBytes); loader.CpuScheduler.Dispose();
    }
    private static void InvalidProfile(TestContext context)
    {
        using var temp = context.CreateTemporaryDirectory(); string path = Path.Combine(temp.DirectoryPath, "invalid.gguf");
        foreach (string precision in new[] { "Q4_0", "F16", "Q8_0" })
        {
            JevTestBytes wire = new();
            wire.Set(JevTestBytes.Text("general.architecture", "maomimarian")); wire.Set(JevTestBytes.Text("maomi.profile", "maomi-marian"));
            wire.Set(JevTestBytes.Number("maomi.marian.profile_version", 1)); wire.Set(JevTestBytes.Text("maomi.marian.precision", precision));
            File.WriteAllBytes(path, wire.Build().Bytes);
            var loader = ModuleComposition.CreateLoader();
            var expected = precision == "Q4_0" ? EngineError.UnsupportedProfile : EngineError.InvalidModelSchema;
            AssertEx.ThrowsWithCode<EngineException, EngineError>(() => loader.Load(path), e => e.Code, expected);
            AssertEx.Equal(0L, loader.Budget.ReservedBytes); AssertEx.Equal(0, loader.Budget.ActiveSessions); loader.CpuScheduler.Dispose();
        }
    }
}
