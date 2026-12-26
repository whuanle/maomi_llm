using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using Maomi.LLM.Runtime.Inference;

if (args.Length == 0) throw new ArgumentException("Pass the original BF16 safetensors path and optionally GGUF paths.");
foreach (var file in args)
{
    var loader = new ModelLoader(new() { MaxCpuConcurrency = 4, MaxControlledBytes = 8L << 30 },
        adapters: new(IndexTranslateRuntime.Adapter));
    using var scheduler = loader.CpuScheduler;
    using (var model = loader.Load(file))
    {
        await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxOperationStateBytes = 105L << 20 });
        var options = new IndexTranslateTranslationSessionOptions { MaxNewTokens = 4 };
        await using var single = runtime.CreateIndexTranslateTranslationSession(model, options);
        await using var batch = runtime.CreateIndexTranslateTranslationBatchSession(model, options);
        IndexTranslateTranslationRequest request = new("Hello, world!");
        if (Path.GetExtension(file).Equals(".gguf", StringComparison.OrdinalIgnoreCase))
        {
            try
            {
                await using var unexpected = runtime.CreateIndexTranslateContinuousSession(model);
                throw new Exception("Continuous BF16 session accepted GGUF.");
            }
            catch (EngineException ex) when (ex.Code == EngineError.UnsupportedProfile) { }
        }
        var expected = (await single.Submit(request).Completion).Output ?? throw new Exception("No single result.");
        void Verify(IndexTranslateTranslationResult result)
        {
            if (!expected.TokenIds.SequenceEqual(result.TokenIds) || expected.Text != result.Text ||
                expected.ReachedTokenLimit != result.ReachedTokenLimit)
                throw new Exception("Different translation.");
        }
        var pair = (await batch.Submit([request, request]).Completion).Output;
        if (pair?.Count != 2) throw new Exception("Incomplete batch.");
        foreach (var row in pair) Verify(row);
        if (Path.GetExtension(file).Equals(".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            await using var session = runtime.CreateIndexTranslateContinuousSession(model, 2, options);
            IndexTranslateTranslationItem[] items = [new(request), new(request), new(request)];
            int cursor = 0;
            if (await session.DrainAsync(() => cursor < items.Length ? items[cursor++] : null) != items.Length)
                throw new Exception("Incomplete drain.");
            foreach (var item in items) Verify(await item.Completion);
        }
        Console.WriteLine($"{Environment.Version} {Path.GetFileName(file)} {string.Join(',', expected.GeneratedTokenIds)}");
    }
    if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0 || scheduler.ActiveCompute != 0)
        throw new Exception("Resource leak.");
}
