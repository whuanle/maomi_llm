using System.Text.Json.Nodes;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Translation.Plamo;
static partial class Suite
{
    private static void Admission(string model, long controlledBytes)
    {
        // One byte refuses the parser before opening even a missing path.
        var tiny = Loader(capacity: 1);
        Check.ThrowsEngine(EngineError.BudgetExceeded, () => tiny.Load("Z:/missing-plamo/model.safetensors"), "parse admission before I/O");
        Check.Equal(0L, tiny.Budget.ReservedBytes, "parse rollback");
        // The default parser reservation is larger than this; calculate a sufficient allowance
        // using a normal loader, then refuse the resident conversion after successful validation.
        var normal = Loader();
        long validation = Math.Max(normal.ParseReservationBytes, normal.SafetensorsParseReservationBytes) + PlamoTranslationRuntime.Adapter.ValidationAllowanceBytes + 1024 * 1024;
        var refused = Loader(capacity: validation);
        Check.ThrowsEngine(EngineError.BudgetExceeded, () => refused.Load(model), "resident admission after validation");
        Check.Equal(0L, refused.Budget.ReservedBytes, "resident refusal rollback");
        Check.Equal(0, refused.Budget.ActiveSessions, "resident refusal sessions");
        var observer = new ObservingAdapter();
        ModelLoader Observed(long bytes) => new(new EngineOptions
        {
            MaxControlledBytes = bytes,
            // Make the initial generic GGUF guard smaller than the safetensors phases,
            // so these controls distinguish parser and adapter validation admission.
            GgufReadLimits = new() { MaxMetadataBytes = 1024, MaxTensorCount = 0 }
        }, adapters: new ModelAdapterRegistry(observer));
        var parserRefused = Observed(normal.SafetensorsParseReservationBytes - 1);
        Check.ThrowsEngine(EngineError.BudgetExceeded, () => parserRefused.Load(model), "safetensors parser admission");
        Check.Equal(0, observer.Validations, "no validation before parser admission");
        Check.Equal(0L, parserRefused.Budget.ReservedBytes, "safetensors parser rollback");
        var validationRefused = Observed(normal.SafetensorsParseReservationBytes + observer.ValidationAllowanceBytes - 1);
        Check.ThrowsEngine(EngineError.BudgetExceeded, () => validationRefused.Load(model), "adapter validation admission");
        Check.Equal(0, observer.Validations, "no callback before validation allowance");
        Check.Equal(0, observer.Builds, "no constants before validation allowance");
        Check.Equal(0L, validationRefused.Budget.ReservedBytes, "validation allowance rollback");
        var residentRefused = Observed(validation);
        Check.ThrowsEngine(EngineError.BudgetExceeded, () => residentRefused.Load(model), "observed resident admission");
        Check.Equal(1, observer.Validations, "validation before resident conversion");
        Check.Equal(0, observer.Builds, "no constant parsing before resident admission");
        Check.Equal(0L, residentRefused.Budget.ReservedBytes, "observed resident rollback");
        var missingConstants = Observed(controlledBytes - checked((long)PlamoProfile.ConstantAllowance));
        Check.ThrowsEngine(EngineError.BudgetExceeded,()=>missingConstants.Load(model),"weights and metadata fit but declared model constants do not");
        Check.Equal(0,observer.Builds,"no actual constants construction before full constant allowance admission");
        Check.Equal(0L,missingConstants.Budget.ReservedBytes,"constant allowance refusal zero ledger");
        var builderFault = Observed(5L * 1024 * 1024 * 1024);
        observer.BeforeBuild = static () => throw new InvalidOperationException("Injected admitted builder failure");
        Check.Throws<InvalidOperationException>(() => builderFault.Load(model), "admitted builder fault");
        Check.Equal(1, observer.Builds, "builder entered only after admission");
        Check.Equal(0L, builderFault.Budget.ReservedBytes, "builder fault rollback");
        using var canceled = new CancellationTokenSource(); canceled.Cancel();
        Check.Throws<OperationCanceledException>(() => normal.Load(model, canceled.Token), "load cancellation");
        Check.Equal(0L, normal.Budget.ReservedBytes, "cancellation rollback");
        using var duringBuild = new CancellationTokenSource();
        observer.BeforeBuild = duringBuild.Cancel;
        Check.Throws<OperationCanceledException>(() => builderFault.Load(model, duringBuild.Token), "admitted constant construction cancellation");
        Check.Equal(0L, builderFault.Budget.ReservedBytes, "admitted constant cancellation rollback");
        Check.Equal(0, builderFault.Budget.ActiveSessions, "admitted constant cancellation sessions");
        observer.BeforeBuild = null;
        using (var recovered = builderFault.Load(model))
        {
            using var recoveredLease = recovered.AcquireSessionLease(observer);
            recoveredLease.WithConstants(static (constants,_)=>Check.Equal("Hello",constants.Tokenizer.Decode(constants.Tokenizer.Encode("Hello")),"actual builder recovery"),0);
        }
        Check.Equal(0L,builderFault.Budget.ReservedBytes,"same loader recovery final zero");
        Check.Equal(0,builderFault.Budget.ActiveSessions,"same loader recovery zero sessions");
        Console.WriteLine("PASS observed parser/validation/resident/constant phases, refusals, builder fault/cancellation rollback and zero ledgers");
    }

    private static void Schemas(string export, string evidence)
    {
        using var fixture = new SparseFixture(export, evidence);
        var loader = Loader();
        fixture.Write();
        File.Move(Path.Combine(fixture.Root,"config.json"),Path.Combine(fixture.Root,"missing-config.saved.json"));
        Check.True(loader.Inspect(fixture.ModelPath).ValidatedProfile is null,"embedded partial v1 codec metadata cannot replace missing companion");
        File.Move(Path.Combine(fixture.Root,"missing-config.saved.json"),Path.Combine(fixture.Root,"config.json"));
        var valid = loader.Inspect(fixture.ModelPath);
        Check.True(valid.ValidatedProfile is PlamoProfile, "valid synthetic BF16 directory with authentic auxiliary bytes");
        var tensorNames = fixture.Header.Select(x => x.Key).Where(x => x != "__metadata__").ToArray();
        string neural = "model.layers.layers.0.mixer.qkv_proj.weight";
        void Reject(string label, Action<JsonObject> mutation)
        {
            fixture.Write(mutation);
            var result = loader.Inspect(fixture.ModelPath);
            Check.True(result.ValidatedProfile is null && result.Capability.Issues.Count > 0, "reject " + label);
            Check.Equal(0L, loader.Budget.ReservedBytes, label + " rollback");
        }
        Reject("missing neural tensor", h => h.Remove(neural));
        Reject("extra tensor", h => h["unexpected.weight"] = h[neural]!.DeepClone());
        Reject("BF16 changed to F16", h => h[neural]!["dtype"] = "F16");
        Reject("BF16 changed to F32", h => h[neural]!["dtype"] = "F32");
        Reject("equal-element reversed shape", h => h["model.layers.layers.0.mlp.gate_up_proj.weight"]!["shape"] = new JsonArray(1536, 12288));
        Reject("tensor renamed", h => { h["model.layers.layers.0.self_attn.q_proj.changed"] = h[neural]!.DeepClone(); h.Remove(neural); });
        Reject("bad auxiliary dtype", h => h["maomi.rope.local.cos"]!["dtype"] = "I32");
        Reject("bad auxiliary shape", h => h["maomi.rope.local.cos"]!["shape"] = new JsonArray(128, 672));
        fixture.Write(duplicateName: neural);
        Check.True(loader.Inspect(fixture.ModelPath).ValidatedProfile is null, "duplicate tensor name");
        fixture.Write();
        foreach (var auxiliary in PlamoProfile.Auxiliary)
        {
            fixture.FlipAuxiliary(auxiliary.Name);
            var result = loader.Inspect(fixture.ModelPath);
            Check.True(result.ValidatedProfile is null, "auxiliary SHA mismatch " + auxiliary.Name);
            Check.Equal(0L, loader.Budget.ReservedBytes, "aux digest rollback");
            fixture.FlipAuxiliary(auxiliary.Name);
        }
        fixture.Write();
        File.AppendAllText(Path.Combine(fixture.Root, "export-manifest.json"), " ");
        Check.True(loader.Inspect(fixture.ModelPath).ValidatedProfile is null, "manifest digest mismatch");
        File.Copy(Path.Combine(export, "export-manifest.json"), Path.Combine(fixture.Root, "export-manifest.json"), true);
        for (int auxiliary = 0; auxiliary < PlamoProfile.Auxiliary.Length; auxiliary++)
        {
            var spec = PlamoProfile.Auxiliary[auxiliary];
            byte[] data = fixture.AuxiliaryCopy(spec.Name);
            PlamoConstants.VerifyMappedAuxiliary(data, auxiliary, default);
            // Core's Windows sharing lock excludes writable mappings during load.
            // Exercise the production mapped-span verifier directly with authentic
            // payloads and deterministic corruptions, without bypassing that lock.
            data[0] ^= 1;
            int slot = auxiliary;
            Check.ThrowsEngine(EngineError.InvalidModelSchema, () => PlamoConstants.VerifyMappedAuxiliary(data, slot, default), "mapped-span verifier corruption " + spec.Name);
            Check.ThrowsEngine(EngineError.InvalidModelSchema, () => PlamoConstants.VerifyMappedAuxiliary(data.AsSpan(1), slot, default), "mapped-span verifier truncated " + spec.Name);
        }
        fixture.Write();
        // Exact original file is never altered. A synthetic zero-neural fixture cannot pass
        // explicit full-file integrity, even though its structural directory is valid.
        Check.Throws<EngineException>(() => Loader(PlamoProfile.ModelDigest).Load(fixture.ModelPath), "full-file integrity negative control");
        Console.WriteLine("PASS valid schema plus missing/extra/duplicate/name/dtype/shape, all eleven validation+mapped-build aux digests, manifest and full-file integrity negatives");
    }

}


