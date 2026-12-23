# Maomi.LLM.Runtime.Decision.WattFlash

`WattFlashRuntime.Load` and `CreateEngineOptions()` default to `Math.Min(4, Environment.ProcessorCount)` CPU permits per scheduler. Use `WattFlashRuntime.CreateEngineOptions() with { MaxCpuConcurrency = 1 }` with a model loader for serial execution. The session factories borrow spare permits for large projections. A standalone `WattFlashProgram(kernels)` stays serial. On Windows 11 hybrid CPUs the model temporarily prefers performance cores during synchronous compute when the process has unrestricted affinity and the host has no selected CPU sets.

Closed pure C# CPU decision module for `zaitlabs/watt-flash-0.1`, revision `d49a3a880b0201b325f2d2299d4c36ffc8735477`: 22-layer, 384-wide ModernBERT/mmBERT with alternating global/local attention, split-half RoPE, gated GELU MLP and learned marker scorer. It does not generate text.

Production loads `models/watt-flash-0.1/watt-flash-0.1-maomi-f32.gguf`, an independently verified exact F32 expansion of original BF16 tensors with unchanged tokenizer bytes and exported F32 RoPE constants. No trained tensor is omitted. Original upstream files remain intact. Python/Torch are independent development references, not production dependencies or inference backends.

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Decision;
using Maomi.LLM.Runtime.Models.Decision.WattFlash;

var loader = new ModelLoader(WattFlashRuntime.CreateEngineOptions(),
    adapters: new ModelAdapterRegistry(WattFlashRuntime.Adapter));
using var cpu = loader.CpuScheduler;
using var model = loader.Load(@"models\watt-flash-0.1\watt-flash-0.1-maomi-f32.gguf");
await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 2, MaxSessions = 4 });
await using var session = model.CreateWattFlashInferenceSession(runtime);
var request = new DecisionRequest("Hello. I was billed twice.", new[] {
    DecisionQuestion.Choose("route", "Classify the request.", new[] {
        new DecisionOption("billing", "Payments and refunds"), new DecisionOption("technical", "Errors and outages") }),
    DecisionQuestion.Noul("refund", "Does the customer request a refund?") });
var completed = await session.Submit(DecisionWork.Run(request)).Completion;
```

Synchronous `CreateWattFlashSession()` uses the same program. A request is packed once: state segment0 is shared, every question has an independent segment and reset position IDs. State sees only state; questions see state and their own segment. Local layers use distance<=64 in position IDs, every third layer is global. User literal `<mask>` text is replaced with a space; only owned option markers are scored. The published question-type/option-count temperatures are applied exactly.

The model accepts up to 8192 packed tokens, 32768 UTF-8 bytes of state and a 256 KiB retained request. Limits are 8 questions, 26 choice options and 10 levels. Clipping to the first 256 instruction tokens and first 64 option tokens remains visible in `TruncatedFields`.

`CreateEngineOptions()` enables `CpuKernels.AllowFp32Accumulation` for Watt. On AVX2/FMA this uses FP32 for attention softmax and weighted values in three-row groups, MLP GELU and residual layer normalization. Scores can differ slightly from strict accumulation. To use the strict path, supply `WattFlashRuntime.CreateEngineOptions() with { CpuKernels = new() { AllowFp32Accumulation = false } }` to the loader. BF16 projection tiles decode 16 columns for 384-wide inputs and 8 for 1152-wide inputs, using up to 36 KiB of stack per active worker plus alignment.

AVX2/FMA projections split output columns and reuse decoded BF16 weights across token rows. The first half of the MLP projection applies GELU directly. For at least 16 tokens, AVX2 attention can process three head pairs in parallel using the retired QKV storage. With four available workers and at least 128 tokens, each worker handles one full head and half of another head's query rows. Both halves use all eligible keys and values. The serial kernel packs one head in the normalization buffer. Each question attends to its own segment and the state, with an inclusive radius of 64 in local layers. At 96 rows and above, residual addition and layer normalization can share 16-row blocks across available workers.

Workspace is declared from a conservative input bound and capped at 100,696,064 bytes. The MLP compacts its gated output into consumed input rows with a 4,608-byte stack buffer. When supplying a runtime for long requests, size `MaxWorkspaceBytes` from `new WattFlashProgram(model.Kernels).WorkspaceBytes` and allow 32 MiB of operation state. The synchronous facade already admits this size. The legacy ten-block estimate remains a safe upper bound. Tokenize uses zero workspace and at least 2 MiB of input-dependent state.

Source BF16/F32 `model.safetensors` is accepted directly with the original `backbone/config.json`, `watt_config.json` and `tokenizer/tokenizer.json`. `WattFlashRuntime.CreateEngineOptions` selects the nested config and validates source and companion hashes. The original F32 GGUF remains available.

No persistent KV/cache. Results are owned snapshots and cancellation is cooperative. Actual independent reference/JIT/AOT/package and resource results, including long input, are in docs/models/community-decision-integration-2026-12-09.md. Full graph execution remains incomplete.
