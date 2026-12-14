# Maomi.Runtime.Decision.WattFlash

With `EngineOptions.MaxCpuConcurrency` above one, the session factories let AVX2 projections of at least nine rows borrow spare CPU permits. Up to four workers including the caller share the mapped weights and write separate token rows. Constructing `WattFlashProgram` directly from a kernel dispatch keeps the original serial policy. See the single-request and four-session results（本地资料）.

Closed pure C# CPU decision module for `zaitlabs/watt-flash-0.1`, revision `d49a3a880b0201b325f2d2299d4c36ffc8735477`: 22-layer, 384-wide ModernBERT/mmBERT with alternating global/local attention, split-half RoPE, gated GELU MLP and learned marker scorer. It does not generate text.

Production loads `G:/models/maomi-bench/watt-flash-0.1/watt-flash-0.1-maomi-f32.gguf`, an independently verified exact F32 expansion of original BF16 tensors with unchanged tokenizer bytes and exported F32 RoPE constants. No trained tensor is omitted. Original upstream files remain intact. Python/Torch are independent development references, not production dependencies or inference backends.

```csharp
using Maomi.Runtime;
using Maomi.Runtime.Extensibility;
using Maomi.Runtime.Models.Decision;
using Maomi.Runtime.Models.Decision.WattFlash;

var loader = new ModelLoader(WattFlashRuntime.CreateEngineOptions(),
    adapters: new ModelAdapterRegistry(WattFlashRuntime.Adapter));
using var cpu = loader.CpuScheduler;
using var model = loader.Load(@"G:\models\maomi-bench\watt-flash-0.1\watt-flash-0.1-maomi-f32.gguf");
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

For AVX2 inputs of at least 16 tokens, the module packs one head at a time into the normalized input buffer after QKV projection. It reuses the state rows across questions and limits each local query to the inclusive radius of 64. Small inputs, noncanonical layouts and scalar CPUs use Core `SegmentAttention`. Neither path retains an attention matrix across layers.

Workspace is declared from a conservative input bound and capped at 100,696,064 bytes. The MLP compacts its gated output into consumed input rows with a 4,608-byte stack buffer. When supplying a runtime for long requests, size `MaxWorkspaceBytes` from `new WattFlashProgram(model.Kernels).WorkspaceBytes` and allow 32 MiB of operation state. The synchronous facade already admits this size. The legacy ten-block estimate remains a safe upper bound. Tokenize uses zero workspace and at least 2 MiB of input-dependent state.

Source BF16/F32 `model.safetensors` is accepted directly with the original `backbone/config.json`, `watt_config.json` and `tokenizer/tokenizer.json`. `WattFlashRuntime.CreateEngineOptions` selects the nested config and validates source and companion hashes. The original F32 GGUF remains available.

No persistent KV/cache. Results are owned snapshots and cancellation is cooperative. Actual independent reference/JIT/AOT/package and resource results, including long input, are in docs/models/community-decision-integration-2026-12-09.md. Full graph execution remains incomplete.
