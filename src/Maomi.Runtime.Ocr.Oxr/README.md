# Maomi.Runtime.Ocr.Oxr

Experimental native CPU implementation of the exact SoMarkAI/OXR-1.0 checkpoint
revision `5dee44e7086f92eb48b21889cd2fb8c4b663b94e`. Stored BF16 weights are
expanded in bounded tiles for FP32 math. The OXR linear layer expands eight BF16
values at a time when AVX2 is selected, with a scalar path for tails and other CPUs.
With AVX2 and FMA, vision, visual embedding and prefill matrices use 3 × 4
tiles with the same FP32 reduction order as the selected CPU kernels. Larger
matrices can borrow idle CPU permits for disjoint groups of 24 activation rows,
up to six workers including the caller. A loader configured with
`MaxCpuConcurrency = 1` keeps all work on the calling worker. The single-row
decode path reads BF16 weights directly on supported CPUs. Unsupported matrix
shapes and CPU modes retain the standard dispatch path.
This is a document generation model;
its output has token IDs and termination reason, without CTC confidence or boxes.
The optional D-FINE layout/crop/reading-order pipeline is separate and unsupported.

Register `OxrRuntime.Adapter` explicitly in `ModelAdapterRegistry`, load the local
`model.safetensors` with its exact companions, then use `runtime.CreateOxrSession`.
The inference runtime must allow at least `OxrRuntime.WorkspaceBytes(options)` and
`OxrRuntime.OperationStateBytes(options)`. The shared model budget must also cover
the 3.07 GB mapped checkpoint, constants, active task scratch and Core KV blocks.
See the OXR migration report for actual measured results and commands.

```csharp
var limits = new OxrSessionOptions();
var loader = new ModelLoader(new() { MaxControlledBytes = 8L << 30 },
    adapters: new ModelAdapterRegistry(OxrRuntime.Adapter));
using var model = loader.Load(@"G:\models\maomi-bench\oxr-1.0\model.safetensors");
await using var runtime = model.CreateInferenceRuntime(new() {
    MaxWorkspaceBytes = OxrRuntime.WorkspaceBytes(limits),
    MaxOperationStateBytes = OxrRuntime.OperationStateBytes(limits)
});
await using var session = runtime.CreateOxrSession(model, limits);
// This synchronous helper copies only pixel rows before returning.
OxrRequest request = OxrRequest.CopyFrom(image, OxrTask.Text);
var result = await session.Submit(request).Completion;
session.ResetSession(); // required before another independent image
```

`ImageView` is borrowed only while `CopyFrom` executes. Source storage must remain
valid and unchanged until it returns. Thereafter mutation, disposal or returning
the source to a pool does not affect the private packed snapshot. `ReadOnlyMemory`
alone is not considered immutable. Snapshot construction is caller-owned; Core
charges every admitted task's retained snapshot until completion. Results own
independent text and token arrays; observer spans expire when each callback returns.

Core controls the session writer, task identity, CPU admission, cancellation,
deadline, scratch clearing, transactional KV and lease cleanup. This family controls
preprocessing, vision/visual-token math, causal generation and fixed task prompts.
Each generation token yields to Core. Only generated IDs/logits survive in declared
operation state; temporary image/network tensors remain within one scratch step.
No nested task submission or external inference process is used. Streaming deltas
are currently absent; the ordinary completion result contains the full content.

The six official task prompts are frozen from the independently verified tokenizer;
arbitrary chat prompts/checkpoints are unsupported. Formula/table/code/chemistry
share the native generation path; task-specific accuracy requires separate fixtures.
Default image bound is 262144 resized pixels, context 1024 tokens. Increasing bounds
increases declared resources. Local small fixture success does not establish general
document quality. The model license includes additional commercial conditions; retain
and review the exact bundled notices before deployment.
