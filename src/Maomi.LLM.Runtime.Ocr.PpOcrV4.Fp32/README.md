# Maomi.LLM.Runtime.Ocr.PpOcrV4.Fp32

Install `Maomi.LLM.Runtime.Ocr.PpOcrV4.Fp32` to recognize text lines with the frozen `maomi.ppocrv4.rec.f32.v1` GGUF. This package depends on `Maomi.LLM.Runtime.Ocr.PaddleCtc`, which brings in the runtime and OCR image contracts. It does not require the original v4 package or a native inference framework.

## Read a line

```csharp
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32;

using var reader = PpOcrV4Fp32Runtime.Load("rec-f32.gguf");
// One 236 × 64 Gray8 line, with three padding bytes per row.
var pixels = File.ReadAllBytes("line-0.gray8");
var line = new ImageView(pixels, 236, 64, 239, ImagePixelFormat.Gray8);
var result = reader.Run(in line);
Console.WriteLine($"{result.Text}  {result.MeanConfidence:P2}");
```

Keep the pixels stable until `Run` returns. A reader handles one line at a time and can be reused. Input can be Gray8 or RGB24. The source line must fit within 320 pixels when scaled to a height of 48. Crop or resize wider lines explicitly.

## Share one loaded model

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32;

var loader = new ModelLoader(new()
{
    MaxControlledBytes = 128L << 20,
    MaxCpuConcurrency = 2,
    MaxSessions = 2,
    CpuKernels = new() { AllowFp32Accumulation = true }
}, adapters: new(PpOcrV4Fp32Runtime.Adapter));
using var scheduler = loader.CpuScheduler;
using var model = loader.Load("rec-f32.gguf");
using var first = PpOcrV4Fp32Runtime.Module.CreateRecognitionSession(model);
using var second = PpOcrV4Fp32Runtime.Module.CreateRecognitionSession(model);
```

Each reader has its own workspace. The two readers can run concurrently and share packed weights. For queued inference use `PpOcrV4Fp32Runtime.Module.CreateSession(runtime, model)` and supply a snapshot from `Module.CopyImage`. Both v4 adapters register the same GGUF architecture, so choose one per loader.

## Read all class probabilities

Use a tensor session for beam search or custom decoding. With the loader above, create this session in place of one of the two readers. Import `Maomi.LLM.Runtime.Models.Ocr.PaddleCtc` to prepare the line image.

```csharp
using var network = PpOcrV4Fp32Runtime.CreateProbabilitySession(model);
var input = new float[3 * 48 * 320];
var scratch = new byte[input.Length];
var probabilities = new float[40 * 6625];

PaddleCtcPreprocessor.Prepare48x320(in line, scratch, input);
network.Run(input, probabilities);
float firstBlank = probabilities[0];
float lastSpace = probabilities[39 * 6625 + 6624];
```

The input is one normalized BGR tensor in NCHW order. Each of the 40 rows contains all 6,625 FP32 probabilities in dictionary order, including blank at index zero. Reuse distinct input and output buffers. The output holds intermediate logits during execution, so read it only after a successful return.

Each probability session uses one session slot, the shared CPU scheduler and its own graph workspace. On .NET 9 and later with FP32 FMA enabled, the session reuses 52,992 bytes of this workspace to store the first 6,624 double-precision exponentials for one row. The final class preserves the original scalar rounding. On .NET 8 the packed classifier calls the runtime softmax. Strict accumulation or unavailable AVX2/FMA selects the complete original graph. The image reader keeps its separate Top1 path and can round winning scores differently.

## Precision and dispatch

`Load` and `Module.Load` enable FP32 accumulation, matching the policy of `PpOcrV4Runtime.LoadFp32` in the original package. A custom loader retains its own CPU policy. On AVX2/FMA the v4 plan packs channels-last convolutions, compacts bit-identical adjacent pixels on eligible pointwise layers, and preserves the seven operations of the affine hard-swish. The squeeze projections use panels of 16 outputs and retain double-precision accumulation in input order. CPUs without the required instructions use the existing fallback. Scores can differ from the original strict `PpOcrV4Runtime.Load`.

The plan, tensor mapping, source hash, individual weights, integer constants and 6,625-entry CTC dictionary are checked during loading. The model file is supplied separately. Preserve the licenses and attribution under `notices/` and `THIRD-PARTY-NOTICES/` when redistributing.

## Fixed FP32 plan

On the pinned v4 graph, convolutions 9 and 57 target the final activation slot when its source is disjoint and dead after the convolution. The convolution output and its seven-operation activation would otherwise partially overlap. This path preserves the original order of operations and expands identical pixels only after activation.

The 5 × 5 depthwise layers process eight horizontal pixels together, skipping invalid taps at the border. The final 3 × 2 pool converts NHWC to 480 × 40 with ordered FP64 sums. The two 1 × 3 sequence convolutions preserve their original edge masks. The CTC classifier projects all 40 steps through each 24-column panel, with 6,624 FP32 columns and a final column accumulated in double precision. This reuses the model's existing graph workspace and replaces the old projection weights. The plan reserves 14 KiB per loaded model for descriptors, including 4 KiB for the compact prefix and 2 KiB for pointwise dispatch.

At node 197 the second squeeze gate often zeros whole input channels. The plan scans the actual FP32 bits of every retained pixel. It skips a channel only if all values are positive or negative zero. Each six-pixel tile shares the same ascending channel indices and a 16-output panel of finite weights. Any negative-zero result is recomputed in the original dense order when channels were skipped. Input selection uses two 480-element integer spans on the caller thread's stack. The plan replaces the original packed matrix and does not cache any image-dependent state.

After the stem, the dedicated plan checks the bit pattern of all 16 channels in each of the 24 rows. If a common repeated suffix exists, nodes 1–160 run with narrower feature maps in the existing workspace. Every depthwise layer retains the pixels needed by the next window and respects the stride phase. The full width is restored before the next reduction. Traces, short execution prefixes and lines without a long repeated suffix retain the original per-layer path.

To use this implementation choose `PpOcrV4Fp32Runtime.Load` or the adapter above. Existing applications using the original v4 package retain their original execution plan.
