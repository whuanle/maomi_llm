# Maomi.LLM.Runtime.Ocr.PpOcrV6.Tiny.Det.Fp32

This package runs the pinned 640 × 640 PP-OCRv6 Tiny FP32 detection network. Its only direct dependency is Maomi.LLM.Runtime.Onnx. Supply the original ONNX file separately. The model image is verified before it is compiled.

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6.Tiny.Det.Fp32;

var loader = new ModelLoader(new()
{
    MaxControlledBytes = 512L << 20,
    MaxSessions = 4, MaxCpuConcurrency = 4,
    CpuKernels = new() { AllowFp32Accumulation = true }
});
using var scheduler = loader.CpuScheduler;
using var model = TinyDetectorFp32.Load(loader, "inference.onnx");
using var session = model.CreateSession();
var map = new float[640 * 640];
session.Run(input, map); // input is a normalized 3 × 640 × 640 float array
```

Input planes follow the model's BGR order. Resize proportionally so the larger side is 640. Normalize the channels with (pixel / 255 − mean) / standard deviation, using means 0.485, 0.456, 0.406 and standard deviations 0.229, 0.224, 0.225. Fill the remaining bottom or right region with normalized zeros. Each output element is the full Sigmoid probability for the corresponding pixel.

For automatic image preparation, boxes and reading order use `PpOcrV6Runtime.LoadDetector` from Maomi.LLM.Runtime.Ocr.PpOcrV6. That entry selects this network for Tiny at side 640. For concurrent pages use `PpOcrV6Runtime.LoadTinyDetectorSessions(loader, path, count)`. Dispose each detector after use. Call DetectSingleThread when scheduling one worker per page.

## CPU and memory

AVX2 and FMA with enabled FP32 accumulation select the specialized convolutions. Other policies use the original ONNX executor. The specialized plan adds a 1.5 MiB reservation per loaded model. Sessions share its immutable packed weights, with independent activation buffers. Use one session per concurrent caller. Model disposal prevents new sessions and retains live session leases until their disposal.

The verified file is 1,780,590 bytes with SHA-256 `193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8`. Other exports and formats need separate validation.

For the verified 640-pixel detector, the 3×3 head uses 33.5 KiB of
temporary buffers on each worker's stack. Each stripe starts with fresh
partial sums. The 8× and 4× nearest-neighbor planes have just three
horizontal neighborhoods per cell (left, interior and right). The kernel
expands the 8× sums to 120 positions and the 4× sums to 160, reusing
identical vertical neighborhoods only within the stripe. The final 32
channels run at full width, with zero padding at the image edges. This
keeps the original bias and FMA order and applies ReLU only at the end.
The five spatial means sum
separate channels in parallel, with double accumulation in pixel order.

Ten gated projections add the residual from the input tile after the last
FMA. The short final tile loads all four residual channels in each group
before reusing those slots for the output. Four GlobalAveragePool nodes
preserve FP32 accumulation in pixel order across eight independent planes.

On this graph the per-layer worker limit is the shared CPU capacity
divided by the number of active images, rounded up and capped at four.
Idle sessions do not reduce parallelism. The loader's scheduler still
controls admission and may grant fewer workers. Prefer one shared model
and separate sessions for concurrent calls. The two 5×5 depthwise layers
process 80 pixels per block, retaining their original accumulation order.
