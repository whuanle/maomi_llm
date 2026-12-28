# Maomi.LLM.Runtime.Embedding.Encoders

This is the canonical NuGet package for Granite, MPNet, Multilingual E5, Multilingual MiniLM and Nomic. Existing family namespaces and public type names remain unchanged inside this assembly.

The default AVX2 path borrows spare CPU permits from the model scheduler for large projections and attention. Set `EngineOptions.MaxCpuConcurrency` to size the shared budget. Up to four permits can cooperate on one request. Granite expands four mapped BF16 rows at a time. Its last layer evaluates only the CLS query when no hidden-state observer is present. MPNet uses a table of signed distance biases. Both Unigram tokenizers use direct root and metaspace lookups.

To trade cold-start time and memory for warm throughput, load the same adapter through `ModelLoader` with `CpuKernels = new() { AllowFp32Accumulation = true }`. AVX2 with FMA enables FP32 projection panels, vectorized GELU, residual addition and layer normalization. Global attention uses packed keys and values from 8 tokens. MPNet adds its distance bias after scaling each score and masks the last partial key tile before softmax. Granite uses full attention for local layers with 8–65 tokens and a packed ±64 window above 65. Its final CLS-only query stays on the single-row path. The result can differ in the last digits. Unsupported CPUs and disabled FMA use the original accumulation policy. No text or vector is cached.

| Model | Additional FP32 panel payload per loaded model |
| --- | ---: |
| Multilingual MiniLM, Multilingual E5 | 81 MiB each |
| Granite | 108 MiB |
| MPNet | 324 MiB |
| Nomic | 369 MiB |

The panels fit within the existing 384 MiB constant allowance of these frozen profiles. They are created lazily under a live tensor lease, shared by all sessions on the same model, and released with the constants. This includes the down projections of MPNet and Nomic. MPNet also shares a 12 × 767 FP32 bias table (36,816 bytes of data). Nomic packs the first five gate matrices (45 MiB) and reads the remaining seven from the mapping. Granite and Nomic each keep 128 KiB of rotary coefficients per model, shared across sessions.

Shared series-side native encoder math and bounded tokenization for explicitly registered checkpoints. Core owns CPU admission, task IDs, cancellation, sessions, model leases and scratch cleanup. This package is not a general computation graph executor.

Supports the frozen profiles exported for MultilingualMiniLM, MpNet, MultilingualE5, Nomic and Granite. No ONNX/Python/remote model code runs in production. Learned weights remain mapped. Serial BF16 tiles use the declared workspace and a parallel worker uses a private tile of at most 24 KiB.

Tokenizer constants and construction are conservatively admitted (384 MiB); each operation declares 32 MiB of bounded temporary state in addition to its numerical workspace. Hosts must size `EngineOptions.MaxControlledBytes` accordingly. These upper bounds are controlled-resource accounting, not measured resident-memory claims.
