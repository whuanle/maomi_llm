# Maomi.LLM.Runtime.Embedding.Encoders

Granite expands four mapped BF16 rows at a time. Once both input projections finish, the gated feed-forward layer borrows the same buffer for GELU. See the native CPU measurements（本地资料）.

Shared series-side native encoder math and bounded tokenization for explicitly registered checkpoints. Core owns CPU admission, task IDs, cancellation, sessions, model leases and scratch cleanup. This package is not a general computation graph executor.

Supports the frozen profiles exported by MultilingualMiniLM, MpNet, MultilingualE5, Nomic and Granite packages. No ONNX/Python/remote model code runs in production. BF16 matrix tiles use declared Core scratch before F32 GEMM; learned weights remain mapped.

Tokenizer constants and construction are conservatively admitted (384 MiB); each operation declares 32 MiB of bounded temporary state in addition to its numerical workspace. Hosts must size `EngineOptions.MaxControlledBytes` accordingly. These upper bounds are controlled-resource accounting, not measured resident-memory claims.
