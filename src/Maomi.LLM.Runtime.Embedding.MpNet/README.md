# Maomi.LLM.Runtime.Embedding.MpNet

Native safetensors C# CPU support for [sentence-transformers/all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/tree/e8c3b32edf5434bc2275fc9bab85f82640a19130).
Frozen config, tokenizer and tensor schema; Core owns model/session/task admission, cancellation and scratch cleanup. No external inference backend or persistent KV.

Register `MpNetEmbeddingRuntime.Adapter` with `ModelAdapterRegistry`; load the model directory with `ModelLoader`.
Use `runtime.CreateMpNetEmbeddingSession(model)` and `session.Submit(text).Completion`, or the synchronous `model.CreateMpNetEmbeddingSession()` facade.
Result vectors are caller-owned snapshots, normalized to unit length. `EncoderOptions.Role` renders source retrieval prefixes for E5/Nomic; Raw adds no prefix.

Qualified token bound: 384 including wrappers; truncation is reported or rejected with `RejectTruncation`. Input limit is 65536 UTF8 bytes. Source context can be larger than this bound.
See `docs/benchmarks/popular-community-embeddings-2026-12-09.md` in the source workspace for actual qualification and limits.
