# Maomi.LLM.Runtime.Embedding.Nomic

Native safetensors C# CPU support for [nomic-ai/nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5/tree/e9b6763023c676ca8431644204f50c2b100d9aab).
Frozen config, tokenizer and tensor schema; Core owns model/session/task admission, cancellation and scratch cleanup. No external inference backend or persistent KV.

Register `NomicEmbeddingRuntime.Adapter` with `ModelAdapterRegistry`; load the model directory with `ModelLoader`.
Use `runtime.CreateNomicEmbeddingSession(model)` and `session.Submit(text).Completion`, or the synchronous `model.CreateNomicEmbeddingSession()` facade.
Result vectors are caller-owned snapshots, normalized to unit length. `EncoderOptions.Role` renders source retrieval prefixes for E5/Nomic; Raw adds no prefix.

Qualified token bound: 512 including wrappers; truncation is reported or rejected with `RejectTruncation`. Input limit is 65536 UTF8 bytes. Source context can be larger than this bound.
See `docs/benchmarks/popular-community-embeddings-2026-12-09.md` in the source workspace for actual qualification and limits.
