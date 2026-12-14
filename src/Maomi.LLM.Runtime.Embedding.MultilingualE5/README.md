# Maomi.LLM.Runtime.Embedding.MultilingualE5

Native safetensors C# CPU support for [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3).
Frozen config, tokenizer and tensor schema; Core owns model/session/task admission, cancellation and scratch cleanup. No external inference backend or persistent KV.

Register `MultilingualE5EmbeddingRuntime.Adapter` with `ModelAdapterRegistry`; load the model directory with `ModelLoader`.
Use `runtime.CreateMultilingualE5EmbeddingSession(model)` and `session.Submit(text).Completion`, or the synchronous `model.CreateMultilingualE5EmbeddingSession()` facade.
Result vectors are caller-owned snapshots, normalized to unit length. `EncoderOptions.Role` renders source retrieval prefixes for E5/Nomic; Raw adds no prefix.

Qualified token bound: 512 including wrappers; truncation is reported or rejected with `RejectTruncation`. Input limit is 65536 UTF8 bytes. Source context can be larger than this bound.
See `docs/benchmarks/popular-community-embeddings-2026-12-09.md` in the source workspace for actual qualification and limits.
