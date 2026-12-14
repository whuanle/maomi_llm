# Maomi.LLM.Runtime.Embedding.Granite

Native safetensors C# CPU support for [ibm-granite/granite-embedding-small-english-r2](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2/tree/2ab6fa8ea2d674564defd37171ae19079b864b33).
Frozen config, tokenizer and tensor schema; Core owns model/session/task admission, cancellation and scratch cleanup. No external inference backend or persistent KV.

Register `GraniteEmbeddingRuntime.Adapter` with `ModelAdapterRegistry`; load the model directory with `ModelLoader`.
Use `runtime.CreateGraniteEmbeddingSession(model)` and `session.Submit(text).Completion`, or the synchronous `model.CreateGraniteEmbeddingSession()` facade.
Result vectors are caller-owned snapshots, normalized to unit length. `EncoderOptions.Role` renders source retrieval prefixes for E5/Nomic; Raw adds no prefix.

Qualified token bound: 512 including wrappers; truncation is reported or rejected with `RejectTruncation`. Input limit is 65536 UTF8 bytes. Source context can be larger than this bound.
See `docs/benchmarks/popular-community-embeddings-2026-12-09.md` in the source workspace for actual qualification and limits.
