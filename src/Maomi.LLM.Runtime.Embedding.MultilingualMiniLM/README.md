# Maomi.LLM.Runtime.Embedding.MultilingualMiniLM

Native safetensors C# CPU support for [sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42).
Frozen config, tokenizer and tensor schema; Core owns model/session/task admission, cancellation and scratch cleanup. No external inference backend or persistent KV.

Register `MultilingualMiniLMEmbeddingRuntime.Adapter` with `ModelAdapterRegistry`; load the model directory with `ModelLoader`.
Use `runtime.CreateMultilingualMiniLMEmbeddingSession(model)` and `session.Submit(text).Completion`, or the synchronous `model.CreateMultilingualMiniLMEmbeddingSession()` facade.
Result vectors are caller-owned snapshots, normalized to unit length. `EncoderOptions.Role` renders source retrieval prefixes for E5/Nomic; Raw adds no prefix.

Qualified token bound: 128 including wrappers; truncation is reported or rejected with `RejectTruncation`. Input limit is 65536 UTF8 bytes. Source context can be larger than this bound.
See `docs/benchmarks/popular-community-embeddings-2026-12-09.md` in the source workspace for actual qualification and limits.
