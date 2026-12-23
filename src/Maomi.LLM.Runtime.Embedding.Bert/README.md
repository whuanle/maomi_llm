# Maomi.LLM.Runtime.Embedding.Bert

This is the canonical NuGet package for BGE, E5 and GTE. Existing family namespaces and public type names remain unchanged inside this assembly.

For BGE, E5 and GTE, raise `EngineOptions.MaxCpuConcurrency` above one to let a single AVX2 request borrow spare CPU permits. `BertEmbeddingOptions.MaxProjectionThreads` caps the encoder including the caller (default 4, set 1 for serial execution). Projections split output columns, GELU splits rows and attention splits heads. Short inputs below eight tokens use one worker. From 16 queries, the encoder can pack its private keys in groups of four for SIMD attention even on one worker. The original weights and the final CLS-only path stay unchanged. See the same-weight CPU comparison（本地资料）.

For CLS pooling the final layer computes the first query against all keys and values. Registering a hidden-state observer restores all final-layer rows. Mean pooling always consumes the full sequence. See the native CPU measurements（本地资料）.

`BertWordPieceTokenizer.Create(definition, vocabularyBytes)` also works independently of the weights. Supply the UTF-8 bytes of the pinned vocab.txt and a trusted family definition. The tokenizer verifies the vocabulary hash and special IDs. Reuse the instance and pass at least 512 integers to `Encode`. Only the returned prefix of the buffer is valid. Dispose after the last use. Family-specific prefixes, padding and pooling remain in the corresponding family namespace inside this package.

Shared pure C# native BERT encoder implementation for the explicitly registered BGE/E5/GTE families. This package contains bounded WordPiece processing, dimension-driven absolute-position BERT math, F32/F16 source weight access, CLS/mean pooling and Core task/session facades. It registers no models by default and does not execute remote Python, ONNX, GPU kernels or model-supplied code.

Models require exact compiled config/tokenizer/vocabulary identities and checked native tensor names/shapes/dtypes. Full weight SHA256 is verified by acquisition and validation tooling; the production loader does not hash all learned weights on every Load. Core retains all weight leases, CPU permits, task/input/state accounting and worker scratch. No legacy ModelSession is created, and there is no KV cache. Numeric operations still form one cooperative step; this is not the future generic graph executor.

`BertEmbeddingOptions.Role` selects explicit family input semantics (Raw/Query/Passage); Raw preserves the caller's text. Families define instruction strings and pooling. All results are caller-owned immutable `EmbeddingResult` snapshots. Native F16 weights decode to F32 for computation, including layer norm and bias; this is not native FP16 GEMM.

The Core registry accepts one adapter per source `model_type`. To host several BERT families concurrently, create one ModelLoader per family using the same MemoryBudget and CPU options, then share one InferenceRuntime across their loaded models. No model-specific branch has been added to Core. See the small embedding validation report for qualified profiles and measured limitations.
