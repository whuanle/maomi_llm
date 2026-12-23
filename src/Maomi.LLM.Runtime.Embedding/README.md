# Maomi.LLM.Runtime.Embedding

BCL-only contracts with no Core or model dependency. Namespace: `Maomi.LLM.Runtime.Models.Embedding`.

Migration and API contract（本地资料）.

`IEmbeddingSession` exposes synchronous `Run` and disposal. `EmbeddingResult(ReadOnlySpan<float>, int, bool)` validates a nonempty finite vector and nonnegative token count, copies the caller's vector once, and exposes a read-only snapshot that survives later calls and session disposal. Dimensions and normalization are implementation-specific. `EmbeddingSessionOptions.RejectTruncation` is the shared strict-input option.

MiniLM's production migration keeps these contracts unchanged. Core-specific asynchronous sessions and task handles are exposed by the MiniLM package, preserving this package's BCL-only dependency boundary. See the MiniLM migration（本地资料） for task/close/error compatibility details.

Model implementations live in [Maomi.LLM.Runtime.Embedding.MiniLM](../Maomi.LLM.Runtime.Embedding.MiniLM/README.md) and [Maomi.LLM.Runtime.Embedding.JevEmbed](../Maomi.LLM.Runtime.Embedding.JevEmbed/README.md). Hosts explicitly select and register a family adapter; the contracts package registers none. Each family owns its tokenizer, profile, inference and validation. Migration and measured validation（本地资料）.

BGE, E5 and GTE implement these unchanged contracts through the canonical [Bert package](../Maomi.LLM.Runtime.Embedding.Bert/README.md). Granite, MPNet, Multilingual E5, Multilingual MiniLM and Nomic are provided by the [Encoders package](../Maomi.LLM.Runtime.Embedding.Encoders/README.md). Existing family namespaces remain unchanged, while the implementation remains outside Core. Qualified small-model matrix（本地资料）.
