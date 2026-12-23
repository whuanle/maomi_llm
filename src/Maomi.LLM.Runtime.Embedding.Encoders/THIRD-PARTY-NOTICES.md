# Algorithm and model references

SentencePiece precompiled normalization behavior was checked against Hugging Face tokenizers 0.23.3 (`tokenizers/src/normalizers/precompiled.rs`, Apache-2.0), including its grapheme and first-prefix behavior. Unigram Viterbi, WordPiece and byte-level BPE are implemented in C# here; no native tokenizer binary is bundled.

Model computation semantics were checked against the built-in Bert, MPNet, NomicBert and ModernBert implementations in Transformers 5.27.0 (Apache-2.0). Reference Python dependencies are separate verification tooling and are not production package dependencies.

# Upstream model attribution

- ibm-granite/granite-embedding-small-english-r2 at `2ab6fa8ea2d674564defd37171ae19079b864b33` — Apache-2.0
- sentence-transformers/all-mpnet-base-v2 at `e8c3b32edf5434bc2275fc9bab85f82640a19130` — Apache-2.0
- intfloat/multilingual-e5-small at `614241f622f53c4eeff9890bdc4f31cfecc418b3` — MIT
- sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 at `e8f8c211226b894fcb81acc59f3b34ba3efd5f42` — Apache-2.0
- nomic-ai/nomic-embed-text-v1.5 at `e9b6763023c676ca8431644204f50c2b100d9aab` — Apache-2.0

Weights are downloaded separately and are not distributed in this package. Consult the pinned upstream model card and license. Additional acquisition metadata is retained in `tools/embedding-community/models.lock.json`.
