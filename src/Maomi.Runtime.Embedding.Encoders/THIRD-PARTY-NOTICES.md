# Algorithm and model references

SentencePiece precompiled normalization behavior was checked against Hugging Face tokenizers 0.23.3 (`tokenizers/src/normalizers/precompiled.rs`, Apache-2.0), including its grapheme and first-prefix behavior. Unigram Viterbi, WordPiece and byte-level BPE are implemented in C# here; no native tokenizer binary is bundled.

Model computation semantics were checked against the built-in Bert, MPNet, NomicBert and ModernBert implementations in Transformers 5.27.0 (Apache-2.0). Reference Python dependencies are separate verification tooling and are not production package dependencies. Model-specific repositories, revisions and source license notices are in each family package and `tools/embedding-community/models.lock.json`.
