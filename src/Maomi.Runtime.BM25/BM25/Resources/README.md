# Bundled Chinese frequency dictionary

- Upstream: https://github.com/fxsjy/jieba
- Pinned revision: `67fa2e36e72f69d9134b8a1037b83fbb070b9775`
- Data URL: https://raw.githubusercontent.com/fxsjy/jieba/67fa2e36e72f69d9134b8a1037b83fbb070b9775/jieba/dict.txt
- License URL: https://raw.githubusercontent.com/fxsjy/jieba/67fa2e36e72f69d9134b8a1037b83fbb070b9775/LICENSE
- Retrieved: 2026-12-08
- `jieba-dict.txt`: original unmodified UTF-8, 5,071,852 bytes, 349,046 nonempty records.
- SHA-256: `7197c3211ddd98962b036cdf40324d1ea2bfaa12bd028e68faa70111a88e12a8`
- `jieba-LICENSE.txt`: MIT, copyright (c) 2013 Sun Junyi.
- License SHA-256: `18ba0984839f85853b29fadaf992f7dba8fd0ca0fbeae34de2b8735222dc7a37`.

Both files are embedded; a license copy is also copied to output/publish under `THIRD-PARTY-NOTICES/`. Runtime validates the data hash. Normalized duplicate entries are merged by summing their frequencies; word count after normalization therefore differs from the raw record count. The shared immutable dictionary is loaded lazily.

Only dictionary data is reused. Segmentation is implemented in C# by Maomi; the Python Jieba runtime, HMM parameters, Paddle and ML dependencies are not included. Jieba compatibility beyond these documented frequency rules is not claimed. The dictionary supports lexical segmentation, while BM25 corpus statistics come from documents added to each index.

## Project-maintained technical glossary

`technical-terms.tsv` is a separate, project-authored table of 79 canonical software/AI/operations/data terms and explicit aliases. Rows use `canonical<TAB>alias<TAB>alias`; this is a small maintained glossary rather than a complete professional corpus or a pretrained resource. Current SHA-256 is `db895c2b27ee439da657fd35f6f90f7d38709eeca08a0f2b69909017ec5cd5e9`.

The multilingual tokenizer embeds this table, includes its fingerprint in snapshots and refuses to silently replace a saved glossary with another revision. Users can disable the default glossary or supplement it through immutable `Bm25Term` definitions / TSV import. Cross-language equivalence only applies to the aliases explicitly declared in the active table.
