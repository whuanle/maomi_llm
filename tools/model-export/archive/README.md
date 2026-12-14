# Historical tokenizer generator bytes

`generate_embedding_tokenizer_goldens.v1.py` is the exact original source from `tools/generate_embedding_tokenizer_goldens.py` used by Package D's accepted 12-case fixture. Length1979 bytes, SHA256 `b44ca16be3577063fd59725e20ab14f03473550b55cc1212fb132cf42fb6d662`, matching both the fixture's generator_sha256 and the D2-before source snapshot. Preserve its actual LF body and final CRLF; do not format or normalize it.

This is a provenance archive, not the maintained entry. Its original relative-path assumptions and overwrite behavior belong to that historical source location. Use the current parameterized generator with an explicit new output for numerical recomputation, and compare records against the accepted fixture. Keep the accepted fixture and its original generator SHA unchanged. Offline dependencies/source pins/commands are in [MINILM-OFFLINE.md](../MINILM-OFFLINE.md).
