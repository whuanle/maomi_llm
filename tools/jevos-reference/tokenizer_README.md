# Frozen JevOS tokenizer validation

Production is BCL-only. Python/tokenizers/gguf are development references and are never shipped or called by production.

Regenerate reference fixtures and pinned Unicode boundaries:

```powershell
& artifacts/community-reference/venv/Scripts/python.exe tools/jevos-reference/tokenizer_generate.py
```

Run the isolated source-linked check:

```powershell
dotnet run --project artifacts/jevos-tokenizer-selftest/TokenizerSelftest.csproj -c Release
```

The generator reads the frozen GGUF vocabulary/merges/types, the matching Hugging Face tokenizer.json, and the upstream corpus plus SHA256 token goldens. It compares the HF reference with all 3054 upstream token-ID hashes (zero differences). Six texts exceed the runtime UTF-8 input cap and are excluded from C# fixtures; remaining cases include expected token-limit rejections. Sixteen additional cases cover supplementary letters/numbers, CJK extensions, specials, CRLF/Unicode whitespace, long words, and emoji. Every case runs the actual production tokenizer. Tests additionally check exact512-token acceptance, no truncation, token caps, UTF-8 byte caps, malformed UTF-16, and cancellation.

The public session can reuse `TokenizerTests.Run` by passing its real tokenization method. No friend assembly or fake state setter is needed.

Frozen split categories come from llama.cpp b11239 rather than host Unicode tables. The trie recognizes GGUF control/user-defined token types (including literal unused tokens); BOS is inserted only when requested. Session temporary arrays and heap are bounded by32768 input bytes; persistent indexes measured8,311,888 bytes in the isolated development check (measurement excludes metadata strings already owned by model constants). This is a footprint check on a concurrently used host, not a timing benchmark.

Package distributions must include `tokenizer_NOTICE.md` or equivalent notices with both MIT copyright statements and license text.
