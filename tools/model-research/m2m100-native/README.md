# M2M100 and SMALL-100 F32 source references

These offline tools use the original CPU PyTorch checkpoints and the pinned tokenizer files. Run the commands from the repository root in PowerShell. Each command uses at most two intra-op threads and one inter-op thread.

```powershell
$python = 'artifacts/model-research/translation/venv/Scripts/python.exe'
$scripts = 'tools/model-research/m2m100-native'
& $python -B -u "$scripts/reference.py" m2m100-418m
& $python -B -u "$scripts/reference.py" small100
& $python -B -u "$scripts/export.py" m2m100-418m
& $python -B -u "$scripts/export.py" small100
```

The scripts copy every listed source file for the requested profile into a fresh temporary directory and verify its length and SHA-256 against `G:/models/maomi-bench/translation-community-20261209.lock.json`. Model, tokenizer and raw tensor loaders read only that directory. Unlisted sidecars in the local model cache are excluded. The reference corpus contains 48 FLORES-200 sentences and eight literal-preservation cases. Input texts for the tokenizer fixture come from the existing tokenizer golden file plus explicit literal and Unicode probes. The four additional translations use the Chinese reference from boundary-08 as input for English, Japanese, French and German. The tools refuse to replace an artifact whose bytes differ.

## Export

Each `G:/models/maomi-bench/<profile>/maomi-m2m100-f32/` directory contains `config.json`, `model.safetensors` and `export-manifest.json`. The config preserves the original HF architecture and adds `maomi_m2m100_profile` with `version`, `id`, `precision`, `source_repo`, `source_revision` and `source_sha256`. The manifest contains original file digests, every exported tensor's shape, type and byte digest, alias evidence, source counts and the whole-file digest.

| Profile | Shared embedding | Encoder | Decoder | Unique F32 parameters | Stored source keys | Elements summed over stored source keys |
|---|---:|---:|---:|---:|---:|---:|
| m2m100-418m | 131,186,688 | 151,156,736 | 201,562,112 | 483,905,536 | 512 | 877,465,600 |
| small100 | 131,186,688 | 151,156,736 | 50,392,064 | 332,735,488 | 275 | 332,735,488 |

`418M` is the upstream repository designation. The M2M100 shared embedding alone contains 128,112 × 1,024 parameters. Counting it once along with the encoder and decoder gives 483,905,536. Its three extra checkpoint keys reference the same embedding storage. SMALL-100 stores only the canonical key and ties the other three at model load. Both exports retain `model.shared.weight`. The untrained positional buffer and tokenizer bytes are accounted for separately.

| Profile | Neural tensors | Total tensors | File bytes | Export SHA-256 |
|---|---:|---:|---:|---|
| m2m100-418m | 509 | 513 | 1,946,020,603 | `d968a61d41cf0367478c16e2f743df5434b8674c73e9c4401ab37fd8c9948771` |
| small100 | 275 | 279 | 1,341,312,478 | `e98a0e0faa43836a6fe97b90fe17e4135b9f15d60c7c08275cf4e456ac073a3d` |

The original F32 weights use canonical Hugging Face names and C-order dimensions. The four auxiliary tensors are as follows.

| Name | Safetensors type and contents |
|---|---|
| `maomi.position_embeddings` | F32 [1026,1024], verbatim from the instantiated Transformers encoder sinusoidal buffer. Decoder buffer verified equal. |
| `maomi.tokenizer.spm` | I8 containing the original SentencePiece protobuf bytes. |
| `maomi.tokenizer.vocab_json` | I8 containing the original UTF-8 vocabulary bytes, mapping piece strings to neural IDs. |
| `maomi.tokenizer.specials_json` | I8 containing UTF-8 JSON with version, profile, encoder_language, force_decoder_language, bos_id, pad_id, eos_id, unk_id, decoder_start_id, vocab_size, language_ids and special_token_ids. |

## Tokenizer and generation

The shared SentencePiece model contains 128,000 BPE entries. The HF vocabulary contains 128,004 entries, followed by 100 language IDs and eight reserved neural rows. Use the vocabulary to map each SentencePiece string to a neural ID. Unmapped pieces fall back to ID 3. Hugging Face first splits literal special strings and then applies SentencePiece to each ordinary segment. The raw whole-string `normalized` and `sp_pieces` fields expose the SentencePiece operation. The `pieces` field records the model tokenizer's actual segments.

M2M100 prepends the source language to the encoder and forces the target language at the first generated position. SMALL-100 prepends the target language to the encoder and lets the decoder choose its first output. Both append EOS 2 to the encoder and start the decoder with 2. The source oracle uses deterministic greedy decoding, up to 160 new tokens, a KV cache, and forced EOS at the limit.

The pinned SMALL tokenizer script is hash-guarded and reviewed before local execution. Comparing its encoder with the stock Hugging Face tokenizer using the same target prefix finds a special case under Transformers 4.49.0. SMALL encodes literal `<unk>` as 128111, whereas the ordinary unknown-piece fallback is still 3. The underlying SMALL `get_vocab` maps the last reserved index to the spelling `<unk>`, and the base tokenizer registers this spelling as an added token. The exported `special_token_ids` preserves the literal mapping. Both models' `decode_cases` record actual skip-special behavior for single and mixed ID sequences.

## Frozen evidence

Artifacts are under `artifacts/marian-inference-migration/20261209-01a25999/community-native/m2m100/reference-v1/`. Shared `sentencepiece/` files contain the normalizer flags, the 237,539-byte precompiled charsmap, and every [piece, score, type] in SentencePiece ID order.

Each profile's `fixture.json` describes 19 binary F32 checkpoints with SHA-256, byte length and shape. Encoder and decoder hidden states retain the singleton batch dimension. K/V buffers use contiguous [tokens, heads, head_width] order. The first and last decoder layers each record self K/V at both steps and cross K/V at the first step. Second-step logits are provided for cached and full-prefix execution. Manual cached greedy generation reproduces the complete `generate` sequence for the fixture.

| Profile | Cached versus full-prefix second logits, maximum absolute difference | BLEU zh, 48 FLORES sentences | chrF, same 48 | Boundary cases passing all literal checks |
|---|---:|---:|---:|---:|
| m2m100-418m | 0.000004292 | 25.4295 | 25.1003 | 5/8 |
| small100 | 0.000038147 | 27.4102 | 27.4889 | 6/8 |

In `predictions.json`, each of the 56 English-to-Chinese rows includes an independently supplied reference translation, input IDs, complete output IDs and generated text. The four additional directions contain the original model's predictions for checking native sequence parity. They have no independent target-language translations or quality scores.

Native comparison requires equal complete greedy sequences and numerical checkpoint maximum absolute error at most 0.003. The quality metrics above characterize the source models on this subset. `environment.json` records the PyTorch CPU build, reduction and FMA caveat, dependency versions and thread settings.

`qualification-index.json` binds the original 53-file evidence index to `provenance.json` and `requirements-qualification.lock.txt`. The provenance records the four replayed commands, their worker exit statuses, source script digests and the interpreter used to reproduce the frozen results.

`qualification-v2/index.json` records the replay with isolated source snapshots. Its provenance also captures `qualification_checks.py`, which exercises both real Hugging Face loaders with unlisted sidecars in a temporary source cache, verifies rejection of a modified locked file, and injects partial writes and close failures into both output writers.
