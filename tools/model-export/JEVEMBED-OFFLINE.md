# JevEmbed offline F32 assets and independent CPU reference

This is the maintained exporter/oracle for **JevEmbed KaLM mini (custom Qwen2)** and
**JevEmbed Qwen3 0.6B**. It is separate from the old recurrent JEV exporter and from
MiniLM. It does not demonstrate Maomi runtime inference or benchmark accuracy.
No F16/Q8 qualification follows from these F32 assets.

## Provenance and prerequisites

The original files stay under `G:/models/maomi-bench/{model-id}/`. The only generated
model files are under each model's new `maomi/` directory. `jevembed_source.json`
pins the exact repository revisions, every catalog file's length and SHA-256,
and numerical Transformers implementation files. Small-file pins were initially
checked against `catalog.lock.json` Git blob SHA-1 values; checkpoint/tokenizer
SHA-256 values were checked against the same catalog. Every export, readback and
oracle run streams the complete checkpoint SHA-256 again before computation.

Pinned checkpoint source bytes:

| Model | Bytes | SHA-256 |
|---|---:|---|
| jevembed-kalm-mini | 1976161736 | `f2723301353e6fbba47c483f2fe8ddeec045b0f2dd53c149298736f9937b1ddc` |
| jevembed-qwen3-0.6b | 2383139480 | `d3e90fdeb21415b57f474d5ac24b9c9f557c538d54e28b651f8ce637c42f4032` |

Use the existing development interpreter
`artifacts/community-reference/jev-venv/Scripts/python.exe`: Torch 2.6.0+cpu,
Transformers 4.51.0, tokenizers 0.21.4, safetensors 0.4.4. Reference generation also
records sentence-transformers 5.3.0. No installation or network is needed.
Qwen2's pinned `modeling.py` is executed **only in this development reference**.
The runtime must not execute downloaded Python source.

## Reproduce

Run from the repository root in PowerShell, with either model ID in `$model`:

```powershell
$py = 'artifacts/community-reference/jev-venv/Scripts/python.exe'
$model = 'jevembed-kalm-mini' # or jevembed-qwen3-0.6b
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& $py tools/model-export/test_jevembed_export.py
& $py tools/model-export/export_jevembed_gguf.py --model-id $model
& $py tools/model-export/verify_jevembed_gguf.py --model-dir "G:/models/maomi-bench/$model"
& $py tools/model-eval/jevembed_reference.py --model-id $model --threads 2
# Optional single 1024-token forward; writes reference-long/, preserving reference/.
& $py tools/model-eval/jevembed_reference.py --model-id $model --threads 2 --long-forward
```

The exporter uses bounded 8 MiB weight copies, a minimal standard-library GGUF-v3
writer, and the actual pinned PyTorch rotary classes. It never creates a giant
checkpoint byte buffer. The verifier imports no exporter code: its own bounded
GGUF parser checks structure, every field/type, every tensor shape/type, complete
source/payload SHA-256, and independently regenerated actual rotary-class bytes.
It proves tensor payloads fit inside the file before seeking/reading padding and
requires the canonical next aligned offset, bounding each padding read to 31 bytes.
The existing other venv's `gguf==0.19.0` reader was additionally used to check every
tensor's dimensions, GGML type and payload SHA-256 (log below).

Asset installation uses temporary files inside the new output directory and an
atomic no-replacement hard-link operation. An existing identical asset is accepted;
an existing different asset is rejected. Temp cleanup only touches files created
by this invocation. Existing short-reference outputs are immutable too: changing
thread settings or arithmetic may correctly fail the identical-output check.

## GGUF schema v1

All strings are UTF-8. Metadata types are String=8, UInt32=4, Bool=7.

| Key | Type | Value |
|---|---|---|
| general.architecture | String | `maomijevqwen2` / `maomijevqwen3` |
| general.name | String | profile string below |
| general.license | String | `apache-2.0` |
| general.alignment | UInt32 | 32 |
| maomi.profile | String | `maomi.jevembed-kalm-mini.f32.v1` / `maomi.jevembed-qwen3-0.6b.f32.v1` |
| maomi.schema_version | UInt32 | 1 |
| maomi.max_tokens | UInt32 | 1024, including appended EOS |
| maomi.source_sha256 | String | complete original model.safetensors SHA-256 |
| maomi.config_sha256 | String | exact original config.json byte SHA-256 |
| maomi.tokenizer_sha256 | String | exact original tokenizer.json byte SHA-256 |
| maomi.config | String | config.json parsed and compact JSON encoded |
| maomi.pooling | String | `mean` / `last` |
| maomi.causal | Bool | false / true |
| maomi.rope.cos_sha256 | String | complete rope.cos payload SHA-256 |
| maomi.rope.sin_sha256 | String | complete rope.sin payload SHA-256 |

The 290/310 learned tensors retain their **original safetensors names and exact F32
payload bytes**. Logical shapes are row-major `[out,in]`; GGUF dimension vectors
reverse the axes. Learned names sort lexicographically, followed by the three
special tensors below. Consumers must identify tensors by name, not table order.

| Tensor | GGML type | Logical shape KaLM / Qwen3 |
|---|---:|---|
| maomi.tokenizer | I8=24 | [11419304] / [11423973], exact original raw tokenizer.json UTF-8 bytes |
| rope.cos | F32=0 | [1024,64] / [1024,128] |
| rope.sin | F32=0 | [1024,64] / [1024,128] |

The tokenizer lives in a tensor to keep metadata bounded; parse/build its resident
vocabulary and merges **after admission**, rather than during a metadata inspection.
The manifest `maomi/jevembed-f32.manifest.json` records source pins, all metadata
types/values, per-tensor source-byte/payload hashes, source and output offsets,
logical shapes, GGML types, output size/SHA-256. Source offsets apply only to
learned safetensors payloads. Generated tensor source-byte hashes identify the
generated reference blobs, not a claimed safetensors location.

| Model | GGUF bytes | GGUF SHA-256 |
|---|---:|---|
| KaLM | 1988096256 | `1b6e35a33b87f39e3748312456bf3674f01b0c19a6afa5221074d985fab729b9` |
| Qwen3 | 2395601824 | `1948bb187efb3b4dd0b973966e90ff28220b311b7e9c1e1fcc11c2589f850308` |

| Model | rope.cos SHA-256 | rope.sin SHA-256 |
|---|---|---|
| KaLM | `e89ba644b85389b5f012ddff24dbe2f92c5326b49ba2a56dbcf7cfac9a2c82f5` | `b0f23cadfdb79956a955b2aaa406261b5f70dcb15e504648782ca0c3d3407477` |
| Qwen3 | `e1209a7361ede945e32eda2a8eb42b7f132859f99f50d39291fd6863ac22cff3` | `56655a2bf4458bf7e6e8d8cf2ef430352b14bac8be6b8498fcd368c63fa9c4cb` |

## Independent reference contract

`tools/model-eval/jevembed_reference.py` never calls Maomi, the exporter, or a
runtime tokenizer. It verifies all sources, then uses local `AutoTokenizer` and
the actual `AutoModel` with CPU F32, eval mode, no KV cache, two Torch threads and
one interop thread. Each call is one fresh unpadded string. Python `.strip()` is
applied (including U+001C–001F); no named prompt is injected. The saved tokenizer
appends **151643**, even though Qwen3's tokenizer config names another EOS token.
Right truncation retains 1023 content tokens plus that EOS, total cap1024.

It pools final normalized hidden states by mean including EOS (KaLM) or last active
token (Qwen3), then applies float32 `F.normalize(p=2,eps=1e-12)` twice. The mean uses
Torch's single-sequence mean; this is the same unpadded pooling definition as the
saved SentenceTransformers mean-mask profile. Eager attention is the primary
diagnostic reference. The model is reloaded with the official YAML's `sdpa` backend
for a secondary comparison on every input, rather than silently substituting it.
After saving the diagnostic reference record, the generator recomputes agreement
from the actual metrics and exits with an error for nonfinite or out-of-gate
secondary results. It emits `complete` only after that check passes; the advisory
`within_frozen_gates` boolean cannot bypass enforcement.

`maomi/reference/contract.json` freezes the gates **before** model output exists:
exact IDs/masks/truncation; normalized vector max-abs<=1e-4 and cosine>=.99999;
final hidden max-abs<=.001; all finite; unit norm error<=1e-5. These gates are for a
future Maomi comparison; producing Python outputs does not pass the Maomi gate.

Each profile has 12 short inputs: empty, hello world, English+Chinese, decomposed
NFC accents, astral letters/digits and emoji, literal EOS, Qwen3 extra markers,
query-formatted text, Python-strip controls, 32/64-token positions, and whitespace
and contraction edge cases. The maintained HF tokenizer is also checked against
all 25 cases/profile of the existing independent audit JSON, pinned to
`4d0c8b50a727c7ab2866e7ac704e6a5ecb32003233a6eca2de7d800af72d7cbd`.
`tokenizer-boundaries.json` separately holds exact 1023/1024-content-token cases.

`references.json` stores text/prepared text, exact IDs/masks, pre-truncation count,
vectors and descriptors (path/shape/byte length/SHA-256) for raw float32-le arrays.
Each case has primary and official SDPA final hidden/vector arrays. Hello and the
multilingual input also have **all L+1 output_hidden_states tensors**: index0 raw
embedding, indices1..L-1 post-residual layers0..L-2, indexL final RMSNorm output.
The final layer's raw residual is absent from the reference API tuple; it is not
mislabelled as a saved layer output. Earlier-layer traces are diagnostics, not an
excuse to relax final gates.

The optional `reference-long/` holds one actual 1024-token forward (1023 content
`a` tokens + EOS), including high-position final hidden/vector data for both eager
and SDPA. It is an independent extended gate and leaves the common short corpus
and its hashes untouched. No timing matrix is generated.

`unicode-categories.json` is a 37583-byte, exact pinned-tokenizers classification
resource: all 1112064 Unicode scalar values were individually passed through
Oniguruma `Regex(\\p{L})` and `Regex(\\p{N})` with Split/removed, yielding 677 L and
144 N closed integer ranges. This does not use Python Unicode categories or .NET
Rune category tables. Both profiles' files are identical, SHA-256
`bb81774dfc7e7a5df9ac8796c2a7b6a7b760a0fee4dba39deb913ee45cb7c673`.
Surrogate code points are excluded. NFC and scalar-scanner whitespace/contraction
semantics still require the separate tokenizer audit contract; ranges alone do
not implement the tokenizer.

## Observed validation (2026-12-08)

- Both full-source verifications and independent GGUF readbacks PASS: 293/313 tensors.
- Existing external `gguf==0.19.0` reader also passes all tensor shapes/types/hashes.
- 10 small tool tests pass, including malformed source offsets, bad GGUF header,
  truncated/trailing payload, payload-corruption hash detection, and immutable install.
  A negative oracle test rejects out-of-gate vector/hidden metrics and NaN despite
  a forged passing advisory flag. A guarded-reader regression rejects UINT64-sized
  offsets and in-file sparse gaps before any large padding read. All ten also
  pass with Python `-O` (integrity
  checks do not rely on assert).
- All 25 tokenizer audit cases pass per profile.
- Eager vs official SDPA on all 12 short cases stays within frozen gates. KaLM's
  largest vector component difference is 2.5331974e-7, final hidden 6.4015388e-5;
  Qwen3's are 4.6566129e-7 and 1.6403198e-4. Float32 cosine calculations can slightly
  exceed one from rounding; these are retained as measured.
- The separate 1024-token reference also passes eager/SDPA agreement: KaLM vector
  max-abs 7.8231096e-8 and hidden 2.9087067e-5; Qwen3 vector max-abs 7.5995922e-7
  and hidden 4.7683716e-4. These are Python-backend comparisons, not Maomi gates.

Short-reference hashes (immutable): KaLM
`35641835b4656b5af1e88743224b29d36c1fba750c59f9beac49627be6815d57`;
Qwen3 `ecbcd95f834a71aababdce66a8f5cec8d2c0f92ce893c8b7cfa7b04c2f57f625`.

Long-reference hashes: KaLM
`7eaa1a6f8a12cf7bd4fd49894c7f580b56f4b19918e3ec258a745c9f3f1b9f30`;
Qwen3 `bb171aa718ab8bba8aa6937b2290d6b29041824c55a63aa487c3672d27951bbe`.

Logs and readback reports are under
`artifacts/embedding-family-split/jevembed/`: `tool-tests.log`,
`kalm-export-readback.json`, `qwen3-export-readback.json`,
`external-gguf-readback.log`, `{kalm,qwen3}-reference.log`, and
`{kalm,qwen3}-long-reference.log`.

These are source/export/reference integrity results. Actual C# CPU inference,
numeric comparisons, budgets/cancellation, JIT/AOT and model compatibility remain
runtime-owner work. The machine has concurrent compilation/inference activity;
no isolated throughput, latency or speedup result is asserted.
