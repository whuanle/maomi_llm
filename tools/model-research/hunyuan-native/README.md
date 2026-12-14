# Hy-MT3-1.8B offline source reference

These tools qualify the original Tencent Hy-MT3-1.8B checkpoint at revision `3e6f986e50bc409f31168973183bf653b236174d`. The Python reference runs entirely on a local CPU. Its numeric gates are max absolute error 0.003 for every F32 checkpoint and exact complete ID sequences for every translation.

## Reproduction

Run these commands in the repository root on the Windows workstation with the pinned local assets. Each command creates a new run directory containing separate stdout, stderr, full command, script hashes and process exit status. Both successful and failed logs are retained. The sealed index covers payloads and stage logs, along with the input files and the source of these tools. Seal and verification logs are recorded separately to avoid self-referencing hashes.

```powershell
$oraclePython = "artifacts/model-research/translation/venv/Scripts/python.exe"
$oracleRunner = "tools/model-research/hunyuan-native/run.py"
& $oraclePython -B $oracleRunner predictions
& $oraclePython -B $oracleRunner export
& $oraclePython -B $oracleRunner fixtures
& $oraclePython -B $oracleRunner codec_bounds
& $oraclePython -B $oracleRunner qualification
& $oraclePython -B $oracleRunner seal
& $oraclePython -B $oracleRunner seal --verify "PUBLISHED_INDEX_SHA256"
```

Use `seal` once after the initial collection. On a later replay, verify the existing index with the SHA-256 printed by the original successful seal. The private `community-native/research/modern-runtime` supplies Transformers 5.6.0, tokenizers 0.22.2 and huggingface_hub 1.33.0. The base interpreter supplies CPU Torch 2.15.0. The tools require ordinary Python execution. They check all ten source files after copying only allowlisted names into a fresh, temporary directory. HF opens that directory with remote code disabled and local files required. Each model load uses F32 CPU parameters expanded from the pinned BF16 values, eager attention, two intra-op threads, one inter-op thread and highest float32 matrix-multiply precision.

## Source request and output

One user message contains the model card's English default instruction, two newlines and the unmodified source. The target language name uses the spelling in the pinned English model card, including `Chinese` for `zh` and `Traditional Chinese` for `zh-TR`. All 102 case-sensitive codes and names and the literal instruction live in `prompt-profile.json`. The source code is validated at the API boundary. The formatted instruction mentions only the target language. Defaults are English source and Chinese target. The pinned Jinja template adds BOS, user and assistant markers. The fixtures compare direct chat tokenization with rendering followed by ordinary encoding with special-token insertion disabled.

The bounded profile accepts at most 65,536 source UTF-8 bytes and 512 **formatted prompt** IDs. Normalization is identity, so every accepted source has the same raw and normalized byte counts. The separate 262,144-byte normalized guard is unreachable under the raw limit. Each independent request permits 1–160 generated tokens including EOS 120020. The original generation config requests sampling at temperature 0.7, top-k 20 and top-p 0.8. This reference uses greedy single-beam decoding and retains the original repetition penalty 1.05. Apply the penalty once per distinct ID in the entire prompt and existing generated suffix. Multiply negative logits by 1.05 and divide nonnegative logits by 1.05. Apply forced EOS on the final allowed step. Decode only the generated suffix with special tokens skipped, tokenization-space cleanup disabled and all output whitespace preserved.

Each prediction contains standalone source IDs, full prompt text and IDs, generated IDs, combined IDs and actually forwarded IDs. The final EOS has no cache entry. The forwarded sequence is the combined sequence with its last token removed. The 56 immutable English-to-Chinese truth rows comprise 48 Flores samples and eight CC0 boundary examples. The four additional Chinese inputs use the final boundary reference as source for English, Japanese, French and German, with complete output parity measured separately from quality. A distinct `max_new_tokens=1` case exercises forced EOS.

## Tensor and tokenizer contracts

The exported folder `G:/models/maomi-bench/hy-mt3-1.8b/maomi-hunyuan-bf16` contains native config, tensor storage and the completion manifest. The manifest binds every copied source tensor and every auxiliary tensor by name, size, dtype, dimensions and SHA-256. All 354 source neural payloads retain their raw BF16 bytes. The HF model's shared output head is the same parameter object as its input embedding. The export checks each BF16 value against its loaded F32 value in bounded slices and independently reads back each payload. The closed config retains original source semantics. Constant tensors carry effective tokenizer JSON, special/prompt/language data, pinned Unicode category ranges and F32 RoPE sine, cosine and inverse frequency. C# code can load these through model-owned tensor storage. The native model file is 3,592,507,893 bytes with SHA-256 `487d821908d88bb41a4c940cd4695b791ecd92430b0600a1a3a0dcf321266cbb`.

The model has 32 pre-RMSNorm layers, 2048 hidden channels, 16 Q heads, four KV heads of width 128 and 6144 feed-forward channels. RMSNorm multiplies by the stored weight directly and uses epsilon 1e-5. The bias-free attention projects Q, K and V, applies RoPE to Q and K, then applies per-head Q/K RMSNorm. The cache stores transformed K and unrotated V in F32. The gated FFN computes `down(silu(gate(x)) * up(x))`. The source dynamically configured NTK base is `10000 * 1000 ** (128 / 126)`. Transformers emits generic unrecognized-key diagnostics for this model-specific RoPE config. The exporter compares the concrete source buffer with the independently evaluated formula and freezes the source's actual cos/sin for positions 0–671. The longest admitted request forwards 671 tokens. The source's 262,144-position context lies outside this qualification.

The BPE vocabulary has 120,000 base entries and 119,758 ranked merge pairs. Every pair has a distinct concatenated output in this checkpoint. The underlying ByteLevel alphabet has 242 represented one-byte symbols. Hex bytes 0D, C0, C1 and F5–FF lack standalone IDs. Byte fallback is disabled and there is no unknown token. The pretokenizer sees the original source including CR, applies its three ordered isolated regex splits, then maps segment bytes through ByteLevel. During BPE symbol initialization a missing symbol can be dropped. The CR, CRLF, letter/mark, digit, emoji, added-token and invalid partial UTF-8 decode probes preserve the upstream behavior. Skip-special decoding removes the 803 flagged specials and retains the 15 nonspecial added literals. Per-segment scalar offsets and full codec/prompt IDs accompany the probes.

## Evidence

The output root is `artifacts/marian-inference-migration/20261209-01a25999/community-native/hunyuan`. The `reference-v1` directory contains the 43 complete F32 checkpoint arrays and their shapes, effective tokenizer probes, language/prompt profile, original-source predictions, quality measures, environment, export manifest and qualification controls. Each row's source HF generation must match an independent manual cached loop before the result can be published. For `Hello, world!`, the first two IDs are 17687 and 270. The second-step raw logits differ from a fresh full-prefix forward by at most 0.000017642974853515625 with matching argmax.

Replaying an export regenerates the entire model before checking for byte equality against published files. A bundle lock serializes publishers on this workstation. Publication failures roll back newly linked files. Earlier immutable outputs survive conflicts. The qualification includes simulated flush, close and publication errors, extra malformed sidecars, corrupt/missing source files, concurrent publication, invalid requests, optimized-Python rejection and a complete independent model export replay.
