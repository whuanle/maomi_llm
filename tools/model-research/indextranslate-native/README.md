# Index source oracle and text export

Offline research tools only. No Python component is a production runtime dependency. Source output does not establish native C# support.

Run from `.` with the original interpreter:

```powershell
& artifacts/model-research/translation/venv/Scripts/python.exe -I -S -B tools/model-research/indextranslate-native/run.py
```

The runner authenticates all ten cataloged originals and the independently pinned official client before creating an owned allowlist snapshot. It copies the modern runtime to an owned attempt directory, prospectively hashes its complete tree, the original CPU dependency tree, interpreter, stdlib, native extensions, possible System32 images and tool bytes. Actual imports and loaded images are checked against this receipt before the first source forward and again before publication. All original environments remain read-only, Python bytecode writes are disabled, and network audit events are rejected.

Each attempt uses a new directory. Failures, snapshots and helper preimages remain there. Successful source reference and derived text bundle are atomically renamed to new `reference-v1` paths with no overwrite. The controller must record the resulting index and standalone verifier SHA256 externally and run:

```powershell
& artifacts/model-research/translation/venv/Scripts/python.exe -I -S -B tools/model-research/indextranslate-native/verify.py <reference-directory> <external-index-sha256> <external-verifier-sha256>
```

The verifier uses only stdlib, does not import family helpers or source/model code, authenticates catalog/corpus/client pins, every reference payload, whole dependency inventories, observed module/image origins, source originals and the derived bundle. It also checks complete IDs, explicit mask lengths/counts, EOS and source prefill comparisons. Eight data mutations exercise these checks. Optimized Python is rejected before task I/O.

The closed text profile fixes original Torch chunk64 prefill before any formal source generation. The alternative all-incremental prefill is compared on every one of the unchanged 56 truth requests and four parity-only multilingual requests; its complete outputs remain in evidence even if F32 decisions differ. HF generation and the independent cached loop on the official chunk path must match complete IDs, text and all forward/count metadata exactly. Every HF and manual forward has an explicit all-ones mask at the total cached length. Final EOS is sampled without a subsequent forward.

The full 632-entry original schema is constructed independently of the class load report, which filters MTP diagnostics. Only text BF16 tensor bytes are retained; exact vision/MTP exclusion sets, every retained tensor comparison, independent Safetensors readback and object-identity tying are recorded. Model-owned auxiliaries include effective tokenizer, derived NFC/category tables, Python whitespace, partial-MRoPE frequencies and bounded buffers, prompt/language/profile data. No large arrays belong to the small runtime profile.

The owned Unicode derivation follows the earlier read-only research algorithm but rederives and requalifies tables under the formal receipt. Every valid Unicode scalar is checked, with 10,000 sequence probes. The scalar scanner and simple independent BPE run contextual differentials; that selected cohort is not exhaustive vocabulary-sequence coverage. ByteLevel covers empty/all bytes/all pairs plus 10,000 random cases. All 243 model-valid padded IDs and all 33 effective added tokens are frozen explicitly. Python strip whitespace and Rust regex whitespace are separate tables. Future C# normalization must use stable sorting or another bounded method for pathological combining runs.

Quality uses unchanged 48 FLORES truth rows and eight boundaries; four added languages have no quality truth. Scores and failures are evidence, with no translation tuning, corpus changes, threshold changes or native performance/capacity claim.
