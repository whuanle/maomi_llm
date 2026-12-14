# Independent miniature GGUF assets

Created 2026-12-08 for P1 Task 2. These are synthetic format fixtures, with no learned model weights. `fixture` is a syntactically valid unknown architecture, not an executable JEV profile. `manifest.json` records every binary's filename, exact byte length, SHA-256, construction and expected future reader error. A null error denotes a valid structural sample. Passing `fixture-manifest` proves asset integrity only; production GGUF parsing, architecture support and model execution have **not** been implemented or accepted by this suite.

## Fixed specification and type definitions

GGML revision: **`4b326040f9303c302abf1ab9703261be2286b167`**.

| Authoritative source | SHA-256 of downloaded raw bytes |
| --- | --- |
| [docs/gguf.md](https://raw.githubusercontent.com/ggml-org/ggml/4b326040f9303c302abf1ab9703261be2286b167/docs/gguf.md) | `64caa0360e093f1ff66bfa67016d24879b8d23acaf11095c0410ab778a2cb2a9` |
| [include/ggml.h](https://raw.githubusercontent.com/ggml-org/ggml/4b326040f9303c302abf1ab9703261be2286b167/include/ggml.h) | `b9d78326a718c78caadb2d64663026853f3995587bbce6faf1a35baf1057cbc1` |
| [LICENSE](https://raw.githubusercontent.com/ggml-org/ggml/4b326040f9303c302abf1ab9703261be2286b167/LICENSE) | `94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d` |

The downloaded reference files are local development artifacts at `artifacts/fixture-tools/upstream/`; no large upstream source is vendored in fixtures. GGML uses MIT; the notice is preserved as [ggml-LICENSE.txt](ggml-LICENSE.txt).

Relevant fixed rules: strings carry a uint64 byte length without NUL termination; arrays may nest; `general.architecture` is a STRING matching `[a-z0-9]+`; `general.alignment` is UINT32 and a multiple of 8, defaults to 32 when absent. Header and directory fields are sequential without implicit internal padding. `ggml.h` assigns F32=0 and I8=24. These plain types have no quantization-version requirement. Data offsets are relative to the aligned start of the data region, and must themselves be aligned. Runtime policy limits and unsupported version/endian/split classifications below are product decisions, not claims that upstream forbids those formats.

## Handwritten byte oracle: manual-i8.gguf

The 132 bytes are explicitly written as hexadecimal constants in [generate_gguf_fixtures.py](../../../tools/test-fixtures/generate_gguf_fixtures.py), independently repeated in the C# fixture suite. No production exporter or upstream writer constructs this sample. Every multibyte numeric field below is little endian; offsets are decimal absolute byte positions, lengths are bytes.

| Offset | Length | Field | Expected bytes/value |
| ---: | ---: | --- | --- |
| 0 | 4 | magic | `47 47 55 46` = ASCII `GGUF` |
| 4 | 4 | version | uint32 3 |
| 8 | 8 | tensor_count | uint64 1 |
| 16 | 8 | metadata_kv_count | uint64 1 |
| 24 | 8 | metadata key length | uint64 20 |
| 32 | 20 | metadata key | UTF-8 `general.architecture` |
| 52 | 4 | metadata value type | uint32 8 = STRING |
| 56 | 8 | metadata string length | uint64 7 |
| 64 | 7 | metadata string | UTF-8 `fixture` |
| 71 | 8 | tensor name length | uint64 1 |
| 79 | 1 | tensor name | `78` = UTF-8 `x` |
| 80 | 4 | n_dimensions | uint32 1 |
| 84 | 8 | dimensions[0] | uint64 4 |
| 92 | 4 | tensor type | uint32 24 = I8 |
| 96 | 8 | relative tensor offset | uint64 0 |
| 104 | 24 | directory-to-data padding | all zero, round 104 up to 128 with alignment 32 |
| 128 | 4 | x data | `80 7f 00 ff` = signed I8 `[-128,127,0,-1]` |
| 132 | 0 | EOF | no terminal padding required for the final tensor |

`general.alignment` is deliberately absent to exercise default 32; the data region begins at 128. This is a minimal one-element-directory sample under the required architecture metadata and the specified I8[4] shape, not a claim that all GGUF files need a tensor or that its architecture can run.

SHA-256: **`c1f14c3db431a8832a482be3fd7936f6b3f5f2bc4ae471920ab27c4871b9a043`**.

## Independent official writer: official-f32.gguf

The independently maintained [GGML gguf Python package 0.19.0](https://pypi.org/project/gguf/0.19.0/) identifies its upstream repository as [ggml-org/llama.cpp / gguf-py](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py). The package release, rather than that moving source link, is fixed by wheel SHA-256 **`70bcd10edfe697fb2dad6e40af2234b9d8ece9a41a99761405121ebda1c3c1cd`** for `gguf-0.19.0-py3-none-any.whl`. Its wheel includes the MIT license, preserved as [gguf-tool-LICENSE.txt](gguf-tool-LICENSE.txt). No upstream writer implementation is copied into our generator.

`GGUFWriter(path, "fixture", endianess=GGUFEndian.LITTLE)` writes one tensor `x` from `numpy.array([-1.0, 0.0, 0.5, 2.0], dtype=float32)`. Calls are `add_tensor`, `write_header_to_file`, `write_kv_data_to_file`, `write_tensors_to_file`, `close`. The official writer pads the last tensor to 32 bytes: the file is 160 bytes, x starts at absolute 128 with 16 payload bytes and 16 tail padding bytes. SHA-256: **`8693a645da8f159dfcdb1b6262e3bfb840725be97b8d50e8b41cbf1b17b35e32`**.

Both valid samples were actually read back with the package's `GGUFReader`, checking architecture `fixture`, one tensor named x, shape [4], exact I8/F32 type, default alignment and every data value. The generator asserts these independently of the future runtime reader. The reference reader is not used on negative samples to decide our policy errors.

Actual tool environment: Windows AMD64, CPython **3.12.4**, gguf **0.19.0**, numpy **2.5.4**, PyYAML **6.0.4**, requests **2.34.2**, tqdm **4.70.1**, certifi **2026.11.20**, charset-normalizer **3.5.3**, colorama **0.4.6**, idna **3.21**, urllib3 **2.8.0**. Installed only in `artifacts/fixture-tools/venv`; no global package or system configuration changed. All ten downloaded wheel filenames and actual byte hashes are in `manifest.json`. [reference-tool-win-py312.lock](../../../tools/test-fixtures/reference-tool-win-py312.lock) fixes every transitive version and wheel SHA; it is intentionally specific to CPython 3.12 / Windows x64. Packages and their licenses remain in the development venv/wheel directory, which is excluded from repository assets.

Commands used from the workspace root (the initial download used the machine's existing Aliyun PyPI mirror; the hashes identify the exact wheels independently of the index):

```powershell
& 'G:\ProgramData\miniconda3\python.exe' -m venv artifacts/fixture-tools/venv
& artifacts/fixture-tools/venv/Scripts/python.exe -m pip download --only-binary=:all: --dest artifacts/fixture-tools/wheels gguf==0.19.0
& artifacts/fixture-tools/venv/Scripts/python.exe -m pip install --no-index --find-links artifacts/fixture-tools/wheels gguf==0.19.0
& artifacts/fixture-tools/venv/Scripts/python.exe tools/test-fixtures/generate_gguf_fixtures.py --output tests/fixtures/gguf --wheel-directory artifacts/fixture-tools/wheels
```

Reproduction with the committed lock (substitute any CPython 3.12 executable in the venv creation command):

```powershell
& artifacts/fixture-tools/venv/Scripts/python.exe -m pip download --index-url https://pypi.org/simple --only-binary=:all: --require-hashes -r tools/test-fixtures/reference-tool-win-py312.lock --dest artifacts/fixture-tools/wheels
& artifacts/fixture-tools/venv/Scripts/python.exe -m pip install --no-index --find-links artifacts/fixture-tools/wheels --require-hashes -r tools/test-fixtures/reference-tool-win-py312.lock
& artifacts/fixture-tools/venv/Scripts/python.exe tools/test-fixtures/generate_gguf_fixtures.py --output tests/fixtures/gguf --wheel-directory artifacts/fixture-tools/wheels
dotnet run --project tests/Maomi.LLM.Runtime.Tests -c Release -- --suite fixture-manifest --fixtures tests/fixtures
```

The generator rewrites the binary assets and manifest, and requires the downloaded wheel directory to match the committed lock hashes and installed versions. It does not rewrite the lock. No Python, numpy or gguf dependency is introduced into Runtime/CLI or the production exporter. Normal C# fixture verification runs offline and needs none of these tools.

## Negative descendants and future reader contract

All 24 negative files derive from the literal manual sample, using standard-library byte slicing, integer packing and directory splicing; they do not use the official writer or a runtime implementation. `manifest.json` contains the per-file digest/length/error/description, including exact mutated values. Header counts and alignment are recomputed after structural splices, avoiding unintended earlier failures where practicable.

| Cases | Expected reader result |
| --- | --- |
| Header/string/directory/data truncation | `TruncatedFile` |
| Tensor/metadata count 16,385, string byte length 1,048,577 | `LimitExceeded`, before allocation or reading missing payload |
| Duplicate metadata key, duplicate tensor name with disjoint complete ranges | `InvalidFormat` |
| Distinct tensor names with overlapping complete ranges | `InvalidFormat` |
| Unknown metadata type `0xffffffff` | `InvalidFormat` |
| Unknown tensor type `0xffffffff` | `UnsupportedTensorType` (future capability report Partial) |
| Relative offset 1, zero dimension, zero dimension count, product 2^63 × 2 | `InvalidFormat` |
| alignment 0, alignment 10, alignment as INT32 rather than UINT32 | `InvalidFormat` |
| alignment 8192 (complete 8192-aligned padding and payload) | `LimitExceeded` under default maximum 4096 |
| Version 2, valid big-endian v3, split.count:uint16=2 | `UnsupportedVersion`, `UnsupportedEndian`, `UnsupportedSplitModel` respectively |
| Incorrect magic | `InvalidFormat` |

These are promised outcomes for Task 3, not observed production-parser results. Full metadata scalar/array/depth/cumulative allocation boundaries, strict UTF-8, every truncation position, overflow in absolute offset/alignment arithmetic and quantized row rules remain for Task 3 tests. No claim of complete GGUF validation follows from this asset suite.
