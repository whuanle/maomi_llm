# Translation packages by model family

Translation algorithms belong to independently versioned family packages. An application references the families it needs and explicitly composes their adapters through Core. Core continues to own loading protocols, budgets, mappings, synchronous leases/sessions, scheduling and general operators.

| Package | Responsibility | Current status |
|---|---|---|
| `Maomi.LLM.Runtime` | Generic loading/execution primitives; empty default adapter registry | Implemented |
| `Maomi.LLM.Runtime.Translation.Marian` | Marian schema, SentencePiece tokenizer, encoder/decoder, KV cache, decoding and its tests | Implemented for the frozen OPUS en-zh profile, F32/F16/Q8_0 |
| `Maomi.LLM.Runtime.Translation.Nllb` | A future NLLB family implementation and its validation | Naming example only; no package or executable support is shipped |
| `Maomi.LLM.Runtime.Translation.Hunyuan` | A future Hunyuan/Hy-MT family implementation and its validation | Naming example only; no package or executable support is shipped |

There is no umbrella `Maomi.LLM.Runtime.Translation` implementation or implicit registration of every family. Marian references only Core. Other families must not reference Marian merely to reuse its tokenizer/graph/cache internals. A shared interface-only package can be introduced when a real multi-family consumer needs one; it should contain contracts, without model algorithms, switches or automatic family loading.

## Family boundaries

- A family owns configuration/profile validation, parameter bindings, tokenizer, numerical graph, cache layout, decoding, unsupported cases, benchmarks and real-model quality gates.
- Different precisions of one network stay in the same family package. New configurations or parameter sizes require explicit supported profiles and verification; a family name alone does not certify arbitrary checkpoints.
- Architecture changes get their own implementation and model-specific tests. Avoid a common base executor with architecture conditionals or flags for every model's mathematical differences.
- Reuse Core operators only where their actual mathematical contract matches. Introduce a common primitive after independent families need it, without moving model policy into Core.
- Models remain external assets. This package rename does not alter GGUF architecture `maomimarian`, profile `maomi-marian`, weights, tokenizer blobs, numerical gates or model SHA.

## Marian public API

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Translation.Marian;

var loader = new ModelLoader(new() { MaxControlledBytes = 512L * 1024 * 1024 },
    adapters: new ModelAdapterRegistry(MarianTranslationRuntime.Adapter));
using var model = loader.Load("maomi-marian-en-zh-f16.gguf");
using MarianTranslationSession session = model.CreateMarianTranslationSession(
    new MarianTranslationSessionOptions { MaxNewTokens = 160 });
MarianTranslationResult result = session.Run("The server uses TCP port 8080.");
Console.WriteLine(result.Text);
```

Migration from the earlier alpha implementation:

| Earlier identity | Family identity |
|---|---|
| `Maomi.LLM.Runtime.Translation` package/project | `Maomi.LLM.Runtime.Translation.Marian` |
| `Maomi.LLM.Runtime.Models.Translation` namespace | `Maomi.LLM.Runtime.Models.Translation.Marian` |
| `TranslationRuntime.Adapter` | `MarianTranslationRuntime.Adapter` |
| `CreateTranslationSession()` | `CreateMarianTranslationSession()` |
| `TranslationSession[Options]`, `TranslationResult` | `MarianTranslationSession[Options]`, `MarianTranslationResult` |

Consumers update their package reference and using/factory names. The previous alpha umbrella assembly is not required. Both benchmark entry points retain `--translation`; they now explicitly register Marian. Numeric results and known Hello/email model defects remain unchanged. Previous qualification evidence is retained with its original assembly identity; new migration verification is under `artifacts/translation-marian/`.
