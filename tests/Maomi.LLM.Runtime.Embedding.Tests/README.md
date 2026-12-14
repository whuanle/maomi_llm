# Embedding public contract tests

This BCL executable references only `Maomi.LLM.Runtime.Embedding` and tests its public API. It has no model assets, Core dependency or friend-assembly access. It checks ownership from array and stack-span sources, read-only vectors, empty/nonfinite/negative-count rejection, public session/options use, and BCL-only assembly references.

Run the untrimmed JIT test assembly so dependency metadata remains inspectable:

```powershell
dotnet run --project tests/Maomi.LLM.Runtime.Embedding.Tests -c Release
```

The test executable sets `IsAotCompatible=false` because `Assembly.GetReferencedAssemblies` inspects untrimmed metadata. Production contracts and MiniLM retain the repository's AOT compatibility setting. Inference quality belongs to the existing MiniLM suites in `Maomi.LLM.Runtime.Tests` and `Maomi.LLM.RealModel.Tests`.
