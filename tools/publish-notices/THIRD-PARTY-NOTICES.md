# Third-party provenance for Maomi CLI

The JEV reference model format and fixed-point algorithm follow llm.asm commit
31ec3af03ce17c3179488357e24adcf0b3db738e, https://github.com/alesha-pro/llm.asm.
The original MIT notice is preserved in llm-asm-LICENSE.txt (copied unchanged from
tests/fixtures/jev/llm-asm-LICENSE.txt). Model files are distributed separately;
this package includes no reference weights or Python development tools.

This Windows x64 NativeAOT build includes .NET/BCL runtime components from .NET
11.0.0, upstream dotnet/dotnet commit 297acf930fb0f5c07fd4e51d78e521b4ad2e5d1f.
dotnet-LICENSE.txt is copied unchanged from
Microsoft.NETCore.App.Runtime.NativeAOT.win-x64 11.0.0 LICENSE.TXT.
dotnet-THIRD-PARTY-NOTICES.txt is copied unchanged from
runtime.win-x64.Microsoft.DotNet.ILCompiler 11.0.0 THIRD-PARTY-NOTICES.TXT.
Both NuGet packages identify MIT licensing and that source revision in their
package metadata. These notices do not assign a license to Maomi's own code.

Windows system DLLs and UCRT are operating-system components, not included files.
See docs/benchmarks/gguf-jev-validation.md in the source distribution for the
measured dynamic dependencies and package inventory.
