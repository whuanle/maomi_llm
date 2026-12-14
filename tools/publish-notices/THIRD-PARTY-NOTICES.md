# Third-party provenance for Maomi CLI

The JEV reference model format and fixed-point algorithm follow llm.asm commit
31ec3af03ce17c3179488357e24adcf0b3db738e, https://github.com/alesha-pro/llm.asm.
The original MIT notice is preserved in llm-asm-LICENSE.txt (copied unchanged from
tests/fixtures/jev/llm-asm-LICENSE.txt). Model files are distributed separately;
this package includes no reference weights or Python development tools.

This Windows x64 NativeAOT build includes .NET/BCL runtime components from .NET
10.0.11, upstream dotnet/dotnet commit e2f47b0110ed922f21a1522da67279133ce28f32.
dotnet-LICENSE.txt is copied unchanged from
Microsoft.NETCore.App.Runtime.NativeAOT.win-x64 10.0.11 LICENSE.TXT.
dotnet-THIRD-PARTY-NOTICES.txt is copied unchanged from
runtime.win-x64.Microsoft.DotNet.ILCompiler 10.0.11 THIRD-PARTY-NOTICES.TXT.
Both NuGet packages identify MIT licensing and that source revision in their
package metadata. These notices do not assign a license to Maomi's own code.

Windows system DLLs and UCRT are operating-system components, not included files.
See docs/benchmarks/gguf-jev-validation.md in the source distribution for the
measured dynamic dependencies and package inventory.
