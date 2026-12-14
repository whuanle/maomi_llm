# Hunyuan public consumer

Standalone public-API-only console consumer. Requires .NET 10, the pinned real
BF16 export directory (model/config/export-manifest) and immutable Hunyuan
`reference-v1`. Missing or changed assets fail. It runs Hello limit=1 and the
complete original FLORES 0001 output, checks IDs/text/counts/cache, invalid-language
rollback, event ownership/revision/terminal semantics, 16 event mutations,
immutable result survival and final controlled ledgers zero.

Run from the repository root in PowerShell, with a fresh build path:

```powershell
$hunyuan = 'artifacts/marian-inference-migration/20261209-01a25999/community-native/hunyuan'
$build = Join-Path $hunyuan ('consumer-build-' + [guid]::NewGuid().ToString('N'))
dotnet build tests/Maomi.LLM.Hunyuan.PublicConsumer/Maomi.LLM.Hunyuan.PublicConsumer.csproj -c Release --artifacts-path $build
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
dotnet "$build/bin/Maomi.LLM.Hunyuan.PublicConsumer/release/Maomi.LLM.Hunyuan.PublicConsumer.dll" G:/models/maomi-bench/hy-mt3-1.8b/maomi-hunyuan-bf16 "$hunyuan/reference-v1"
if ($LASTEXITCODE -ne 0) { throw 'Consumer failed' }
```

For a fresh portable Windows x64 AOT publish/run:

```powershell
$aotBuild = Join-Path $hunyuan ('consumer-aot-build-' + [guid]::NewGuid().ToString('N'))
$publish = Join-Path $hunyuan ('consumer-aot-publish-' + [guid]::NewGuid().ToString('N'))
dotnet publish tests/Maomi.LLM.Hunyuan.PublicConsumer/Maomi.LLM.Hunyuan.PublicConsumer.csproj -c Release -r win-x64 -p:PublishAot=true -p:OS=Windows_NT --artifacts-path $aotBuild -o $publish
if ($LASTEXITCODE -ne 0) { throw 'Publish failed' }
& "$publish/Maomi.LLM.Hunyuan.PublicConsumer.exe" G:/models/maomi-bench/hy-mt3-1.8b/maomi-hunyuan-bf16 "$hunyuan/reference-v1"
if ($LASTEXITCODE -ne 0) { throw 'AOT consumer failed' }
```

Task 4 already executed equivalent commands: JIT build-v4/run-v3 observed
.NET 10.0.11 AVX2/FMA=true, DynamicCode=true; AOT build/run-v3 observed .NET 10.0.15
Scalar/FMA=false, DynamicCode=false. This is a public smoke test, not full scalar
or AOT corpus qualification. Original logs, per-build DLL/PDB and ILC source
bindings are in `hunyuan/acceptance`; no Task 5 AOT rerun was necessary for docs.
The complete three-entry public example is in
migration documentation（本地资料）.
