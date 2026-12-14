param(
    [Parameter(Mandatory)][string]$Assets,
    [Parameter(Mandatory)][string]$Models,
    [string]$Output = (Join-Path $PSScriptRoot 'ReferenceInventory.json')
)
$ErrorActionPreference = 'Stop'
$assetRoot = [IO.Path]::GetFullPath($Assets)
$modelRoot = [IO.Path]::GetFullPath($Models)
function Assert-Hash([string]$Path, [string]$Sha) {
    if ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() -cne $Sha) { throw "Frozen input hash mismatch: $Path" }
}
Assert-Hash (Join-Path $assetRoot 'embedding-ocr-contract.json') '03394da79dd42720ca1a1d64c2058fcd31dcf69b3588d2e1ca36edcc0332087c'
Assert-Hash (Join-Path $assetRoot 'translation/contract.json') 'b0c8d1518c8070e3e1e9aa0cf8e8226caa18cc596f51c89cdaef8d54e9b12c77'
Assert-Hash (Join-Path $assetRoot 'translation/asset-manifest.json') '813fc243f68fe8e5e97be19d4692ad4867b33004749e48b19435a082af6e1016'
$contract = Get-Content -LiteralPath (Join-Path $assetRoot 'embedding-ocr-contract.json') -Raw | ConvertFrom-Json
$translation = Get-Content -LiteralPath (Join-Path $assetRoot 'translation/contract.json') -Raw | ConvertFrom-Json
$translationAssets = Get-Content -LiteralPath (Join-Path $assetRoot 'translation/asset-manifest.json') -Raw | ConvertFrom-Json
$entries = [Collections.Generic.Dictionary[string,object]]::new([StringComparer]::Ordinal)
function Add-Entry([string]$Root, [string]$Path, [long]$Bytes, [string]$Sha) {
    $relative = $Path.Replace('\','/')
    if ($relative.StartsWith('/') -or $relative.Contains(':') -or $relative.Split('/') -contains '..') { throw "Invalid relative input: $Path" }
    $key = "$Root/$relative"
    if ($entries.ContainsKey($key)) {
        if ($entries[$key].sha256 -cne $Sha -or $entries[$key].bytes -ne $Bytes) { throw "Conflicting input: $key" }
    } else { $entries.Add($key, [ordered]@{root=$Root; path=$relative; bytes=$Bytes; sha256=$Sha}) }
}
foreach ($file in $contract.files) { Add-Entry 'assets' $file.path $file.bytes $file.sha256 }
# Historical index predates the final translation re-export. Record one exact,
# authorized evidence supersession; never change the original index or log.
$logKey = 'assets/translation/export-gguf.log'
if ($entries[$logKey].sha256 -cne '93d9be60680b4f513812674e134541203ac64225283bcc2b8baf3ba26ccfb15f') { throw 'Unexpected old translation log SHA' }
Assert-Hash (Join-Path $assetRoot 'translation/export-gguf.log') '3f0f1aae87d3113c3e4c96de4dbb7e1f35b217aacf1589c0f40d59eb278f119a'
$entries[$logKey] = [ordered]@{root='assets'; path='translation/export-gguf.log'; bytes=160; sha256='3f0f1aae87d3113c3e4c96de4dbb7e1f35b217aacf1589c0f40d59eb278f119a'}
function Add-LocalAsset([string]$Relative) {
    # Frozen indexed expectations take precedence even when local evidence drifted.
    if ($entries.ContainsKey('assets/' + $Relative.Replace('\','/'))) { return }
    $full = Join-Path $assetRoot $Relative
    Add-Entry 'assets' $Relative (Get-Item -LiteralPath $full).Length (Get-FileHash -LiteralPath $full -Algorithm SHA256).Hash.ToLowerInvariant()
}
Add-LocalAsset 'embedding-ocr-contract.json'
Add-LocalAsset 'embedding-ocr-contract.md'
# All original translation evidence, excluding the environment and cache. This is an
# inventory of externally supplied frozen research, not a supported download tool.
foreach ($file in (Get-ChildItem -LiteralPath (Join-Path $assetRoot 'translation') -File)) {
    Add-LocalAsset ('translation/' + $file.Name)
}
foreach ($file in (Get-ChildItem -LiteralPath (Join-Path $assetRoot 'translation/sources') -File -Recurse)) {
    Add-LocalAsset ([IO.Path]::GetRelativePath($assetRoot, $file.FullName).Replace('\','/'))
}
foreach ($model in $contract.models) {
    $path = $model.path.Replace('\','/')
    if (-not $path.StartsWith('artifacts/models/', [StringComparison]::Ordinal)) { throw "Unexpected model path: $path" }
    Add-Entry 'models' $path.Substring('artifacts/models/'.Length) $model.bytes $model.sha256
}
foreach ($model in $translationAssets.files) {
    $path = $model.path.Replace('\','/')
    if (-not $path.StartsWith('artifacts/models/', [StringComparison]::Ordinal)) { throw "Unexpected model path: $path" }
    Add-Entry 'models' $path.Substring('artifacts/models/'.Length) $model.size $model.sha256
}
# Never resolve the absolute Windows paths recorded in original GGUF manifests.
$gguf = @(
    @('gguf/minilm-l6-v2-f32.gguf',91317984,'a479633e1b70d61f6cecc720542e0e7aeaa4c7dae021c526a7be855223d6b62f'),
    @('gguf/rec-f32.gguf',11073792,'746e754d7e22c53661708a8e620f1c44d6da8d4fc963dd8281271db0b12300e7'),
    @('gguf/det320-f32.gguf',4924000,'2fdd3a1272b98c4032e61a59f315bd81c04888e0874f81b00a3862e30f982b5c'),
    @('gguf/det640-f32.gguf',4924160,'c7d6b88718477de911c3cc83cc403627811778809219d3a6dabab65e90df3fd4'),
    @('opus-mt-en-zh/maomi-marian-en-zh-f16.gguf',159865952,'a341c486ce21b26f81f62b5ec3223d00132ad08342e3119c6e6befb8ad335fbd'),
    @('opus-mt-en-zh/maomi-marian-en-zh-q8_0.gguf',87377792,'5abeccb151d6778d8cb632367d038fc7b8d345af469a573833185afaf637a2b2')
)
foreach ($file in $gguf) { Add-Entry 'models' $file[0] $file[1] $file[2] }
$mini = $contract.models | Where-Object repo -EQ 'sentence-transformers/all-MiniLM-L6-v2' | Select-Object -First 1
$ocr = $contract.models | Where-Object repo -EQ 'SWHL/RapidOCR' | Select-Object -First 1
$keys = [string[]]@($entries.Keys)
[Array]::Sort($keys, [StringComparer]::Ordinal)
$inventory = [ordered]@{
    version=1
    command='pwsh -NoProfile -File tests/Maomi.LLM.RealModel.Tests/BuildReferenceInventory.ps1 -Assets artifacts/model-research -Models artifacts/models'
    sources=@(
        [ordered]@{repository=$mini.repo; revision=$mini.revision; license='Apache-2.0 (model card/API; no independent LICENSE at frozen revision)'; evidence='docs/models/embedding-reference.md'},
        [ordered]@{repository=$ocr.repo; revision=$ocr.revision; license='Apache-2.0 (RapidOCR/PaddleOCR notices retained; training rights not independently audited)'; evidence='docs/models/ocr-rec-reference.md; docs/models/ocr-det-reference.md; RapidOCR c4aa417d73cbf3f64fba9f03ab04f2416757624b; PaddleOCR 5cf92330404ea5860077b488557bdce2268e980e'},
        [ordered]@{repository=$translation.repository; revision=$translation.revision; license='Apache-2.0 model; FLORES-200 CC-BY-SA-4.0; authored boundary CC0'; evidence='docs/models/translation-reference.md; translation/source-manifest.json; translation/corpus-manifest.json'}
    )
    supersessions=@(
        [ordered]@{
            path='translation/export-gguf.log'; bytes=160
            original_sha256='93d9be60680b4f513812674e134541203ac64225283bcc2b8baf3ba26ccfb15f'
            current_sha256='3f0f1aae87d3113c3e4c96de4dbb7e1f35b217aacf1589c0f40d59eb278f119a'
            reason='The 246-entry embedding/OCR index froze before final translation export corrected Q8 maxabs/127 and round-away quantization, legal architecture and tokenizer blobs. Final re-export rewrote only this indexed log. Original index and current log preserved; no model/numeric quality tolerance changed.'
            final_f16_sha256='a341c486ce21b26f81f62b5ec3223d00132ad08342e3119c6e6befb8ad335fbd'
            final_q8_sha256='5abeccb151d6778d8cb632367d038fc7b8d345af469a573833185afaf637a2b2'
        }
    )
    files=@(foreach ($key in $keys) { $entries[$key] })
}
$json = ($inventory | ConvertTo-Json -Depth 8).Replace("`r`n","`n") + "`n"
[IO.File]::WriteAllText([IO.Path]::GetFullPath($Output), $json, [Text.UTF8Encoding]::new($false))
Write-Output "Inventory entries=$($entries.Count) SHA256=$((Get-FileHash -LiteralPath $Output -Algorithm SHA256).Hash.ToLowerInvariant())"
