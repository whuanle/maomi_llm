# Run from the repository root with two compatible sets of model DLLs.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Models,
    [Parameter(Mandatory)][string]$Baseline,
    [Parameter(Mandatory)][string]$Candidate,
    [Parameter(Mandatory)][string]$Output,
    [ValidateRange(1,100)][int]$Rounds = 2,
    [ValidateRange(1,64)][int]$Permits = 4,
    [ValidateSet('Hunyuan','Plamo','IndexTranslate')]
    [string[]]$Families = @('Hunyuan','Plamo','IndexTranslate')
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Output) { throw 'Select a fresh output directory.' }
$root = (New-Item -ItemType Directory -Path $Output).FullName
$paths = @{
    Hunyuan = "$Models/hy-mt3-1.8b/maomi-hunyuan-bf16"
    Plamo = "$Models/plamo-3-translate-0.8b/maomi-plamo-bf16/reference-v2-contextual-decoder"
    IndexTranslate = "$Models/index-translate-2b/maomi-indextranslate-bf16/reference-v2-standalone-config"
}
$symbols = @{ Hunyuan = 'HUNYUAN'; Plamo = 'PLAMO'; IndexTranslate = 'INDEX_TRANSLATE' }
foreach ($family in $Families) {
    $driver = "$root/driver-$family"
    dotnet build "$PSScriptRoot/hunyuan-decode-batch.cs" -c Release -p:SelfContained=false -p:PublishAot=false -p:NuGetAudit=false "-p:DefineConstants=$($symbols[$family])" -o $driver -v:q
    if ($LASTEXITCODE) { throw "Failed to build $family benchmark" }
    $dll = "Maomi.LLM.Runtime.Translation.$family.dll"
    foreach ($version in 'old','new') {
        $dir = (New-Item -ItemType Directory -Path "$root/$family-$version").FullName
        Copy-Item "$driver/*" $dir
        $source = if ($version -eq 'old') { $Baseline } else { $Candidate }
        Copy-Item -LiteralPath "$source/$dll" -Destination $dir -Force
    }
}
foreach ($family in $Families) {
    $run = 0
    foreach ($version in 'old','new','new','old') {
        $run++
        $tag = "$root/$family-$run-$version"
        dotnet "$root/$family-$version/hunyuan-decode-batch.dll" $paths[$family] $Permits $Rounds batch > "$tag.csv" 2> "$tag.log"
        if ($LASTEXITCODE) { throw "Batch failed, see $tag.log" }
        if ((Get-FileHash -LiteralPath "$tag.log").Hash -ne (Get-FileHash -LiteralPath "$root/$family-1-old.log").Hash) {
            throw "$family output mismatch in $tag.log"
        }
        Write-Output "$family $run $version"
        Get-Content -LiteralPath "$tag.csv" -Tail 1
    }
}
