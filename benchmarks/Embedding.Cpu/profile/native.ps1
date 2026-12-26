param(
    [string]$Models = "G:/models/maomi-bench",
    [string]$Mini = "F:/workspace/maomi_llm/artifacts/models/embedding/model.safetensors",
    [ValidateSet('avx2','portable','all')][string]$Target = 'all'
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../../..").Path
$project = "Maomi.LLM.Embedding.Packed.Tests"
$artifacts = Join-Path $root 'artifacts/bert-native'
$cpu = [System.Diagnostics.Process]::GetCurrentProcess()
$oldMask = $cpu.ProcessorAffinity
$oldCount = $env:DOTNET_PROCESSOR_COUNT
try {
    $cpu.ProcessorAffinity = 0x100
    $env:DOTNET_PROCESSOR_COUNT = '1'
    foreach ($mode in 'avx2','portable') {
        if ($Target -ne 'all' -and $Target -ne $mode) { continue }
        $isa = @()
        $flags = @('native')
        if ($mode -eq 'avx2') {
            $isa += '-p:IlcInstructionSet=avx2'
            $flags += 'require-fma'
        }
        $build = Join-Path $artifacts "$mode/build"
        $dest = Join-Path $artifacts "$mode/native"
        dotnet publish "$root/tests/$project" -m:1 -c Release -f net11.0 -r win-x64 -p:OS=Windows_NT -p:UseSharedCompilation=false -p:IlcSingleThreaded=true -p:PublishAot=true @isa --artifacts-path $build -o $dest
        if ($LASTEXITCODE -ne 0) { throw "AOT $mode build failed." }
        $exe = Join-Path $dest "$project.exe"
        $hash = (Get-FileHash $exe -Algorithm SHA256).Hash
        "$hash  $project.exe" | Set-Content "$PSScriptRoot/aot-$mode.sha256" -Encoding utf8
        & $exe | Tee-Object -FilePath "$PSScriptRoot/aot-$mode-math.txt"
        if ($LASTEXITCODE -ne 0) { throw "AOT $mode math checks failed." }
        & $exe $Models $Mini '' 1 @flags | Tee-Object -FilePath "$PSScriptRoot/aot-$mode.csv"
        if ($LASTEXITCODE -ne 0) { throw "AOT $mode real-model checks failed." }
        if ((Import-Csv "$PSScriptRoot/aot-$mode.csv").Count -ne 16) { throw "Incomplete checks." }
    }
}
finally {
    $cpu.ProcessorAffinity = $oldMask
    $env:DOTNET_PROCESSOR_COUNT = $oldCount
}
