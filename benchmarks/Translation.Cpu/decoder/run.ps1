[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Driver,
    [Parameter(Mandatory)][string]$Models,
    [Parameter(Mandatory)][string]$Gguf,
    [string]$HunyuanGguf,
    [Parameter(Mandatory)][string]$Output,
    [string]$Corpus,
    [int]$Rounds = 3,
    [int]$Permits = 2,
    [long]$Mask = 786432,
    [string[]]$Families = @('Plamo', 'Hunyuan', 'IndexTranslate'),
    [string[]]$Formats = @('bf16', 'q8_0', 'q4_k', 'q4_k_m')
)
$ErrorActionPreference = 'Stop'
$native = @{ Plamo = 'plamo-3-translate-0.8b'; Hunyuan = 'hy-mt3-1.8b'; IndexTranslate = 'index-translate-2b' }
$originalMask = $env:TRANSLATION_CPU_MASK
try {
    $env:TRANSLATION_CPU_MASK = $Mask
    $directory = New-Item -ItemType Directory -Path $Output -Force
    foreach ($format in $Formats) {
        foreach ($family in $Families) {
            $file = if ($format -eq 'bf16') { "$Models/$($native[$family])/model.safetensors" }
                    elseif ($HunyuanGguf -and $family -eq 'Hunyuan' -and $format -ne 'q4_k_m') { "$HunyuanGguf/$format.gguf" }
                    else { "$Gguf/$family/$format.gguf" }
            $log = Join-Path $directory.FullName "$family-$format.jsonl"
            if (Test-Path -LiteralPath $log) { throw "Output already exists: $log" }
            $arguments = @($Driver, $family, $file, $Permits, $Rounds)
            if ($Corpus) { $arguments += $Corpus }
            & dotnet @arguments > $log
            if ($LASTEXITCODE) { throw "Failed $family $format" }
        }
    }
}
finally {
    $env:TRANSLATION_CPU_MASK = $originalMask
}
