[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Driver,
    [Parameter(Mandatory)][string]$Models,
    [Parameter(Mandatory)][string]$Output,
    [long]$Mask = 196608
)
$ErrorActionPreference = 'Stop'
$original = @($env:DECODER_WARMUP, $env:DECODER_DIRECTION, $env:TRANSLATION_CPU_MASK)
try {
    foreach ($direction in 'en-zh','zh-en') {
        $env:DECODER_DIRECTION = $direction
        $env:DECODER_WARMUP = (Get-Content "$PSScriptRoot/../reference/data/warmup.$direction.jsonl" -Encoding UTF8 -TotalCount 1 | ConvertFrom-Json).text
        $path = New-Item -Path "$Output/$direction" -ItemType Directory -Force
        $cases = Get-Content "$PSScriptRoot/../reference/data/business.$direction.jsonl" -Encoding UTF8 | ConvertFrom-Json
        $corpus = Join-Path $path.FullName 'requests.jsonl'
        $cases | Where-Object { $_.id -in @("business.12.$direction", "business.15.$direction") } |
            ForEach-Object { ConvertTo-Json -InputObject @($_.text) -Compress } |
            Set-Content $corpus -Encoding utf8NoBOM
        & "$PSScriptRoot/run.ps1" -Driver $Driver -Models $Models -Gguf $Models -Output $path.FullName -Corpus $corpus -Rounds 1 -Mask $Mask -Formats bf16
    }
}
finally {
    $env:DECODER_WARMUP, $env:DECODER_DIRECTION, $env:TRANSLATION_CPU_MASK = $original
}
