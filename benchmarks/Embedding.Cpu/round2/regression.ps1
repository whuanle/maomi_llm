param([string]$Lab='G:/embed-lab',[string]$Work='G:/embed-r2/tests',[string]$Refs='F:/workspace/maomi_llm/artifacts/embedding-community-current-20261209/qualified-final/reference')
$ErrorActionPreference='Stop'
(Get-Process -Id $PID).ProcessorAffinity=0x300
$env:DOTNET_PROCESSOR_COUNT='2'
$env:DOTNET_TieredCompilation='0'
function Invoke-EmbeddingCheck([string]$Project,[string[]]$Options) {
    $dll=Join-Path $Work "bin/$Project/release/$Project.dll"
    dotnet $dll @Options
    if ($LASTEXITCODE) { throw "Failed $Project" }
}
foreach ($project in 'Maomi.LLM.Runtime.Embedding.Tests','Maomi.LLM.Embedding.Cpu.Tests','Maomi.LLM.Embedding.Packed.Tests','Maomi.LLM.Embedding.Community.Tests','Maomi.LLM.Embedding.Web.Tests') {
    dotnet build "$PSScriptRoot/../../../tests/$project" -m:1 -c Release -p:NuGetAudit=false -p:UseSharedCompilation=false --artifacts-path $Work
    if ($LASTEXITCODE) { throw "Build failed $project" }
    switch ($project) {
        'Maomi.LLM.Embedding.Packed.Tests' {
            Invoke-EmbeddingCheck $project @()
            foreach ($mode in 'auto','no-fma','strict') {
                Invoke-EmbeddingCheck $project @("$Lab/models","$Lab/models/minilm-l6-v2/model.safetensors",'','2',$mode)
            }
        }
        'Maomi.LLM.Embedding.Community.Tests' {
            Invoke-EmbeddingCheck $project @('--root',"$Lab/models",'--reference',$Refs,'--suite','all','--mode','auto','--fma','auto','--packed','true','--json',"$Work/encoders.json")
        }
        'Maomi.LLM.Embedding.Web.Tests' {
            Invoke-EmbeddingCheck $project @("$Lab/models",'bge-small-zh-v1.5','minilm-l6-v2','all-mpnet-base-v2')
        }
        default { Invoke-EmbeddingCheck $project @() }
    }
}
