param(
    [Parameter(Mandatory)] [string] $Model,
    [Parameter(Mandatory)] [string[]] $Inputs,
    [Parameter(Mandatory)] [string] $Output,
    [int] $Threads = 1,
    [int] $Repetitions = 12,
    [ValidateSet(40, 512)] [int] $BudgetMiB = 512,
    [ValidateSet('Jit', 'NativeAot', 'NativeAotV3')] [string] $Runtime = 'Jit',
    [switch] $AllowGeneric,
    [switch] $Disassemble
)

$ErrorActionPreference = 'Stop'
$project = Join-Path $PSScriptRoot 'Maomi.LLM.Yolo.KernelBenchmarks.csproj'
$runner = Join-Path $PSScriptRoot 'bin/Release/net11.0/Maomi.LLM.Yolo.KernelBenchmarks.dll'
$checker = Join-Path $PSScriptRoot 'graph_profile.py'
$metadata = Get-Content -Raw -LiteralPath (Join-Path $Model 'meta.json') | ConvertFrom-Json
$onnx = Join-Path $Model $metadata.onnx.name
if ($Repetitions -lt $Inputs.Count) { throw 'Request at least one iteration per input.' }
if (Test-Path -LiteralPath $Output) { throw 'Choose a new output directory for every run.' }
New-Item -ItemType Directory -Path $Output | Out-Null
if ($Runtime -eq 'Jit') {
    dotnet build $project -f net11.0 -c Release --no-restore -m:2 -p:UseSharedCompilation=false -nodeReuse:false
    $command = 'dotnet'
    $arguments = @($runner)
}
else {
    if ($Disassemble) { throw 'JitDisasm requires the Jit runtime.' }
    $rid = [System.Runtime.InteropServices.RuntimeInformation]::RuntimeIdentifier
    if ($rid -notin 'win-x64', 'linux-x64') { throw "Unsupported Native AOT host $rid." }
    $target = Join-Path $Output 'publish'
    $build = Join-Path $Output 'build'
    $isa = @()
    if ($Runtime -eq 'NativeAotV3') { $isa = @('-p:IlcInstructionSet=x86-64-v3') }
    dotnet publish $project -f net11.0 -c Release -r $rid -p:PublishAot=true @isa -m:2 -p:UseSharedCompilation=false -nodeReuse:false --artifacts-path $build -o $target
    $runner = Join-Path $target 'Maomi.LLM.Yolo.KernelBenchmarks'
    if ($rid -eq 'win-x64') { $runner += '.exe' }
    $command = $runner
    $arguments = @()
}
if ($LASTEXITCODE) { throw 'Build failed.' }
if ($AllowGeneric) { $arguments += '--allow-generic' }

$originalTiering = $env:DOTNET_TieredCompilation
$originalFilter = $env:DOTNET_JitDisasm
$originalOutput = $env:DOTNET_JitStdOutFile
try {
    $env:DOTNET_TieredCompilation = '0'
    if ($Disassemble) {
        $env:DOTNET_JitDisasm = '*YoloV8Convolution:*'
        $env:DOTNET_JitStdOutFile = Join-Path $Output 'kernels.asm'
    }
    & $command @arguments $Model $Output $Threads $Repetitions $BudgetMiB @Inputs | Tee-Object -FilePath (Join-Path $Output 'run.log')
    if ($LASTEXITCODE) { throw 'Kernel benchmark failed.' }
}
finally {
    $env:DOTNET_TieredCompilation = $originalTiering
    $env:DOTNET_JitDisasm = $originalFilter
    $env:DOTNET_JitStdOutFile = $originalOutput
}

$generic = [bool](Select-String -LiteralPath (Join-Path $Output 'run.log') -Pattern '^specialized=False ')
$info = [ordered]@{
    mode = $Runtime
    specialized = -not $generic
    model = $metadata.onnx.sha256
    threads = $Threads
    budget_mib = $BudgetMiB
    repetitions = $Repetitions
    logical_cpu_mask = [System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity.ToInt64()
    sdk = (dotnet --version)
    runtime = (dotnet --list-runtimes | Select-String '^Microsoft.NETCore.App 11' | ForEach-Object { $_.Line })
    os = [System.Runtime.InteropServices.RuntimeInformation]::OSDescription
    inputs = $Inputs | ForEach-Object { Split-Path -Leaf $_ }
    files = Get-ChildItem (Join-Path $PSScriptRoot '../../src/Maomi.LLM.Runtime.Vision.Yolo/YoloV8*.cs'),
        (Join-Path $PSScriptRoot '../../src/Maomi.LLM.Runtime.Vision.Yolo/YoloRuntime.cs'),
        (Join-Path $PSScriptRoot 'Program.cs'), $runner, $PSCommandPath, $checker |
        ForEach-Object { [ordered]@{ path = $_.Name; sha256 = (Get-FileHash -LiteralPath $_.FullName).Hash } }
}
$info | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $Output 'environment.json')
$flags = @()
if ($generic) { $flags = @('--generic') }
elseif ($BudgetMiB -eq 40) { $flags = @('--direct') }
python $checker $onnx $Output @Inputs @flags
if ($LASTEXITCODE) { throw 'Graph inspection or output comparison failed.' }
