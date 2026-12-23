param([Parameter(Mandatory)][string]$CliPath)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$cli = (Resolve-Path $CliPath).Path
$model = Join-Path $root 'tests/fixtures/jev/maomi-jev-reference.gguf'
$temp = Join-Path $root ('artifacts/cli-tests-' + [Guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($temp)
$script:passed = 0
function Invoke-Cli([string[]]$Arguments, [int]$Exit, [int]$Lines = -1) {
    $start = [Diagnostics.ProcessStartInfo]::new()
    $start.FileName = if ($cli.EndsWith('.dll')) { 'dotnet' } else { $cli }
    if ($cli.EndsWith('.dll')) { $start.ArgumentList.Add($cli) }
    foreach ($arg in $Arguments) { $start.ArgumentList.Add($arg) }
    $start.UseShellExecute = $false; $start.CreateNoWindow = $true
    $start.RedirectStandardOutput = $true; $start.RedirectStandardError = $true
    $process = [Diagnostics.Process]::Start($start)
    $stdout = $process.StandardOutput.ReadToEndAsync(); $stderr = $process.StandardError.ReadToEndAsync()
    if (-not $process.WaitForExit(60000)) { $process.Kill(); throw 'CLI timeout' }
    $out = $stdout.GetAwaiter().GetResult(); $err = $stderr.GetAwaiter().GetResult()
    $actual = $process.ExitCode; $process.Dispose()
    if ($actual -ne $Exit) { throw "Expected exit $Exit, got $actual; args=$Arguments; stderr=$err" }
    if ($err -match 'Unhandled exception| at Maomi\.| at System\.|StackTrace') { throw "Stack trace: $err" }
    $records = @($out -split '\r?\n' | Where-Object Length -gt 0)
    if ($Lines -ge 0 -and $records.Count -ne $Lines) { throw "Expected $Lines outputs, got $($records.Count)" }
    $script:passed++
    return @{Out=$out; Err=$err; Records=$records}
}
function Event-Case([string]$Name, [string]$Text, [int]$Exit, [int]$Lines=0) {
    $path = Join-Path $temp "$Name.jsonl"
    [IO.File]::WriteAllText($path, $Text, [Text.UTF8Encoding]::new($false))
    return Invoke-Cli @('run-jev',$model,'--events',$path) $Exit $Lines
}
$valid = Invoke-Cli @('inspect',$model,'--json') 0 1
$descriptor = $valid.Out | ConvertFrom-Json
if ($descriptor.format -ne 'Valid' -or $descriptor.compute -ne 'Supported' -or $descriptor.tensors.Count -ne 6 -or $descriptor.weightBytes -ne 22032 -or $descriptor.estimatedSessionWorkspaceBytes -ne 2048) { throw 'Incomplete inspect descriptor' }
[void](Invoke-Cli @('inspect',$model) 0)
foreach ($case in @(@('manual-i8',3),@('version-two',3),@('unknown-tensor-type',3),@('big-endian',3),@('split-model',3),@('truncated-header',1),@('truncated-data',1),@('wrong-magic',1),@('duplicate-key',1),@('tensor-count-limit',4))) {
    $r = Invoke-Cli @('inspect',(Join-Path $root "tests/fixtures/gguf/$($case[0]).gguf"),'--json') $case[1] 1
    $d = $r.Out | ConvertFrom-Json
    if ($d.issues.Count -lt 1 -or -not $d.issues[0].code -or -not $d.issues[0].object -or -not $d.issues[0].message) { throw 'Missing concrete diagnostic' }
}
[void](Invoke-Cli @('inspect',(Join-Path $temp 'missing.gguf'),'--json') 1 1)
if ($IsWindows) {
    $nul = Invoke-Cli @('inspect','NUL','--json') 1 1
    $d = $nul.Out | ConvertFrom-Json
    if ($d.issues[0].code -ne 'IoError' -or $null -ne $d.fileBytes -or $d.compute -ne 'NotEvaluated') { throw 'Device model input must be an unmeasured IO failure' }
    $nulRun = Invoke-Cli @('run-jev','NUL','--events',(Join-Path $root 'tests/fixtures/jev/events.jsonl')) 1 0
    if (($nulRun.Err | ConvertFrom-Json).code -ne 'IoError') { throw 'Device model run must fail with structured IO error' }
}
# Change only a test-local copy; preserve model/vector/manifest assets.
$bytes = [IO.File]::ReadAllBytes($model)
$needle = [Text.Encoding]::ASCII.GetBytes('maomijev')
$offset = -1
for ($i=0; $i -le $bytes.Length-$needle.Length; $i++) {
    if ([Text.Encoding]::ASCII.GetString($bytes,$i,$needle.Length) -ceq 'maomijev') { $offset=$i; break }
}
if ($offset -lt 0) { throw 'Architecture metadata not found' }
[Text.Encoding]::ASCII.GetBytes('unknownx').CopyTo($bytes,$offset)
$unknown = Join-Path $temp 'unknown.gguf'; [IO.File]::WriteAllBytes($unknown,$bytes)
$r = Invoke-Cli @('inspect',$unknown,'--json') 3 1
$d = $r.Out | ConvertFrom-Json
if ($d.architectureStatus -ne 'Unsupported' -or $d.compute -ne 'NotEvaluated') { throw 'Unknown architecture falsely executable' }
[void](Invoke-Cli @('run-jev',$unknown,'--events',(Join-Path $root 'tests/fixtures/jev/events.jsonl')) 3 0)
foreach ($arguments in @(@(),@('inspect'),@('bogus'),@('inspect',$model,'--bad'),@('run-jev',$model,'--events'))) { [void](Invoke-Cli $arguments 2 0) }
$r = Invoke-Cli @('run-jev',$model,'--events',(Join-Path $root 'tests/fixtures/jev/events.jsonl')) 0 5
$expected = @(Get-Content (Join-Path $root 'tests/fixtures/jev/parity_vectors.json') -Raw | ConvertFrom-Json | Where-Object sequence -eq 0)
for ($i=0;$i -lt 5;$i++) {
    $actual = $r.Records[$i] | ConvertFrom-Json
    foreach ($pair in @(@('logits','logit',4),@('scores','scores',4),@('nextState','h_next',32))) {
        $a = $actual.($pair[0]); $e = $expected[$i].($pair[1])
        if ($a -is [string] -or $a.Count -ne $pair[2] -or ($a -join ',') -cne ($e -join ',')) { throw "Step $i $($pair[0]) parity/array failure" }
    }
}
foreach ($case in @(
    @{ Profile = 'jevos-v4-q4'; Mode = 'invalid'; Code = 'InvalidArgument' }
    @{ Profile = 'jevos-v4'; Mode = 'invalid'; Code = 'InvalidArgument' }
    @{ Profile = 'jevos-v5'; Mode = 'invalid'; Code = 'InvalidArgument' }
    @{ Profile = 'verdict-small'; Mode = 'true'; Code = 'UnsupportedProfile' }
    @{ Profile = 'watt-flash'; Mode = 'false'; Code = 'UnsupportedProfile' }
)) {
    $result = Invoke-Cli @('decision', '--profile', $case.Profile, '--model', 'missing.gguf',
        '--input', 'missing.json', '--int8-activations', $case.Mode) 2 0
    if (($result.Err | ConvertFrom-Json).code -ne $case.Code) {
        throw "Unexpected activation argument error for $($case.Profile): $($result.Err)"
    }
}
$one = (Get-Content (Join-Path $root 'tests/fixtures/jev/events.jsonl'))[0]
$f = '0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0'
foreach ($case in @(@('bad-json','{'),@('root-array','[]'),@('root-string','"x"'),@('root-null','null'),@('features-null','{"features":null,"name":""}'),@('features-string','{"features":"x","name":""}'),@('feature-string',('{"features":["1",'+($f.Substring(2))+'],"name":""}')),@('feature-null',('{"features":[null,'+($f.Substring(2))+'],"name":""}')),@('fraction',('{"features":[1.5,'+($f.Substring(2))+'],"name":""}')),@('name-number',('{"features":['+$f+'],"name":1}')),@('name-null',('{"features":['+$f+'],"name":null}')),@('unicode',('{"features":['+$f+'],"name":"\uD800"}')),@('duplicate',('{"features":['+$f+'],"name":"","name":""}')),@('empty',''))) {
    [void](Event-Case $case[0] ($case[1]+"`n") 1)
}
foreach ($case in @(@('short','0'),@('long',($f+',0')),@('range',('128,'+$f.Substring(2))),@('negative',('-129,'+$f.Substring(2))),@('huge',('999999999999999999999,'+$f.Substring(2))))) { [void](Event-Case $case[0] ('{"features":['+$case[1]+'],"name":""}') 4) }
[void](Event-Case 'later-failure' ($one+"`n{`n") 1 1)
[void](Event-Case 'unterminated' $one 0 1)
[void](Event-Case 'crlf' ($one+"`r`n") 0 1)
[void](Event-Case 'valid-unicode' ('{"features":['+$f+'],"name":"中文😀\u0000abc"}') 0 1)
$invalidUtf = Join-Path $temp 'utf8.jsonl'; [IO.File]::WriteAllBytes($invalidUtf,[byte[]]@(255,10))
[void](Invoke-Cli @('run-jev',$model,'--events',$invalidUtf) 1 0)
$boundary = $one + (' ' * (16384-[Text.Encoding]::UTF8.GetByteCount($one)))
[void](Event-Case 'boundary-lf' ($boundary+"`n") 0 1)
[void](Event-Case 'boundary-crlf' ($boundary+"`r`n") 0 1)
[void](Event-Case 'boundary-eof' $boundary 0 1)
[void](Event-Case 'overlong' ($boundary+" `n") 4 0)
[void](Event-Case 'overlong-cr' ($boundary+"`r") 4 0)
[void](Event-Case '10000' (($one+"`n")*10000) 0 10000)
[void](Event-Case '10001' (($one+"`n")*10001) 4 10000)
Write-Output "CLI tests: $script:passed/$script:passed PASS ($cli); temporary evidence: $temp"

