param([Parameter(Mandatory)][string]$JitDll,[Parameter(Mandatory)][string]$NativeExe,[Parameter(Mandatory)][string]$OutputRoot,
    [switch]$RequireInt8)
$ErrorActionPreference='Stop'
if(Test-Path -LiteralPath $OutputRoot){throw 'Use a fresh CLI test directory.'}
New-Item -ItemType Directory -Path $OutputRoot | Out-Null
$cases=@(
    @{profile='jevos-v4';model='G:/models/maomi-bench/jevos-v4/jevos-v4-q8_0.gguf'}
    @{profile='jevos-v4-q4';model='G:/models/maomi-bench/jevos-v4/jevos-v4-q4_k_m.gguf'}
    @{profile='jevos-v5';model='G:/models/maomi-bench/jevos-v5/jevos-v5-q8_0.gguf'}
    @{profile='verdict-small';model='G:/models/maomi-bench/verdict-small/model.safetensors'}
    @{profile='watt-flash';model='G:/models/maomi-bench/watt-flash-0.1/model.safetensors'}
)
$operations = @('tokenize','choose','score','noul')
$results=[Collections.Generic.List[object]]::new()
foreach($native in @($false,$true)){
    foreach($case in $cases){
        foreach($operation in $operations){
            $request=@{operation=$operation;state='I was billed twice. Please refund the duplicate payment.';instructions='Classify the request.';text='Hello.';levels=@('negative','neutral','positive');candidates=@('billing','technical');options=@(@{label='billing';description='Payments and refunds'},@{label='technical';description='Errors and outages'})}
            $name=('{0}-{1}-{2}' -f $native,$case.profile,$operation)
            $file=Join-Path $OutputRoot ($name+'.input.json')
            $request|ConvertTo-Json -Depth 5|Set-Content -LiteralPath $file -Encoding utf8
            $arguments=@('decision','--profile',$case.profile,'--model',$case.model,'--input',$file,'--request-id',$name,'--timeout-ms','120000')
            $output=if($native){& $NativeExe @arguments}else{dotnet $JitDll @arguments}
            $exit=$LASTEXITCODE
            $output|Set-Content (Join-Path $OutputRoot ($name+'.output.json'))
            if($exit -ne 0){throw "CLI invocation failed: $name ($exit)"}
            $value=$output|ConvertFrom-Json
            if($value.status -ne 'Completed' -or $value.requestId -ne $name -or -not $value.taskId -or -not $value.sessionId -or -not $value.modelInstanceId){throw "CLI attribution failure: $name"}
            $results.Add([ordered]@{native=$native;profile=$case.profile;operation=$operation;exit=$exit;taskId=$value.taskId})
        }
    }
    $file = Join-Path $OutputRoot 'int8.input.json'
    @{ operation = 'run'; state = 'The store is closed on Sundays.'; instructions = 'Is the store open on Sunday?' } |
        ConvertTo-Json | Set-Content -LiteralPath $file -Encoding utf8NoBOM
    # These reference probabilities differ from the default activation path.
    $expectedInt8 = @{
        'jevos-v4' = 0.0015369078
        'jevos-v4-q4' = 0.0008964254
        'jevos-v5' = 0.0019468294
    }
    foreach ($case in $cases | Where-Object { $expectedInt8.ContainsKey($_.profile) }) {
        $arguments = @('decision', '--profile', $case.profile, '--model', $case.model,
            '--input', $file, '--int8-activations', 'true')
        $output = if ($native) { & $NativeExe @arguments 2>&1 } else { dotnet $JitDll @arguments 2>&1 }
        $exit = $LASTEXITCODE
        $output | Set-Content (Join-Path $OutputRoot "$native-$($case.profile)-int8.output.json")
        $value = "$output" | ConvertFrom-Json
        if ($exit -eq 0) {
            $probability = $value.output.binary.yesProbability
            if ($value.status -ne 'Completed' -or $null -eq $probability -or
                [Math]::Abs($probability - $expectedInt8[$case.profile]) -gt 0.000001) {
                throw "Unexpected $($case.profile) INT8 result: $output"
            }
        } elseif ($RequireInt8 -or $exit -ne 3 -or $value.code -ne 'UnsupportedInstructionSet') {
            throw "Unexpected $($case.profile) INT8 failure ($exit): $output"
        }
        $results.Add([ordered]@{native=$native; profile=$case.profile; operation='int8'; exit=$exit})
    }
    $file=Join-Path $OutputRoot 'cancel.input.json'
    @{operation='noul';state='Hello.';instructions='Is this a greeting?'}|ConvertTo-Json|Set-Content $file
    foreach($mode in @('cancel','timeout','unsupported','nonseekable','nonseekable-model')){
        $arguments=@('decision','--profile','watt-flash','--model','G:/models/maomi-bench/watt-flash-0.1/model.safetensors','--input',$file,'--request-id',$mode)
        if($mode -eq 'cancel'){$arguments+=@('--cancel-after-ms','0');$expected=5}
        elseif($mode -eq 'timeout'){$arguments+=@('--timeout-ms','0');$expected=6}
        elseif($mode -eq 'unsupported'){@{operation='embedding';state='Hello.'}|ConvertTo-Json|Set-Content $file;$expected=2}
        elseif($mode -eq 'nonseekable'){$index=[Array]::IndexOf($arguments,'--input');$arguments[$index+1]='NUL';$expected=1}
        else{@{operation='noul';state='Hello.';instructions='Greeting?'}|ConvertTo-Json|Set-Content $file;$index=[Array]::IndexOf($arguments,'--model');$arguments[$index+1]='NUL';$arguments+=@('--sha256',('0'*64));$expected=1}
        $output=if($native){& $NativeExe @arguments 2>&1}else{dotnet $JitDll @arguments 2>&1}
        $exit=$LASTEXITCODE
        $output|Set-Content (Join-Path $OutputRoot ("$native-$mode.output.json"))
        if($exit -ne $expected){throw "CLI $mode expected $expected, actual $exit"}
        $results.Add([ordered]@{native=$native;operation=$mode;exit=$exit})
    }
}
$expectedTasks = 2 * $cases.Count * $operations.Count
if(@($results|Where-Object {$_.Contains('taskId')}|ForEach-Object {$_['taskId']}|Sort-Object -Unique).Count -ne $expectedTasks){throw 'Task identities must be unique.'}
$results|ConvertTo-Json -Depth 4|Set-Content (Join-Path $OutputRoot 'results.json')
Write-Output "PASS $($results.Count) CLI cases with $expectedTasks attributed operations plus INT8, cancel, timeout, unsupported and nonseekable input/model in JIT/AOT."
