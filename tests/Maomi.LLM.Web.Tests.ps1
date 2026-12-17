# Run against an isolated publish directory. ModelRoot optionally contains a catalog BGE download.
param(
    [Parameter(Mandatory)][string]$Executable,
    [string]$ModelRoot,
    [string]$IndraDirectory
)
$ErrorActionPreference = 'Stop'
$exe = (Resolve-Path -LiteralPath $Executable).Path
$data = Join-Path ([IO.Path]::GetTempPath()) ("maomi-web-" + [Guid]::NewGuid().ToString('N'))
$adminKey = [Guid]::NewGuid().ToString('N')
$apiKey = [Guid]::NewGuid().ToString('N')
$id = 'bge-small-zh-v1.5'
$server = $null

function Start-ModelHost {
    $start = [Diagnostics.ProcessStartInfo]::new($exe)
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardOutput = $true
    $start.Environment['MAOMI_DATA'] = $data
    $start.Environment['MAOMI_ADMIN_KEY'] = $adminKey
    $start.Environment['MAOMI_API_KEY'] = $apiKey
    $start.Environment['Logging__LogLevel__Default'] = 'Information'
    $start.Environment['Logging__LogLevel__Microsoft.AspNetCore'] = 'Warning'
    $start.Arguments = '--urls http://127.0.0.1:0'
    $script:server = [Diagnostics.Process]::Start($start)
    while ($null -ne ($line = $server.StandardOutput.ReadLineAsync().WaitAsync([TimeSpan]::FromSeconds(30)).GetAwaiter().GetResult())) {
        if ($line -match 'http://127\.0\.0\.1:\d+') {
            $script:url = $Matches[0]
            $script:drain = $server.StandardOutput.ReadToEndAsync()
            return
        }
    }
    throw 'Server did not start.'
}

function Stop-ModelHost {
    if ($null -ne $server) {
        if (!$server.HasExited) { $server.Kill(); $server.WaitForExit() }
        $server.Dispose()
        $script:server = $null
    }
}

function Test-Endpoint([string]$Path, [int]$Expected, [string]$Key = '', [string]$Method = 'GET', [string]$Body = '') {
    $headers = @{}
    if ($Key) { $headers.Authorization = "Bearer $Key" }
    $request = @{ Uri = $url + $Path; Headers = $headers; Method = $Method; SkipHttpErrorCheck = $true; TimeoutSec = 60 }
    if ($Body) { $request.Body = $Body; $request.ContentType = 'application/json' }
    $r = Invoke-WebRequest @request
    if ($r.StatusCode -ne $Expected) { throw "$Path returned $($r.StatusCode), expected $Expected" }
    return $r.Content
}

function Wait-ModelState([string]$Expected) {
    for ($i = 0; $i -lt 200; $i++) {
        $row = Test-Endpoint /admin/models 200 $adminKey | ConvertFrom-Json | Where-Object id -eq $id
        if ($row.state -eq $Expected) { return }
        if ($row.state -eq 'failed') { throw $row.error }
        Start-Sleep -Milliseconds 150
    }
    throw "Timeout waiting for $Expected"
}

try {
    New-Item -ItemType Directory -Path "$data/models" | Out-Null
    if ($ModelRoot) { Copy-Item -LiteralPath (Join-Path $ModelRoot $id) -Destination "$data/models" -Recurse }
    if ($IndraDirectory) {
        New-Item -ItemType Directory -Path "$data/models/indra-ocr" | Out-Null
        foreach ($name in 'meta.json', 'det.onnx', 'script.onnx', 'rec.onnx', 'rec_cjk.onnx') {
            Copy-Item -LiteralPath (Join-Path $IndraDirectory $name) -Destination "$data/models/indra-ocr"
        }
    }
    Start-ModelHost
    if ((Test-Endpoint / 200) -notmatch 'blazor.webassembly') { throw 'Missing Blazor bootstrap' }
    if ((Test-Endpoint /scalar/ 200) -notmatch 'scalar') { throw 'Missing Scalar' }
    $spec = Test-Endpoint /openapi/v1.json 200 | ConvertFrom-Json
    if (!$spec.paths.'/v1/embeddings' -or !$spec.components.securitySchemes.Bearer) { throw 'OpenAPI contract' }
    $null = Test-Endpoint /health 200
    $null = Test-Endpoint /admin/models 401
    $null = Test-Endpoint /admin/models 401 $apiKey
    $null = Test-Endpoint /v1/models 401
    $null = Test-Endpoint /v1/ocr/line 401 '' POST '{'
    $null = Test-Endpoint /v1/unknown 404 $apiKey
    $null = Test-Endpoint /admin/models/unknown/enable 404 $adminKey POST
    $null = Test-Endpoint "/admin/models/$id/enable" 401 $apiKey POST
    $body = @{model=$id;input='猫咪智能助手'} | ConvertTo-Json
    $null = Test-Endpoint /v1/embeddings 409 $apiKey POST $body
    $null = Test-Endpoint /v1/embeddings 400 $apiKey POST '{}'
    if ((Test-Endpoint /v1/models 200 $apiKey) -ne '[]') { throw 'Unexpected active models' }
    if ($ModelRoot) {
        $null = Test-Endpoint "/admin/models/$id/download" 202 $adminKey POST
        Wait-ModelState 'local'
        $null = Test-Endpoint /v1/embeddings 409 $apiKey POST $body
        $null = Test-Endpoint "/admin/models/$id/enable" 202 $adminKey POST
        Wait-ModelState 'active'
        $null = Test-Endpoint "/admin/models/$id/enable" 409 $adminKey POST
        $null = Test-Endpoint /v1/embeddings 400 $apiKey POST ('{"model":"' + $id + '","input":""}')
        $first = Test-Endpoint /v1/embeddings 200 $apiKey POST $body
        if (($first | ConvertFrom-Json).vector.Count -ne 512) { throw 'Unexpected vector size' }
        Stop-ModelHost
        Start-ModelHost
        Wait-ModelState 'active'
        if ($first -ne (Test-Endpoint /v1/embeddings 200 $apiKey POST $body)) { throw 'Vector changed after restart' }
        $null = Test-Endpoint "/admin/models/$id/disable" 202 $adminKey POST
        Wait-ModelState 'local'
        $null = Test-Endpoint /v1/embeddings 409 $apiKey POST $body
        Stop-ModelHost
        Start-ModelHost
        Wait-ModelState 'local'
        if ((Test-Endpoint /v1/models 200 $apiKey) -ne '[]') { throw 'Disabled model restored' }
    }
    $id = 'indra-ocr'
    foreach ($task in 'line', 'detect', 'document') {
        $null = Test-Endpoint "/v1/ocr/$task" 409 $apiKey POST '{"model":"indra-ocr","image":""}'
    }
    $null = Test-Endpoint /v1/embeddings 400 $apiKey POST '{"model":"indra-ocr","input":"test"}'
    if ($IndraDirectory) {
        $null = Test-Endpoint "/admin/models/$id/enable" 202 $adminKey POST
        Wait-ModelState 'active'
        $page = Join-Path $PSScriptRoot 'Maomi.LLM.Indra.Tests/page.png'
        $body = @{model=$id; image=[Convert]::ToBase64String([IO.File]::ReadAllBytes($page))} | ConvertTo-Json
        $boxes = Test-Endpoint /v1/ocr/detect 200 $apiKey POST $body | ConvertFrom-Json
        if ($boxes.Count -ne 4 -or $boxes[0].score -lt .9) { throw 'Indra detection failed' }
        $doc = Test-Endpoint /v1/ocr/document 200 $apiKey POST $body | ConvertFrom-Json
        if ($doc.termination -ne 'Completed' -or $doc.text -cne "Hello Maomi 2026`n中文识别测试`nCPU OCR 123`n你好世界") {
            throw 'Indra page recognition failed'
        }
        $null = Test-Endpoint "/admin/models/$id/disable" 202 $adminKey POST
        Wait-ModelState 'local'
    }
    Write-Output 'Maomi Web smoke tests passed.'
}
finally {
    Stop-ModelHost
    $resolved = (Resolve-Path -LiteralPath $data).Path
    if ($resolved -eq $data -and (Split-Path -Leaf $resolved) -match '^maomi-web-[a-f0-9]{32}$') {
        Remove-Item -LiteralPath $resolved -Recurse -Force
    }
}
