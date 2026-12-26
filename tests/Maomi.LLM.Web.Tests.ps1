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
$yoloRoot = Join-Path $data 'yolo-models'
$yoloId = 'local-yolo-fixed'
$brokenYoloId = 'local-yolo-broken'
$sharedBudgetYoloIds = @($yoloId) + @(1..4 | ForEach-Object { 'local-yolo-budget-' + $_ })
$yoloFixture = Join-Path $PSScriptRoot 'Maomi.LLM.Yolo.Tests/fixtures/yolo_session_fixed.onnx'
$yoloPng = 'iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGP4z8DA8J+BkYHh////DAAe9gT9Ce00PgAAAABJRU5ErkJggg=='
$server = $null

function New-YoloPackage([string]$PackageId, [switch]$BrokenHash) {
    $directory = Join-Path $yoloRoot $PackageId
    New-Item -ItemType Directory -Path $directory | Out-Null
    $onnx = Join-Path $directory 'model.onnx'
    Copy-Item -LiteralPath $yoloFixture -Destination $onnx
    $hash = (Get-FileHash -LiteralPath $onnx -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($BrokenHash) { $hash = '0' * 64 }
    $meta = @{
        schema = 'maomi-yolo-onnx-export-v1'
        task = 'detect'
        names = @('person', 'car')
        onnx = @{
            name = 'model.onnx'
            bytes = (Get-Item -LiteralPath $onnx).Length
            sha256 = $hash
            inputs = @(@{ name = 'images'; shape = @(1, 3, 640, 640); elem_type = 1; data_type = 'FLOAT' })
            outputs = @(@{ name = 'output0'; shape = @(1, 6, 2); elem_type = 1; data_type = 'FLOAT' })
            opsets = @(@{ domain = ''; version = 17 })
        }
        export = @{
            format = 'onnx'
            opset = 17
            nms = $false
            half = $false
            dynamic = $false
            end2end = $false
            imgsz = @(640, 640)
            precision = 'fp32'
        }
    } | ConvertTo-Json -Depth 5 -Compress
    [IO.File]::WriteAllText((Join-Path $directory 'meta.json'), $meta, [Text.UTF8Encoding]::new($false))
    [IO.File]::WriteAllText((Join-Path $directory 'labels.txt'), "person`ncar`n", [Text.UTF8Encoding]::new($false))
}

function Start-ModelHost {
    $start = [Diagnostics.ProcessStartInfo]::new($exe)
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardOutput = $true
    $start.Environment['MAOMI_DATA'] = $data
    $start.Environment['MAOMI_YOLO_MODEL_DIR'] = $yoloRoot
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

function Check-Float([object]$Actual, [double]$Expected, [string]$Name) {
    if ([Math]::Abs([double]$Actual - $Expected) -gt 1e-5) {
        throw "$Name was $Actual, expected $Expected"
    }
}

function Test-YoloBusyGate([string]$Body) {
    $client = [Net.Http.HttpClient]::new()
    $client.Timeout = [TimeSpan]::FromSeconds(60)
    try {
        for ($round = 0; $round -lt 8; $round++) {
            $requests = @()
            $tasks = @()
            for ($requestNumber = 0; $requestNumber -lt 96; $requestNumber++) {
                $request = [Net.Http.HttpRequestMessage]::new([Net.Http.HttpMethod]::Post, $url + '/v1/vision/detect')
                $request.Headers.Authorization = [Net.Http.Headers.AuthenticationHeaderValue]::new('Bearer', $apiKey)
                $request.Content = [Net.Http.StringContent]::new($Body, [Text.Encoding]::UTF8, 'application/json')
                $requests += $request
                $tasks += $client.SendAsync($request)
            }
            [Threading.Tasks.Task]::WaitAll([Threading.Tasks.Task[]]$tasks)
            $statuses = @()
            foreach ($task in $tasks) {
                $response = $task.GetAwaiter().GetResult()
                $statuses += [int]$response.StatusCode
                $response.Dispose()
            }
            foreach ($request in $requests) { $request.Dispose() }
            if ($statuses -contains 200 -and $statuses -contains 429) { return }
            if (@($statuses | Where-Object { $_ -ne 200 -and $_ -ne 429 }).Count -ne 0) {
                throw "YOLO concurrency returned unexpected statuses: $($statuses -join ',')"
            }
        }
        throw 'YOLO request gate never returned 429 under concurrent requests.'
    }
    finally {
        $client.Dispose()
    }
}

function Test-YoloSharedBudget([string]$Image) {
    $client = [Net.Http.HttpClient]::new()
    $client.Timeout = [TimeSpan]::FromSeconds(60)
    try {
        foreach ($modelId in $sharedBudgetYoloIds) {
            $body = @{ model = $modelId; image = $Image } | ConvertTo-Json -Compress
            $null = Test-Endpoint /v1/vision/detect 200 $apiKey POST $body
        }

        # Image inference queues up to 32 requests behind four sessions.
        # Five IDs alone fit in that queue. Interleave IDs in a larger burst
        # so that even a per-ID queue of 32 would not fill on its own.
        $bodies = foreach ($modelId in $sharedBudgetYoloIds) {
            @{ model = $modelId; image = $Image } | ConvertTo-Json -Compress
        }
        for ($round = 0; $round -lt 16; $round++) {
            $requests = @()
            $tasks = @()
            for ($i = 0; $i -lt 20 * $bodies.Count; $i++) {
                $body = $bodies[$i % $bodies.Count]
                $request = [Net.Http.HttpRequestMessage]::new([Net.Http.HttpMethod]::Post, $url + '/v1/vision/detect')
                $request.Headers.Authorization = [Net.Http.Headers.AuthenticationHeaderValue]::new('Bearer', $apiKey)
                $request.Content = [Net.Http.StringContent]::new($body, [Text.Encoding]::UTF8, 'application/json')
                $requests += $request
                $tasks += $client.SendAsync($request)
            }
            [Threading.Tasks.Task]::WaitAll([Threading.Tasks.Task[]]$tasks)
            $statuses = @()
            foreach ($task in $tasks) {
                $response = $task.GetAwaiter().GetResult()
                $statuses += [int]$response.StatusCode
                $response.Dispose()
            }
            foreach ($request in $requests) { $request.Dispose() }
            if ($statuses -contains 200 -and $statuses -contains 429) { return }
            if (@($statuses | Where-Object { $_ -ne 200 -and $_ -ne 429 }).Count -ne 0) {
                throw "YOLO shared-budget concurrency returned unexpected statuses: $($statuses -join ',')"
            }
        }
        throw 'YOLO shared budget never returned 429 across distinct model IDs.'
    }
    finally {
        $client.Dispose()
    }
}

try {
    New-Item -ItemType Directory -Path "$data/models" | Out-Null
    New-Item -ItemType Directory -Path $yoloRoot | Out-Null
    foreach ($modelId in $sharedBudgetYoloIds) { New-YoloPackage $modelId }
    New-YoloPackage $brokenYoloId -BrokenHash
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
    if (!$spec.paths.'/v1/embeddings' -or !$spec.paths.'/v1/vision/detect' -or
        !$spec.components.securitySchemes.Bearer) { throw 'OpenAPI contract' }
    $null = Test-Endpoint /health 200
    $null = Test-Endpoint /admin/models 401
    $null = Test-Endpoint /admin/models 401 $apiKey
    $null = Test-Endpoint /v1/models 401
    $null = Test-Endpoint /v1/ocr/line 401 '' POST '{'
    $null = Test-Endpoint /v1/vision/detect 401 '' POST '{'
    $null = Test-Endpoint /v1/vision/detect 400 $apiKey POST '{'
    $null = Test-Endpoint /v1/unknown 404 $apiKey
    $null = Test-Endpoint /admin/models/unknown/enable 404 $adminKey POST
    $null = Test-Endpoint "/admin/models/$id/enable" 401 $apiKey POST
    $body = @{model=$id;input='猫咪智能助手'} | ConvertTo-Json
    $null = Test-Endpoint /v1/embeddings 409 $apiKey POST $body
    $null = Test-Endpoint /v1/embeddings 400 $apiKey POST '{}'
    if ((Test-Endpoint /v1/models 200 $apiKey) -ne '[]') { throw 'Unexpected active models' }
    $yoloBody = @{ model = $yoloId; image = $yoloPng } | ConvertTo-Json -Compress
    $null = Test-Endpoint /v1/vision/detect 404 $apiKey POST (@{ model = 'unknown-yolo'; image = $yoloPng } | ConvertTo-Json -Compress)
    $null = Test-Endpoint /v1/vision/detect 409 $apiKey POST (@{ model = $brokenYoloId; image = $yoloPng } | ConvertTo-Json -Compress)
    $null = Test-Endpoint /v1/vision/detect 400 $apiKey POST (@{ model = $yoloId; image = '' } | ConvertTo-Json -Compress)
    $null = Test-Endpoint /v1/vision/detect 400 $apiKey POST (@{ model = $yoloId; image = '%%%' } | ConvertTo-Json -Compress)
    $notAnImage = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes('not an image'))
    $null = Test-Endpoint /v1/vision/detect 400 $apiKey POST (@{ model = $yoloId; image = $notAnImage } | ConvertTo-Json -Compress)
    $oversizedImage = [Convert]::ToBase64String([byte[]]::new(4 * 1024 * 1024 + 1))
    $null = Test-Endpoint /v1/vision/detect 400 $apiKey POST (@{ model = $yoloId; image = $oversizedImage } | ConvertTo-Json -Compress)
    foreach ($request in @(
        @{ model = $yoloId; image = $yoloPng; confidence = -0.01 },
        @{ model = $yoloId; image = $yoloPng; confidence = 1.01 },
        @{ model = $yoloId; image = $yoloPng; iou = -0.01 },
        @{ model = $yoloId; image = $yoloPng; iou = 1.01 }
    )) {
        $null = Test-Endpoint /v1/vision/detect 400 $apiKey POST ($request | ConvertTo-Json -Compress)
    }
    $boxes = (Test-Endpoint /v1/vision/detect 200 $apiKey POST $yoloBody | ConvertFrom-Json).boxes
    if ($boxes.Count -ne 2) { throw "Unexpected YOLO box count: $($boxes.Count)" }
    Check-Float $boxes[0].x 0 'person x'
    Check-Float $boxes[0].y 0.5 'person y'
    Check-Float $boxes[0].width 0.2 'person width'
    Check-Float $boxes[0].height 0.1 'person height'
    if ($boxes[0].classId -ne 0 -or $boxes[0].className -cne 'person') { throw 'Unexpected person classification' }
    Check-Float $boxes[0].confidence 0.9 'person confidence'
    Check-Float $boxes[1].x 0.8 'car x'
    Check-Float $boxes[1].y 0.9 'car y'
    Check-Float $boxes[1].width 0.4 'car width'
    Check-Float $boxes[1].height 0.2 'car height'
    if ($boxes[1].classId -ne 1 -or $boxes[1].className -cne 'car') { throw 'Unexpected car classification' }
    Check-Float $boxes[1].confidence 0.8 'car confidence'
    $busyImage = [Convert]::ToBase64String([IO.File]::ReadAllBytes((Join-Path $PSScriptRoot 'Maomi.LLM.Indra.Tests/page.png')))
    $busyBody = @{ model = $yoloId; image = $busyImage } | ConvertTo-Json -Compress
    Test-YoloBusyGate $busyBody
    Test-YoloSharedBudget $busyImage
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
