param([string]$OutputPath = (Join-Path $PSScriptRoot ('../artifacts/runtime-packages/' + [guid]::NewGuid().ToString('N'))), [string]$Version, [string[]]$ModuleIds)
$ErrorActionPreference='Stop'
$workspace=[IO.Path]::GetFullPath((Split-Path $PSScriptRoot -Parent))
if (!$Version) {
    $Version = ([xml](Get-Content -Raw -LiteralPath (Join-Path $workspace 'Directory.Build.props'))).Project.PropertyGroup.MaomiPackageVersion.InnerText
    if (!$Version) { throw 'MaomiPackageVersion is missing.' }
}
$allowed=[IO.Path]::GetFullPath((Join-Path $workspace 'artifacts'))
$output=[IO.Path]::GetFullPath($OutputPath)
if($output -ne $allowed -and -not $output.StartsWith($allowed+[IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)) {throw 'Package output must stay in workspace artifacts.'}
New-Item -ItemType Directory -Path $output -Force | Out-Null
if (Get-ChildItem -LiteralPath $output -File | Where-Object Extension -in '.nupkg', '.snupkg') { throw 'Package output already contains packages; choose a fresh directory.' }
$modules = @(
    @{ Id = 'Maomi.LLM.Models'; Dependencies = @() }
    @{ Id = 'Maomi.LLM.Image'; Dependencies = @() }
    @{ Id = 'Maomi.LLM.Image.SkiaSharp'; Dependencies = @('Maomi.LLM.Image'); External = @{ SkiaSharp = '4.159.0'; 'SkiaSharp.NativeAssets.Win32' = '4.159.0'; 'SkiaSharp.NativeAssets.Linux.NoDependencies' = '4.159.0' } }
    @{ Id = 'Maomi.LLM.Runtime'; Dependencies = @() }
    @{ Id = 'Maomi.LLM.Runtime.Onnx'; Dependencies = @('Maomi.LLM.Runtime') }
    @{ Id = 'Maomi.LLM.Runtime.Vision.Yolo'; Dependencies = @('Maomi.LLM.Runtime.Onnx') }
    @{ Id = 'Maomi.LLM.Runtime.Vision.Yolo.OnnxRuntime'; Dependencies = @('Maomi.LLM.Runtime.Vision.Yolo'); External = @{ 'Microsoft.ML.OnnxRuntime' = '1.23.2' } }
    @{ Id = 'Maomi.LLM.Runtime.Vision.Video'; Dependencies = @('Maomi.LLM.Image', 'Maomi.LLM.Runtime.Vision.Yolo') }
    @{ Id = 'Maomi.LLM.Runtime.Vision.Video.FFmpeg'; Dependencies = @('Maomi.LLM.Runtime.Vision.Video') }
    @{ Id = 'Maomi.LLM.Runtime.Vision.StbImageSharp'; Dependencies = @('Maomi.LLM.Image.SkiaSharp', 'Maomi.LLM.Runtime.Vision.Yolo') }
    @{ Id = 'Maomi.LLM.Runtime.Vision.Yolo.Media'; Dependencies = @('Maomi.LLM.Runtime.Vision.Video.FFmpeg', 'Maomi.LLM.Runtime.Vision.StbImageSharp') }
    @{ Id = 'Maomi.LLM.Runtime.Decision.Common'; Dependencies = @('Maomi.LLM.Runtime') }
    @{ Id = 'Maomi.LLM.Runtime.Jev.JevOS.Q4'; Dependencies = @('Maomi.LLM.Runtime') }
    @{ Id = 'Maomi.LLM.Runtime.Jev.JevOS.V5'; Dependencies = @('Maomi.LLM.Runtime') }
    @{ Id = 'Maomi.LLM.Runtime.Decision.VerdictSmall'; Dependencies = @('Maomi.LLM.Runtime.Decision.Common') }
    @{ Id = 'Maomi.LLM.Runtime.Decision.WattFlash'; Dependencies = @('Maomi.LLM.Runtime.Decision.Common') }
    @{ Id = 'Maomi.LLM.Runtime.Jev'; Dependencies = @('Maomi.LLM.Runtime') }
    @{ Id = 'Maomi.LLM.Runtime.Jev.JevOS'; Dependencies = @('Maomi.LLM.Runtime') }
    @{ Id = 'Maomi.LLM.Runtime.Embedding'; Dependencies = @() }
    @{ Id = 'Maomi.LLM.Runtime.Embedding.MiniLM'; Dependencies = @('Maomi.LLM.Runtime', 'Maomi.LLM.Runtime.Embedding') }
    @{ Id = 'Maomi.LLM.Runtime.Embedding.Bert'; Dependencies = @('Maomi.LLM.Runtime', 'Maomi.LLM.Runtime.Embedding') }
    @{ Id = 'Maomi.LLM.Runtime.Embedding.Bge'; Dependencies = @('Maomi.LLM.Runtime.Embedding.Bert') }
    @{ Id = 'Maomi.LLM.Runtime.Embedding.E5'; Dependencies = @('Maomi.LLM.Runtime.Embedding.Bert') }
    @{ Id = 'Maomi.LLM.Runtime.Embedding.Gte'; Dependencies = @('Maomi.LLM.Runtime.Embedding.Bert') }
    @{ Id = 'Maomi.LLM.Runtime.Embedding.Encoders'; Dependencies = @('Maomi.LLM.Runtime', 'Maomi.LLM.Runtime.Embedding') }
    @{ Id = 'Maomi.LLM.Runtime.Embedding.MultilingualMiniLM'; Dependencies = @('Maomi.LLM.Runtime.Embedding.Encoders') }
    @{ Id = 'Maomi.LLM.Runtime.Embedding.MpNet'; Dependencies = @('Maomi.LLM.Runtime.Embedding.Encoders') }
    @{ Id = 'Maomi.LLM.Runtime.Embedding.MultilingualE5'; Dependencies = @('Maomi.LLM.Runtime.Embedding.Encoders') }
    @{ Id = 'Maomi.LLM.Runtime.Embedding.Nomic'; Dependencies = @('Maomi.LLM.Runtime.Embedding.Encoders') }
    @{ Id = 'Maomi.LLM.Runtime.Embedding.Granite'; Dependencies = @('Maomi.LLM.Runtime.Embedding.Encoders') }
    @{ Id = 'Maomi.LLM.Runtime.Embedding.JevEmbed'; Dependencies = @('Maomi.LLM.Runtime', 'Maomi.LLM.Runtime.Embedding') }
    @{ Id = 'Maomi.LLM.Runtime.Ocr'; Dependencies = @('Maomi.LLM.Runtime') }
    @{ Id = 'Maomi.LLM.Runtime.Ocr.StbImageSharp'; Dependencies = @('Maomi.LLM.Runtime.Ocr'); External = @{ StbImageSharp = '2.30.15' } }
    @{ Id = 'Maomi.LLM.Runtime.Ocr.PaddleCtc'; Dependencies = @('Maomi.LLM.Runtime', 'Maomi.LLM.Runtime.Ocr') }
    @{ Id = 'Maomi.LLM.Runtime.Ocr.PpOcrV3'; Dependencies = @('Maomi.LLM.Runtime.Ocr.PaddleCtc') }
    @{ Id = 'Maomi.LLM.Runtime.Ocr.PpOcrV4'; Dependencies = @('Maomi.LLM.Runtime', 'Maomi.LLM.Runtime.Ocr', 'Maomi.LLM.Runtime.Ocr.PaddleCtc') }
    @{ Id = 'Maomi.LLM.Runtime.Ocr.PpOcrV5'; Dependencies = @('Maomi.LLM.Runtime.Ocr.PaddleCtc') }
    @{ Id = 'Maomi.LLM.Runtime.Ocr.PpOcrV6'; Dependencies = @('Maomi.LLM.Runtime.Ocr.PaddleCtc', 'Maomi.LLM.Runtime.Onnx') }
    @{ Id = 'Maomi.LLM.Runtime.Ocr.Indra'; Dependencies = @('Maomi.LLM.Runtime', 'Maomi.LLM.Runtime.Ocr') }
    @{ Id = 'Maomi.LLM.Runtime.Translation.Hunyuan'; Dependencies = @('Maomi.LLM.Runtime') }
    @{ Id = 'Maomi.LLM.Runtime.Translation.M2M100'; Dependencies = @('Maomi.LLM.Runtime') }
    @{ Id = 'Maomi.LLM.Runtime.Translation.IndexTranslate'; Dependencies = @('Maomi.LLM.Runtime') }
    @{ Id = 'Maomi.LLM.Runtime.Translation.Plamo'; Dependencies = @('Maomi.LLM.Runtime') }
    @{ Id = 'Maomi.LLM.Runtime.Translation.QingYi'; Dependencies = @('Maomi.LLM.Runtime') }
    @{ Id = 'Maomi.LLM.Runtime.Translation.Marian'; Dependencies = @('Maomi.LLM.Runtime') }
    @{ Id = 'Maomi.LLM.Runtime.BM25'; Dependencies = @('Maomi.LLM.Runtime') }
)
$expected = @{}
$external = @{}
foreach ($module in $modules) {
    $expected[$module.Id] = $module.Dependencies
    if ($module.External) { $external[$module.Id] = $module.External }
}
if ($ModuleIds) {
    $selectedIds = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    function SelectModule([string]$Id) {
        if (-not $expected.ContainsKey($Id)) { throw "Unknown module: $Id" }
        if ($selectedIds.Add($Id)) { foreach($dependency in $expected[$Id]) { SelectModule $dependency } }
    }
    foreach($moduleId in $ModuleIds) { SelectModule $moduleId }
    $modules = @($modules | Where-Object { $selectedIds.Contains($_.Id) })
}
$buildRoot = $output + '-build'
Push-Location $workspace
try {
    # Pack the selected dependency closure as one graph so shared projects build once per TFM.
    New-Item -ItemType Directory -Path $buildRoot -Force | Out-Null
    $solution = Join-Path $buildRoot 'modules.slnx'
    $projects = foreach ($module in $modules) {
        $name = $module.Id
        $path = [IO.Path]::GetRelativePath($buildRoot, (Join-Path $workspace "src/$name/$name.csproj"))
        '<Project Path="' + [Security.SecurityElement]::Escape($path.Replace('\','/')) + '" />'
    }
    @('<Solution>'; $projects; '</Solution>') | Set-Content -LiteralPath $solution -Encoding utf8
    dotnet pack $solution -c Release --artifacts-path $buildRoot -p:MaomiPackageVersion=$Version -o $output
    if ($LASTEXITCODE -ne 0) { throw "Pack failed ($LASTEXITCODE)" }
    $frameworks = ([xml](Get-Content -LiteralPath 'Directory.Build.props' -Raw)).Project.PropertyGroup.MaomiTargetFrameworks.Split(';')
    $packages=@(Get-ChildItem -LiteralPath $output -Filter '*.nupkg' -File)
    if($packages.Count -ne $modules.Count){throw "Expected $($modules.Count) packages, found $($packages.Count)"}
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $evidence=foreach($package in $packages) {
        $zip=[IO.Compression.ZipFile]::OpenRead($package.FullName)
        try {
            $entry=@($zip.Entries | Where-Object FullName -like '*.nuspec')[0]
            $reader=[IO.StreamReader]::new($entry.Open())
            try {[xml]$spec=$reader.ReadToEnd()}finally{$reader.Dispose()}
            $id=$spec.package.metadata.id
            if (!$spec.package.metadata.description -or $spec.package.metadata.description -eq 'Package Description') {
                throw "Missing package description: $id"
            }
            if ($spec.package.metadata.version -ne $Version) { throw "Version mismatch: $id" }
            if (-not $expected.ContainsKey([string]$id)) { throw "Unexpected package: $id" }
            $versions = @{}
            foreach ($dependency in $expected[[string]$id]) { $versions[$dependency] = "[$Version]" }
            if ($external.ContainsKey($id)) { $versions += $external[$id] }
            $wanted = @($versions.Keys | Sort-Object)
            $groups = @($spec.SelectNodes("//*[local-name()='dependencies']/*[local-name()='group']"))
            if ($groups.Count -ne $frameworks.Count -or (Compare-Object $frameworks $groups.targetFramework)) {
                throw "Invalid target framework groups for $id"
            }
            $dlls = @($zip.Entries | Where-Object FullName -like '*.dll' | ForEach-Object FullName)
            $expectedDlls = @($frameworks | ForEach-Object { "lib/$_/$id.dll" })
            if ($id -eq 'Maomi.LLM.Runtime.Vision.Video.FFmpeg') {
                $expectedDlls += @(
                    'runtimes/win-x64/native/avformat-61.dll',
                    'runtimes/win-x64/native/avcodec-61.dll',
                    'runtimes/win-x64/native/avutil-59.dll',
                    'runtimes/win-x64/native/swscale-8.dll',
                    'runtimes/win-x64/native/swresample-5.dll'
                )
            }
            if ($dlls.Count -ne $expectedDlls.Count -or (Compare-Object $expectedDlls $dlls)) {
                throw "Invalid DLL payload for $id. Expected [$($expectedDlls -join ', ')]; actual [$($dlls -join ', ')]."
            }
            if ($id -eq 'Maomi.LLM.Runtime.Vision.Video.FFmpeg') {
                $expectedRuntime = @(
                    'runtimes/win-x64/native/avformat-61.dll',
                    'runtimes/win-x64/native/avcodec-61.dll',
                    'runtimes/win-x64/native/avutil-59.dll',
                    'runtimes/win-x64/native/swscale-8.dll',
                    'runtimes/win-x64/native/swresample-5.dll',
                    'runtimes/win-x64/native/FFMPEG-VENDOR-MANIFEST.json',
                    'runtimes/linux-x64/native/libavformat.so.61',
                    'runtimes/linux-x64/native/libavcodec.so.61',
                    'runtimes/linux-x64/native/libavutil.so.59',
                    'runtimes/linux-x64/native/libswscale.so.8',
                    'runtimes/linux-x64/native/libswresample.so.5',
                    'runtimes/linux-x64/native/FFMPEG-VENDOR-MANIFEST.json'
                )
                $actualRuntime = @($zip.Entries | Where-Object FullName -like 'runtimes/*' |
                    ForEach-Object FullName)
                if ($actualRuntime.Count -ne $expectedRuntime.Count -or
                    (Compare-Object ($expectedRuntime | Sort-Object) ($actualRuntime | Sort-Object))) {
                    throw "Invalid FFmpeg runtime payload. Expected [$($expectedRuntime -join ', ')]; actual [$($actualRuntime -join ', ')]."
                }
                $expectedPayload = @(
                    'buildTransitive/Maomi.LLM.Runtime.Vision.Video.FFmpeg.targets',
                    'notices/FFMPEG-COPYRIGHT.txt',
                    'notices/FFMPEG-SOURCE-OFFER.md',
                    'notices/FFMPEG-LINUX-SOURCE-OFFER.md',
                    'notices/GPL-3.0-or-later.txt',
                    'notices/LGPL-3.0-or-later.txt'
                )
                $actualPayload = @($zip.Entries | Where-Object {
                    $_.FullName -like 'buildTransitive/*' -or
                    $_.FullName -like 'notices/*' -or
                    $_.FullName -like 'runtimes/*'
                } | Where-Object {
                    $_.FullName -notin $expectedRuntime
                } | ForEach-Object FullName)
                if ($actualPayload.Count -ne $expectedPayload.Count -or
                    (Compare-Object ($expectedPayload | Sort-Object) ($actualPayload | Sort-Object))) {
                    throw "Invalid FFmpeg target or legal payload. Expected [$($expectedPayload -join ', ')]; actual [$($actualPayload -join ', ')]."
                }
            }
            if ($id -eq 'Maomi.LLM.Runtime.Vision.Yolo.Media') {
                $mediaNative = @($zip.Entries | Where-Object FullName -like 'runtimes/*')
                if ($mediaNative.Count -ne 0) { throw 'Yolo.Media must not own native binaries.' }
            }
            foreach ($group in $groups) {
                $dependencies = @($group.SelectNodes("./*[local-name()='dependency']"))
                $actual = @($dependencies | ForEach-Object { [string]$_.id })
                if ($actual.Count -ne $wanted.Count -or ($wanted -join ",") -ne (($actual | Sort-Object) -join ",") -or @($dependencies | Where-Object { $_.version -ne $versions[$_.id] }).Count -ne 0) {
                    throw "Invalid dependencies for $id on $($group.targetFramework)"
                }
            }
            $symbols = Get-Item -LiteralPath ([IO.Path]::ChangeExtension($package.FullName, '.snupkg'))
            $symbolZip = [IO.Compression.ZipFile]::OpenRead($symbols.FullName)
            try {
                $pdbs = @($symbolZip.Entries | Where-Object FullName -like '*.pdb' | ForEach-Object FullName)
                $expectedPdbs = @($frameworks | ForEach-Object { "lib/$_/$id.pdb" })
                if ($pdbs.Count -ne $expectedPdbs.Count -or (Compare-Object $expectedPdbs $pdbs)) {
                    throw "Invalid symbol payload for $id"
                }
            } finally { $symbolZip.Dispose() }
            [ordered]@{
                id=$id; file=$package.Name; bytes=$package.Length
                sha256=(Get-FileHash -LiteralPath $package.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
                symbolFile=$symbols.Name
                symbolSha256=(Get-FileHash -LiteralPath $symbols.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
                dependencies=$wanted; frameworks=$frameworks; entries=@($zip.Entries | ForEach-Object FullName)
            }
        }finally{$zip.Dispose()}
    }
    $evidence|ConvertTo-Json -Depth 5|Set-Content -LiteralPath (Join-Path $output 'manifest.json') -Encoding utf8
}finally{Pop-Location}
