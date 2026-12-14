param([string]$OutputPath = (Join-Path $PSScriptRoot ('../artifacts/runtime-packages/' + [guid]::NewGuid().ToString('N'))), [string]$Version = '0.2.0-alpha.20261214.1', [string[]]$ModuleIds)
$ErrorActionPreference='Stop'
$workspace=[IO.Path]::GetFullPath((Split-Path $PSScriptRoot -Parent))
$allowed=[IO.Path]::GetFullPath((Join-Path $workspace 'artifacts'))
$output=[IO.Path]::GetFullPath($OutputPath)
if($output -ne $allowed -and -not $output.StartsWith($allowed+[IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)) {throw 'Package output must stay in workspace artifacts.'}
New-Item -ItemType Directory -Path $output -Force | Out-Null
if (@(Get-ChildItem -LiteralPath $output -Filter '*.nupkg' -File).Count -ne 0) { throw 'Package output already contains packages; choose a fresh directory.' }
$modules = @(
    @{ Id = 'Maomi.Runtime'; Dependencies = @() }
    @{ Id = 'Maomi.Runtime.Onnx'; Dependencies = @('Maomi.Runtime') }
    @{ Id = 'Maomi.Runtime.Decision.Common'; Dependencies = @('Maomi.Runtime') }
    @{ Id = 'Maomi.Runtime.Jev.JevOS.V5'; Dependencies = @('Maomi.Runtime') }
    @{ Id = 'Maomi.Runtime.Decision.VerdictSmall'; Dependencies = @('Maomi.Runtime.Decision.Common') }
    @{ Id = 'Maomi.Runtime.Decision.WattFlash'; Dependencies = @('Maomi.Runtime.Decision.Common') }
    @{ Id = 'Maomi.Runtime.Jev'; Dependencies = @('Maomi.Runtime') }
    @{ Id = 'Maomi.Runtime.Jev.JevOS'; Dependencies = @('Maomi.Runtime') }
    @{ Id = 'Maomi.Runtime.Embedding'; Dependencies = @() }
    @{ Id = 'Maomi.Runtime.Embedding.MiniLM'; Dependencies = @('Maomi.Runtime', 'Maomi.Runtime.Embedding') }
    @{ Id = 'Maomi.Runtime.Embedding.Bert'; Dependencies = @('Maomi.Runtime', 'Maomi.Runtime.Embedding') }
    @{ Id = 'Maomi.Runtime.Embedding.Bge'; Dependencies = @('Maomi.Runtime.Embedding.Bert') }
    @{ Id = 'Maomi.Runtime.Embedding.E5'; Dependencies = @('Maomi.Runtime.Embedding.Bert') }
    @{ Id = 'Maomi.Runtime.Embedding.Gte'; Dependencies = @('Maomi.Runtime.Embedding.Bert') }
    @{ Id = 'Maomi.Runtime.Embedding.Encoders'; Dependencies = @('Maomi.Runtime', 'Maomi.Runtime.Embedding') }
    @{ Id = 'Maomi.Runtime.Embedding.MultilingualMiniLM'; Dependencies = @('Maomi.Runtime.Embedding.Encoders') }
    @{ Id = 'Maomi.Runtime.Embedding.MpNet'; Dependencies = @('Maomi.Runtime.Embedding.Encoders') }
    @{ Id = 'Maomi.Runtime.Embedding.MultilingualE5'; Dependencies = @('Maomi.Runtime.Embedding.Encoders') }
    @{ Id = 'Maomi.Runtime.Embedding.Nomic'; Dependencies = @('Maomi.Runtime.Embedding.Encoders') }
    @{ Id = 'Maomi.Runtime.Embedding.Granite'; Dependencies = @('Maomi.Runtime.Embedding.Encoders') }
    @{ Id = 'Maomi.Runtime.Embedding.JevEmbed'; Dependencies = @('Maomi.Runtime', 'Maomi.Runtime.Embedding') }
    @{ Id = 'Maomi.Runtime.Ocr'; Dependencies = @('Maomi.Runtime') }
    @{ Id = 'Maomi.Runtime.Ocr.PaddleCtc'; Dependencies = @('Maomi.Runtime', 'Maomi.Runtime.Ocr') }
    @{ Id = 'Maomi.Runtime.Ocr.PpOcrV3'; Dependencies = @('Maomi.Runtime.Ocr.PaddleCtc') }
    @{ Id = 'Maomi.Runtime.Ocr.PpOcrV4'; Dependencies = @('Maomi.Runtime', 'Maomi.Runtime.Ocr', 'Maomi.Runtime.Ocr.PaddleCtc') }
    @{ Id = 'Maomi.Runtime.Ocr.PpOcrV5'; Dependencies = @('Maomi.Runtime.Ocr.PaddleCtc') }
    @{ Id = 'Maomi.Runtime.Ocr.PpOcrV6'; Dependencies = @('Maomi.Runtime.Ocr.PaddleCtc') }
    @{ Id = 'Maomi.Runtime.Ocr.Oxr'; Dependencies = @('Maomi.Runtime', 'Maomi.Runtime.Ocr') }
    @{ Id = 'Maomi.Runtime.Translation.Hunyuan'; Dependencies = @('Maomi.Runtime') }
    @{ Id = 'Maomi.Runtime.Translation.M2M100'; Dependencies = @('Maomi.Runtime') }
    @{ Id = 'Maomi.Runtime.Translation.IndexTranslate'; Dependencies = @('Maomi.Runtime') }
    @{ Id = 'Maomi.Runtime.Translation.Plamo'; Dependencies = @('Maomi.Runtime') }
    @{ Id = 'Maomi.Runtime.Translation.Marian'; Dependencies = @('Maomi.Runtime') }
    @{ Id = 'Maomi.Runtime.BM25'; Dependencies = @('Maomi.Runtime') }
)
$expected = @{}
foreach ($module in $modules) { $expected[$module.Id] = $module.Dependencies }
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
            if ($spec.package.metadata.version -ne $Version) { throw "Version mismatch: $id" }
            if (-not $expected.ContainsKey([string]$id)) { throw "Unexpected package: $id" }
            $wanted = @($expected[[string]$id])
            $groups = @($spec.SelectNodes("//*[local-name()='dependencies']/*[local-name()='group']"))
            if ($groups.Count -ne $frameworks.Count -or (Compare-Object $frameworks $groups.targetFramework)) {
                throw "Invalid target framework groups for $id"
            }
            $dlls = @($zip.Entries | Where-Object FullName -like '*.dll' | ForEach-Object FullName)
            $expectedDlls = @($frameworks | ForEach-Object { "lib/$_/$id.dll" })
            if ($dlls.Count -ne $expectedDlls.Count -or (Compare-Object $expectedDlls $dlls)) {
                throw "Invalid library payload for $id"
            }
            foreach ($group in $groups) {
                $dependencies = @($group.SelectNodes("./*[local-name()='dependency']"))
                $actual = @($dependencies | ForEach-Object { [string]$_.id })
                if ($actual.Count -ne $wanted.Count -or (($wanted | Sort-Object) -join ",") -ne (($actual | Sort-Object) -join ",") -or @($dependencies | Where-Object version -ne "[$Version]").Count -ne 0) {
                    throw "Invalid dependencies for $id on $($group.targetFramework)"
                }
            }
            [ordered]@{id=$id;file=$package.Name;bytes=$package.Length;sha256=(Get-FileHash -LiteralPath $package.FullName -Algorithm SHA256).Hash.ToLowerInvariant();dependencies=$wanted;frameworks=$frameworks;entries=@($zip.Entries|ForEach-Object{$_.FullName})}
        }finally{$zip.Dispose()}
    }
    $evidence|ConvertTo-Json -Depth 5|Set-Content -LiteralPath (Join-Path $output 'manifest.json') -Encoding utf8
}finally{Pop-Location}
