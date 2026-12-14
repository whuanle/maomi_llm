param([Parameter(Mandatory)][string]$RunnerPath)
$ErrorActionPreference = 'Stop'
$runner = (Resolve-Path -LiteralPath $RunnerPath).Path
$temp = Join-Path ([IO.Path]::GetTempPath()) ('maomi-real-cli-' + [Guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($temp)
$passed = 0
function Assert-Failure([string[]]$Arguments, [string]$Diagnostic) {
    $start = [Diagnostics.ProcessStartInfo]::new()
    $start.FileName = if ($runner.EndsWith('.dll')) { 'dotnet' } else { $runner }
    if ($runner.EndsWith('.dll')) { $start.ArgumentList.Add($runner) }
    foreach ($arg in $Arguments) { $start.ArgumentList.Add($arg) }
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $process = [Diagnostics.Process]::Start($start)
    $stdout = $process.StandardOutput.ReadToEndAsync()
    $stderr = $process.StandardError.ReadToEndAsync()
    if (-not $process.WaitForExit(60000)) { $process.Kill(); throw 'Runner timeout' }
    $out = $stdout.GetAwaiter().GetResult()
    $err = $stderr.GetAwaiter().GetResult()
    if ($process.ExitCode -ne 2 -or -not $err.Contains($Diagnostic, [StringComparison]::Ordinal)) {
        throw "Expected exit2 and exact diagnostic '$Diagnostic'; exit=$($process.ExitCode); $out $err"
    }
    Write-Output "PASS exit=$($process.ExitCode) args=$($Arguments -join ' ') diagnostic=$($err.Trim())"
    $script:passed++
    $process.Dispose()
}
try {
    $valid = @('--suite','assets','--assets',$temp,'--models',$temp)
    Assert-Failure $valid (Join-Path $temp 'embedding-ocr-contract.json')
    $missingRoot = Join-Path $temp 'absent-root'
    Assert-Failure @('--suite','assets','--assets',$missingRoot,'--models',$temp) (Join-Path $missingRoot 'embedding-ocr-contract.json')
    Assert-Failure @('--suite','unknown-suite','--assets',$temp,'--models',$temp) "Unknown or unimplemented suite 'unknown-suite'; assets=$temp; models=$temp"
    Assert-Failure @('--suite','assets','--models',$temp) 'Missing required flag: --assets'
    Assert-Failure @('--suite','assets','--assets',$temp) 'Missing required flag: --models'
    Assert-Failure @('--assets',$temp,'--models',$temp) 'Missing required flag: --suite'
    Assert-Failure ($valid + @('--assets',$temp)) 'Duplicate flag: --assets'
    Assert-Failure ($valid + @('--unknown',$temp)) 'Unknown flag: --unknown'
    Assert-Failure @('--suite') 'Missing value for --suite'
    Write-Output "PASS negative CLI $passed/$passed"
} finally {
    # Only this explicitly-created, checked temporary directory is removed.
    $resolved = [IO.Path]::GetFullPath($temp)
    $parent = [IO.Path]::GetFullPath([IO.Path]::GetTempPath())
    if (-not $resolved.StartsWith($parent, [StringComparison]::OrdinalIgnoreCase) -or -not ([IO.Path]::GetFileName($resolved)).StartsWith('maomi-real-cli-')) { throw 'Unsafe temporary path' }
    Remove-Item -LiteralPath $resolved -Recurse -Force
}
