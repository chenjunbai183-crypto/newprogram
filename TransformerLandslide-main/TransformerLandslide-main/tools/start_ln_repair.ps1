$ErrorActionPreference = 'Stop'
$taskProject = Split-Path -Parent $PSScriptRoot
$taskRun = Join-Path $taskProject 'checkpoints\nepal_ln_repair_20260920'
$taskPython = (Get-Command python -ErrorAction Stop).Source
$taskPreflight = Join-Path $taskRun 'preflight.json'
if (-not (Test-Path -LiteralPath $taskPreflight)) { throw 'Run run_ln_repair.py --preflight first.' }
if ((Get-Content -LiteralPath $taskPreflight -Raw -Encoding UTF8 | ConvertFrom-Json).status -ne 'passed') {
    throw 'The full-waveform preflight did not pass.'
}
$taskExisting = Get-CimInstance Win32_Process -Filter "name = 'python.exe'" |
    Where-Object { $_.CommandLine -like '*run_ln_repair.py*' -and $_.CommandLine -like '*--run*' }
if ($taskExisting) { throw 'The repaired LN experiment is already running.' }
$taskStatePath = Join-Path $taskRun 'job_state.json'
if (Test-Path -LiteralPath $taskStatePath) {
    $taskOldState = Get-Content -LiteralPath $taskStatePath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($taskOldState.state -eq 'complete') { throw 'The repaired LN experiment is complete; read its results.' }
}
$taskStamp = Get-Date -Format 'yyyyMMddTHHmmss'
$taskStdout = Join-Path $taskRun ('train_' + $taskStamp + '.stdout.log')
$taskStderr = Join-Path $taskRun ('train_' + $taskStamp + '.stderr.log')
$taskArguments = @('-u', '-X', 'utf8', ('"' + (Join-Path $PSScriptRoot 'run_ln_repair.py') + '"'),
    '--config', ('"' + (Join-Path $taskProject 'params\ln_repair_20260920.json') + '"'), '--run')
$taskProcess = Start-Process -FilePath $taskPython -ArgumentList $taskArguments -WorkingDirectory $taskProject `
    -WindowStyle Hidden -RedirectStandardOutput $taskStdout -RedirectStandardError $taskStderr -PassThru
$taskLaunch = [ordered]@{
    launcher_pid = $taskProcess.Id
    launched_at = (Get-Date).ToString('o')
    stdout = $taskStdout
    stderr = $taskStderr
    monitor_enabled = $false
    baseline_retrained = $false
}
$taskLaunch | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskRun 'launcher.json') -Encoding UTF8
Start-Sleep -Seconds 3
$taskProcess.Refresh()
if ($taskProcess.HasExited -and $taskProcess.ExitCode -ne 0) {
    Get-Content -LiteralPath $taskStderr -Tail 25
    throw ('Training failed during launch, exit code ' + $taskProcess.ExitCode)
}
$taskLaunch | ConvertTo-Json
