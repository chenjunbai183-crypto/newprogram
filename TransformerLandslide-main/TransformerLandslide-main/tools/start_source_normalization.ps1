$ErrorActionPreference = 'Stop'
$taskProject = Split-Path -Parent $PSScriptRoot
$taskRun = Join-Path $taskProject 'checkpoints\nepal_normalization_20260919'
$taskPython = (Get-Command python -ErrorAction Stop).Source
$taskStatePath = Join-Path $taskRun 'job_state.json'
if (Test-Path -LiteralPath $taskStatePath) {
    $taskOldState = Get-Content -LiteralPath $taskStatePath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($taskOldState.state -eq 'running') {
        $taskRunning = Get-CimInstance Win32_Process -Filter ('ProcessId = ' + [int]$taskOldState.pid)
        if ($taskRunning -and $taskRunning.CommandLine -like '*run_source_normalization.py*') {
            throw 'The normalization experiment is already running.'
        }
    }
    if ($taskOldState.state -eq 'complete') {
        throw 'The normalization experiment is already complete; read its results instead of relaunching.'
    }
}
New-Item -ItemType Directory -Path $taskRun -Force | Out-Null
$taskStamp = Get-Date -Format 'yyyyMMddTHHmmss'
$taskStdout = Join-Path $taskRun ('train_' + $taskStamp + '.stdout.log')
$taskStderr = Join-Path $taskRun ('train_' + $taskStamp + '.stderr.log')
$taskArguments = @('-u', '-X', 'utf8', ('"' + (Join-Path $PSScriptRoot 'run_source_normalization.py') + '"'),
                   '--config', ('"' + (Join-Path $taskProject 'params\normalization_20260919.json') + '"'), '--run')
$taskProcess = Start-Process -FilePath $taskPython -ArgumentList $taskArguments -WorkingDirectory $taskProject `
    -WindowStyle Hidden -RedirectStandardOutput $taskStdout -RedirectStandardError $taskStderr -PassThru
$taskLaunch = [ordered]@{
    launcher_pid = $taskProcess.Id
    launched_at = (Get-Date).ToString('o')
    stdout = $taskStdout
    stderr = $taskStderr
    monitor_enabled = $false
}
$taskLaunch | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskRun 'launcher.json') -Encoding UTF8
# One launch acknowledgement only. This script does not watch training.
Start-Sleep -Seconds 3
$taskProcess.Refresh()
if ($taskProcess.HasExited -and $taskProcess.ExitCode -ne 0) {
    Get-Content -LiteralPath $taskStderr -Tail 20
    throw ('Training failed during launch, exit code ' + $taskProcess.ExitCode)
}
$taskLaunch | ConvertTo-Json
