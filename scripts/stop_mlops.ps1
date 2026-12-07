param(
    [switch]$StreamlitOnly
)

$ErrorActionPreference = "Stop"
$Runtime = Join-Path $env:LOCALAPPDATA "TrafficIntelligenceDashboard"
$StatePath = Join-Path $Runtime "processes.json"

if (-not (Test-Path $StatePath)) {
    Write-Output "No process ownership file found; no processes were stopped."
    Write-Output "Docker containers and volumes were not changed."
    exit 0
}

$state = Get-Content -Raw -Path $StatePath | ConvertFrom-Json
$ownedProcesses = @()
if ($state.streamlit) { $ownedProcesses += @($state.streamlit) }
if (-not $StreamlitOnly -and $state.exporter) {
    if ($state.exporter -is [array]) {
        $ownedProcesses += @($state.exporter)
    } elseif ($state.exporter.ProcessId) {
        $ownedProcesses += @($state.exporter)
    }
}

$stopped = 0
foreach ($owned in $ownedProcesses) {
    $processId = [int]$owned.ProcessId
    $current = Get-CimInstance Win32_Process -Filter "ProcessId=$processId" -ErrorAction SilentlyContinue
    if (-not $current) {
        Write-Output "SKIP PID $processId is no longer running."
        continue
    }
    if ([string]$current.CreationDate -ne [string]$owned.CreationDate) {
        Write-Output "SKIP PID $processId has been reused by a different process."
        continue
    }
    $commandLine = [string]$current.CommandLine
    $isExporter = $commandLine -like "*prometheus_exporter.py*"
    $isStreamlit = $commandLine -match "streamlit.*run.*app\.py"
    if (-not ($isExporter -or $isStreamlit)) {
        Write-Output "SKIP PID $processId does not match the recorded application process."
        continue
    }
    Stop-Process -Id $processId -Force
    Write-Output "STOPPED PID $processId ($([IO.Path]::GetFileName($current.ExecutablePath)))"
    $stopped++
}

if ($StreamlitOnly) {
    $state.streamlit = @()
    $state | ConvertTo-Json -Depth 6 | Set-Content -Path $StatePath -Encoding UTF8
} elseif ($stopped -gt 0) {
    Remove-Item -LiteralPath $StatePath -Force
}
Write-Output "Stopped $stopped process(es) started by start_mlops.ps1."
Write-Output "Docker containers, databases, and persistent volumes were not changed."
