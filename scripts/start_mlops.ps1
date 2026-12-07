$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = Join-Path $Root ".venv311\Scripts\python.exe"
$Runtime = Join-Path $env:LOCALAPPDATA "TrafficIntelligenceDashboard"
$StatePath = Join-Path $Runtime "processes.json"
$ExporterScript = Join-Path $PSScriptRoot "prometheus_exporter.py"
New-Item -ItemType Directory -Path $Runtime -Force | Out-Null

function Test-Http([string]$Url) {
    try {
        $response = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 3
        return $response.StatusCode -eq 200
    } catch {
        return $false
    }
}

function Wait-Http([string]$Url, [int]$TimeoutSeconds = 45) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if (Test-Http $Url) { return $true }
        Start-Sleep -Seconds 2
    }
    return $false
}

function Test-PortListening([int]$Port) {
    return [bool](Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
}

function Get-ProcessTree([int]$RootPid) {
    $all = @(Get-CimInstance Win32_Process)
    $selected = @()
    $pending = @($RootPid)
    while ($pending.Count -gt 0) {
        $parentId = [int]$pending[0]
        if ($pending.Count -eq 1) { $pending = @() } else { $pending = @($pending[1..($pending.Count - 1)]) }
        $children = @($all | Where-Object { [int]$_.ParentProcessId -eq $parentId })
        foreach ($child in $children) {
            $selected += $child
            $pending += [int]$child.ProcessId
        }
    }
    $root = Get-CimInstance Win32_Process -Filter "ProcessId=$RootPid" -ErrorAction SilentlyContinue
    if ($root) { $selected += $root }
    return $selected
}

function Save-ProcessTree([int]$RootPid, [string]$CommandPattern) {
    $processes = @(Get-ProcessTree $RootPid | Where-Object {
        [string]$_.CommandLine -match $CommandPattern
    } | ForEach-Object {
        [pscustomobject]@{
            ProcessId = [int]$_.ProcessId
            CreationDate = [string]$_.CreationDate
            Name = [string]$_.Name
            CommandLine = [string]$_.CommandLine
        }
    })
    return $processes
}

if (-not (Test-Path $Python)) {
    throw "Project Python environment not found: $Python"
}
try {
    $dockerVersion = & docker info --format '{{.ServerVersion}}' 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $dockerVersion) {
        throw "Docker Desktop is unavailable. Start Docker Desktop and retry."
    }
    Write-Output "PASS Docker Desktop: $dockerVersion"
} catch {
    Write-Output "FAIL Docker Desktop: $($_.Exception.Message)"
    exit 1
}

$containerNames = @(
    "mlflow-db", "mlflow-server", "prometheus", "grafana", "alertmanager",
    "marquez-db", "marquez-api", "marquez-web"
)
foreach ($containerName in $containerNames) {
    $state = & docker inspect --format '{{.State.Status}}' $containerName 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $state) {
        Write-Output "FAIL container ${containerName}: existing container not found; refusing to recreate it."
        exit 1
    }
    if ($state.Trim() -ne "running") {
        & docker start $containerName | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-Output "FAIL container ${containerName}: could not start existing container."
            exit 1
        }
    }
    Write-Output "PASS container ${containerName}: running"
}

$serviceUrls = [ordered]@{
    MLflow = "http://127.0.0.1:5001/health"
    Prometheus = "http://127.0.0.1:9090/-/healthy"
    Grafana = "http://127.0.0.1:3000/api/health"
    Alertmanager = "http://127.0.0.1:9093/-/healthy"
    Marquez = "http://127.0.0.1:5011/healthcheck"
}
foreach ($service in $serviceUrls.GetEnumerator()) {
    if (-not (Wait-Http $service.Value 45)) {
        Write-Output "FAIL $($service.Key): $($service.Value)"
        exit 1
    }
    Write-Output "PASS $($service.Key): $($service.Value)"
}

$state = [ordered]@{ exporter = $null; streamlit = @() }
if (Test-Path $StatePath) {
    try {
        $previousState = Get-Content -Raw -Path $StatePath | ConvertFrom-Json
        if ($previousState.exporter) {
            if ($previousState.exporter -is [array]) {
                $state.exporter = @($previousState.exporter)
            } elseif ($previousState.exporter.ProcessId) {
                $oldExporter = Get-CimInstance Win32_Process -Filter "ProcessId=$($previousState.exporter.ProcessId)" -ErrorAction SilentlyContinue
                if ($oldExporter) {
                    $state.exporter = @(Save-ProcessTree ([int]$previousState.exporter.ProcessId) "prometheus_exporter\.py")
                } else {
                    $state.exporter = @($previousState.exporter)
                }
            }
        }
        if ($previousState.streamlit) {
            $state.streamlit = @($previousState.streamlit | Where-Object {
                $_.CommandLine -match "streamlit.*run.*app\.py"
            })
        }
    } catch {
        Write-Output "WARN Could not read previous process ownership file; existing processes will not be stopped."
    }
}

if (-not (Test-Http "http://127.0.0.1:8000/health")) {
    if ((Test-PortListening 8000) -or (Test-PortListening 8001)) {
        Write-Output "FAIL exporter ports 8000/8001 are occupied by an unrecognized service; refusing to start a duplicate."
        exit 1
    }
    $exporter = Start-Process -FilePath $Python `
        -ArgumentList "-u `"$ExporterScript`"" `
        -WorkingDirectory $Root `
        -PassThru `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $Runtime "exporter.stdout.log") `
        -RedirectStandardError (Join-Path $Runtime "exporter.stderr.log")
    if (-not (Wait-Http "http://127.0.0.1:8000/health" 20)) {
        Write-Output "FAIL Prometheus exporter startup. See $Runtime\exporter.stderr.log"
        exit 1
    }
    $state.exporter = @(Save-ProcessTree $exporter.Id "prometheus_exporter\.py")
    Write-Output "PASS exporter started independently on port 8000"
} else {
    if (-not (Test-Http "http://127.0.0.1:8001/health")) {
        Write-Output "FAIL port 8000 is occupied by a non-managed exporter; update listener 8001 is unavailable."
        exit 1
    }
    Write-Output "PASS exporter already running; no duplicate started"
}

if (-not (Test-Http "http://127.0.0.1:8501/_stcore/health")) {
    if (Test-PortListening 8501) {
        Write-Output "FAIL Streamlit port 8501 is occupied but its health endpoint is unavailable."
        exit 1
    }
    $streamlit = Start-Process -FilePath $Python `
        -ArgumentList "-u -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true" `
        -WorkingDirectory $Root `
        -PassThru `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $Runtime "streamlit.stdout.log") `
        -RedirectStandardError (Join-Path $Runtime "streamlit.stderr.log")
    if (-not (Wait-Http "http://127.0.0.1:8501/_stcore/health" 90)) {
        Write-Output "FAIL Streamlit startup. See $Runtime\streamlit.stderr.log"
        exit 1
    }
    $state.streamlit = @(Save-ProcessTree $streamlit.Id "streamlit.*run.*app\.py")
    Write-Output "PASS Streamlit started on port 8501"
} else {
    Write-Output "PASS Streamlit already healthy; no duplicate started"
}

$state | ConvertTo-Json -Depth 6 | Set-Content -Path $StatePath -Encoding UTF8
Write-Output ""
Write-Output "Service URLs:"
Write-Output "  Streamlit:    http://127.0.0.1:8501"
Write-Output "  Metrics:      http://127.0.0.1:8000/metrics"
Write-Output "  Prometheus:   http://localhost:9090"
Write-Output "  Grafana:      http://localhost:3000"
Write-Output "  Alertmanager: http://localhost:9093"
Write-Output "  MLflow:       http://localhost:5001"
Write-Output "  Marquez API:  http://localhost:5012"
Write-Output "  Marquez UI:   http://localhost:3001"
