$ErrorActionPreference = "Continue"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ExpectedModelSha256 = "dfbee16c0b6360ab541f32d620f6557a7c7db1c85c6ebbfa01c816397787de30"
$Checks = @()

function Add-Check([string]$Name, [bool]$Passed, [string]$Evidence) {
    $script:Checks += [pscustomobject]@{
        Task = $Name
        Status = if ($Passed) { "PASS" } else { "FAIL" }
        Evidence = $Evidence
    }
}

function Get-Http([string]$Url) {
    try {
        return Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 5
    } catch {
        return $null
    }
}

$modelPath = Join-Path $Root "best.pt"
$summaryPath = Join-Path $Root "reports\model_evaluation\evaluation_summary.json"
$reportPath = Join-Path $Root "reports\model_evaluation\evaluation_report.md"
$summary = $null
$hash = $null
if (Test-Path $modelPath) {
    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $modelPath).Hash.ToLowerInvariant()
    Add-Check "Model file and original SHA256" ($hash -eq $ExpectedModelSha256) $hash
} else {
    Add-Check "Model file and original SHA256" $false "best.pt is missing"
}

if (Test-Path $summaryPath) {
    try { $summary = Get-Content -Raw -Path $summaryPath | ConvertFrom-Json } catch {}
    Add-Check "Evaluation report exists" (Test-Path $reportPath) $reportPath
    $datasetPassed = $summary -and $summary.dataset_audit -and $summary.dataset_audit.status -eq "valid"
    Add-Check "Test dataset validation" ([bool]$datasetPassed) $(if ($datasetPassed) { "valid test split audited" } else { [string]$summary.blocking_reason })
    $evaluationPassed = $summary -and $summary.status -eq "COMPLETED" -and $summary.metrics
    Add-Check "YOLO model evaluation" ([bool]$evaluationPassed) $(if ($evaluationPassed) { "metrics present" } else { "evaluation status: $($summary.status)" })
    $integrityPassed = $summary -and $summary.model_sha256_before -eq $summary.model_sha256_after -and $summary.model_sha256_after -eq $hash
    Add-Check "Model integrity before/after evaluation" ([bool]$integrityPassed) "before=$($summary.model_sha256_before); after=$($summary.model_sha256_after); current=$hash"
    if ($summary.mlflow_run_id) {
        try {
            $runUrl = "http://127.0.0.1:5001/api/2.0/mlflow/runs/get?run_id=$($summary.mlflow_run_id)"
            $runResponse = Invoke-RestMethod -Uri $runUrl -TimeoutSec 10
            $runPassed = $runResponse.run.info.status -eq "FINISHED"
            Add-Check "MLflow evaluation logging" ([bool]$runPassed) "run_id=$($summary.mlflow_run_id); status=$($runResponse.run.info.status)"
        } catch {
            Add-Check "MLflow evaluation logging" $false "run $($summary.mlflow_run_id) not available: $($_.Exception.Message)"
        }
    } else {
        Add-Check "MLflow evaluation logging" $false "No genuine evaluation run was recorded."
    }
} else {
    Add-Check "Evaluation report exists" $false $summaryPath
    Add-Check "Test dataset validation" $false "No evaluation audit summary exists."
    Add-Check "YOLO model evaluation" $false "No evaluation summary exists."
    Add-Check "Model integrity before/after evaluation" $false "No evaluation hash comparison exists."
    Add-Check "MLflow evaluation logging" $false "No evaluation run ID exists."
}

$streamlit = Get-Http "http://127.0.0.1:8501/_stcore/health"
Add-Check "Streamlit health" ($null -ne $streamlit -and $streamlit.StatusCode -eq 200) $(if ($streamlit) { "HTTP $($streamlit.StatusCode)" } else { "unreachable" })

$exporterHealth = Get-Http "http://127.0.0.1:8000/health"
$metricsResponse = Get-Http "http://127.0.0.1:8000/metrics"
Add-Check "Exporter health" ($null -ne $exporterHealth -and $exporterHealth.StatusCode -eq 200) $(if ($exporterHealth) { "HTTP $($exporterHealth.StatusCode)" } else { "unreachable" })
$requiredMetrics = @(
    "traffic_intelligence_app_up",
    "traffic_intelligence_image_detections_total",
    "traffic_intelligence_video_detections_total",
    "traffic_intelligence_signs_detected_total",
    "traffic_intelligence_signs_by_class_total",
    "traffic_intelligence_inference_seconds",
    "traffic_intelligence_prediction_failures_total",
    "traffic_intelligence_application_errors_total"
)
$missingMetrics = @()
if ($metricsResponse) {
    foreach ($metric in $requiredMetrics) {
        if (-not $metricsResponse.Content.Contains($metric)) { $missingMetrics += $metric }
    }
}
Add-Check "Prometheus metrics" ($null -ne $metricsResponse -and $metricsResponse.StatusCode -eq 200 -and $missingMetrics.Count -eq 0) $(if ($null -eq $metricsResponse) { "metrics endpoint unreachable" } elseif ($missingMetrics.Count) { "missing: $($missingMetrics -join ', ')" } else { "HTTP 200; all required metric families present" })

try {
    $targets = Invoke-RestMethod -Uri "http://127.0.0.1:9090/api/v1/targets" -TimeoutSec 5
    $active = @($targets.data.activeTargets)
    $expectedJobs = @("prometheus", "traffic-intelligence")
    $targetEvidence = @()
    $targetsPassed = $true
    foreach ($job in $expectedJobs) {
        $target = $active | Where-Object { $_.labels.job -eq $job } | Select-Object -First 1
        if (-not $target -or $target.health -ne "up") { $targetsPassed = $false }
        $targetEvidence += "$job=$($(if ($target) { $target.health } else { 'missing' }))"
    }
    Add-Check "Prometheus targets" $targetsPassed ($targetEvidence -join "; ")
} catch {
    Add-Check "Prometheus targets" $false $_.Exception.Message
}

try {
    & docker exec prometheus promtool check rules /etc/prometheus/alert_rules.yml | Out-Null
    Add-Check "Prometheus alert rules" ($LASTEXITCODE -eq 0) $(if ($LASTEXITCODE -eq 0) { "promtool accepted alert_rules.yml" } else { "promtool failed" })
} catch {
    Add-Check "Prometheus alert rules" $false $_.Exception.Message
}

foreach ($service in @(
    @{Name="Grafana health"; Url="http://127.0.0.1:3000/api/health"},
    @{Name="Alertmanager health"; Url="http://127.0.0.1:9093/-/healthy"},
    @{Name="Marquez API health"; Url="$(if ($env:MARQUEZ_URL) { $env:MARQUEZ_URL.TrimEnd('/') } else { 'http://127.0.0.1:5012' })/healthcheck"}
)) {
    $response = Get-Http $service.Url
    Add-Check $service.Name ($null -ne $response -and $response.StatusCode -eq 200) $(if ($response) { "HTTP $($response.StatusCode)" } else { "unreachable: $($service.Url)" })
}

try {
    Push-Location $Root
    & docker compose config --quiet
    $composePassed = $LASTEXITCODE -eq 0
    Pop-Location
    Add-Check "Docker Compose configuration" $composePassed $(if ($composePassed) { "docker compose config valid" } else { "docker compose config failed" })
} catch {
    if ((Get-Location).Path -eq $Root) { Pop-Location }
    Add-Check "Docker Compose configuration" $false $_.Exception.Message
}

$Checks | Format-Table -AutoSize -Wrap
$failed = @($Checks | Where-Object { $_.Status -eq "FAIL" })
Write-Output "Summary: $($Checks.Count - $failed.Count) passed; $($failed.Count) failed."
if ($failed.Count -gt 0) { exit 1 }
exit 0
