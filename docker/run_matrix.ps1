# Corx local Docker capacity matrix: concurrency {1,2,4} x engine {whisper-base.en+prompt,
# faster-whisper-base.en+prompt}, each in a FRESH container (--cpus=2 --memory=4g
# --memory-swap=4g) so cold_start_s and docker-stats are clean per cell, using the warm
# shared-model worker pool (docker/worker.py) -- not one fresh process per call.
#
# Still a LOCAL DOCKER CAPACITY TEST on this laptop's Docker Desktop VM, not a DigitalOcean
# latency prediction. See docker/README.md.
#
# Usage:
#   .\docker\run_matrix.ps1                 # build, then run all 6 cells
#   .\docker\run_matrix.ps1 -SkipBuild

param(
    [switch]$SkipBuild,
    [string[]]$Engines = @("faster-whisper-base.en+prompt", "whisper-base.en+prompt"),
    [int[]]$Concurrencies = @(1, 2, 4),
    [int]$PoolSize = 2,
    [string]$ContainerName = "corx-matrix",
    [string]$ImageTag = "corx:loadtest"
)

$ErrorActionPreference = "Stop"
if (Test-Path variable:PSNativeCommandUseErrorActionPreference) { $PSNativeCommandUseErrorActionPreference = $false }
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

function Section($title) { Write-Host ""; Write-Host "=== $title ===" -ForegroundColor Cyan }

if (-not $SkipBuild) {
    Section "Build"
    docker build -t $ImageTag .
    if ($LASTEXITCODE -ne 0) { throw "docker build failed" }
}

function Percentile($values, $p) {
    if (-not $values -or $values.Count -eq 0) { return $null }
    $sorted = $values | Sort-Object
    $idx = [Math]::Min([Math]::Floor($sorted.Count * $p / 100), $sorted.Count - 1)
    return $sorted[$idx]
}

$hfCache = "$env:USERPROFILE\.cache\huggingface"
$cells = @()

foreach ($engine in $Engines) {
    foreach ($concurrency in $Concurrencies) {
        Section "engine=$engine concurrency=$concurrency pool_size=$PoolSize"

        docker rm -f $ContainerName 2>$null | Out-Null
        docker run -d --name $ContainerName --platform linux/amd64 `
            --cpus=2 --memory=4g --memory-swap=4g `
            -v "${RepoRoot}\models:/models:ro" -v "${RepoRoot}\benchmarks\utterances:/audio:ro" `
            -v "${hfCache}:/root/.cache/huggingface:ro" `
            $ImageTag | Out-Null

        $statsSamples = @()
        $statsJob = Start-Job -ScriptBlock {
            param($name)
            while ($true) {
                $l = docker stats $name --no-stream --format "{{.CPUPerc}}|{{.MemUsage}}" 2>$null
                if ($l) { $l }
                Start-Sleep -Milliseconds 300
            }
        } -ArgumentList $ContainerName

        $t0 = Get-Date
        $out = docker exec $ContainerName python3 docker/worker.py `
            --engine $engine --concurrency $concurrency --pool-size $PoolSize 2>$null
        $wallS = ((Get-Date) - $t0).TotalSeconds

        Stop-Job -Job $statsJob | Out-Null
        $statsSamples = Receive-Job -Job $statsJob -ErrorAction SilentlyContinue
        Remove-Job -Job $statsJob -Force

        docker rm -f $ContainerName | Out-Null

        try {
            $parsed = $out | ConvertFrom-Json
        } catch {
            Write-Host "UNPARSEABLE worker.py output:" -ForegroundColor Red
            Write-Host $out
            continue
        }
        if ($parsed.error -and -not $parsed.results) {
            Write-Host "worker.py-level error: $($parsed.error)" -ForegroundColor Red
            continue
        }

        $results = $parsed.results
        $allTtfa = $results | Where-Object { -not $_.error } | ForEach-Object { $_.ttfa_ms } | Where-Object { $_ -ne $null }
        $allTtmr = $results | Where-Object { -not $_.error } | ForEach-Object { $_.ttmr_ms } | Where-Object { $_ -ne $null }
        # Split TTFA into cold (first-ever ack synth on that pool slot) vs warm (every later
        # ack on the same slot, cached -- see orchestrator._synthesize_ack). Blending the two
        # into one p50 makes a real, correct near-zero cache-hit number look like a bug.
        $coldTtfa = @(); $warmTtfa = @()
        foreach ($r in ($results | Where-Object { -not $_.error })) {
            if (-not $r.ttfa_ms -or $r.ttfa_ms.Count -eq 0) { continue }
            if ($r.is_first_call_on_slot) {
                $coldTtfa += $r.ttfa_ms[0]
                if ($r.ttfa_ms.Count -gt 1) { $warmTtfa += $r.ttfa_ms[1..($r.ttfa_ms.Count - 1)] }
            } else {
                $warmTtfa += $r.ttfa_ms
            }
        }
        $errCount = ($results | Where-Object { $_.error }).Count
        $okCount = ($results | Where-Object { $_.committed_ok }).Count
        $cpuVals = $statsSamples | ForEach-Object { [double](($_ -split '\|')[0].TrimEnd('%')) }
        $memLast = if ($statsSamples.Count -ge 2) { ($statsSamples[-2] -split '\|')[1] } else { $null }

        $cell = [ordered]@{
            engine = $engine; concurrency = $concurrency; pool_size = $PoolSize
            cold_start_s = $parsed.cold_start_s
            ttfa_ms_p50 = Percentile $allTtfa 50; ttfa_ms_p95 = Percentile $allTtfa 95
            ttfa_cold_ms_p50 = Percentile $coldTtfa 50; ttfa_cold_ms_p95 = Percentile $coldTtfa 95
            ttfa_warm_ms_p50 = Percentile $warmTtfa 50; ttfa_warm_ms_p95 = Percentile $warmTtfa 95
            ttmr_ms_p50 = Percentile $allTtmr 50; ttmr_ms_p95 = Percentile $allTtmr 95
            cpu_pct_p50 = Percentile $cpuVals 50; cpu_pct_p95 = Percentile $cpuVals 95
            cpu_pct_max = if ($cpuVals) { ($cpuVals | Measure-Object -Maximum).Maximum } else { $null }
            peak_mem = $memLast
            errors = $errCount; committed_ok = $okCount; n_calls = $results.Count
            wall_s = [Math]::Round($wallS, 2)
            results = $results
        }
        $cells += [PSCustomObject]$cell

        Write-Host ("cold_start=$($cell.cold_start_s)s  TTFA(all) p50/p95=$($cell.ttfa_ms_p50)/$($cell.ttfa_ms_p95)ms " +
            "[cold-synth p50/p95=$($cell.ttfa_cold_ms_p50)/$($cell.ttfa_cold_ms_p95)ms, " +
            "cache-hit p50/p95=$($cell.ttfa_warm_ms_p50)/$($cell.ttfa_warm_ms_p95)ms]  " +
            "TTMR p50/p95=$($cell.ttmr_ms_p50)/$($cell.ttmr_ms_p95)ms  CPU p50/max=$($cell.cpu_pct_p50)/$($cell.cpu_pct_max)%  " +
            "peak_mem=$($cell.peak_mem)  errors=$($cell.errors)/$($cell.n_calls)  committed_ok=$($cell.committed_ok)/$($cell.n_calls)")
    }
}

Section "Matrix summary"
$cells | Format-Table engine, concurrency, cold_start_s, ttfa_ms_p50, ttfa_ms_p95, ttmr_ms_p50, ttmr_ms_p95, `
    cpu_pct_p50, cpu_pct_max, peak_mem, errors, committed_ok -AutoSize

$cells | ConvertTo-Json -Depth 10 | Out-File "$RepoRoot\docker\matrix_report.json" -Encoding utf8
Write-Host ""
Write-Host "Full report written to docker\matrix_report.json" -ForegroundColor Green
Write-Host "LOCAL DOCKER CAPACITY TEST on this laptop's Docker Desktop VM -- not a DigitalOcean prediction." -ForegroundColor Yellow
