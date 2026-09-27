# Corx local Docker capacity test: 4 concurrent calls against a container limited to
# --cpus=2 --memory=4g --memory-swap=4g. See docker/README.md for the full explanation of
# what this does and does not measure (short version: a LOCAL DOCKER CAPACITY TEST, not a
# prediction of DigitalOcean or any other cloud host's latency).
#
# This script (the "load runner") runs on the HOST, OUTSIDE the resource-limited container,
# so its own CPU/memory use is never counted against the container's budget. The actual
# pipeline work for each of the 4 calls runs INSIDE the container via `docker exec`, which is
# what puts it under the --cpus/--memory limits -- there is no server in this codebase to
# call over a socket instead (see orchestrator.py; `send_to_caller` is a stub).
#
# Usage:
#   .\docker\run_4call_loadtest.ps1                      # build, smoke test, run, clean up
#                                                         # (default engine: faster-whisper-base.en+prompt)
#   .\docker\run_4call_loadtest.ps1 -SkipBuild            # reuse an already-built image
#   .\docker\run_4call_loadtest.ps1 -Engine whisper-base.en+prompt   # compare against pywhispercpp
#   .\docker\run_4call_loadtest.ps1 -NoCleanup            # leave the container up for inspection

param(
    [string]$Engine = "faster-whisper-base.en+prompt",   # must match orchestrator.STT_ENGINES; keep
                                                          # this in sync with orchestrator.DEFAULT_STT_ENGINE
    [switch]$SkipBuild,
    [switch]$MountHfCache,     # auto-enabled below for a faster-whisper-* engine (downloads via HF);
                               # pass explicitly only if you need it for some other reason
    [switch]$NoCleanup,
    [string]$ContainerName = "corx-loadtest",
    [string]$ImageTag = "corx:loadtest"
)

$ErrorActionPreference = "Stop"
# PS 7.3+ turns a non-zero exit code from ANY native command (docker included) into a
# terminating exception when $ErrorActionPreference = "Stop". That's too aggressive here --
# `docker stats`/`docker exec` can return a transient non-zero exit mid-run without it being
# a real failure, and we already check $LASTEXITCODE explicitly at the points that matter.
if (Test-Path variable:PSNativeCommandUseErrorActionPreference) {
    $PSNativeCommandUseErrorActionPreference = $false
}
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

function Section($title) {
    Write-Host ""
    Write-Host "=== $title ===" -ForegroundColor Cyan
}

# ---------------------------------------------------------------- 1. build
if (-not $SkipBuild) {
    Section "Build"
    docker build -t $ImageTag .
    if ($LASTEXITCODE -ne 0) { throw "docker build failed" }
}

# ---------------------------------------------------------- 2. start container
Section "Start container (--cpus=2 --memory=4g --memory-swap=4g)"
docker rm -f $ContainerName 2>$null | Out-Null

$volumeArgs = @(
    "-v", "${RepoRoot}\models:/models:ro",
    "-v", "${RepoRoot}\benchmarks\utterances:/audio:ro"
)
if ($MountHfCache -or $Engine.StartsWith("faster-whisper")) {
    $hfCache = "$env:USERPROFILE\.cache\huggingface"
    $volumeArgs += @("-v", "${hfCache}:/root/.cache/huggingface:ro")
}

docker run -d --name $ContainerName `
    --platform linux/amd64 `
    --cpus=2 --memory=4g --memory-swap=4g `
    @volumeArgs `
    $ImageTag
if ($LASTEXITCODE -ne 0) { throw "docker run failed" }

try {
    # ------------------------------------------------------ 3. verify limits
    Section "Verify the container actually sees the limits (not just that we asked for them)"
    Write-Host "nproc inside container:"
    docker exec $ContainerName nproc
    Write-Host "cgroup CPU quota/period (cpu.max):"
    docker exec $ContainerName sh -c "cat /sys/fs/cgroup/cpu.max 2>/dev/null || cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us /sys/fs/cgroup/cpu/cpu.cfs_period_us"
    Write-Host "cgroup memory limit (memory.max):"
    docker exec $ContainerName sh -c "cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes"
    docker inspect $ContainerName --format "docker inspect: NanoCpus={{.HostConfig.NanoCpus}} Memory={{.HostConfig.Memory}} MemorySwap={{.HostConfig.MemorySwap}}"

    # ------------------------------------------------------ 4. smoke test
    Section "Smoke test (imports + build_stt + one call)"
    docker exec $ContainerName python3 -c "import orchestrator, stt, stt_whisper, stt_faster_whisper, tts, vad, fsm, reference_fsm, intent; from pathlib import Path; s = orchestrator.build_stt('$Engine', Path('/models')); print('build_stt OK:', type(s).__name__)"
    if ($LASTEXITCODE -ne 0) { throw "smoke test import/build_stt failed -- see output above" }

    $manifest = Get-Content "$RepoRoot\benchmarks\utterances\manifest_real.json" | ConvertFrom-Json
    $usable = $manifest | Where-Object { -not $_.rerecord_pending }
    if ($usable.Count -lt 4) { throw "need at least 4 usable (non-stale) manifest_real.json entries, found $($usable.Count)" }
    $picked = $usable[0..3]

    $smokeEntry = $picked[0]
    $smokeArgs = @(
        "--stream-id", "smoke", "--order-wav", "/audio/$($smokeEntry.wav)", "--confirm-wav", "/audio/yes.wav",
        "--reference", $smokeEntry.reference, "--expected-order-json", ($smokeEntry.expected_order | ConvertTo-Json -Compress -Depth 10),
        "--engine", $Engine
    )
    $smokeOut = docker exec $ContainerName python3 docker/call_once.py @smokeArgs 2>$null
    Write-Host $smokeOut
    $smokeJson = $smokeOut | ConvertFrom-Json
    if ($smokeJson.error) { throw "smoke test call_once.py reported an error:`n$($smokeJson.error)" }
    Write-Host "Smoke test OK: cold_start_s=$($smokeJson.cold_start_s) wer=$($smokeJson.wer) committed_ok=$($smokeJson.committed_ok)" -ForegroundColor Green

    # ------------------------------------------------------ 5. 4-concurrent-call run
    Section "4 concurrent calls"
    $jobs = @()
    for ($i = 0; $i -lt 4; $i++) {
        $entry = $picked[$i]
        $callArgs = @(
            "exec", $ContainerName, "python3", "docker/call_once.py",
            "--stream-id", "$i", "--order-wav", "/audio/$($entry.wav)", "--confirm-wav", "/audio/yes.wav",
            "--reference", $entry.reference, "--expected-order-json", ($entry.expected_order | ConvertTo-Json -Compress -Depth 10),
            "--engine", $Engine
        )
        $jobs += Start-Job -ScriptBlock {
            param($dockerArgs)
            # 2>$null: whisper.cpp logs its model-load chatter to stderr. Left unredirected,
            # Receive-Job surfaces those lines as error-stream records, which get promoted to
            # a terminating RemoteException by the caller's $ErrorActionPreference = "Stop" --
            # aborting the whole script on ordinary log noise, not a real failure.
            & docker @dockerArgs 2>$null
        } -ArgumentList (,$callArgs)
    }

    # Sample container CPU/memory (docker stats), on the HOST, while the 4 calls run.
    $statsSamples = @()
    try {
        while ($jobs | Where-Object { $_.State -eq "Running" }) {
            $line = docker stats $ContainerName --no-stream --format "{{.CPUPerc}}|{{.MemUsage}}"
            if ($line) { $statsSamples += $line }
            Start-Sleep -Milliseconds 300
        }
        Wait-Job -Job $jobs | Out-Null
        # -ErrorAction SilentlyContinue: belt-and-suspenders alongside the 2>$null above --
        # don't let any stray error-stream record from a job abort the whole script.
        $results = $jobs | ForEach-Object { Receive-Job -Job $_ -ErrorAction SilentlyContinue }
        Remove-Job -Job $jobs
    } catch {
        Write-Host "4-concurrent-call section failed: $($_.Exception.Message)" -ForegroundColor Red
        throw
    }

    # ------------------------------------------------------ 6. report
    Section "Results"
    $parsed = @()
    foreach ($r in $results) {
        try { $parsed += ($r | ConvertFrom-Json) } catch { Write-Host "UNPARSEABLE OUTPUT: $r" -ForegroundColor Red }
    }
    foreach ($p in $parsed) {
        if ($p.error) {
            Write-Host "stream $($p.stream_id): ERROR" -ForegroundColor Red
            Write-Host $p.error
        } else {
            Write-Host "stream $($p.stream_id): cold_start=$($p.cold_start_s)s wer=$($p.wer) committed_ok=$($p.committed_ok) total=$($p.total_s)s ttfa_ms=$($p.ttfa_ms -join ',') ttmr_ms=$($p.ttmr_ms -join ',')"
        }
    }

    function Percentile($values, $p) {
        if (-not $values -or $values.Count -eq 0) { return $null }
        $sorted = $values | Sort-Object
        $idx = [Math]::Min([Math]::Floor($sorted.Count * $p / 100), $sorted.Count - 1)
        return $sorted[$idx]
    }

    $allTtfa = $parsed | Where-Object { -not $_.error } | ForEach-Object { $_.ttfa_ms } | Where-Object { $_ -ne $null }
    $allTtmr = $parsed | Where-Object { -not $_.error } | ForEach-Object { $_.ttmr_ms } | Where-Object { $_ -ne $null }
    $allTotal = $parsed | Where-Object { -not $_.error } | ForEach-Object { $_.total_s }
    $allCold = $parsed | ForEach-Object { $_.cold_start_s } | Where-Object { $_ -ne $null }
    $errCount = ($parsed | Where-Object { $_.error }).Count
    $okCount = ($parsed | Where-Object { $_.committed_ok }).Count

    Write-Host ""
    Write-Host "TIME-TO-FIRST-AUDIO ms   p50=$(Percentile $allTtfa 50) p95=$(Percentile $allTtfa 95) (n=$($allTtfa.Count))"
    Write-Host "TIME-TO-MEANINGFUL-RESPONSE ms   p50=$(Percentile $allTtmr 50) p95=$(Percentile $allTtmr 95) (n=$($allTtmr.Count))"
    Write-Host "Per-call total_s   p50=$(Percentile $allTotal 50) p95=$(Percentile $allTotal 95)"
    Write-Host "Cold start s (per stream, always cold -- see docker/README.md)   values=$($allCold -join ', ')"
    Write-Host "Errors: $errCount / 4   |   committed_ok: $okCount / 4"
    Write-Host ""
    Write-Host "Container docker stats samples during the run (CPU% | MemUsage), $($statsSamples.Count) samples:"
    $statsSamples | ForEach-Object { Write-Host "  $_" }

    $report = @{
        engine = $Engine
        results = $parsed
        docker_stats_samples = $statsSamples
        ttfa_ms_p50 = Percentile $allTtfa 50
        ttfa_ms_p95 = Percentile $allTtfa 95
        ttmr_ms_p50 = Percentile $allTtmr 50
        ttmr_ms_p95 = Percentile $allTtmr 95
        errors = $errCount
        committed_ok = $okCount
    }
    $report | ConvertTo-Json -Depth 10 | Out-File "$RepoRoot\docker\loadtest_report.json" -Encoding utf8
    Write-Host ""
    Write-Host "Full report written to docker\loadtest_report.json" -ForegroundColor Green
}
finally {
    if (-not $NoCleanup) {
        Section "Cleanup"
        docker rm -f $ContainerName | Out-Null
        Write-Host "Container removed."
    } else {
        Write-Host "NoCleanup set -- container '$ContainerName' left running. Remove with: docker rm -f $ContainerName"
    }
}
