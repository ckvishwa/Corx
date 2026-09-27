# Corx local Docker capacity test

Answers one question: **does the current pipeline fit inside 2 x86 CPUs and 4 GiB RAM under
4 concurrent calls, on this laptop?** It does not, and cannot, tell you what a DigitalOcean
(or any cloud) droplet would measure -- see "What this is NOT" below.

## What was actually inspected before building this

- `README.md`: documents Vosk + Piper + Silero VAD, no whisper family, no server -- **stale**
  relative to this session's Phase 1 work (whisper adapters added, Vosk kept only as a
  comparison baseline). Not edited here per "preserve unrelated work" / "don't change things
  to improve the score" -- flagging it, not fixing it, since that wasn't asked.
- `requirements.txt`: floor-only (`vosk>=0.3.45` etc.), no whisper family pinned. Left as-is;
  `requirements-docker.txt` (new, Docker-only) pins exact versions verified working this
  session (`py -m pip freeze`).
- `orchestrator.py`, `stt.py`, `stt_whisper.py`, `stt_faster_whisper.py`: the actual pipeline.
  **No server, no socket, no HTTP endpoint anywhere in this codebase** (grepped for
  FastAPI/Flask/socket/websocket/uvicorn/aiohttp -- zero hits). `orchestrator.py`'s
  `__main__` runs against a WAV file; `send_to_caller(chunk)` is a comment, never
  implemented. This has direct consequences for what "4 concurrent calls" can mean here --
  see below.
- `benchmarks/run_benchmark.py`, `benchmarks/phase0_stt_bakeoff.py`: existing benchmark/load
  scripts. `run_benchmark.py --real` is the closest existing analog to what this task wants,
  and `docker/call_once.py` reuses its same building blocks (`orchestrator.run_turns`,
  `scoring.wer`/`item_recovery`, `telephony.load_recording`) rather than reinventing them.
- Model paths: `models/vosk-model-small-en-us-0.15/`, `models/whisper/ggml-*.bin`,
  `models/en_US-amy-medium.onnx(.json)`. faster-whisper does not use a local file at all --
  it downloads/caches a CTranslate2 model from Hugging Face into `~/.cache/huggingface` on
  first use.
- `git status`: clean at the start of this task (local repo from the earlier Codespace
  pre-flight; that temp GitHub remote was already deleted). Nothing here was committed.

## Why there's no server, and what "4 concurrent calls" means as a result

Since `orchestrator.py` has no request-handling loop, "a call" here means: build a
VAD+STT+TTS+FSM instance and run one order recording through it end to end
(`docker/call_once.py`, invoked once per call). There is no persistent process that could
stay warm between calls, so **every one of the 4 "concurrent calls" is a cold start** --
this codebase has no warm-handler path to measure, so none is invented. `cold_start_s` in
the report is the real, honest cost of building those four instances from scratch, not a
stand-in for a production "Nth call on an already-warm server" number (which would require
building an actual service -- out of scope here, flagged rather than faked).

"Concurrent" is real, though: `docker/run_4call_loadtest.ps1` launches all 4 calls via
`docker exec` into the SAME running container at (approximately) the same time, so they
genuinely share and contend for that one container's `--cpus=2 --memory=4g` budget -- that
contention is exactly what this test is measuring.

## How models are supplied

None are baked into the image (`.dockerignore` excludes `models/`). They're mounted
read-only at `docker run` time:

- `models/` (host) -> `/models` (container, read-only): Vosk, whisper.cpp ggml files, the
  Piper voice. Already present locally in this repo.
- faster-whisper only: `~/.cache/huggingface` (host) -> `/root/.cache/huggingface`
  (container, read-only), via `-MountHfCache`. If that cache doesn't already have the
  `base.en` CTranslate2 model, faster-whisper will try to download it inside the container,
  which needs network access the container may not have -- pre-populate the cache on the
  host first (`python -c "from faster_whisper import WhisperModel; WhisperModel('base.en')"`)
  if so.

This keeps the image small (~1-2 GB from Python + deps, not 250+ MB of weights) and
reproducible from source alone; anyone with the models directory can run it without
rebuilding.

## What gets measured, and what's honestly NOT measurable here

Per call (`docker/call_once.py`), for the order recording + its "yes" confirmation, through
the SAME single 8 kHz mu-law phone path `benchmarks/run_benchmark.py --real` uses
(`telephony.load_recording(path, codec=True)`, applied exactly once to each ORIGINAL
wideband source file -- never to an already-degraded one):

- time-to-first-audio (`ttfa_ms`, the ack -- only present for a batch/whisper engine;
  vosk-small has no ack-first path and this list will be empty for it)
- time-to-meaningful-response (`ttmr_ms`)
- total wall time for the call (`total_s`)
- error (full traceback if the call raised, instead of silently reporting a fake number)
- order correctness: `wer` (transcript accuracy) and `committed_ok` (did the FSM commit
  exactly the expected item set)
- cold_start_s (see above -- this is real, but it is not a warm-handler number)

The driver (`run_4call_loadtest.ps1`) additionally samples `docker stats` on the host during
the run for container CPU% and memory usage, and prints the container's own view of its
cgroup limits (`nproc`, `cpu.max`, `memory.max`) so you can see it's *actually* constrained,
not just asked to be.

## What this is NOT

This is a **local Docker capacity test on your Windows laptop's Docker Desktop VM**. It does
not predict DigitalOcean (or any cloud host's) latency: different CPU microarchitecture,
different noisy-neighbor situation, different storage/network, and Docker Desktop's own
VM/WSL2 layer sits between this container and the real host CPU. Use it to answer "does this
pipeline fit in 2 CPU / 4 GiB at all, roughly" -- not "what will the droplet measure."

## Exact PowerShell commands

```powershell
# Build, smoke test, run the 4-call test, clean up -- all in one:
.\docker\run_4call_loadtest.ps1

# Reuse an already-built image (skip the build step):
.\docker\run_4call_loadtest.ps1 -SkipBuild

# Test the faster-whisper engine instead (needs the HF cache mounted):
.\docker\run_4call_loadtest.ps1 -Engine faster-whisper-base.en+prompt -MountHfCache

# Leave the container running afterward, for manual inspection:
.\docker\run_4call_loadtest.ps1 -NoCleanup

# Manual equivalents, if you want to run steps yourself instead of the script:
docker build -t corx:loadtest .
docker run -d --name corx-loadtest --platform linux/amd64 --cpus=2 --memory=4g --memory-swap=4g `
    -v "${PWD}\models:/models:ro" -v "${PWD}\benchmarks\utterances:/audio:ro" corx:loadtest

# Inspect the limits the container actually sees:
docker exec corx-loadtest nproc
docker exec corx-loadtest sh -c "cat /sys/fs/cgroup/cpu.max; cat /sys/fs/cgroup/memory.max"
docker inspect corx-loadtest --format "NanoCpus={{.HostConfig.NanoCpus}} Memory={{.HostConfig.Memory}}"

# Smoke test one call:
docker exec corx-loadtest python3 docker/call_once.py --stream-id 0 `
    --order-wav /audio/real_u01_single_toppings.wav --confirm-wav /audio/yes.wav `
    --reference "..." --expected-order-json "{...}" --engine whisper-base.en+prompt

# Watch resource use live during a run (separate terminal):
docker stats corx-loadtest

# Clean up:
docker rm -f corx-loadtest
```
