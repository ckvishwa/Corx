# CPU-only Linux x86_64 image for the current Corx pipeline (VAD -> STT -> reference FSM ->
# TTS), for local Docker capacity testing only -- see docker/README.md.
#
# No model weights are baked in (see "models are supplied" in docker/README.md): they are
# mounted read-only at `docker run` time from the host's models/ directory and, for the
# faster-whisper engine, the host's Hugging Face cache. This keeps the image small and
# reproducible from source alone.
#
# There is no server/streaming endpoint in this codebase (orchestrator.py runs against a WAV
# file; `send_to_caller` is an unimplemented stub). This image does not add one -- it stays
# idle (`sleep infinity`) so a host-side driver can `docker exec` into it per call, which is
# what actually puts the pipeline work inside this container's --cpus/--memory limits while
# keeping the driver itself outside them.

FROM --platform=linux/amd64 python:3.12-slim

# libsndfile1: soundfile's manylinux wheel usually bundles it, but installing it directly
# avoids a class of "works on my machine" failures for a few pounds of image size.
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Source only -- see .dockerignore for what's excluded (models/, recordings, venv, git, test
# audio). Order matters for Docker layer caching: dependencies above change far less often
# than source below.
COPY *.py ./
COPY benchmarks/*.py benchmarks/
COPY tests/ tests/
COPY docker/*.py docker/

# Blanket thread-count safety net: every compute library here (whisper.cpp/pywhispercpp,
# ctranslate2/faster-whisper, onnxruntime/Silero+Piper, numpy/scipy's BLAS) defaults its
# thread pool to the CPU COUNT IT SEES, not the quota it's actually given -- 16 seen vs 2
# quota'd under --cpus=2, which caused real oversubscription (measured: 25 OS threads for a
# single decode, see docker/README.md "thread caps"). This env-level cap is the backstop;
# docker/worker.py additionally passes explicit per-library thread params (n_threads,
# cpu_threads, intra/inter_op_threads) for the ones that expose them, since not every
# library reliably honors these env vars alone.
ENV OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1

ENV PYTHONUNBUFFERED=1
CMD ["sleep", "infinity"]
