# Corx

A self-hosted, CPU-only, GPU-free voice orchestration engine — the "brain" that
replaces Vapi/Retell's managed platform layer. Target: round-trip turn latency
under 600ms, measured (not assumed) on your actual hardware.

## Why this exists

Vapi's own engineering writeup describes their real latency win as architectural,
not just "faster models": process audio continuously in small chunks, start
working from *partial* transcripts while the caller is still talking, predict
end-of-turn with a model instead of a fixed silence timer, and stream TTS output
so audio starts before the full response text exists. This project reproduces
that pattern with open-source, CPU-native components:

| Stage              | Component        | Why this one |
|---------------------|-------------------|---------------|
| Turn detection (VAD) | Silero VAD        | Tiny, fast, CPU-native, MIT license |
| Speech-to-text       | Vosk              | Genuinely streaming/incremental (partial results as words are spoken) — not a batch engine like Whisper/Faster-Whisper |
| Order logic          | **your lakewood FSM** | Not built here — see Integration Point below |
| Text-to-speech        | Piper             | CPU-native, streams audio chunks incrementally, already your production TTS choice |

No GPU anywhere in this stack. That's deliberate — it's what removes both the
~$300/mo always-on GPU cost and the 12-second cold-start problem you hit
testing Parakeet.

## What's in this scaffold right now

This is the **core audio loop**, testable locally against a WAV file or a
microphone, *before* it's wired to a live phone call. Get this measuring real
numbers first, then plug it into your LiveKit SIP call loop once the core
timing is proven.

- `vad.py` — Silero VAD wrapper: frame-by-frame speech/silence detection
- `stt.py` — Vosk streaming wrapper: emits partial transcripts continuously,
  a final transcript at end-of-speech
- `tts.py` — Piper streaming wrapper: yields audio chunks incrementally
- `latency_harness.py` — per-turn timing (now with partial-transcript
  checkpoints, not just VAD-end-to-final)
- `orchestrator.py` — wires all four together into one turn loop, with two
  clearly marked integration points for your lakewood FSM

## Setup

```bash
pip install -r requirements.txt

# Vosk model (small English model, ~50MB, good starting point)
wget https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
unzip vosk-model-small-en-us-0.15.zip -d models/

# Piper voice (pick any en_US voice)
# https://github.com/rhasspy/piper/blob/master/VOICES.md
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx -P models/
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx.json -P models/
```

## Integration point 1: partial transcripts → speculative retrieval

In `orchestrator.py`, `on_partial(text)` fires every time Vosk updates its
guess *while the caller is still talking*. This is where you'd call into
your `MenuCandidateRetriever` (exact → alias → fuzzy) speculatively — warm
the cache, don't authorize a mutation. Throw the result away if the next
partial changes the interpretation. It's cheap because it's local lookups,
not an LLM call.

## Integration point 2: final transcript → your FSM boundary

`on_final(text)` fires once at end-of-speech (VAD silence + Vosk's finalized
result). This is where your real turn happens:

```python
proposal = interpreter.propose(text, session)
decision = authorize_cart_mutation(proposal)
if decision.allowed:
    session.commit(proposal)
    response_text = ...  # confirmation
else:
    response_text = ...  # clarification, per decision.reason
```

That logic lives in your lakewood repo, not here. `intent.py` defines the
Protocols (interpreter / validator / authorizer / session / responder) and
`fsm.OrderTurnHandler` runs a turn through them; `reference_fsm.py` is a
rule-based implementation for testing only. Corx never imports Lakewood.

## Next steps, in order

1. Run `orchestrator.py` against a test WAV file, confirm the pipeline works
   end to end and look at `latency_log.jsonl`
2. Swap `fsm_turn_stub` for your real lakewood interpreter/authorization call
3. Run `python latency_harness.py analyze` — see where you actually stand
   against 600ms before touching telephony at all
4. Only once that's proven: wire `orchestrator.py`'s audio input/output to a
   LiveKit SIP audio track instead of a WAV file, so it runs on real calls
