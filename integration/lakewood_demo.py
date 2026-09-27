"""
Corx <-> Lakewood integration: Corx supplies VAD + STT + TTS (real
components: vad.StreamingVAD, orchestrator.build_stt()'s default
faster-whisper base.en/int8, tts.StreamingTTS/Piper); Lakewood alone owns
the cart, pricing, corrections, and confirmation
(lakewood.chat.PersistentChat + RuleBasedInterpreter). Corx's own pizza
parser/FSM (fsm.py/reference_fsm.py) is NEVER used here — see
integration/voice_bridge.py's module docstring for the full seam.

Two modes:
  python -m integration.lakewood_demo            scripted verification —
      no live microphone (see below); everything else in the pipeline is
      real: real Corx VAD/STT feed loop, real faster-whisper decode, real
      Lakewood PersistentChat turn, real Piper synthesis of the reply.
  python -m integration.lakewood_demo --live      real microphone + real
      speaker playback, press Enter per turn (see gui.py for the
      continuously-listening Start/End product build on the same bridge).

SYNTHETIC CALLER AUDIO in the scripted mode: this agent has no physical
microphone, so each scripted line is synthesized with Corx's own Piper voice
(resampled 22050Hz -> 16000Hz) and fed through the REAL VAD+STT exactly as
a live caller's audio would be — clearly logged as synthetic, never claimed
as a live-human test. `--live` is the real-microphone path.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

LAKEWOOD_ROOT = Path(r"D:\Projects\Ai")
CORX_ROOT = Path(__file__).resolve().parent.parent

# Env vars a couple of Lakewood modules still read directly (config.py,
# printer defaults) -- harmless here since Lakewood's own STT/TTS providers
# are never imported by this module (Corx's are used instead).
import os  # noqa: E402
os.environ.setdefault("PRINTER_DRY_RUN", "1")

sys.path.insert(0, str(LAKEWOOD_ROOT))
sys.path.insert(0, str(CORX_ROOT))

from integration.voice_bridge import (  # noqa: E402
    CorxLakewoodBridge, SAMPLE_RATE, pcm_to_frames, resample_pcm16,
)

CALLER_TTS_RATE_HINT = 22050  # Piper's native rate; bridge reports the real one


def _speak_headless(bridge: CorxLakewoodBridge, text: str, label: str) -> float:
    """Synthesize (Corx TTS) and report timing/size, but do not play it —
    used by the scripted (no-microphone) path to prove the reply really
    goes through Corx TTS without needing a speaker."""
    t0 = time.perf_counter()
    pcm = bridge.synthesize(text)
    dt = time.perf_counter() - t0
    seconds = len(pcm) / 2 / bridge.tts_sample_rate
    print(f"  [Corx TTS, {label}] {seconds:.2f}s audio synthesized in {dt*1000:.0f}ms: {text!r}")
    return dt


def run_scripted_sequence(bridge: CorxLakewoodBridge, lines: list[str], call_id: str, label: str):
    from lakewood import orders as oe
    from lakewood.chat import session_snapshot

    print(f"\n{'='*90}\n{label}\n{'='*90}")
    print("SYNTHETIC CALLER AUDIO -- no live microphone in this run (see module docstring). "
          "Real Corx VAD + faster-whisper base.en/int8 + Piper, real Lakewood PersistentChat.")

    call = bridge.start_call(call_id)  # one PersistentChat for this whole sequence

    # T-057: disclosure must be spoken before the FIRST transcription of a
    # call -- never inferred, never skipped. Corx TTS, same as every reply.
    _speak_headless(bridge, oe.DISCLOSURE_TEXT, "disclosure")
    call.mark_disclosure_played()

    turns = []
    for i, line in enumerate(lines, start=1):
        print(f"\n-- turn {i} --")
        t_capture0 = time.perf_counter()
        caller_pcm_native = bridge.synthesize(line)  # Corx TTS stands in for the caller's voice
        caller_pcm_16k = resample_pcm16(caller_pcm_native, bridge.tts_sample_rate, SAMPLE_RATE)
        capture_s = time.perf_counter() - t_capture0
        print(f"  caller (synthesized, not live) said : {line!r}")

        t_stt0 = time.perf_counter()
        transcript = bridge.listen_and_transcribe(pcm_to_frames(caller_pcm_16k))
        stt_s = time.perf_counter() - t_stt0
        print(f"  Corx VAD+STT transcribed it as        : {transcript!r}")

        t_app0 = time.perf_counter()
        result = bridge.process_customer_utterance(call, transcript or "")
        app_s = time.perf_counter() - t_app0
        print(f"  Lakewood replied                      : {result.reply!r}")
        print(f"  calls executed                        : {[c['tool'] for c in result.calls]}")

        tts_s = _speak_headless(bridge, result.reply, "reply")
        print(f"  capture(synthesis)={capture_s:.3f}s  stt={stt_s:.3f}s  "
             f"lakewood(app)={app_s:.3f}s  tts={tts_s:.3f}s")
        turns.append(result)

    sess = call.chat.session
    snap = session_snapshot(sess)
    print(f"\nFINAL LAKEWOOD ORDER  state={snap['state']}  cart={snap['cart']}")
    print(f"  subtotal=${snap['subtotal']}  total=${snap['total']}")
    return turns, sess


def verify_two_turn_sequence(bridge: CorxLakewoodBridge):
    """The literal required verification: "A large pepperoni." -> "Add
    mushrooms." must land in the SAME Lakewood session as one pizza line
    carrying both toppings."""
    _turns, sess = run_scripted_sequence(
        bridge, ["A large pepperoni.", "Add mushrooms."],
        "DEMO-TWOTURN", "Required verification: one session, one pizza, both toppings")
    assert len(sess.order.lines) == 1, f"expected 1 line, got {len(sess.order.lines)}"
    line = sess.order.lines[0]
    topping_names = {t.name for t in line.toppings}
    assert topping_names == {"PEPPERONI", "MUSHROOMS"}, f"unexpected toppings: {topping_names}"
    print("\nVERIFIED: one Lakewood session, one pizza line, both toppings present.")


def run_working_flow(bridge: CorxLakewoodBridge):
    """Full flow demonstrating the T-061 size-correction fix (see
    lakewood/interpreter.py): add -> correct size -> add -> close -> confirm
    x2 (T-019/F14 requires the readback answered in a SEPARATE turn) ->
    commit."""
    run_scripted_sequence(
        bridge,
        ["A large pepperoni.", "Actually, make it medium.", "Add mushrooms.",
         "That's it.", "Yes, confirm.", "Yes, confirm."],
        "DEMO-WORKING", "Full working flow incl. size correction (add -> correct size -> "
        "add -> close -> confirm x2 -> commit)",
    )


def run_live():
    """Real microphone + real speaker playback, one turn per Enter press.
    (gui.py builds the continuously-listening Start/End product on the same
    bridge/audio_io primitives.)"""
    from integration import audio_io
    from lakewood import orders as oe

    if not audio_io.microphone_available():
        print("No microphone detected on this machine -- --live cannot capture real audio here.\n"
             "Human microphone acceptance is left PENDING (see report). Run the scripted "
             "verification instead: python -m integration.lakewood_demo")
        return

    print("Building Corx VAD/STT/TTS + Lakewood session (one-time load)...")
    bridge = CorxLakewoodBridge()
    call = bridge.start_call("LIVE-CALL")

    print("Speaking disclosure...")
    disclosure_pcm = bridge.synthesize(oe.DISCLOSURE_TEXT)
    audio_io.play_pcm16(disclosure_pcm, bridge.tts_sample_rate)
    call.mark_disclosure_played()

    print("LAKEWOOD x CORX LIVE VOICE (Enter starts listening; Corx VAD ends the turn "
         "automatically; type quit to exit)")
    while input("Press Enter > ").strip().lower() not in {"quit", "exit"}:
        transcript = bridge.listen_and_transcribe(audio_io.capture_frames(max_seconds=15.0))
        if not transcript:
            print("  (no speech heard)")
            continue
        print(f"STT > {transcript}")
        result = bridge.process_customer_utterance(call, transcript)
        print(f"Assistant > {result.reply}")
        reply_pcm = bridge.synthesize(result.reply)
        audio_io.play_pcm16(reply_pcm, bridge.tts_sample_rate)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true",
                    help="real microphone + speaker, one turn per Enter press")
    args = ap.parse_args()

    if args.live:
        run_live()
        return

    bridge = CorxLakewoodBridge()  # one warm load, reused by both sequences below
    verify_two_turn_sequence(bridge)
    run_working_flow(bridge)


if __name__ == "__main__":
    main()
