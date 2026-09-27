"""
Corx <-> Lakewood integration demo: Corx supplies audio capture, endpointing,
transcription, and spoken playback; Lakewood owns the cart, pricing,
clarification, and confirmation (lakewood.chat.PersistentChat + RuleBasedInterpreter).

This does NOT reimplement STT/TTS/VAD -- Lakewood already has its own, real,
faster-whisper + Piper + Silero-VAD implementation (lakewood/voice.py's
LocalVoiceLoop, SoundDeviceMicrophone), built well before this session. The
"smallest demo" here is: confirm that implementation is wired for base.en/int8/
Piper, and drive it through the specified verification sequence.

For a REAL microphone/headphone run (a human actually speaking), use Lakewood's
own entry point directly -- see run_live() / the module docstring below for the
exact command. This script's automated verification path (run_scripted_sequence)
exists because this agent has no physical microphone: it stands in a caller by
synthesizing each scripted line with Piper (the SAME TTS voice Lakewood replies
with) into a WAV, then feeds that WAV through Lakewood's REAL faster-whisper
transcription, REAL PersistentChat turn processing, and REAL Piper reply
synthesis -- everything except the live microphone and live human voice is the
real pipeline, not a stand-in. This is clearly logged as synthetic caller audio,
never presented as a live-human test.

Usage:
    python -m integration.lakewood_demo                 # scripted verification
    python -m integration.lakewood_demo --live           # print the real live-mic command
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import tempfile
from pathlib import Path

LAKEWOOD_ROOT = Path(r"D:\Projects\Ai")
CORX_ROOT = Path(__file__).resolve().parent.parent

# Env vars Lakewood's own providers read (lakewood/stt/faster_whisper_provider.py,
# lakewood/tts/piper_provider.py) -- set before any lakewood import touches them.
os.environ.setdefault("LAKEWOOD_STT_PROVIDER", "faster_whisper")
os.environ.setdefault("LAKEWOOD_STT_MODEL", "base.en")
os.environ.setdefault("LAKEWOOD_STT_DEVICE", "cpu")
os.environ.setdefault("LAKEWOOD_STT_COMPUTE_TYPE", "int8")
os.environ.setdefault("LAKEWOOD_TTS_PROVIDER", "piper")
os.environ.setdefault("LAKEWOOD_PIPER_MODEL", str(LAKEWOOD_ROOT / "piper-voices" / "en_US-lessac-medium.onnx"))
os.environ.setdefault("PRINTER_DRY_RUN", "1")   # no real kitchen dispatch -- Lakewood's own default too

sys.path.insert(0, str(LAKEWOOD_ROOT))


class SynthesizedCallerMicrophone:
    """
    Stands in for lakewood.voice.SoundDeviceMicrophone's `capture(output_path,
    seconds) -> float` interface -- same shape LocalVoiceLoop expects, so it
    drops in without touching LocalVoiceLoop/PersistentChat/the real STT or TTS
    at all. Each call pops the next scripted line and synthesizes it with Piper
    (via the SAME TTS provider Lakewood uses for replies) as the "caller's"
    audio -- there is no live microphone here, and this is never claimed to be
    live-human audio in the report this script prints.
    """

    def __init__(self, lines: list[str], tts_for_caller_voice):
        self._lines = list(lines)
        self._tts = tts_for_caller_voice
        self.synthesized_lines: list[str] = []

    def capture(self, output_path: str, seconds: float = 15.0) -> float:
        if not self._lines:
            raise RuntimeError("SynthesizedCallerMicrophone: no more scripted lines")
        line = self._lines.pop(0)
        self.synthesized_lines.append(line)
        r = self._tts.synthesize(line, output_path)
        return r.latency_seconds   # reported as "capture_seconds" -- honestly labeled below, not hidden


def run_scripted_sequence(lines: list[str], call_id: str, label: str):
    from lakewood.chat import PersistentChat
    from lakewood.persistence.memory_repository import InMemorySessionRepository
    from lakewood.config import CONFIG
    from lakewood.stt.faster_whisper_provider import make_stt_provider
    from lakewood.tts import make_tts_provider
    from lakewood.voice import LocalVoiceLoop, report_latency

    print(f"\n{'='*90}\n{label}\n{'='*90}")

    stt = make_stt_provider()
    tts = make_tts_provider()
    mic = SynthesizedCallerMicrophone(lines, tts_for_caller_voice=tts)
    call = PersistentChat.start(InMemorySessionRepository(), CONFIG.inbound_did, call_id, "+10000000000")
    loop = LocalVoiceLoop(call, stt, tts, mic)

    turns = []
    for i in range(len(lines)):
        turn = loop.turn(seconds=15.0)
        turns.append(turn)
        print(f"\n-- turn {i+1} --")
        print(f"  caller (synthesized, not live) said : {mic.synthesized_lines[i]!r}")
        print(f"  STT transcribed it as                : {turn.transcript!r}")
        print(f"  Lakewood replied                     : {turn.reply!r}")
        print(f"  capture(synthesis of caller line)={turn.capture_seconds:.3f}s  "
              f"stt={turn.stt_seconds:.3f}s  lakewood(app)={turn.app_seconds:.3f}s  "
              f"tts_first_audio={turn.tts_first_audio_seconds:.3f}s  "
              f"tts_synth_total={turn.tts_seconds:.3f}s")
        print(f"  PERCEIVED (speech-end -> first meaningful audio, incl. Lakewood): "
              f"{turn.perceived_seconds:.3f}s")

    sess = call.chat.session
    cart = [sess._describe(l) for l in sess.order.lines]
    print(f"\nFINAL LAKEWOOD ORDER  state={sess.state}  cart={cart}")
    try:
        q = sess.order.quote()
        print(f"  subtotal=${q['subtotal']}  total=${q['total']}")
    except Exception as e:
        print(f"  (quote() not available in this state: {e})")

    print(f"\n{report_latency(turns)}")
    return turns, sess


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true",
                    help="print the command for a REAL microphone/headphone run instead of "
                        "the synthesized-caller verification")
    args = ap.parse_args()

    if args.live:
        print("Real live-mic/headphone run (a human actually speaks) -- Lakewood's own\n"
              "existing local voice loop, unmodified, run from the Ai/ project root:\n\n"
              "  cd D:\\Projects\\Ai\n"
              "  set LAKEWOOD_STT_PROVIDER=faster_whisper\n"
              "  set LAKEWOOD_STT_MODEL=base.en\n"
              "  set LAKEWOOD_TTS_PROVIDER=piper\n"
              "  set LAKEWOOD_PIPER_MODEL=piper-voices\\en_US-lessac-medium.onnx\n"
              "  python -m lakewood.voice\n\n"
              "Needs `pip install sounddevice` (not installed in this session's env) for real\n"
              "microphone capture; ffmpeg/ffplay on PATH for playback (already present here).\n"
              "Press Enter to start each turn; Silero-VAD ends it automatically when you stop\n"
              "talking. Type 'quit' to exit; it prints report_latency() over all turns at the end.")
        return

    print("SYNTHETIC CALLER AUDIO -- no live microphone in this run (see module docstring).\n"
         "faster-whisper base.en/int8 (Corx's chosen default this session) + Piper, via\n"
         "Lakewood's own existing providers and LocalVoiceLoop -- nothing reimplemented.")

    # The literal user-specified sequence -- reproduces the found gap end to end,
    # through real audio, not just text (see report: two separate root causes).
    run_scripted_sequence(
        ["A large pepperoni.", "Actually, make it medium.", "Yes."],
        "DEMO-ASSPEC", "Sequence AS SPECIFIED",
    )

    # The full working flow: add -> close -> confirm (twice, by design -- T-019/F14) ->
    # commit. Corrects two things the as-specified sequence got wrong for THIS interpreter
    # (see report): (1) update_item has no rule_based dispatch at all, so no phrasing
    # corrects a line's size -- an ADD (a real capability) stands in instead; (2) a bare
    # "yes" never matches _CONFIRM_RE at any state -- it needs an action word ("confirm"/
    # "place"/"go ahead") paired with it, and Lakewood deliberately requires that pairing
    # TWICE (once to open the confirmation window, once to actually place it).
    run_scripted_sequence(
        ["A large pepperoni.", "Add mushrooms.", "That's it.", "Yes, confirm.", "Yes, confirm."],
        "DEMO-WORKING", "Full working flow (add -> close -> confirm x2 -> commit)",
    )


if __name__ == "__main__":
    main()
