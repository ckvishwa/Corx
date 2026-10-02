"""Replay the T-077 order as Piper WAVs through the real Corx/Lakewood path.

Run from Corx: python -m integration.t077_synthetic_order
Artifacts go to recordings/t077_synthetic/ (gitignored). Synthetic speech is
only a plumbing check; it does not measure recognition of the owner's voice.
"""
from __future__ import annotations

import json
import os
import wave
from pathlib import Path

from integration.voice_bridge import (
    CorxLakewoodBridge, FRAME_BYTES, SAMPLE_RATE, pcm_to_frames, resample_pcm16,
)

SCRIPT = [
    "one large pepperoni pizza",
    "add six piece wings",
    "and a two liter coke",
    "pickup",
    "that's all",
    "yes",
    "yes",
]
EXPECTED_CART = [
    ["LARGE CHEESE PIZZA"],
    ["LARGE CHEESE PIZZA", "6PC WINGS"],
    ["LARGE CHEESE PIZZA", "6PC WINGS", "COKE 2 LITERS"],
]
OUT = Path(__file__).resolve().parent.parent / "recordings" / "t077_synthetic"


def _write_wav(path: Path, pcm: bytes, rate: int) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm)


def _read_wav(path: Path) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as wav:
        assert wav.getnchannels() == 1 and wav.getsampwidth() == 2
        return wav.readframes(wav.getnframes()), wav.getframerate()


def main() -> None:
    os.environ["LAKEWOOD_INTERPRETER"] = "rule_based"
    from lakewood import orders as oe
    from lakewood.interpreter import RuleBasedInterpreter

    OUT.mkdir(parents=True, exist_ok=True)
    bridge = CorxLakewoodBridge()
    assert isinstance(bridge.interpreter, RuleBasedInterpreter)
    call = bridge.start_call("T077-SYNTHETIC")
    bridge.synthesize(oe.DISCLOSURE_TEXT)
    call.mark_disclosure_played()
    rows = []
    first_wrong_turn = None
    for n, sentence in enumerate(SCRIPT, 1):
        caller_wav = OUT / f"{n:02d}_caller.wav"
        _write_wav(caller_wav, bridge.synthesize(sentence), bridge.tts_sample_rate)
        pcm, rate = _read_wav(caller_wav)
        audio = resample_pcm16(pcm, rate, SAMPLE_RATE)
        audio += b"\x00\x00" * int(SAMPLE_RATE * 0.6)
        if len(audio) % FRAME_BYTES:
            audio += b"\x00" * (FRAME_BYTES - len(audio) % FRAME_BYTES)
        transcript = bridge.listen_and_transcribe(pcm_to_frames(audio))
        if not transcript:
            print(f"BROKE at turn {n}: {sentence!r} -> no transcript")
            raise SystemExit(1)
        turn = bridge.process_customer_utterance(call, transcript)
        _write_wav(OUT / f"{n:02d}_reply.wav", bridge.synthesize(turn.reply),
                   bridge.tts_sample_rate)
        row = {
            "turn": n, "said": sentence, "transcript": transcript,
            "calls": [c["tool"] for c in turn.calls], "reply": turn.reply,
            "cart": turn.cart["cart"], "state": turn.cart["state"],
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False, default=str))
        if n <= len(EXPECTED_CART):
            actual = [item["name"] for item in row["cart"]]
            if actual != EXPECTED_CART[n - 1] and first_wrong_turn is None:
                first_wrong_turn = (n, EXPECTED_CART[n - 1], actual)
    (OUT / "result.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False,
                                                 default=str), encoding="utf-8")
    sess = call.chat.session
    names = [oe.Session._describe(line) for line in sess.order.lines]
    print(f"FINAL state={sess.state} items={names}")
    if first_wrong_turn:
        n, expected, actual = first_wrong_turn
        print(f"BROKE at turn {n}: expected cart {expected}, got {actual}")
        raise SystemExit(1)
    if sess.state != "CONFIRMED" or [item.name for item in sess.order.lines[1:]] != ["6PC WINGS", "COKE 2 LITERS"]:
        print("BROKE: final state or cart differs from the three-item confirmed order")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
