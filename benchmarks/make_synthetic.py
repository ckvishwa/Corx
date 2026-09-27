"""
Generate placeholder WAVs for the manifest with Piper (16 kHz mono PCM16).

SYNTHETIC SPEECH IS CLEAN AND SINGLE-VOICE: accuracy numbers from it are an
optimistic smoke test of the harness, not a measure of real-caller accuracy.
Replace each WAV with a real recording (same filename) for a real benchmark;
speech_end_ms is then unknown, so delete that key and cut-off checks are skipped.

Run:  python benchmarks/make_synthetic.py
"""

import json
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tts import StreamingTTS  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
from telephony import resample  # noqa: E402

UTT_DIR = Path(__file__).parent / "utterances"
SAMPLE_RATE = 16000
LEAD_MS = 600
TRAIL_MS = 1000


def silence(ms: int) -> np.ndarray:
    return np.zeros(int(SAMPLE_RATE * ms / 1000), dtype=np.float64)


def trim_silence(x: np.ndarray, rel_threshold: float = 0.02) -> np.ndarray:
    """Piper pads each utterance with silence; trim it so pause_ms is the true gap."""
    loud = np.flatnonzero(np.abs(x) > rel_threshold * np.abs(x).max())
    return x[loud[0]: loud[-1] + 1]


def synth_segment(tts: StreamingTTS, text: str) -> np.ndarray:
    pcm = b"".join(tts.synthesize_stream(text))
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
    return trim_silence(resample(x, tts.sample_rate, SAMPLE_RATE))


def main() -> None:
    manifest_path = UTT_DIR / "manifest.json"
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    tts = StreamingTTS(voice_path=str(ROOT / "models" / "en_US-amy-medium.onnx"))

    for e in entries:
        segs, pauses = e["synth"]["segments"], e["synth"]["pause_ms"]
        parts = [silence(LEAD_MS)]
        for i, text in enumerate(segs):
            parts.append(synth_segment(tts, text))
            if i < len(pauses):
                parts.append(silence(pauses[i]))
        speech = np.concatenate(parts)
        e["speech_end_ms"] = round(len(speech) / SAMPLE_RATE * 1000)
        audio = np.concatenate([speech, silence(TRAIL_MS)])
        pcm = np.clip(audio, -32768, 32767).astype(np.int16)
        with wave.open(str(UTT_DIR / e["wav"]), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm.tobytes())
        print(f"{e['wav']}: speech_end={e['speech_end_ms']}ms total={len(pcm) / SAMPLE_RATE * 1000:.0f}ms")

    manifest_path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
