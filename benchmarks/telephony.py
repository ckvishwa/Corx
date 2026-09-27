"""
Approximate phone-line audio: 8 kHz sampling + G.711-style mu-law companding,
then back up to the 16 kHz the pipeline expects. numpy only.

The mu-law step is continuous companding (mu=255) rounded to 8-bit codes, which
matches G.711's quantization behaviour closely but is not a bit-exact codec.
"""

from typing import Tuple

import numpy as np

TELEPHONY_RATE = 8000
PIPELINE_RATE = 16000
MU = 255.0


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    """Band-limited resample via FFT truncation/zero-padding (whole clip at once)."""
    if src == dst or len(x) == 0:
        return x.astype(np.float64)
    n_out = int(round(len(x) * dst / src))
    spec = np.fft.rfft(x.astype(np.float64))
    keep = min(len(spec), n_out // 2 + 1)
    out_spec = np.zeros(n_out // 2 + 1, dtype=np.complex128)
    out_spec[:keep] = spec[:keep]
    return np.fft.irfft(out_spec, n=n_out) * (n_out / len(x))


def mulaw_roundtrip(x: np.ndarray) -> np.ndarray:
    """Compress to 8-bit mu-law codes and expand again. x is float in [-1, 1]."""
    x = np.clip(x, -1.0, 1.0)
    y = np.sign(x) * np.log1p(MU * np.abs(x)) / np.log1p(MU)
    y = np.round(y * 127.0) / 127.0
    return np.sign(y) * np.expm1(np.abs(y) * np.log1p(MU)) / MU


def telephony_roundtrip(x: np.ndarray, sample_rate: int) -> np.ndarray:
    """Any-rate mono float audio -> 8 kHz -> mu-law -> 16 kHz float audio."""
    narrow = resample(x, sample_rate, TELEPHONY_RATE)
    return np.clip(resample(mulaw_roundtrip(narrow), TELEPHONY_RATE, PIPELINE_RATE), -1.0, 1.0)


def load_recording(path: str, codec: bool = True) -> Tuple[bytes, int]:
    """
    Read any WAV soundfile can open, mix to mono, and return 16 kHz PCM16 bytes
    plus the original sample rate. codec=True applies the telephony round trip;
    codec=False only converts the rate (for recordings already telephony-degraded).
    """
    import soundfile as sf

    data, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1).astype(np.float64)
    out = telephony_roundtrip(mono, rate) if codec else np.clip(resample(mono, rate, PIPELINE_RATE), -1.0, 1.0)
    return (out * 32767.0).astype(np.int16).tobytes(), rate


def energy_above_db(pcm16: bytes, cutoff_hz: float, rate: int = PIPELINE_RATE) -> float:
    """Energy above cutoff_hz relative to total energy, in dB (0 dB = all of it). 16 kHz PCM16 in."""
    x = np.frombuffer(pcm16, dtype=np.int16).astype(np.float64)
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / rate)
    return float(10 * np.log10(spec[freqs >= cutoff_hz].sum() / max(spec.sum(), 1e-12) + 1e-12))
