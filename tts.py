"""
Piper streaming TTS wrapper — yields audio chunks incrementally as they're
synthesized, so you can start sending audio down the phone line before the
full response has finished generating. This is your existing production
TTS choice; nothing new to evaluate here, just wired for streaming use.

Usage:
    tts = StreamingTTS(voice_path="models/en_US-amy-medium.onnx")
    for chunk in tts.synthesize_stream("Got it, one large pepperoni."):
        send_to_caller(chunk)   # chunk is mono 16-bit PCM bytes
"""

import json
from typing import Iterator, Optional

import onnxruntime
from piper import PiperVoice, SynthesisConfig
from piper.config import PiperConfig


class StreamingTTS:
    def __init__(self, voice_path: str, speaker_id: int = 0,
                intra_op_threads: Optional[int] = None, inter_op_threads: Optional[int] = None):
        """
        intra_op_threads / inter_op_threads: cap onnxruntime's thread pool for this voice.
        PiperVoice.load() builds its session with a bare, unconfigured SessionOptions(), so
        onnxruntime defaults both to the CPU COUNT IT SEES -- 16 in a --cpus=2 container,
        not the 2 actually budgeted. Leave both None for PiperVoice.load()'s normal behavior
        (unchanged from before); pass 1/1 when running under a CPU-limited worker pool.
        """
        # Load once at startup and reuse — repeated model loading is
        # itself a latency cost you don't want inside the turn loop.
        if intra_op_threads is not None or inter_op_threads is not None:
            self._voice = self._load_thread_capped(voice_path, intra_op_threads, inter_op_threads)
        else:
            self._voice = PiperVoice.load(voice_path)
        self._config = SynthesisConfig(speaker_id=speaker_id)

    @staticmethod
    def _load_thread_capped(voice_path: str, intra_op_threads: Optional[int],
                            inter_op_threads: Optional[int]) -> "PiperVoice":
        with open(f"{voice_path}.json", "r", encoding="utf-8") as f:
            config_dict = json.load(f)

        opts = onnxruntime.SessionOptions()
        if intra_op_threads is not None:
            opts.intra_op_num_threads = intra_op_threads
        if inter_op_threads is not None:
            opts.inter_op_num_threads = inter_op_threads

        session = onnxruntime.InferenceSession(str(voice_path), sess_options=opts,
                                               providers=["CPUExecutionProvider"])
        return PiperVoice(config=PiperConfig.from_dict(config_dict), session=session)

    def synthesize_stream(self, text: str) -> Iterator[bytes]:
        """
        Yields raw PCM audio chunks as Piper generates them. Send each
        chunk onward as soon as it arrives — don't buffer the whole
        response before forwarding it.
        """
        for chunk in self._voice.synthesize(text, syn_config=self._config):
            yield chunk.audio_int16_bytes

    @property
    def sample_rate(self) -> int:
        # Piper voices are commonly 22050Hz; telephony is usually 8000Hz,
        # so you'll need to resample before sending to a SIP/Twilio leg.
        # Handled at the telephony integration layer, not here.
        return self._voice.config.sample_rate
