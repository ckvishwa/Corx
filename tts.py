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

from typing import Iterator

from piper import PiperVoice, SynthesisConfig


class StreamingTTS:
    def __init__(self, voice_path: str, speaker_id: int = 0):
        # Load once at startup and reuse — repeated model loading is
        # itself a latency cost you don't want inside the turn loop.
        self._voice = PiperVoice.load(voice_path)
        self._config = SynthesisConfig(speaker_id=speaker_id)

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
