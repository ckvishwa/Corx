"""
Unit tests for the whisper.cpp adapter (stt_whisper.WhisperSTT) against the same
accept_frame/force_final/reset contract as stt.StreamingSTT, plus its hallucination
guards. A FakeModel stands in for pywhispercpp.model.Model (injected via the
`model=` constructor arg) so these run without a real ggml file.
"""
from stt_whisper import WhisperSTT, MIN_AUDIO_MS, SAMPLE_RATE


class FakeSegment:
    def __init__(self, text, probability=1.0):
        self.text = text
        self.probability = probability


class FakeModel:
    """Records every transcribe() call's kwargs and audio length; returns canned segments."""

    def __init__(self, segments=None):
        self.segments = segments if segments is not None else [FakeSegment("hello")]
        self.calls = []

    def transcribe(self, x, extract_probability=False, **params):
        self.calls.append({"n_samples": len(x), "extract_probability": extract_probability, **params})
        return self.segments


def pcm_ms(ms):
    """`ms` milliseconds of arbitrary silence-shaped 16-bit PCM at 16 kHz."""
    n_samples = int(SAMPLE_RATE * ms / 1000)
    return b"\x00\x00" * n_samples


def test_accept_frame_never_returns_partial_or_final():
    stt = WhisperSTT(model=FakeModel())
    partial, final = stt.accept_frame(pcm_ms(20))
    assert (partial, final) == (None, None)


def test_force_final_decodes_the_full_buffered_turn():
    model = FakeModel([FakeSegment("small pepperoni pizza")])
    stt = WhisperSTT(model=model)
    for _ in range(10):
        stt.accept_frame(pcm_ms(20))          # 200ms buffered
    assert stt.force_final() == "small pepperoni pizza"
    assert model.calls[0]["n_samples"] == SAMPLE_RATE * 200 // 1000


def test_force_final_clears_the_buffer():
    model = FakeModel([FakeSegment("hi")])
    stt = WhisperSTT(model=model)
    stt.accept_frame(pcm_ms(300))
    stt.force_final()
    assert stt.force_final() == ""          # nothing buffered -> below min-length, no 2nd decode
    assert len(model.calls) == 1


def test_reset_clears_the_buffer():
    model = FakeModel([FakeSegment("hi")])
    stt = WhisperSTT(model=model)
    stt.accept_frame(pcm_ms(300))
    stt.reset()
    assert stt.force_final() == ""
    assert model.calls == []


def test_below_min_length_skips_decode_entirely():
    model = FakeModel([FakeSegment("bye")])   # would hallucinate if it ran
    stt = WhisperSTT(model=model, min_audio_ms=MIN_AUDIO_MS)
    stt.accept_frame(pcm_ms(MIN_AUDIO_MS - 20))
    assert stt.force_final() == ""
    assert model.calls == []


def test_at_or_above_min_length_does_decode():
    model = FakeModel([FakeSegment("ok")])
    stt = WhisperSTT(model=model, min_audio_ms=MIN_AUDIO_MS)
    stt.accept_frame(pcm_ms(MIN_AUDIO_MS))
    assert stt.force_final() == "ok"
    assert len(model.calls) == 1


def test_low_probability_segment_is_dropped():
    model = FakeModel([FakeSegment("large pepperoni", probability=0.9),
                       FakeSegment("thank you for watching", probability=0.1)])
    stt = WhisperSTT(model=model, min_segment_prob=0.35)
    stt.accept_frame(pcm_ms(300))
    assert stt.force_final() == "large pepperoni"


def test_nan_probability_is_not_filtered():
    import math
    model = FakeModel([FakeSegment("large pepperoni", probability=math.nan)])
    stt = WhisperSTT(model=model, min_segment_prob=0.35)
    stt.accept_frame(pcm_ms(300))
    assert stt.force_final() == "large pepperoni"


def test_blocklisted_phrase_dropped_even_at_high_confidence():
    model = FakeModel([FakeSegment("Thank you for watching!", probability=0.99)])
    stt = WhisperSTT(model=model)
    stt.accept_frame(pcm_ms(300))
    assert stt.force_final() == ""


def test_blocklist_is_case_and_punctuation_insensitive():
    model = FakeModel([FakeSegment("  BYE.  ", probability=0.99)])
    stt = WhisperSTT(model=model)
    stt.accept_frame(pcm_ms(300))
    assert stt.force_final() == ""


def test_multiple_segments_join_with_spaces_in_order():
    model = FakeModel([FakeSegment("small pepperoni"), FakeSegment("and a large veggie")])
    stt = WhisperSTT(model=model)
    stt.accept_frame(pcm_ms(300))
    assert stt.force_final() == "small pepperoni and a large veggie"


def test_prompt_is_passed_through_as_initial_prompt():
    model = FakeModel([FakeSegment("ok")])
    stt = WhisperSTT(model=model, prompt="Pizza order. Sizes: small, medium, large.")
    stt.accept_frame(pcm_ms(300))
    stt.force_final()
    assert model.calls[0]["initial_prompt"] == "Pizza order. Sizes: small, medium, large."


def test_no_prompt_omits_initial_prompt_param():
    model = FakeModel([FakeSegment("ok")])
    stt = WhisperSTT(model=model)
    stt.accept_frame(pcm_ms(300))
    stt.force_final()
    assert "initial_prompt" not in model.calls[0]


def test_no_speech_thold_passed_to_decode_params():
    model = FakeModel([FakeSegment("ok")])
    stt = WhisperSTT(model=model, no_speech_thold=0.45)
    stt.accept_frame(pcm_ms(300))
    stt.force_final()
    assert model.calls[0]["no_speech_thold"] == 0.45


def test_custom_blocklist_overrides_default():
    model = FakeModel([FakeSegment("thank you for watching")])  # not in the custom list
    stt = WhisperSTT(model=model, blocklist={"only this phrase"})
    stt.accept_frame(pcm_ms(300))
    assert stt.force_final() == "thank you for watching"
