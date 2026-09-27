"""
Unit tests for the faster-whisper adapter (stt_faster_whisper.FasterWhisperSTT), same
accept_frame/force_final/reset contract and guard philosophy as stt_whisper.WhisperSTT
(min-length skip, no-speech filter, phrase blocklist) -- but using faster-whisper's own
per-segment no_speech_prob/avg_logprob fields instead of pywhispercpp's extract_probability.
A FakeModel stands in for faster_whisper.WhisperModel (injected via `model=`).
"""
from stt_faster_whisper import FasterWhisperSTT, MIN_AUDIO_MS, SAMPLE_RATE


class FakeSegment:
    def __init__(self, text, no_speech_prob=0.0, avg_logprob=-0.1):
        self.text = text
        self.no_speech_prob = no_speech_prob
        self.avg_logprob = avg_logprob


class FakeInfo:
    language = "en"


class FakeModel:
    """Records every transcribe() call's kwargs and audio length; returns canned (segments, info)."""

    def __init__(self, segments=None):
        self.segments = segments if segments is not None else [FakeSegment("hello")]
        self.calls = []

    def transcribe(self, x, **params):
        self.calls.append({"n_samples": len(x), **params})
        return iter(self.segments), FakeInfo()


def pcm_ms(ms):
    n_samples = int(SAMPLE_RATE * ms / 1000)
    return b"\x00\x00" * n_samples


def test_accept_frame_never_returns_partial_or_final():
    stt = FasterWhisperSTT(model=FakeModel())
    assert stt.accept_frame(pcm_ms(20)) == (None, None)


def test_force_final_decodes_the_full_buffered_turn():
    model = FakeModel([FakeSegment("small pepperoni pizza")])
    stt = FasterWhisperSTT(model=model)
    for _ in range(10):
        stt.accept_frame(pcm_ms(20))
    assert stt.force_final() == "small pepperoni pizza"
    assert model.calls[0]["n_samples"] == SAMPLE_RATE * 200 // 1000


def test_force_final_clears_the_buffer():
    model = FakeModel([FakeSegment("hi")])
    stt = FasterWhisperSTT(model=model)
    stt.accept_frame(pcm_ms(300))
    stt.force_final()
    assert stt.force_final() == ""
    assert len(model.calls) == 1


def test_reset_clears_the_buffer():
    model = FakeModel([FakeSegment("hi")])
    stt = FasterWhisperSTT(model=model)
    stt.accept_frame(pcm_ms(300))
    stt.reset()
    assert stt.force_final() == ""
    assert model.calls == []


def test_below_min_length_skips_decode_entirely():
    model = FakeModel([FakeSegment("bye")])
    stt = FasterWhisperSTT(model=model, min_audio_ms=MIN_AUDIO_MS)
    stt.accept_frame(pcm_ms(MIN_AUDIO_MS - 20))
    assert stt.force_final() == ""
    assert model.calls == []


def test_at_or_above_min_length_does_decode():
    model = FakeModel([FakeSegment("ok")])
    stt = FasterWhisperSTT(model=model, min_audio_ms=MIN_AUDIO_MS)
    stt.accept_frame(pcm_ms(MIN_AUDIO_MS))
    assert stt.force_final() == "ok"


def test_high_no_speech_prob_segment_is_dropped():
    model = FakeModel([FakeSegment("large pepperoni", no_speech_prob=0.1),
                       FakeSegment("thank you for watching", no_speech_prob=0.9)])
    stt = FasterWhisperSTT(model=model, no_speech_threshold=0.5)
    stt.accept_frame(pcm_ms(300))
    assert stt.force_final() == "large pepperoni"


def test_low_confidence_avg_logprob_segment_is_dropped():
    model = FakeModel([FakeSegment("large pepperoni", avg_logprob=-0.1),
                       FakeSegment("garbled noise", avg_logprob=-2.5)])
    stt = FasterWhisperSTT(model=model, min_avg_logprob=-1.0)
    stt.accept_frame(pcm_ms(300))
    assert stt.force_final() == "large pepperoni"


def test_blocklisted_phrase_dropped_even_at_high_confidence():
    model = FakeModel([FakeSegment("Thank you for watching!", no_speech_prob=0.01, avg_logprob=-0.05)])
    stt = FasterWhisperSTT(model=model)
    stt.accept_frame(pcm_ms(300))
    assert stt.force_final() == ""


def test_blocklist_is_case_and_punctuation_insensitive():
    model = FakeModel([FakeSegment("  BYE.  ")])
    stt = FasterWhisperSTT(model=model)
    stt.accept_frame(pcm_ms(300))
    assert stt.force_final() == ""


def test_multiple_segments_join_with_spaces_in_order():
    model = FakeModel([FakeSegment("small pepperoni"), FakeSegment("and a large veggie")])
    stt = FasterWhisperSTT(model=model)
    stt.accept_frame(pcm_ms(300))
    assert stt.force_final() == "small pepperoni and a large veggie"


def test_prompt_is_passed_through_as_initial_prompt():
    model = FakeModel([FakeSegment("ok")])
    stt = FasterWhisperSTT(model=model, prompt="Pizza order. Sizes: small, medium, large.")
    stt.accept_frame(pcm_ms(300))
    stt.force_final()
    assert model.calls[0]["initial_prompt"] == "Pizza order. Sizes: small, medium, large."


def test_no_prompt_omits_initial_prompt_param():
    model = FakeModel([FakeSegment("ok")])
    stt = FasterWhisperSTT(model=model)
    stt.accept_frame(pcm_ms(300))
    stt.force_final()
    assert "initial_prompt" not in model.calls[0]


def test_no_speech_threshold_passed_to_decode_params():
    model = FakeModel([FakeSegment("ok")])
    stt = FasterWhisperSTT(model=model, no_speech_threshold=0.45)
    stt.accept_frame(pcm_ms(300))
    stt.force_final()
    assert model.calls[0]["no_speech_threshold"] == 0.45


def test_custom_blocklist_overrides_default():
    model = FakeModel([FakeSegment("thank you for watching")])
    stt = FasterWhisperSTT(model=model, blocklist={"only this phrase"})
    stt.accept_frame(pcm_ms(300))
    assert stt.force_final() == "thank you for watching"


def test_language_pinned_to_english():
    model = FakeModel([FakeSegment("ok")])
    stt = FasterWhisperSTT(model=model)
    stt.accept_frame(pcm_ms(300))
    stt.force_final()
    assert model.calls[0]["language"] == "en"
