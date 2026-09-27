"""
Integration test for the ack-first turn-taking prototype: run_turn() must emit a
neutral acknowledgement before the STT/FSM work for the real reply, producing two
distinct latency marks (ack_first_chunk, tts_first_chunk) -- never one blended figure.
"""
from dataclasses import dataclass, field

from latency_harness import TurnTimer
from orchestrator import DEFAULT_ACK_TEXT, run_turn
from reference_fsm import build_reference_handler


class FakeVAD:
    """Speech starts at frame 0, ends at frame 3 (of the 5 fed)."""

    def __init__(self):
        self.config = type("cfg", (), {"silence_ms": 280})()
        self.i = 0

    def process_frame(self, frame):
        i, self.i = self.i, self.i + 1
        if i == 0:
            return "speech_start"
        if i == 3:
            return "speech_end"
        return None

    def flush(self):
        return None

    def reset(self):
        self.i = 0


@dataclass
class FakeSTT:
    text: str = "one large pepperoni"
    calls: list = field(default_factory=list)

    def accept_frame(self, frame):
        return None, None

    def force_final(self):
        self.calls.append("force_final")
        return self.text

    def reset(self):
        pass


@dataclass(eq=False)  # identity hash/eq, like the real StreamingTTS -- needed as a WeakKeyDictionary key
class FakeTTS:
    synthesized: list = field(default_factory=list)

    def synthesize_stream(self, text):
        self.synthesized.append(text)
        yield b"\x00\x00"


def frames(n):
    return iter([bytes(4)] * n)


def test_ack_first_marks_ack_before_meaningful_response_and_synthesizes_both():
    stt, tts = FakeSTT(), FakeTTS()
    rec = run_turn(frames(5), FakeVAD(), stt, tts, build_reference_handler(), call_id="t",
                   persist=False, ack_first=True)
    assert tts.synthesized[0] == DEFAULT_ACK_TEXT
    assert len(tts.synthesized) == 2                 # ack, then the real reply
    assert "first_audio_wait_ms" in rec
    assert "post_speech_wait_ms" in rec
    assert rec["first_audio_wait_ms"] <= rec["post_speech_wait_ms"]


def test_ack_first_ack_runs_before_stt_force_final():
    stt, tts = FakeSTT(), FakeTTS()
    run_turn(frames(5), FakeVAD(), stt, tts, build_reference_handler(), call_id="t",
             persist=False, ack_first=True)
    assert tts.synthesized[0] == DEFAULT_ACK_TEXT
    assert stt.calls == ["force_final"]               # confirms the ack closure ran, not stt, first


def test_without_ack_first_only_the_real_reply_is_synthesized():
    stt, tts = FakeSTT(), FakeTTS()
    rec = run_turn(frames(5), FakeVAD(), stt, tts, build_reference_handler(), call_id="t",
                   persist=False, ack_first=False)
    assert len(tts.synthesized) == 1
    assert "first_audio_wait_ms" not in rec
    assert "post_speech_wait_ms" in rec


def test_custom_ack_text_is_used():
    stt, tts = FakeSTT(), FakeTTS()
    run_turn(frames(5), FakeVAD(), stt, tts, build_reference_handler(), call_id="t",
             persist=False, ack_first=True, ack_text="One sec.")
    assert tts.synthesized[0] == "One sec."


def test_ack_is_synthesized_once_and_cached_across_turns():
    """The ack text is fixed, so paying Piper's synth cost every single turn is pure waste --
    especially under concurrent load (Phase 2). Confirm it's synthesized once per (tts, text)
    and replayed from cache on every later turn, not re-synthesized."""
    stt, tts = FakeSTT(), FakeTTS()
    for _ in range(3):
        run_turn(frames(5), FakeVAD(), stt, tts, build_reference_handler(), call_id="t",
                 persist=False, ack_first=True)
    ack_calls = [t for t in tts.synthesized if t == DEFAULT_ACK_TEXT]
    assert len(ack_calls) == 1, f"expected synthesize_stream called once for the ack, got {len(ack_calls)}"


def test_ack_cache_is_per_tts_instance_not_global():
    stt = FakeSTT()
    tts_a, tts_b = FakeTTS(), FakeTTS()
    run_turn(frames(5), FakeVAD(), stt, tts_a, build_reference_handler(), call_id="t",
             persist=False, ack_first=True)
    run_turn(frames(5), FakeVAD(), stt, tts_b, build_reference_handler(), call_id="t",
             persist=False, ack_first=True)
    assert tts_a.synthesized[0] == DEFAULT_ACK_TEXT
    assert tts_b.synthesized[0] == DEFAULT_ACK_TEXT  # not skipped just because tts_a already cached it


def test_ack_suppressed_when_previous_turn_left_an_incomplete_pending_intent():
    """~41% of ack fires were mid-order (VAD splitting a pause inside one thought into >1
    turn) before this suppression -- see benchmarks notes. A held/incomplete intent (fsm.pending)
    carried in from the previous turn means this turn is very likely a continuation, not a new
    utterance, so the ack must not fire."""
    stt, tts = FakeSTT(), FakeTTS()
    fsm = build_reference_handler()
    fsm.handle("one cheese pizza banana")   # missing size -> sets fsm.pending, per test_fsm.py
    assert fsm.pending is not None

    rec = run_turn(frames(5), FakeVAD(), stt, tts, fsm, call_id="t", persist=False, ack_first=True)
    # Just one synthesize_stream call (the real reply) -- not two calls with the first being the ack.
    # (Note: this FSM's own clarify wording happens to start with "Okay." too -- that's the real
    # reply's text, not a coincidentally-matching ack, which is exactly why first_audio_wait_ms,
    # not text content, is the reliable signal that the ack path did or didn't run.)
    assert len(tts.synthesized) == 1
    assert "first_audio_wait_ms" not in rec


def test_ack_fires_normally_when_no_pending_intent_carried_in():
    stt, tts = FakeSTT(), FakeTTS()
    fsm = build_reference_handler()
    assert fsm.pending is None
    rec = run_turn(frames(5), FakeVAD(), stt, tts, fsm, call_id="t", persist=False, ack_first=True)
    assert tts.synthesized[0] == DEFAULT_ACK_TEXT
    assert "first_audio_wait_ms" in rec


def test_ack_suppressed_when_previous_turn_left_a_complete_order_awaiting_confirmation():
    """
    The dominant remaining mid-order ack pattern after the pending check alone (~37% of all
    ack fires, was ~41%): a complete order gets read back (fsm.awaiting set), the caller
    pauses before saying yes/no, VAD splits that pause into two turns. Injecting a second
    "Okay." between the question the system just asked and the answer the caller is still
    forming reads as the system talking over them -- suppress it the same way as pending.
    """
    stt, tts = FakeSTT(), FakeTTS()
    fsm = build_reference_handler()
    fsm.handle("one large cheese pizza")   # complete order -> confirm, sets fsm.awaiting
    assert fsm.awaiting is not None and fsm.pending is None

    rec = run_turn(frames(5), FakeVAD(), stt, tts, fsm, call_id="t", persist=False, ack_first=True)
    assert len(tts.synthesized) == 1        # only the real reply, no separate ack call
    assert "first_audio_wait_ms" not in rec


def test_ack_cache_keyed_by_text_so_a_different_ack_text_still_synthesizes():
    stt, tts = FakeSTT(), FakeTTS()
    run_turn(frames(5), FakeVAD(), stt, tts, build_reference_handler(), call_id="t",
             persist=False, ack_first=True, ack_text="Okay.")
    run_turn(frames(5), FakeVAD(), stt, tts, build_reference_handler(), call_id="t",
             persist=False, ack_first=True, ack_text="One sec.")
    assert tts.synthesized[0] == "Okay."
    assert tts.synthesized[2] == "One sec."  # index 1 is turn 1's real reply
