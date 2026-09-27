import json

import latency_harness
import orchestrator
from latency_harness import TurnTimer
from orchestrator import FRAME_MS, PreRollBuffer, process_stream


class FakeVAD:
    """Emits speech_start at frame index `start_at`, speech_end at `end_at` (None = never)."""

    def __init__(self, start_at, end_at=None):
        self.start_at, self.end_at, self.i = start_at, end_at, 0

    def process_frame(self, frame):
        i, self.i = self.i, self.i + 1
        if i == self.start_at:
            return "speech_start"
        if i == self.end_at:
            return "speech_end"
        return None

    def flush(self):
        return None


class FakeSTT:
    def __init__(self):
        self.received = []

    def accept_frame(self, frame):
        self.received.append(frame)
        return None, None

    def force_final(self):
        return "text"


def frames(n):
    return [bytes([i]) * 4 for i in range(n)]


def run(n_frames, start_at, end_at, preroll_ms):
    stt = FakeSTT()
    process_stream(frames(n_frames), FakeVAD(start_at, end_at), stt, TurnTimer("t"), "s", preroll_ms)
    return stt.received


def test_preroll_frames_reach_stt_in_order_exactly_once():
    fs = frames(30)
    got = run(30, start_at=20, end_at=25, preroll_ms=300)  # 300ms = 15 frames
    # 15 buffered frames (6..20, includes the trigger frame), then live 21..25
    assert got == fs[6:26]


def test_preroll_shorter_than_history_at_stream_start():
    fs = frames(30)
    got = run(30, start_at=3, end_at=8, preroll_ms=300)
    assert got == fs[0:9]


def test_preroll_zero_degrades_to_trigger_frame_only():
    fs = frames(30)
    got = run(30, start_at=10, end_at=12, preroll_ms=0)
    assert got == fs[10:13]


def test_no_speech_feeds_nothing_to_stt():
    assert run(30, start_at=999, end_at=None, preroll_ms=300) == []


class SegmentedFakeSTT:
    """
    Fires a 'final' mid-turn (before VAD's speech_end) at frame `final_at`, the way an
    engine that emits multiple final segments per utterance would -- Vosk when its own
    endpointer decides a segment is done, or a future batch/whisper adapter that
    decodes in chunks for long audio instead of buffering the whole turn.
    """

    def __init__(self, final_at, mid_final="first segment", tail="second segment"):
        self.final_at, self.mid_final, self.tail = final_at, mid_final, tail
        self.i = 0
        self.force_final_called = False

    def accept_frame(self, frame):
        i, self.i = self.i, self.i + 1
        if i == self.final_at:
            return None, self.mid_final
        return None, None

    def force_final(self):
        self.force_final_called = True
        return self.tail


def test_on_speech_end_hook_fires_after_vad_speech_end_before_force_final():
    """
    This is the ack-first hook point: it must run after the VAD has closed the turn
    (so it's not fired on a false start) but before stt.force_final() (so a batch
    engine's decode time never delays the caller's first audio).
    """
    order = []

    class OrderedFakeSTT(FakeSTT):
        def force_final(self):
            order.append("force_final")
            return "text"

    process_stream(frames(30), FakeVAD(start_at=10, end_at=15), OrderedFakeSTT(), TurnTimer("t"), "s",
                   preroll_ms=0, on_speech_end=lambda: order.append("hook"))
    assert order == ["hook", "force_final"]


def test_on_speech_end_hook_defaults_to_none_and_is_never_called_when_omitted():
    process_stream(frames(30), FakeVAD(start_at=10, end_at=15), FakeSTT(), TurnTimer("t"), "s", preroll_ms=0)
    # No assertion needed beyond "didn't raise" -- omitting on_speech_end must be safe.


def test_on_speech_end_hook_does_not_fire_when_no_speech_found():
    calls = []
    process_stream(frames(30), FakeVAD(start_at=999, end_at=None), FakeSTT(), TurnTimer("t"), "s",
                   preroll_ms=0, on_speech_end=lambda: calls.append("hook"))
    assert calls == []


def test_process_stream_keeps_both_segments_of_a_mid_turn_final():
    """
    A 'final' partway through a turn must not (a) get discarded when more speech
    follows, or (b) block the end-of-turn force_final() flush -- both segments belong
    to the same order and process_stream currently overwrites/drops one of them.
    """
    stt = SegmentedFakeSTT(final_at=12)
    final_text, _ = process_stream(frames(30), FakeVAD(start_at=10, end_at=25), stt,
                                   TurnTimer("t"), "s", preroll_ms=0)
    assert stt.force_final_called, "force_final must still run to flush audio after a mid-turn final"
    assert final_text == "first segment second segment"


def test_preroll_buffer_bounds_and_drain():
    b = PreRollBuffer(preroll_ms=60, frame_ms=FRAME_MS)
    for i in range(10):
        b.push(bytes([i]))
    assert b.drain() == [bytes([7]), bytes([8]), bytes([9])]
    assert b.drain() == []


def test_persist_false_writes_no_log(tmp_path, monkeypatch):
    log = tmp_path / "log.jsonl"
    monkeypatch.setattr(latency_harness, "LOG_PATH", log)
    t = TurnTimer("warm")
    t.mark("vad_speech_end")
    t.mark("tts_first_chunk")
    rec = t.finish(persist=False)
    assert not log.exists()
    assert "post_speech_wait_ms" in rec
    TurnTimer("real").finish(persist=True)
    assert len(log.read_text().splitlines()) == 1
    assert json.loads(log.read_text())["call_id"] == "real"
