"""
Isolation between concurrent calls sharing docker/worker.py's warm pool: two (or more) calls
routed to the SAME pool slot (same OS thread, same STT/TTS instances, reused not reloaded)
must never leak transcript, FSM, or committed-order state into each other. Runs worker.py's
real asyncio + ThreadPoolExecutor machinery with real OS threads; only the model-loading calls
(StreamingVAD/StreamingTTS/orchestrator.build_stt) and audio loading (telephony.load_recording)
are faked, so this runs fast and needs no real models.
"""
import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "docker"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))   # telephony.py, imported lazily inside worker.py
import worker  # noqa: E402

SAMPLE_RATE = 16000
FRAME_BYTES = 640   # 20ms @ 16kHz mono 16-bit, matches orchestrator.FRAME_BYTES


class FakeVAD:
    """Speech starts on the 1st frame, ends on the 3rd -- a short, fixed span per turn."""

    def __init__(self):
        self.i = 0
        self.config = type("cfg", (), {"silence_ms": 280})()

    def process_frame(self, frame):
        self.i += 1
        if self.i == 1:
            return "speech_start"
        if self.i == 3:
            return "speech_end"
        return None

    def flush(self):
        return None

    def reset(self):
        self.i = 0


class FakeSTT:
    """
    Shared across every call routed to one pool slot (thread), like the real adapters. The
    fake "transcribes" by reading back whatever marker was written at the start of its
    buffer -- accept_frame() only concatenates, so reset() between calls (called by
    orchestrator.run_turn) is what actually proves isolation: if it didn't run, a later
    call's buffer would still carry an earlier call's marker prefix.
    """

    def __init__(self):
        self._buf = bytearray()
        self.reset_calls = 0

    def accept_frame(self, frame):
        self._buf.extend(frame)
        return None, None

    def force_final(self):
        marker = bytes(self._buf).split(b"\x00", 1)[0].decode("ascii", errors="ignore")
        self._buf = bytearray()
        return marker

    def reset(self):
        self.reset_calls += 1
        self._buf = bytearray()


class FakeTTS:
    def synthesize_stream(self, text):
        yield b"\x00\x00"


def fake_load_recording(path, codec=True):
    """PCM whose content IS the marker: the order_wav path's stem, ascii, null-padded so
    accept_frame's chunking never splits it mid-marker across two frames unpredictably."""
    marker = Path(path).stem.encode("ascii")
    pcm = marker + b"\x00" * (FRAME_BYTES * 6 - len(marker))
    return pcm, SAMPLE_RATE


def make_call(stream_id: str, marker: str) -> worker.CallArgs:
    # reference/expected_order aren't exercised by the fakes' scoring path here beyond
    # producing a hypothesis string -- the isolation property is what's under test.
    return (stream_id, f"/audio/{marker}.wav", "/audio/yes.wav", marker, {"items": []}, True)


def test_four_concurrent_calls_on_a_2_slot_pool_never_cross_contaminate_transcripts():
    calls = [make_call(str(i), f"call{i}") for i in range(4)]

    with patch("vad.StreamingVAD", FakeVAD), \
         patch("tts.StreamingTTS", lambda *a, **k: FakeTTS()), \
         patch("orchestrator.build_stt", lambda *a, **k: FakeSTT()), \
         patch("telephony.load_recording", fake_load_recording):
        cold_start_s, results = asyncio.run(worker.run_pool("whisper-base.en+prompt",
                                                             Path("/models"), pool_size=2, calls=calls))

    assert len(results) == 4
    by_id = {r["stream_id"]: r for r in results}
    for i in range(4):
        r = by_id[str(i)]
        assert r["error"] is None, r["error"]
        # Each call's transcript must be exactly ITS OWN marker -- never another call's.
        assert r["hypothesis"] == f"call{i}", (
            f"stream {i} got {r['hypothesis']!r} -- pool slot reuse leaked another call's audio")


def test_reused_stt_instance_is_reset_between_every_call_it_serves():
    """A pool slot's STT instance is shared across every call routed to it -- reset() (called
    by orchestrator.run_turn at the start of each turn) is what makes that safe. Force
    concurrency=1/pool_size=1 so all calls land on the SAME single FakeSTT instance and its
    reset_calls count is directly observable."""
    calls = [make_call(str(i), f"solo{i}") for i in range(3)]
    built = []

    def build_and_track(*a, **k):
        s = FakeSTT()
        built.append(s)
        return s

    with patch("vad.StreamingVAD", FakeVAD), \
         patch("tts.StreamingTTS", lambda *a, **k: FakeTTS()), \
         patch("orchestrator.build_stt", build_and_track), \
         patch("telephony.load_recording", fake_load_recording):
        cold_start_s, results = asyncio.run(worker.run_pool("whisper-base.en+prompt",
                                                             Path("/models"), pool_size=1, calls=calls))

    assert len(built) == 1, "pool_size=1 must build exactly one STT instance, reused for all calls"
    assert built[0].reset_calls >= 3, "each call must reset() the shared STT, not just the first"
    for i, r in enumerate(results):
        assert r["hypothesis"] == f"solo{i}"
