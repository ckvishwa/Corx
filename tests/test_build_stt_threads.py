"""
orchestrator.build_stt()'s optional `threads` override -- needed so a bounded worker pool
(docker/worker.py) can cap each pooled model instance to 1 thread, matching the pool's own
concurrency limit instead of each instance defaulting to 2 (see docker/README.md "thread
caps": oversubscription measured at 25 OS threads for a single decode before this).
"""
from pathlib import Path
from unittest.mock import MagicMock, patch

import orchestrator


def test_threads_none_uses_each_engines_own_default():
    with patch("stt_whisper.WhisperSTT") as MockWhisper:
        orchestrator.build_stt("whisper-base.en+prompt", Path("/models"))
        _, kwargs = MockWhisper.call_args
        assert "threads" not in kwargs


def test_threads_override_passed_to_pywhispercpp_adapter():
    with patch("stt_whisper.WhisperSTT") as MockWhisper:
        orchestrator.build_stt("whisper-base.en+prompt", Path("/models"), threads=1)
        _, kwargs = MockWhisper.call_args
        assert kwargs["threads"] == 1


def test_threads_override_passed_to_faster_whisper_adapter():
    with patch("stt_faster_whisper.FasterWhisperSTT") as MockFW:
        orchestrator.build_stt("faster-whisper-base.en+prompt", Path("/models"), threads=1)
        _, kwargs = MockFW.call_args
        assert kwargs["threads"] == 1


def test_threads_override_ignored_for_vosk_which_has_no_such_param():
    # orchestrator.py imports StreamingSTT at module scope (not lazily like the whisper
    # adapters), so the patch target is orchestrator.StreamingSTT, not stt.StreamingSTT.
    with patch("orchestrator.StreamingSTT") as MockVosk:
        orchestrator.build_stt("vosk-small", Path("/models"), threads=1)
        MockVosk.assert_called_once()
