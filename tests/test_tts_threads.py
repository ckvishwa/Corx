"""
StreamingTTS's thread-cap option. PiperVoice.load() builds its onnxruntime.InferenceSession
with a bare, unconfigured SessionOptions() -- onnxruntime then defaults intra/inter-op threads
to the CPU count it sees (16 in the load-test container, even though only 2 are budgeted),
which is exactly the oversubscription this fixes. Default behavior (no threads given) is
unchanged -- these tests only cover the new opt-in path.
"""
from unittest.mock import MagicMock, patch

import numpy as np


class FakeAudioChunk:
    def __init__(self):
        self.audio_int16_bytes = b"\x00\x00"


def _fake_config_json(tmp_path):
    import json
    cfg = tmp_path / "voice.onnx.json"
    cfg.write_text(json.dumps({
        "audio": {"sample_rate": 22050}, "espeak": {"voice": "en"}, "inference": {},
        "phoneme_type": "espeak", "phoneme_id_map": {}, "num_symbols": 1, "num_speakers": 1,
    }))
    return cfg


def test_default_construction_is_unchanged(tmp_path):
    """No threads kwargs given -> still goes through PiperVoice.load() untouched."""
    from tts import StreamingTTS
    voice_path = tmp_path / "voice.onnx"
    voice_path.write_bytes(b"")
    _fake_config_json(tmp_path)

    with patch("tts.PiperVoice") as MockPiperVoice:
        MockPiperVoice.load.return_value = MagicMock()
        StreamingTTS(voice_path=str(voice_path))
        MockPiperVoice.load.assert_called_once_with(str(voice_path))


def test_intra_and_inter_threads_are_applied_to_the_onnx_session(tmp_path):
    from tts import StreamingTTS

    voice_path = tmp_path / "voice.onnx"
    voice_path.write_bytes(b"")
    _fake_config_json(tmp_path)

    captured = {}

    def fake_inference_session(path, sess_options=None, providers=None):
        captured["intra"] = sess_options.intra_op_num_threads
        captured["inter"] = sess_options.inter_op_num_threads
        return MagicMock()

    with patch("tts.onnxruntime.InferenceSession", side_effect=fake_inference_session):
        StreamingTTS(voice_path=str(voice_path), intra_op_threads=1, inter_op_threads=1)

    assert captured == {"intra": 1, "inter": 1}


def test_only_intra_threads_given_still_builds_a_capped_session(tmp_path):
    from tts import StreamingTTS

    voice_path = tmp_path / "voice.onnx"
    voice_path.write_bytes(b"")
    _fake_config_json(tmp_path)

    captured = {}

    def fake_inference_session(path, sess_options=None, providers=None):
        captured["intra"] = sess_options.intra_op_num_threads
        return MagicMock()

    with patch("tts.onnxruntime.InferenceSession", side_effect=fake_inference_session):
        StreamingTTS(voice_path=str(voice_path), intra_op_threads=1)

    assert captured["intra"] == 1
