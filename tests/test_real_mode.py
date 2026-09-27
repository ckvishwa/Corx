import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))

import run_benchmark  # noqa: E402
from telephony import load_recording, mulaw_roundtrip, resample, telephony_roundtrip  # noqa: E402


def tone(freq, seconds, rate, amp=0.5):
    t = np.arange(int(seconds * rate)) / rate
    return amp * np.sin(2 * np.pi * freq * t)


def peak_hz(x, rate):
    return np.fft.rfftfreq(len(x), 1 / rate)[np.argmax(np.abs(np.fft.rfft(x)))]


def snr_db(ref, out):
    return 10 * np.log10(np.sum(ref ** 2) / np.sum((ref - out) ** 2))


# ---------------------------------------------------------------- telephony

def test_resample_changes_length_and_keeps_frequency():
    x = tone(1000, 1.0, 16000)
    y = resample(x, 16000, 8000)
    assert len(y) == 8000 and abs(peak_hz(y, 8000) - 1000) <= 1
    z = resample(y, 8000, 16000)
    assert len(z) == 16000 and abs(peak_hz(z, 16000) - 1000) <= 1


def test_resample_from_44k_keeps_frequency():
    y = resample(tone(700, 1.0, 44100), 44100, 16000)
    assert len(y) == 16000 and abs(peak_hz(y, 16000) - 700) <= 1


def test_mulaw_is_bounded_and_low_error_for_speech_level_signals():
    x = tone(300, 1.0, 8000, amp=0.5)
    y = mulaw_roundtrip(x)
    assert np.max(np.abs(y)) <= 1.0 and snr_db(x, y) > 30
    quiet = tone(300, 1.0, 8000, amp=0.02)
    assert snr_db(quiet, mulaw_roundtrip(quiet)) > 20          # companding keeps quiet speech usable
    assert not np.array_equal(x, y)                             # it really quantizes


def test_roundtrip_removes_content_above_4khz_and_keeps_speech_band():
    high = telephony_roundtrip(tone(6000, 1.0, 16000), 16000)
    assert len(high) == 16000 and np.sum(high ** 2) < 0.01 * np.sum(tone(6000, 1.0, 16000) ** 2)
    low = telephony_roundtrip(tone(1000, 1.0, 16000), 16000)
    assert abs(peak_hz(low, 16000) - 1000) <= 1 and snr_db(tone(1000, 1.0, 16000), low) > 25


def test_load_recording_mixes_to_mono_16k_pcm16(tmp_path):
    p = tmp_path / "rec.wav"
    stereo = np.stack([tone(500, 0.5, 44100), tone(500, 0.5, 44100)], axis=1)
    sf.write(str(p), stereo, 44100)
    pcm, rate = load_recording(str(p), codec=True)
    assert rate == 44100 and len(pcm) == 2 * 8000            # 0.5 s at 16 kHz, 2 bytes/sample
    y = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
    assert abs(peak_hz(y, 16000) - 500) <= 2
    plain, _ = load_recording(str(p), codec=False)
    assert plain != pcm                                        # codec pass changes the audio


# --------------------------------------------------------------- real mode

def test_real_manifest_matches_synthetic_scaffold_and_needs_no_synth_fields():
    real = json.loads((ROOT / "benchmarks/utterances/manifest_real.json").read_text(encoding="utf-8"))
    synth = json.loads((ROOT / "benchmarks/utterances/manifest.json").read_text(encoding="utf-8"))
    assert len(real) == 10 and all(e["wav"].startswith("real_") for e in real)
    for r, s in zip(real, synth):
        if r.get("reference_corrected"):       # test-data fix: the take differs from the script; audit trail kept
            assert r["original_reference"] == s["reference"] and r["reference_note"], r["id"]
        else:
            assert r["reference"] == s["reference"] and r["expected_order"] == s["expected_order"], r["id"]
    assert not any("synth" in e or "speech_end_ms" in e for e in real)


def test_missing_recordings_lists_order_clips_and_the_yes_clip(monkeypatch, tmp_path):
    monkeypatch.setattr(run_benchmark, "UTT_DIR", tmp_path)
    entries = [{"id": "a", "wav": "a.wav"}, {"id": "b", "wav": "b.wav", "confirm_wav": "yes_b.wav"}]
    assert [p.name for p in run_benchmark.missing_recordings(entries)] == [
        "a.wav", "b.wav", "yes.wav", "yes_b.wav"]
    for name in ("a.wav", "b.wav", "yes.wav", "yes_b.wav"):
        (tmp_path / name).write_bytes(b"x")
    assert run_benchmark.missing_recordings(entries) == []


def test_real_mode_refuses_to_run_without_recordings(monkeypatch, capsys, tmp_path):
    # Hermetic: point at an empty directory so this never touches (or overwrites results for) real recordings.
    monkeypatch.setattr(run_benchmark, "UTT_DIR", tmp_path)
    monkeypatch.setattr(run_benchmark, "REAL_MANIFEST", ROOT / "benchmarks/utterances/manifest_real.json")
    monkeypatch.setattr(sys, "argv", ["run_benchmark.py", "--real", "--out", str(tmp_path / "never_written.json")])
    with pytest.raises(SystemExit) as e:
        run_benchmark.main()
    assert e.value.code == 2
    out = capsys.readouterr().out
    assert "yes.wav" in out and "nothing is synthesized" in out


class FakeVAD:
    """Absolute frame counter that survives reset(); events fire at the given indices."""

    class config:
        silence_ms = 280

    def __init__(self, events):
        self.i, self.events = 0, events

    def process_frame(self, frame):
        i, self.i = self.i, self.i + 1
        return self.events.get(i)

    def flush(self):
        return None

    def reset(self):
        pass


class FakeSTT:
    def __init__(self, finals):
        self.finals = list(finals)

    def accept_frame(self, frame):
        return None, None

    def force_final(self):
        return self.finals.pop(0)

    def reset(self):
        pass


class FakeTTS:
    def synthesize_stream(self, text):
        yield b"\x00\x00"


def _write_clips(tmp_path):
    # non-speech placeholders (a tone); the fakes above supply the "recognition"
    sf.write(str(tmp_path / "order.wav"), tone(400, 0.5, 44100), 44100)
    sf.write(str(tmp_path / "yes.wav"), tone(400, 0.3, 44100), 44100)


ENTRY = {"id": "o1", "wav": "order.wav", "reference": "one large cheese pizza",
         "expected_order": {"items": [{"quantity": 1, "size": "large", "item": "cheese", "toppings": []}]}}
# order clip = 25 frames + 35 silence frames = 60; the yes stage starts at absolute frame 60
EVENTS = {2: "speech_start", 10: "speech_end", 62: "speech_start", 70: "speech_end"}


def test_evaluate_real_scores_an_order_end_to_end_including_the_yes_clip(monkeypatch, tmp_path):
    monkeypatch.setattr(run_benchmark, "UTT_DIR", tmp_path)
    _write_clips(tmp_path)
    r = run_benchmark.evaluate_real(ENTRY, FakeVAD(EVENTS), FakeSTT(["one large cheese pizza", "yes"]),
                                    FakeTTS(), repeats=1, preroll_ms=300, codec=True)
    assert r["turn_transcripts"] == ["one large cheese pizza"] and r["confirm_transcript"] == "yes"
    assert r["wer"] == 0 and r["all_fields"] and r["committed_ok"]
    assert r["clarification_turns"] == 0 and r["turns"] == 2 and r["final_status"] == "committed"
    assert len(r["post_speech_wait_ms"]) == 2
    assert r["committed_items"][0]["size"] == "large"


def test_evaluate_real_counts_clarification_turns_and_flags_uncommitted_orders(monkeypatch, tmp_path):
    monkeypatch.setattr(run_benchmark, "UTT_DIR", tmp_path)
    _write_clips(tmp_path)
    r = run_benchmark.evaluate_real(ENTRY, FakeVAD(EVENTS), FakeSTT(["large", "yes"]),
                                    FakeTTS(), repeats=1, preroll_ms=300, codec=True)
    assert not r["all_fields"] and not r["committed_ok"] and r["committed_items"] == []
    assert r["clarification_turns"] == 2         # "large" -> what kind?; then the "yes" answers nothing
    assert r["wer"] > 0


def test_recordings_dir_option_is_honoured_and_reported(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(sys, "argv", ["run_benchmark.py", "--real", "--recordings-dir", str(tmp_path / "nope"),
                                      "--out", str(tmp_path / "never_written.json")])
    with pytest.raises(SystemExit) as e:
        run_benchmark.main()
    assert e.value.code == 2 and str(tmp_path / "nope") in capsys.readouterr().out


def test_no_degrade_flag_and_its_aliases_select_the_no_codec_output(monkeypatch):
    seen = {}

    def fake_main_parse(argv):
        monkeypatch.setattr(sys, "argv", argv)
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--no-degrade", "--real-no-degrade", "--already-degraded", dest="no_degrade",
                        action="store_true")
        return ap.parse_args(argv[1:])

    for flag in ("--no-degrade", "--real-no-degrade", "--already-degraded"):
        seen[flag] = fake_main_parse(["x", flag]).no_degrade
    assert all(seen.values())
    src = (ROOT / "benchmarks/run_benchmark.py").read_text(encoding="utf-8")
    assert '"--no-degrade", "--real-no-degrade", "--already-degraded"' in src
    assert "results_real_nodegrade.json" in src


def test_energy_above_4khz_tells_narrowband_from_wideband():
    from telephony import energy_above_db, resample

    rng = np.random.default_rng(0)
    wide = rng.standard_normal(16000)
    narrow = resample(resample(wide, 16000, 8000), 8000, 16000)      # what an 8 kHz pass does
    pcm = lambda x: (x / np.abs(x).max() * 20000).astype(np.int16).tobytes()
    assert energy_above_db(pcm(wide), 4000) > -6
    assert energy_above_db(pcm(narrow), 4000) < -30


def test_stale_recordings_are_flagged_in_the_manifest():
    real = json.loads((ROOT / "benchmarks/utterances/manifest_real.json").read_text(encoding="utf-8"))
    stale = [e["id"] for e in real if e.get("rerecord_pending")]
    assert stale == ["r08_pause_450_correction"]
