"""
integration/voice_bridge.py regressions -- the Corx<->Lakewood seam. Two
things this covers that no other suite does: (1) listen_turn's VAD-driven
state callbacks (listening/speech_detected/processing), independent of any
real STT/VAD model, and (2) CorxLakewoodBridge keeps ONE PersistentChat per
call across multiple turns (Lakewood's own cart/session persists turn to
turn) without ever touching Corx's own fsm/pizza parser.

VAD/STT/TTS are faked here (no model load) -- the REAL faster-whisper/
Silero/Piper path is exercised by integration/lakewood_demo.py's scripted
sequence (synthetic-caller audio through the real pipeline), which this
suite does not duplicate.
"""
from unittest.mock import patch

import pytest

from integration import voice_bridge as vb


class FakeVAD:
    """Speech starts at frame index `start_at`, ends at `end_at` (both
    inclusive of the triggering frame)."""

    def __init__(self, start_at: int, end_at: int):
        self.start_at, self.end_at = start_at, end_at
        self._i = -1
        self.reset_count = 0

    def process_frame(self, frame: bytes):
        self._i += 1
        if self._i == self.start_at:
            return "speech_start"
        if self._i == self.end_at:
            return "speech_end"
        return None

    def flush(self):
        return None

    def reset(self):
        self.reset_count += 1


class FakeSTT:
    def __init__(self, final_text: str):
        self.final_text = final_text
        self.reset_count = 0

    def accept_frame(self, frame: bytes):
        return None, None  # batch engine shape: nothing until force_final()

    def force_final(self) -> str:
        return self.final_text

    def reset(self):
        self.reset_count += 1


def test_listen_turn_reports_states_in_order_and_returns_transcript():
    vad = FakeVAD(start_at=2, end_at=5)
    stt = FakeSTT("a large pepperoni")
    frames = [b"\x00\x00" * 160 for _ in range(8)]
    seen = []

    transcript = vb.listen_turn(vad, stt, frames, on_state=seen.append)

    assert transcript == "a large pepperoni"
    assert seen == ["listening", "speech_detected", "processing"]
    # reset() before AND after the turn, matching orchestrator.run_turn's own contract.
    assert vad.reset_count == 2
    assert stt.reset_count == 2


def test_listen_turn_no_speech_returns_none_without_processing_state():
    vad = FakeVAD(start_at=99, end_at=100)  # never fires within the stream
    stt = FakeSTT("should never be reached")
    frames = [b"\x00\x00" * 160 for _ in range(4)]
    seen = []

    transcript = vb.listen_turn(vad, stt, frames, on_state=seen.append)

    assert transcript is None
    assert seen == ["listening"]


def _build_bridge_with_fakes():
    with patch("integration.voice_bridge.StreamingVAD", return_value="fake-vad"), \
         patch("integration.voice_bridge.orchestrator.build_stt", return_value="fake-stt"), \
         patch("integration.voice_bridge.StreamingTTS", return_value="fake-tts"):
        return vb.CorxLakewoodBridge()


def test_bridge_uses_lakewood_rule_based_interpreter_not_corx_fsm(monkeypatch):
    monkeypatch.setenv("LAKEWOOD_INTERPRETER", "rule_based")
    bridge = _build_bridge_with_fakes()
    from lakewood.interpreter import RuleBasedInterpreter
    assert isinstance(bridge.interpreter, RuleBasedInterpreter)


def test_bridge_one_persistent_chat_session_accumulates_across_turns():
    """The exact required verification, driven through the bridge's own
    process_customer_utterance (text in, no audio) rather than lakewood_demo's
    full audio path: two turns land in the SAME session as one pizza line
    with both toppings."""
    bridge = _build_bridge_with_fakes()
    call = bridge.start_call("TEST-SESSION")

    t1 = bridge.process_customer_utterance(call, "A large pepperoni.")
    t2 = bridge.process_customer_utterance(call, "Add mushrooms.")

    assert t1.cart["cart"][0]["name"] == "LARGE CHEESE PIZZA"
    assert len(t2.cart["cart"]) == 1  # still one line -- mushrooms modified it, not a second item
    assert float(t2.cart["subtotal"]) > float(t1.cart["subtotal"])  # priced topping added
    sess = call.chat.session
    assert len(sess.order.lines) == 1
    line = sess.order.lines[0]
    assert {t.name for t in line.toppings} == {"PEPPERONI", "MUSHROOMS"}
    assert line.size == "LARGE"


def test_bridge_size_correction_updates_the_open_line_not_a_new_pizza():
    """T-061 regression at the bridge/session layer (interpreter-level
    regression lives in tests/test_t061_size_correction.py in the Lakewood
    repo) -- "Actually, make it medium." must update_item the existing line,
    never search_menu/no-op it."""
    bridge = _build_bridge_with_fakes()
    call = bridge.start_call("TEST-CORRECTION")

    bridge.process_customer_utterance(call, "A large pepperoni.")
    turn = bridge.process_customer_utterance(call, "Actually, make it medium.")

    assert [c["tool"] for c in turn.calls] == ["update_item"]
    sess = call.chat.session
    assert len(sess.order.lines) == 1
    assert sess.order.lines[0].size == "MEDIUM"


# --- step 3a (T-076, 2026-09-29): real-menu Whisper prompt -----------------

def test_menu_whisper_prompt_includes_previously_missing_real_call_vocabulary():
    """orchestrator.WHISPER_MENU_PROMPT (the old static default) has no
    wings, no drinks, no quantity phrasing -- exactly the vocabulary a real
    live call had Whisper mangle ("6 base wings", "gok"/"cook" for coke).
    build_menu_whisper_prompt() must cover it, sourced from lakewood.menu
    (the real, current menu), not a hand-copied snapshot."""
    prompt = vb.build_menu_whisper_prompt()
    for phrase in (
        "six-piece wings", "twelve-piece wings", "two-liter coke",
        "pickup", "pick up", "carry out", "delivery", "yes", "no",
        "that's all",
    ):
        assert phrase in prompt
    # Real current menu vocabulary, not the old static prompt's six names.
    assert "Pepperoni" in prompt
    assert "Mushrooms" in prompt


def test_menu_whisper_prompt_stays_well_under_the_context_token_budget():
    """faster-whisper only attends to roughly the last 224 tokens of
    initial_prompt -- a real budget, not a style preference. A rough
    words-as-proxy-for-tokens check (English averages under 1.5 tokens per
    word) with a generous margin."""
    prompt = vb.build_menu_whisper_prompt()
    assert len(prompt.split()) < 150


def test_bridge_passes_the_real_menu_prompt_to_build_stt():
    """CorxLakewoodBridge must hand orchestrator.build_stt the REAL menu
    prompt, not fall back to its generic default -- the actual fix, not
    just the existence of build_menu_whisper_prompt() in isolation."""
    with patch("integration.voice_bridge.StreamingVAD", return_value="fake-vad"), \
         patch("integration.voice_bridge.orchestrator.build_stt",
               return_value="fake-stt") as build_stt, \
         patch("integration.voice_bridge.StreamingTTS", return_value="fake-tts"):
        vb.CorxLakewoodBridge()

    _, kwargs = build_stt.call_args
    assert kwargs["prompt"] == vb.build_menu_whisper_prompt()
    assert "six-piece wings" in kwargs["prompt"]
