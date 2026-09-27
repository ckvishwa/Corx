"""
Rexi — minimal local desktop GUI for the Corx<->Lakewood voice bridge.

Real microphone -> Corx VAD/STT -> Lakewood PersistentChat -> Corx TTS ->
audible playback, with live transcript + Lakewood's authoritative cart on
screen. Lakewood alone owns orders/pricing/corrections/confirmation; this
window only drives audio I/O and displays state (see
integration/voice_bridge.py for the actual seam).

Toolkit: tkinter (stdlib — no GUI package installed in either repo's
environment; PyQt5/PySide6/customtkinter were checked and are all absent,
tkinter needs nothing new). "Simplest suitable option" per the task.

Threading: all audio capture/playback and every Corx/Lakewood call
(STT decode, Lakewood turn, Piper synthesis) run on ONE background
"conversation" thread — never the Tk main thread, so the window stays
responsive throughout a turn. The background thread only ever
`queue.put()`s plain dicts; only `_drain_queue` (running via `root.after`,
on the Tk main thread) touches widgets.

Launch:
    powershell -File .\\run_gui.ps1
(see run_gui.ps1 next to this file, or the module docstring's raw command)
"""
from __future__ import annotations

import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk

LAKEWOOD_ROOT = Path(r"D:\Projects\Ai")
CORX_ROOT = Path(__file__).resolve().parent.parent

import os  # noqa: E402
os.environ.setdefault("PRINTER_DRY_RUN", "1")

sys.path.insert(0, str(LAKEWOOD_ROOT))
sys.path.insert(0, str(CORX_ROOT))

from integration import audio_io  # noqa: E402
from integration.voice_bridge import CorxLakewoodBridge  # noqa: E402

GREETING_TEXT = "Hey, I'm Rexi, your AI ordering assistant."
CAPTURE_MAX_SECONDS = 15.0

STATE_LABELS = {
    "idle": "Idle",
    "starting": "Starting call...",
    "listening": "Listening...",
    "speech_detected": "Listening (speech detected)...",
    "processing": "Processing...",
    "speaking": "Speaking - please wait.",
    "stopping": "Ending call...",
    "stopped": "Idle",
    "no_mic": "No microphone detected",
}
# Colors are tokens, not literals sprinkled through the layout code below.
COLOR_IDLE = "#9e9e9e"
COLOR_LISTEN = "#2e7d32"
COLOR_SPEECH = "#43a047"
COLOR_BUSY = "#f9a825"
COLOR_SPEAK = "#1565c0"
STATE_COLORS = {
    "idle": COLOR_IDLE, "starting": COLOR_BUSY, "listening": COLOR_LISTEN,
    "speech_detected": COLOR_SPEECH, "processing": COLOR_BUSY,
    "speaking": COLOR_SPEAK, "stopping": COLOR_BUSY, "stopped": COLOR_IDLE,
    "no_mic": "#c62828",
}


class ConversationWorker(threading.Thread):
    """Owns the one PersistentChat for this conversation and drives the
    listen -> transcribe -> Lakewood turn -> speak loop. Every user-visible
    event is a dict put on `events` — this thread never touches Tk."""

    def __init__(self, bridge: CorxLakewoodBridge, events: "queue.Queue[dict]"):
        super().__init__(daemon=True)
        self.bridge = bridge
        self.events = events
        self.stop_event = threading.Event()

    def _emit(self, kind: str, **data):
        self.events.put({"kind": kind, **data})

    def _speak(self, text: str) -> None:
        if not text or self.stop_event.is_set():
            return
        self._emit("state", state="speaking")
        pcm = self.bridge.synthesize(text)
        audio_io.play_pcm16(pcm, self.bridge.tts_sample_rate, stop_event=self.stop_event)

    def stop(self) -> None:
        self.stop_event.set()

    def run(self) -> None:
        from lakewood import orders as oe
        from lakewood.printer import TicketPrinter

        self._emit("state", state="starting")
        # T-049: dry_run=True runs the REAL dispatch path (ESC/POS ticket
        # build + transport) with no socket/device ever opened — "generate
        # a dry-run kitchen ticket", never real printing.
        printer = TicketPrinter(dry_run=True)
        call = self.bridge.start_call("GUI-CALL", printer=printer)

        self._speak(GREETING_TEXT)
        if self.stop_event.is_set():
            self._emit("state", state="stopped")
            return
        # T-057: disclosure must be spoken, and marked played, before the
        # FIRST transcription of this call — never inferred, never skipped.
        self._speak(oe.DISCLOSURE_TEXT)
        call.mark_disclosure_played()

        while not self.stop_event.is_set():
            self._emit("state", state="listening")
            frames = audio_io.capture_frames(stop_event=self.stop_event,
                                             max_seconds=CAPTURE_MAX_SECONDS)
            transcript = self.bridge.listen_and_transcribe(
                frames, on_state=lambda s: self._emit("state", state=s))
            if self.stop_event.is_set():
                break
            if not transcript:
                continue  # nothing heard this window; keep listening, no dead air handling needed

            self._emit("transcript", text=transcript)
            self._emit("state", state="processing")
            turn = self.bridge.process_customer_utterance(call, transcript)
            self._emit("reply", text=turn.reply)
            self._emit("cart", cart=turn.cart)

            for c in turn.calls:
                if c["tool"] == "confirm_order" and c["result"].get("status") == "ok":
                    self._emit("ticket", text=c["result"].get("ticket", ""))

            self._speak(turn.reply)

        self._emit("state", state="stopped")


class RexiApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Rexi")
        root.geometry("640x640")
        root.minsize(520, 480)

        self.events: "queue.Queue[dict]" = queue.Queue()
        self.worker: ConversationWorker | None = None
        self.bridge: CorxLakewoodBridge | None = None
        self._current_state = "idle"

        self._build_layout()
        self._set_state("idle")
        self._poll_mic()
        root.protocol("WM_DELETE_WINDOW", self._on_close)

    # -- layout ----------------------------------------------------------

    def _build_layout(self) -> None:
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill="x")

        self.start_btn = ttk.Button(top, text="Start", command=self._on_start)
        self.start_btn.pack(side="left", padx=(0, 8))
        self.end_btn = ttk.Button(top, text="End", command=self._on_end, state="disabled")
        self.end_btn.pack(side="left")

        self.mic_label = ttk.Label(top, text="Mic: checking...")
        self.mic_label.pack(side="left", padx=(20, 0))

        indicator = ttk.Frame(top)
        indicator.pack(side="right")
        ttk.Label(indicator, text="Voice activity").pack(side="left", padx=(0, 6))
        self.vad_canvas = tk.Canvas(indicator, width=22, height=22, highlightthickness=0)
        self.vad_dot = self.vad_canvas.create_oval(3, 3, 19, 19, fill=COLOR_IDLE, outline="")
        self.vad_canvas.pack(side="left")

        state_frame = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        state_frame.pack(fill="x")
        self.state_label = ttk.Label(state_frame, text="Idle", font=("Segoe UI", 13, "bold"))
        self.state_label.pack(side="left")

        body = ttk.Panedwindow(self.root, orient="vertical")
        body.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        transcript_frame = ttk.Labelframe(body, text="Conversation")
        self.transcript = tk.Text(transcript_frame, height=14, wrap="word", state="disabled")
        self.transcript.pack(fill="both", expand=True)
        body.add(transcript_frame, weight=3)

        cart_frame = ttk.Labelframe(body, text="Lakewood cart (authoritative)")
        self.cart_text = tk.Text(cart_frame, height=8, wrap="word", state="disabled")
        self.cart_text.pack(fill="both", expand=True)
        body.add(cart_frame, weight=2)

        ticket_frame = ttk.Labelframe(body, text="Kitchen ticket (dry-run)")
        self.ticket_text = tk.Text(ticket_frame, height=8, wrap="none", state="disabled",
                                   font=("Consolas", 9))
        self.ticket_text.pack(fill="both", expand=True)
        body.add(ticket_frame, weight=2)

    # -- helpers -----------------------------------------------------------

    def _append(self, widget: tk.Text, line: str) -> None:
        widget.configure(state="normal")
        widget.insert("end", line + "\n")
        widget.see("end")
        widget.configure(state="disabled")

    def _set_text(self, widget: tk.Text, text: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", text)
        widget.configure(state="disabled")

    def _set_state(self, state: str) -> None:
        self._current_state = state
        self.state_label.configure(text=STATE_LABELS.get(state, state))
        color = STATE_COLORS.get(state, COLOR_IDLE)
        lit = state in ("speech_detected",)
        self.vad_canvas.itemconfigure(self.vad_dot, fill=color if lit else COLOR_IDLE)
        if state == "listening":
            self.vad_canvas.itemconfigure(self.vad_dot, fill=COLOR_LISTEN)

    def _poll_mic(self) -> None:
        ok = audio_io.microphone_available()
        self.mic_label.configure(text=f"Mic: {'available' if ok else 'NOT DETECTED'}")
        if not ok:
            self.start_btn.configure(state="disabled")
        self.root.after(3000, self._poll_mic)

    # -- Start/End ---------------------------------------------------------

    def _on_start(self) -> None:
        if not audio_io.microphone_available():
            self._set_state("no_mic")
            return
        self.start_btn.configure(state="disabled")
        self.end_btn.configure(state="normal")
        self._set_text(self.cart_text, "")
        self._set_text(self.ticket_text, "")
        if self.bridge is None:
            self._set_state("starting")
            # Loading Corx's VAD/STT/TTS is the one slow (multi-second)
            # step; keep it off the Tk thread too.
            threading.Thread(target=self._load_bridge_then_start, daemon=True).start()
        else:
            self._start_worker()

    def _load_bridge_then_start(self) -> None:
        self.bridge = CorxLakewoodBridge()
        self.root.after(0, self._start_worker)

    def _start_worker(self) -> None:
        self.worker = ConversationWorker(self.bridge, self.events)
        self.worker.start()
        self.root.after(100, self._drain_queue)

    def _on_end(self) -> None:
        self.end_btn.configure(state="disabled")
        self._set_state("stopping")
        if self.worker is not None:
            self.worker.stop()
        self.root.after(100, self._await_worker_stop)

    def _await_worker_stop(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            self.root.after(100, self._await_worker_stop)
            return
        self.worker = None
        self._set_state("stopped")
        self.start_btn.configure(state="normal")

    def _on_close(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.worker.join(timeout=5.0)
        self.root.destroy()

    # -- event pump ----------------------------------------------------------

    def _drain_queue(self) -> None:
        try:
            while True:
                ev = self.events.get_nowait()
                self._handle_event(ev)
        except queue.Empty:
            pass
        if self.worker is not None and self.worker.is_alive():
            self.root.after(100, self._drain_queue)

    def _handle_event(self, ev: dict) -> None:
        kind = ev["kind"]
        if kind == "state":
            self._set_state(ev["state"])
        elif kind == "transcript":
            self._append(self.transcript, f"You: {ev['text']}")
        elif kind == "reply":
            self._append(self.transcript, f"Rexi: {ev['text']}")
        elif kind == "cart":
            self._render_cart(ev["cart"])
        elif kind == "ticket":
            self._set_text(self.ticket_text, ev["text"])

    def _render_cart(self, cart: dict) -> None:
        lines = [f"State: {cart['state']}"]
        for line in cart["cart"]:
            lines.append(f"  {line['name']}  ${line['total']}")
        lines.append(f"Subtotal: ${cart['subtotal']}   Total: ${cart['total']}")
        self._set_text(self.cart_text, "\n".join(lines))


def main() -> None:
    root = tk.Tk()
    RexiApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
