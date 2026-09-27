# Launches the Rexi GUI (integration/gui.py): real microphone -> Corx VAD/STT
# -> Lakewood PersistentChat -> Corx TTS -> speaker playback, with live
# transcript + Lakewood's authoritative cart on screen.
#
# Must run from THIS directory (Corx root) -- `python -m integration.gui`
# relies on the current working directory being on sys.path so bare imports
# of Corx's own top-level modules (vad, stt, tts, orchestrator) resolve; the
# module itself also inserts D:\Projects\Ai (Lakewood) onto sys.path.
Set-Location $PSScriptRoot
python -m integration.gui
