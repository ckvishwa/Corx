"""
Convert original recordings (m4a, mp3, wav ... anything ffmpeg reads) into the wideband
16 kHz mono PCM16 WAVs that run_benchmark.py --real expects. Plain ffmpeg resample: no
band-limiting, so the 4-8 kHz content of the speech is kept. run_benchmark then applies (or
skips, with --no-degrade) the 8 kHz mu-law telephony pass itself.

    python benchmarks/convert_recordings.py --src "C:/Users/me/Documents/Sound Recordings" \
        --dst benchmarks/utterances_wideband
    python benchmarks/run_benchmark.py --real --recordings-dir benchmarks/utterances_wideband

"real_u01_single_toppings.wav.m4a" -> "real_u01_single_toppings.wav"; "yes.m4a" -> "yes.wav".
Needs the ffmpeg executable on PATH (a tool, not a Python dependency). Prints the energy above
4 kHz of every output so a band-limited conversion is obvious.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from telephony import energy_above_db  # noqa: E402

SUFFIXES = {".m4a", ".mp3", ".aac", ".ogg", ".flac", ".wav"}


def out_name(src: Path) -> str:
    name = src.name
    for suffix in SUFFIXES:
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name if name.lower().endswith(".wav") else name + ".wav"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="directory with the original recordings")
    ap.add_argument("--dst", default=str(Path(__file__).parent / "utterances_wideband"))
    ap.add_argument("--only", default="real_u,yes", help="comma list of filename prefixes to convert")
    args = ap.parse_args()

    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found on PATH")
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    prefixes = tuple(p for p in args.only.split(",") if p)
    done = 0
    for src in sorted(Path(args.src).iterdir()):
        if src.suffix.lower() not in SUFFIXES or not src.name.lower().startswith(prefixes):
            continue
        out = dst / out_name(src)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-ac", "1", "-ar", "16000",
                        "-sample_fmt", "s16", str(out)], check=True)
        pcm = out.read_bytes()[44:]
        print(f"{src.name:44s} -> {out.name:36s} energy above 4 kHz: {energy_above_db(pcm, 4000):6.1f} dB")
        done += 1
    print(f"converted {done} file(s) into {dst}")


if __name__ == "__main__":
    main()
