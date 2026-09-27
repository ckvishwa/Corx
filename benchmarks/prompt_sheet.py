"""
Build a recording prompt sheet (and a matching manifest) for an additional speaker.

Phrases come from the seeded text-variation generator, so every one has a known expected order; the
manifest is scored by the SAME path as every other real recording:

    python benchmarks/prompt_sheet.py --speaker s2 --count 40
    # ...record the phrases + one "yes", convert the originals (convert_recordings.py), then:
    python benchmarks/run_benchmark.py --real --manifest benchmarks/utterances/manifest_s2.json \
        --recordings-dir benchmarks/utterances_wideband_s2

Only single-turn, complete orders are used (no clarification or self-correction turns, no spoken
"um"), so a perfect transcript must yield an exactly-correct order. The seed differs from the
checked-in text-benchmark seed, so these are not the phrases the interpreter was tuned on.
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).parent))

from text_variations import generator  # noqa: E402

DEFAULT_SEED = 4242
# (axis, how many); filler and self-correction are excluded (not natural to read aloud / multi-turn).
QUOTAS = [("politeness", 5), ("item_count", 7), ("size_phrasing", 3), ("quantity_phrasing", 6),
          ("topping_phrasing", 6), ("negation", 6), ("connectors", 3), ("combined", 4)]


def tidy(text: str) -> str:
    """Reading-friendly text: no stray spaces before commas, single spaces, sentence-initial capital."""
    text = re.sub(r"\s+,", ",", re.sub(r"\s+", " ", text)).strip()
    return text[0].upper() + text[1:]


def pick(examples: List[dict], count: int, seed: int) -> List[dict]:
    rng = random.Random(seed)
    usable = [e for e in examples if len(e["turns"]) == 1 and e["expected_status"] == "confirm"
              and e["axis"] in {a for a, _ in QUOTAS}]
    chosen, seen = [], set()
    for axis, quota in QUOTAS:
        pool = [e for e in usable if e["axis"] == axis]
        rng.shuffle(pool)
        taken = 0
        for e in pool:
            key = e["turns"][0].lower()
            if key not in seen and taken < quota:
                seen.add(key)
                chosen.append(e)
                taken += 1
    return chosen[:count]


def build(speaker: str, count: int, seed: int) -> Dict[str, object]:
    # several generator seeds pooled, so every quota can be filled with distinct phrases
    pool = [e for s in range(seed, seed + 6) for e in generator.generate(s)]
    chosen = pick(pool, count, seed)
    entries = []
    for i, e in enumerate(chosen, 1):
        entries.append({
            "id": f"{speaker}_p{i:02d}_{e['axis']}",
            "wav": f"{speaker}_p{i:02d}.wav",
            "reference": tidy(e["turns"][0]),
            "axis": e["axis"], "variant": e["variant"],
            "expected_order": e["expected_order"],
            "confirm_wav": f"{speaker}_yes.wav",
        })
    return {"entries": entries}


def sheet_text(speaker: str, entries: List[dict]) -> str:
    lines = [f"RECORDING SHEET - speaker {speaker} - {len(entries)} phrases + 1 'yes'", "",
             "Same microphone/device as speaker 1 if possible. Quiet room, natural speaking pace, do not read",
             "faster than you would order on the phone. Leave about 1 s of silence before and after each phrase.",
             "Save each take under the file name shown (any format ffmpeg reads, e.g. m4a, with .m4a appended).",
             "Then:  python benchmarks/convert_recordings.py --src <folder> --dst benchmarks/utterances_wideband_"
             + speaker + f" --only {speaker}_", ""]
    for e in entries:
        lines.append(f"{e['wav']:18s} {e['reference']}")
    lines += ["", f"{speaker}_yes.wav".ljust(18) + " Yes."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", default="s2")
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out-dir", default=str(Path(__file__).parent))
    args = ap.parse_args()

    built = build(args.speaker, args.count, args.seed)
    out = Path(args.out_dir)
    manifest = out / "utterances" / f"manifest_{args.speaker}.json"
    manifest.write_text(json.dumps(built["entries"], indent=2) + "\n", encoding="utf-8")
    sheet = out / f"prompt_sheet_{args.speaker}.txt"
    sheet.write_text(sheet_text(args.speaker, built["entries"]), encoding="utf-8")
    print(f"wrote {manifest.name} ({len(built['entries'])} phrases) and {sheet.name}")


if __name__ == "__main__":
    main()
