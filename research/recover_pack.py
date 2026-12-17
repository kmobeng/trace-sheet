"""Save the shift patterns of the sheets printed for the visibility test.

print_pack.py did not save pattern files, but the printed PDF is lossless, so every
word's move can be read back exactly by comparing it with the original page.

Reads the safe copy in data/print/printed/, so rerunning print_pack.py can't break it.
Marked sheets of the same page share one code (only the shift size differs).

Command line (from the repo root):
    python research/recover_pack.py
    -> data/copies/printed_exam_page/   document.json, original/, sheet_B.json, ...
    -> data/copies/printed_text_heavy/  document.json, original/, sheet_E.json, ...
"""

import json
import re
from pathlib import Path

import numpy as np

from ecc import decode
from layout import mm_to_px
from make_copies import COPIES_DIR, DEMO_KEY, prepare_original
from payload import from_bits, split_payload, verify
from render import render_page

ROOT = Path(__file__).resolve().parent.parent
PRINTED = ROOT / "data" / "print" / "printed"
DPI = 600
CODE_BITS = 112


def read_bits(original, marked, words, shift_px):
    """One '0'/'1' per word. Raises if any word isn't exactly at one of its two spots."""
    bits = []
    for i, (x0, y0, x1, y1) in enumerate(words):
        word = original[y0:y1, x0:x1]
        right = np.array_equal(marked[y0:y1, x0 + shift_px : x1 + shift_px], word)
        left = np.array_equal(marked[y0:y1, x0 - shift_px : x1 - shift_px], word)
        if right == left:
            raise ValueError(f"word {i}: can't tell which way it moved")
        bits.append("1" if right else "0")
    return "".join(bits)


def main():
    key_text = (PRINTED / "visibility_key.txt").read_text()
    sheets = re.findall(r"Sheet (\w): (\w+), (?:marked ([\d.]+) mm|original)", key_text)
    originals = {}
    for page_number, (label, source, mm) in enumerate(sheets, start=1):
        out_dir = COPIES_DIR / f"printed_{source}"
        if source not in originals:
            pages = prepare_original(ROOT / "data" / "samples" / f"{source}.pdf", out_dir, DPI)
            img, layout, _ = pages[0]
            originals[source] = img, [w for line in layout for w in line.words]
        if not mm:
            print(f"sheet {label}: {source}, unmarked (no pattern)")
            continue

        img, words = originals[source]
        shift_px = mm_to_px(float(mm), DPI)
        marked = render_page(PRINTED / "visibility_pack.pdf", page_number, DPI)
        bits = read_bits(img, marked, words, shift_px)
        payload = decode(from_bits([int(b) for b in bits[:CODE_BITS]]))
        if payload is None or not verify(payload, DEMO_KEY):
            raise SystemExit(f"sheet {label}: recovered code fails its check stamp")
        copy_id, tag = split_payload(payload)
        record = {
            "recipient": f"Sheet {label}",
            "copy_id": copy_id,
            "hmac_tag": tag.hex(),
            "payload": payload.hex(),
            "code_bits": bits[:CODE_BITS],
            "shift_mm": float(mm),
            "shift_px": shift_px,
            "dpi": DPI,
            "pages": [{"page": 1, "bits": bits}],
        }
        (out_dir / f"sheet_{label}.json").write_text(json.dumps(record, indent=1))
        print(f"sheet {label}: {source}, {mm} mm, {len(bits)} words, check stamp OK")


if __name__ == "__main__":
    main()
