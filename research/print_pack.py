"""Make a blind print pack for the visibility test (task 1.10).

For each source page: the unmarked original plus marked versions at 0.1, 0.2 and
0.3 mm, in a random order, labelled only "Sheet A", "Sheet B", ... in the bottom
corner. The answer key goes in a separate file: don't open it until you have
written your guesses in research/NOTES.md.

All marked versions of one page carry the SAME code, so the only difference
between them is the shift size.

Command line (from the repo root):
    python research/print_pack.py
    -> data/print/visibility_pack.pdf   (8 sheets: print at "Actual size" / 100%)
    -> data/print/visibility_key.txt    (answers: don't peek)
"""

import argparse
import random
import string
from pathlib import Path

import pymupdf

from ecc import encode
from embed import embed_code
from layout import find_layout, mm_to_px
from make_copies import DEMO_KEY
from payload import make_payload, to_bits
from render import render_page
from topdf import images_to_pdf, page_size_of

ROOT = Path(__file__).resolve().parent.parent
PRINT_DIR = ROOT / "data" / "print"
DEFAULT_SOURCES = [ROOT / "data" / "samples" / "exam_page.pdf",
                   ROOT / "data" / "samples" / "text_heavy.pdf"]
SHIFTS_MM = (0.1, 0.2, 0.3)


def build_pack(sources, out_pdf, out_key, shifts_mm=SHIFTS_MM, dpi=600, rng=None):
    """Write the shuffled, labelled pack and its answer key. Returns the key entries."""
    rng = rng or random.SystemRandom()  # truly unpredictable order
    labels = iter(string.ascii_uppercase)
    images, sizes, key = [], [], []

    for source in sources:
        img = render_page(source, 1, dpi)
        layout = find_layout(img, dpi=dpi)
        bits = to_bits(encode(make_payload(DEMO_KEY)))  # one code, shared by all sizes
        versions = [("original (unmarked)", img)]
        for mm in shifts_mm:
            marked, _ = embed_code(img, layout, bits, mm_to_px(mm, dpi))
            versions.append((f"marked {mm} mm", marked))
        rng.shuffle(versions)
        size = page_size_of(source, 1)
        for what, image in versions:
            label = next(labels)
            images.append(image)
            sizes.append(size)
            key.append((label, Path(source).stem, what))

    images_to_pdf(images, sizes, out_pdf)

    # Stamp a small label in the bottom-right corner, well away from the text.
    with pymupdf.open(out_pdf) as doc:
        for page, (label, _, _) in zip(doc, key):
            r = page.rect
            page.insert_text((r.width - 90, r.height - 28), f"Sheet {label}",
                             fontname="helv", fontsize=9)
        doc.saveIncr()

    lines = ["Visibility test answer key. Don't read until your guesses are in NOTES.md.", ""]
    lines += [f"Sheet {label}: {page}, {what}" for label, page, what in key]
    Path(out_key).write_text("\n".join(lines) + "\n")
    return key


def main():
    parser = argparse.ArgumentParser(description="Make the blind visibility print pack.")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()

    PRINT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = PRINT_DIR / "visibility_pack.pdf"
    out_key = PRINT_DIR / "visibility_key.txt"
    key = build_pack(DEFAULT_SOURCES, out_pdf, out_key, dpi=args.dpi)

    print(f"saved {out_pdf}  ({len(key)} sheets)")
    print(f"saved {out_key}  (answers: don't open it yet)")
    groups = {}
    for label, page, _ in key:
        groups.setdefault(page, []).append(label)
    for page, labels in groups.items():
        print(f"  {page}: sheets {', '.join(labels)}  (one is the original)")
    print('Print at "Actual size" / 100%.')


if __name__ == "__main__":
    main()
