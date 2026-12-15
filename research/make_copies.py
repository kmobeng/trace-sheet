"""Make N marked copies of a PDF, each with its own code, plus their pattern files.

For each copy: new payload (copy ID + HMAC tag) -> Reed-Solomon -> bits -> move every
word (bit 1 right, bit 0 left) -> marked PDF. Each page starts the code fresh, so
any page can be traced on its own.

Words are found ONCE, on the original pages. Copies only record which way each
word moved, by word number. (Never re-detect words on a marked page: shifts
change the gaps.)

Output (data/copies/<pdf name>/):
    document.json      source PDF, dpi, page sizes, every word box per page
    original/page_1.png
    copy_01.pdf        marked copy, ready to print
    copy_01.json       copy ID, tag, recipient, shift, and one bit per word per page
    ...

Command line (from the repo root):
    python research/make_copies.py data/samples/exam_page.pdf --copies 5 --shift-mm 0.2
    python research/make_copies.py data/samples/exam_page.pdf --copies 3 --recipients "Ama,Kofi,Esi"
"""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import cv2
import pymupdf

from ecc import encode
from embed import embed_code
from layout import find_layout, mm_to_px
from payload import KEY_ENV, make_payload, split_payload, to_bits
from render import render_page
from topdf import images_to_pdf

COPIES_DIR = Path(__file__).resolve().parent.parent / "data" / "copies"
DEMO_KEY = b"demo-key-not-secret"


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_original(pdf_path, out_dir, dpi):
    """Render every page and find its words once. Saves original/ and document.json.

    Returns a list of (image, layout, page_size_pt) per page.
    """
    (out_dir / "original").mkdir(parents=True, exist_ok=True)
    pages, doc_pages = [], []
    with pymupdf.open(pdf_path) as doc:
        sizes = [(p.rect.width, p.rect.height) for p in doc]
    for number, size in enumerate(sizes, start=1):
        img = render_page(pdf_path, number, dpi)
        layout = find_layout(img, dpi=dpi)
        image_name = f"original/page_{number}.png"
        cv2.imwrite(str(out_dir / image_name), img)
        words = [list(w) for line in layout for w in line.words]  # reading order
        doc_pages.append({"page": number, "size_pt": list(size), "image": image_name,
                          "words": words})
        pages.append((img, layout, size))

    document = {
        "source": Path(pdf_path).name,
        "original_hash": sha256_file(pdf_path),
        "dpi": dpi,
        "page_count": len(sizes),
        "pages": doc_pages,
    }
    (out_dir / "document.json").write_text(json.dumps(document))
    return pages


def make_copy(pages, number, recipient, key, shift_mm, dpi, out_dir):
    """Mark every page with one new code. Saves copy_NN.pdf and copy_NN.json."""
    payload = make_payload(key)
    copy_id, tag = split_payload(payload)
    bits = to_bits(encode(payload))
    shift_px = mm_to_px(shift_mm, dpi)

    marked_images, page_patterns = [], []
    for page_number, (img, layout, _) in enumerate(pages, start=1):
        marked, marks = embed_code(img, layout, bits, shift_px)
        marked_images.append(marked)
        page_patterns.append({"page": page_number, "bits": "".join(str(m.bit) for m in marks)})

    stem = f"copy_{number:02d}"
    pdf_path = out_dir / f"{stem}.pdf"
    images_to_pdf(marked_images, [size for _, _, size in pages], pdf_path)

    record = {
        "copy_number": number,
        "recipient": recipient,
        "copy_id": copy_id,
        "hmac_tag": tag.hex(),
        "payload": payload.hex(),
        "code_bits": "".join(map(str, bits)),
        "shift_mm": shift_mm,
        "shift_px": shift_px,
        "dpi": dpi,
        "pdf": pdf_path.name,
        "copy_hash": sha256_file(pdf_path),
        "pages": page_patterns,  # one bit per word, in reading order: 1 = moved right
    }
    (out_dir / f"{stem}.json").write_text(json.dumps(record, indent=1))
    return record


def clear_old_copies(out_dir):
    """Remove copy files from an earlier run, so old copies can't be mixed in."""
    for p in itertools.chain(out_dir.glob("copy_*.pdf"), out_dir.glob("copy_*.json")):
        p.unlink()


def make_copies(pdf_path, n, shift_mm, out_dir, key, recipients=None, dpi=600):
    """Make n marked copies. Returns the list of copy records (as saved in the JSON files)."""
    if recipients is None:
        recipients = [f"Copy {i}" for i in range(1, n + 1)]
    if len(recipients) != n:
        raise ValueError(f"got {len(recipients)} recipients for {n} copies")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clear_old_copies(out_dir)

    pages = prepare_original(pdf_path, out_dir, dpi)
    return [make_copy(pages, i, r, key, shift_mm, dpi, out_dir)
            for i, r in enumerate(recipients, start=1)]


def agreement(bits_a, bits_b):
    """Share of words that moved the same way on two copies (0.0 to 1.0)."""
    if len(bits_a) != len(bits_b) or not bits_a:
        raise ValueError("patterns must be the same, non-zero length")
    return sum(a == b for a, b in zip(bits_a, bits_b)) / len(bits_a)


def all_bits(record):
    return "".join(p["bits"] for p in record["pages"])


def main():
    parser = argparse.ArgumentParser(description="Make N marked copies of a PDF.")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--copies", type=int, default=5)
    parser.add_argument("--shift-mm", type=float, default=0.2)
    parser.add_argument("--recipients", help='comma-separated labels, e.g. "Ama,Kofi,Esi"')
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--out", type=Path, help="output folder (default data/copies/<pdf name>)")
    args = parser.parse_args()

    recipients = [r.strip() for r in args.recipients.split(",")] if args.recipients else None
    n = len(recipients) if recipients else args.copies
    env_key = os.environ.get(KEY_ENV)
    key = env_key.encode() if env_key else DEMO_KEY
    out_dir = args.out or COPIES_DIR / args.pdf.stem

    records = make_copies(args.pdf, n, args.shift_mm, out_dir, key, recipients, args.dpi)

    print(f"{n} copies of {args.pdf.name} at {args.shift_mm} mm -> {out_dir}")
    if not env_key:
        print(f"  (demo key used: set {KEY_ENV} for real copies)")
    words = len(all_bits(records[0]))
    print(f"  words carrying bits: {words}")
    for r in records:
        print(f"  {r['pdf']}  {r['recipient']:<10} copy ID {r['copy_id']:>14}"
              f"  bits start {all_bits(r)[:16]}...")

    if n >= 2:
        pairs = [(a, b, agreement(all_bits(a), all_bits(b)))
                 for a, b in itertools.combinations(records, 2)]
        values = [v for _, _, v in pairs]
        print(f"  words moved the same way, between pairs of copies:"
              f" min {min(values):.0%}, average {sum(values) / len(values):.0%},"
              f" max {max(values):.0%}  (about 50% expected)")
        distinct = len({all_bits(r) for r in records})
        print(f"  different patterns: {distinct} of {n}")


if __name__ == "__main__":
    main()
