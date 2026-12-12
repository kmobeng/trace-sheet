"""Put marked page images back into a PDF, at exactly the original page size.

The image is stretched to fill the page exactly, so a 600 dpi image of an A4 page
prints at 600 dpi on A4 paper. Any other size would move every word a little and
blur our tiny shifts.

Usage:
    size = page_size_of("data/samples/exam_page.pdf", 1)       # (width_pt, height_pt)
    images_to_pdf([marked_img], [size], "out.pdf")

Command line (from the repo root):
    python research/topdf.py data/marked/exam_page_p1_600dpi_marked_0p2mm.png --like data/samples/exam_page.pdf
    -> data/marked/exam_page_p1_600dpi_marked_0p2mm.pdf
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pymupdf

MM_PER_INCH = 25.4
PT_PER_INCH = 72


def page_size_of(pdf_path, page_number=1):
    """(width, height) in PDF points of one page (numbered from 1)."""
    with pymupdf.open(pdf_path) as doc:
        r = doc[page_number - 1].rect
        return r.width, r.height


def images_to_pdf(images, page_sizes, out_path):
    """Write one PDF page per image. page_sizes: list of (width_pt, height_pt).

    Images are stored losslessly (PNG), so no pixel is changed on the way in.
    """
    if len(images) != len(page_sizes):
        raise ValueError("need one page size per image")
    doc = pymupdf.open()
    for img, (w_pt, h_pt) in zip(images, page_sizes):
        ok, png = cv2.imencode(".png", img)
        if not ok:
            raise ValueError("could not encode image as PNG")
        page = doc.new_page(width=w_pt, height=h_pt)
        page.insert_image(page.rect, stream=png.tobytes(), keep_proportion=False)
    doc.save(out_path, garbage=3, deflate=True)
    doc.close()


def pt_to_mm(pt):
    return pt / PT_PER_INCH * MM_PER_INCH


def compare(a, b):
    """How different two same-size grayscale images are.

    Returns (share of pixels that differ clearly, i.e. by more than 64 of 255, and
    the largest difference).
    """
    if a.shape != b.shape:
        raise ValueError(f"sizes differ: {a.shape} vs {b.shape}")
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return float((d > 64).mean()), int(d.max())


def main():
    from layout import find_layout
    from render import render_page

    parser = argparse.ArgumentParser(description="Turn a marked page image into a PDF.")
    parser.add_argument("image", type=Path, help="marked page PNG")
    parser.add_argument("--like", type=Path, required=True,
                        help="original PDF, to copy the page size from")
    parser.add_argument("--page", type=int, default=1, help="page of --like to copy the size of")
    parser.add_argument("--dpi", type=int, default=600, help="dpi the image was rendered at")
    args = parser.parse_args()

    img = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"could not read {args.image}")
    size = page_size_of(args.like, args.page)
    out = args.image.with_suffix(".pdf")
    images_to_pdf([img], [size], out)

    # Check 1: the new PDF's page size.
    w_pt, h_pt = page_size_of(out)
    print(f"saved {out}  ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"  page size: {pt_to_mm(w_pt):.1f} x {pt_to_mm(h_pt):.1f} mm"
          f"  (original {pt_to_mm(size[0]):.1f} x {pt_to_mm(size[1]):.1f} mm)")
    print(f"  image on paper: {img.shape[1] / (w_pt / PT_PER_INCH):.1f} dpi")

    # Check 2: render the PDF back and compare with the marked image.
    back = render_page(out, 1, args.dpi)
    if back.shape == img.shape:
        share, biggest = compare(img, back)
        print(f"  round trip: {share:.4%} of pixels clearly different (largest diff {biggest})")
        a = [w for ln in find_layout(img) for w in ln.words]
        b = [w for ln in find_layout(back) for w in ln.words]
        moved = max((abs(p.x0 - q.x0) for p, q in zip(a, b)), default=0)
        print(f"  word positions: {len(a)} words before, {len(b)} after,"
              f" largest move {moved} px")
    else:
        print(f"  round trip: size changed {img.shape} -> {back.shape}")


if __name__ == "__main__":
    main()
