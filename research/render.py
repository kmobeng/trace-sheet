"""Render a PDF page to a high-resolution grayscale image.

Library use:
    from render import render_page
    img = render_page("data/samples/exam_page.pdf", page_number=1)  # NumPy array, H x W, uint8

Command line (from the repo root):
    python research/render.py data/samples/exam_page.pdf --page 1 --dpi 600
    -> data/renders/exam_page_p1_600dpi.png
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pymupdf

RENDER_DIR = Path(__file__).resolve().parent.parent / "data" / "renders"
MM_PER_INCH = 25.4


def render_page(pdf_path, page_number=1, dpi=600):
    """Render one page (numbered from 1) as a grayscale image.

    Returns a 2-D uint8 NumPy array: 0 = black, 255 = white.
    """
    with pymupdf.open(pdf_path) as doc:
        if not 1 <= page_number <= doc.page_count:
            raise ValueError(f"page {page_number} out of range (1-{doc.page_count})")
        page = doc[page_number - 1]
        # alpha=False gives a white background instead of a transparent one.
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
        # pix.samples is a flat bytes buffer, one byte per pixel, row by row.
        # Rows can be padded, so use pix.stride (bytes per row) to reshape.
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)
        return img[:, : pix.width].copy()


def expected_size(width_mm, height_mm, dpi):
    """Pixel size (width, height) of a page of the given size at the given dpi."""
    return round(width_mm / MM_PER_INCH * dpi), round(height_mm / MM_PER_INCH * dpi)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--page", type=int, default=1, help="page number, from 1")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()

    img = render_page(args.pdf, args.page, args.dpi)

    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    out = RENDER_DIR / f"{args.pdf.stem}_p{args.page}_{args.dpi}dpi.png"
    cv2.imwrite(str(out), img)

    h, w = img.shape
    ew, eh = expected_size(210, 297, args.dpi)
    print(f"saved {out}")
    print(f"size  {w} x {h} px   (A4 at {args.dpi} dpi = {ew} x {eh} px)")
    print(f"1 px = {MM_PER_INCH / args.dpi:.4f} mm")


if __name__ == "__main__":
    main()
