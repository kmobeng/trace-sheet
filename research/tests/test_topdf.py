import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from layout import find_layout
from render import render_page
from topdf import compare, images_to_pdf, page_size_of, pt_to_mm

A4_PT = (595, 842)  # how PDFs store A4 (whole points)
DPI = 600


def a4_test_image():
    """A blank A4 page at 600 dpi with a few black bars (fake lines of text)."""
    # Same size render.py gives for an A4 PDF page (it rounds partial pixels up).
    h, w = math.ceil(A4_PT[1] / 72 * DPI), math.ceil(A4_PT[0] / 72 * DPI)
    img = np.full((h, w), 255, dtype=np.uint8)
    for i in range(5):
        y = 600 + i * 300
        img[y : y + 80, 600:1400] = 0
        img[y : y + 80, 1500:2600] = 0
    return img


def test_pdf_page_has_the_requested_size(tmp_path):
    out = tmp_path / "page.pdf"
    images_to_pdf([a4_test_image()], [A4_PT], out)
    w, h = page_size_of(out)
    assert (w, h) == A4_PT
    assert round(pt_to_mm(w)) == 210 and round(pt_to_mm(h)) == 297


def test_one_page_per_image(tmp_path):
    out = tmp_path / "pages.pdf"
    img = a4_test_image()
    images_to_pdf([img, img, img], [A4_PT] * 3, out)
    import pymupdf

    with pymupdf.open(out) as doc:
        assert doc.page_count == 3


def test_mismatched_sizes_list_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        images_to_pdf([a4_test_image()], [], tmp_path / "x.pdf")


def test_round_trip_keeps_word_positions(tmp_path):
    img = a4_test_image()
    out = tmp_path / "page.pdf"
    images_to_pdf([img], [A4_PT], out)
    back = render_page(out, 1, DPI)
    assert back.shape == img.shape
    share, _ = compare(img, back)
    assert share < 0.001  # fewer than 0.1% of pixels clearly different
    before = [w for ln in find_layout(img) for w in ln.words]
    after = [w for ln in find_layout(back) for w in ln.words]
    assert len(before) == len(after) == 10
    assert all(abs(p.x0 - q.x0) <= 1 for p, q in zip(before, after))


MARKED = Path(__file__).resolve().parents[2] / "data" / "marked" / "exam_page_p1_600dpi_marked_0p2mm.png"


@pytest.mark.skipif(not MARKED.exists(), reason="run embed.py code on exam_page first")
def test_real_marked_page_round_trip(tmp_path):
    img = cv2.imread(str(MARKED), cv2.IMREAD_GRAYSCALE)
    out = tmp_path / "marked.pdf"
    images_to_pdf([img], [A4_PT], out)
    back = render_page(out, 1, DPI)
    before = [w for ln in find_layout(img) for w in ln.words]
    after = [w for ln in find_layout(back) for w in ln.words]
    assert len(before) == len(after)
    assert all(abs(p.x0 - q.x0) <= 1 for p, q in zip(before, after))
