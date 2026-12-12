from pathlib import Path

import numpy as np
import pymupdf
import pytest

from render import MM_PER_INCH, expected_size, render_page

SAMPLES = Path(__file__).resolve().parents[2] / "data" / "samples"
EXAM = SAMPLES / "exam_page.pdf"

pytestmark = pytest.mark.skipif(
    not EXAM.exists(), reason="run research/make_samples.py first"
)


def test_render_matches_the_pdf_page_size():
    with pymupdf.open(EXAM) as doc:
        w_pt, h_pt = doc[0].rect.width, doc[0].rect.height
    img = render_page(EXAM, page_number=1, dpi=600)
    h, w = img.shape
    # 1 pt = 1/72 inch. Allow 1 px for rounding of the page edge.
    assert abs(w - w_pt / 72 * 600) <= 1
    assert abs(h - h_pt / 72 * 600) <= 1


def test_render_is_a4_at_600_dpi():
    img = render_page(EXAM, page_number=1, dpi=600)
    h, w = img.shape
    ew, eh = expected_size(210, 297, 600)
    assert (ew, eh) == (4961, 7016)
    # PDFs store A4 as 595 x 842 whole points, not the exact 595.28 x 841.89,
    # so the render can be 2-3 px off true A4. Allow 0.2 mm (about 5 px).
    tolerance_px = 0.2 / MM_PER_INCH * 600
    assert abs(w - ew) <= tolerance_px
    assert abs(h - eh) <= tolerance_px


def test_image_is_grayscale_with_white_background_and_dark_text():
    img = render_page(EXAM, page_number=1, dpi=150)
    assert img.ndim == 2 and img.dtype == np.uint8
    assert img[0, 0] == 255  # the corner is white margin
    assert img.min() < 50  # there is dark text somewhere


def test_bad_page_number_raises():
    with pytest.raises(ValueError):
        render_page(EXAM, page_number=2)
