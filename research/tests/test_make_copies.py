import json

import cv2
import numpy as np
import pymupdf
import pytest

from ecc import decode
from make_copies import agreement, all_bits, make_copies
from payload import from_bits, verify
from render import render_page

KEY = b"test-key-only-for-tests"
DPI = 300  # lower than 600 to keep the tests quick; 0.2 mm = 2 px here


@pytest.fixture(scope="module")
def copies(tmp_path_factory):
    """Make 3 copies of a small 2-page PDF once, shared by the tests below."""
    tmp = tmp_path_factory.mktemp("copies")
    pdf = tmp / "doc.pdf"
    doc = pymupdf.open()
    text = ("The quick brown fox jumps over the lazy dog near the river bank today. " * 6)
    for _ in range(2):
        page = doc.new_page(width=595, height=842)
        page.insert_textbox(pymupdf.Rect(72, 72, 523, 770), text, fontname="tiro", fontsize=12)
    doc.save(pdf)
    out = tmp / "out"
    records = make_copies(pdf, 3, 0.2, out, KEY, recipients=["Ama", "Kofi", "Esi"], dpi=DPI)
    return out, records


def test_one_pdf_and_one_pattern_file_per_copy(copies):
    out, records = copies
    assert len(records) == 3
    for i in (1, 2, 3):
        assert (out / f"copy_{i:02d}.pdf").exists()
        assert (out / f"copy_{i:02d}.json").exists()
    assert (out / "document.json").exists()
    assert (out / "original" / "page_1.png").exists()
    assert (out / "original" / "page_2.png").exists()


def test_recipients_are_recorded(copies):
    _, records = copies
    assert [r["recipient"] for r in records] == ["Ama", "Kofi", "Esi"]


def test_codes_and_patterns_are_all_different(copies):
    _, records = copies
    assert len({r["copy_id"] for r in records}) == 3
    assert len({all_bits(r) for r in records}) == 3


def test_saved_payload_passes_the_check_stamp(copies):
    _, records = copies
    for r in records:
        assert verify(bytes.fromhex(r["payload"]), KEY)


def test_saved_code_bits_decode_back_to_the_payload(copies):
    _, records = copies
    for r in records:
        code = from_bits([int(b) for b in r["code_bits"]])
        assert decode(code) == bytes.fromhex(r["payload"])


def test_each_page_starts_the_code_fresh(copies):
    _, records = copies
    for r in records:
        code = r["code_bits"]
        for page in r["pages"]:
            n = len(page["bits"])
            expected = (code * (n // len(code) + 1))[:n]
            assert page["bits"] == expected


def test_pattern_file_matches_the_printed_copy(copies):
    """Render a copy PDF back and check sampled words really moved the way the file says."""
    out, records = copies
    document = json.loads((out / "document.json").read_text())
    for r in records:
        for page in document["pages"]:
            original = cv2.imread(str(out / page["image"]), cv2.IMREAD_GRAYSCALE)
            marked = render_page(out / r["pdf"], page["page"], DPI)
            bits = r["pages"][page["page"] - 1]["bits"]
            for i in range(0, len(page["words"]), 7):  # a sample of words
                x0, y0, x1, y1 = page["words"][i]
                dx = r["shift_px"] if bits[i] == "1" else -r["shift_px"]
                moved = marked[y0:y1, x0 + dx : x1 + dx]
                assert np.array_equal(moved, original[y0:y1, x0:x1]), (r["recipient"], i)


def test_rerun_removes_old_copies(tmp_path, copies):
    out, _ = copies
    pdf = tmp_path / "small.pdf"
    doc = pymupdf.open()
    doc.new_page(width=595, height=842).insert_text((72, 100), "one two three four five",
                                                     fontname="tiro", fontsize=12)
    doc.save(pdf)
    target = tmp_path / "rerun"
    make_copies(pdf, 3, 0.2, target, KEY, dpi=DPI)
    make_copies(pdf, 1, 0.2, target, KEY, dpi=DPI)
    assert sorted(p.name for p in target.glob("copy_*")) == ["copy_01.json", "copy_01.pdf"]


def test_wrong_number_of_recipients_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        make_copies("unused.pdf", 3, 0.2, tmp_path, KEY, recipients=["only one"])


def test_agreement():
    assert agreement("1100", "1100") == 1.0
    assert agreement("1100", "1001") == 0.5
    assert agreement("1111", "0000") == 0.0
