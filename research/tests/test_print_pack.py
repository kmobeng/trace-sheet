import random

import pymupdf

from print_pack import build_pack


def make_pdf(path, text):
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(pymupdf.Rect(72, 72, 523, 770), text, fontname="tiro", fontsize=12)
    doc.save(path)


def test_pack_has_every_version_once_per_page_with_labels(tmp_path):
    a, b = tmp_path / "a.pdf", tmp_path / "b.pdf"
    make_pdf(a, "alpha beta gamma delta " * 20)
    make_pdf(b, "one two three four five " * 20)
    out_pdf, out_key = tmp_path / "pack.pdf", tmp_path / "key.txt"

    key = build_pack([a, b], out_pdf, out_key, dpi=150, rng=random.Random(1))

    assert [label for label, _, _ in key] == list("ABCDEFGH")
    for page in ("a", "b"):
        versions = sorted(what for _, p, what in key if p == page)
        assert versions == ["marked 0.1 mm", "marked 0.2 mm", "marked 0.3 mm",
                            "original (unmarked)"]
    with pymupdf.open(out_pdf) as doc:
        assert doc.page_count == 8
        assert "Sheet A" in doc[0].get_text()
        assert "Sheet H" in doc[7].get_text()
    assert "Sheet A:" in out_key.read_text()
