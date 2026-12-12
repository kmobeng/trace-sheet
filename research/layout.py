"""Find text lines and words on a rendered page image.

Lines: horizontal projection profile.
  1. Binarise the page into ink (1) and paper (0) with Otsu's threshold.
  2. Count ink pixels in every row: the "profile". Text lines are bumps, gaps are zeros.
  3. Each run of rows with ink is a line band. Merge bands split by tiny gaps
     (e.g. the dot of an "i"), and drop bands too short to be text.
  4. Within each band, the leftmost and rightmost ink columns give the line's box.

Words: vertical projection inside each line.
  5. Mark which columns of the line contain ink. Runs of ink columns are letters
     (or letter groups); runs of empty columns are gaps.
  6. Gaps wider than a fraction of the line height are word breaks; smaller gaps
     are between letters and get merged.

This assumes the page is straight (not rotated), which is true for our renders.

Command line (from the repo root):
    python research/layout.py data/renders/exam_page_p1_600dpi.png --pdf data/samples/exam_page.pdf
    -> data/debug/exam_page_p1_600dpi_lines.png    (red box around every line)
    -> data/debug/exam_page_p1_600dpi_words.png    (green box around every word)
    -> data/debug/exam_page_p1_600dpi_profile.png  (plot of the line profile)
"""

import argparse
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

DEBUG_DIR = Path(__file__).resolve().parent.parent / "data" / "debug"
MM_PER_INCH = 25.4


class Box(NamedTuple):
    """Pixel box. x1 and y1 are exclusive, like Python slices: img[y0:y1, x0:x1]."""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self):
        return self.x1 - self.x0

    @property
    def height(self):
        return self.y1 - self.y0


class Line(NamedTuple):
    box: Box
    words: list  # list[Box], left to right


def mm_to_px(mm, dpi):
    return max(1, round(mm / MM_PER_INCH * dpi))


def binarize(img):
    """Grayscale page -> uint8 array with 1 for ink and 0 for paper.

    Otsu's method picks the threshold that best separates the two peaks of the
    histogram (dark text, light paper), so we don't hard-code a value.
    """
    if img.min() == img.max():  # blank page: Otsu has nothing to separate
        return np.zeros_like(img, dtype=np.uint8)
    _, ink = cv2.threshold(img, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return ink


def runs(mask):
    """Start/end (end exclusive) of each run of True values in a 1-D boolean array."""
    padded = np.concatenate(([0], mask.astype(np.int8), [0]))
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[0::2], edges[1::2]))


def merge_close(bands, min_gap):
    """Join neighbouring (start, end) bands whose gap is smaller than min_gap."""
    merged = []
    for start, end in bands:
        if merged and start - merged[-1][1] < min_gap:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def tight_box(ink, x0, y0, x1, y1):
    """Shrink a box to the ink inside it. Returns None if there is no ink."""
    region = ink[y0:y1, x0:x1]
    rows = np.flatnonzero(region.any(axis=1))
    cols = np.flatnonzero(region.any(axis=0))
    if len(rows) == 0:
        return None
    return Box(x0 + int(cols[0]), y0 + int(rows[0]), x0 + int(cols[-1]) + 1, y0 + int(rows[-1]) + 1)


# --- lines ------------------------------------------------------------------


def lines_from_ink(ink, dpi=600, min_gap_mm=0.3, min_height_mm=0.4):
    profile = ink.sum(axis=1)  # ink pixels per row
    bands = runs(profile > 0)
    bands = merge_close(bands, mm_to_px(min_gap_mm, dpi))
    min_height = mm_to_px(min_height_mm, dpi)

    lines = []
    for y0, y1 in bands:
        if y1 - y0 < min_height:
            continue
        cols = np.flatnonzero(ink[y0:y1].any(axis=0))
        lines.append(Box(int(cols[0]), int(y0), int(cols[-1]) + 1, int(y1)))
    return lines


def find_lines(img, dpi=600, min_gap_mm=0.3, min_height_mm=0.4):
    """Return a Box for every text line, top to bottom.

    min_gap_mm:    bands closer than this are one line (0.3 mm = 7 px at 600 dpi).
    min_height_mm: bands shorter than this are specks, not text (0.4 mm = 9 px).
    """
    return lines_from_ink(binarize(img), dpi, min_gap_mm, min_height_mm)


# --- words ------------------------------------------------------------------


def column_gaps(ink, line):
    """Widths of the empty-column gaps between ink runs inside a line."""
    cols = ink[line.y0 : line.y1, line.x0 : line.x1].any(axis=0)
    letter_runs = runs(cols)
    return [b[0] - a[1] for a, b in zip(letter_runs, letter_runs[1:])]


def words_from_ink(ink, line, min_word_gap):
    """Split one line into word boxes, left to right.

    Gaps of min_word_gap px or more separate words; smaller gaps are inside a word.
    """
    cols = ink[line.y0 : line.y1, line.x0 : line.x1].any(axis=0)
    groups = merge_close(runs(cols), min_word_gap)
    words = []
    for a, b in groups:
        box = tight_box(ink, line.x0 + int(a), line.y0, line.x0 + int(b), line.y1)
        if box is not None:
            words.append(box)
    return words


def word_gap_px(lines, gap_ratio):
    """Word-break threshold: a fraction of the page's median line height.

    Using the median over the page (not each line's own height) keeps the
    threshold steady: a line without tall or hanging letters is shorter, but its
    spaces are just as wide.
    """
    median_height = float(np.median([b.height for b in lines]))
    return max(1, round(gap_ratio * median_height))


def find_layout(img, dpi=600, gap_ratio=0.2):
    """Return a Line (box + word boxes) for every text line, top to bottom."""
    ink = binarize(img)
    line_boxes = lines_from_ink(ink, dpi)
    if not line_boxes:
        return []
    min_word_gap = word_gap_px(line_boxes, gap_ratio)
    return [Line(box, words_from_ink(ink, box, min_word_gap)) for box in line_boxes]


def find_words(img, line, min_word_gap):
    """Word boxes for one line of a grayscale image (handy for testing one line)."""
    return words_from_ink(binarize(img), line, min_word_gap)


# --- debug output -----------------------------------------------------------


def draw_boxes(img, boxes, color=(0, 0, 255), thickness=4, out=None):
    """Draw boxes on a colour copy of a grayscale image (BGR), or on `out` if given."""
    if out is None:
        out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for b in boxes:
        cv2.rectangle(out, (b.x0, b.y0), (b.x1 - 1, b.y1 - 1), color, thickness)
    return out


def save_profile_plot(img, lines, path):
    import matplotlib

    matplotlib.use("Agg")  # draw to a file, no window
    import matplotlib.pyplot as plt

    profile = binarize(img).sum(axis=1)
    fig, ax = plt.subplots(figsize=(6, 10))
    ax.plot(profile, np.arange(len(profile)), linewidth=0.6, color="black")
    for b in lines:
        ax.axhspan(b.y0, b.y1, color="red", alpha=0.15)
    ax.invert_yaxis()  # row 0 at the top, like the image
    ax.set_xlabel("ink pixels in row")
    ax.set_ylabel("row (px)")
    ax.set_title(f"Horizontal projection profile: {len(lines)} lines")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def pdf_line_count(pdf_path, page_number=1):
    """Count text lines in the PDF's own text layer (only possible for our samples).

    Lines from different text blocks at the same height count once.
    """
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        data = doc[page_number - 1].get_text("dict")
    centres = sorted(
        (line["bbox"][1] + line["bbox"][3]) / 2
        for block in data["blocks"]
        for line in block.get("lines", [])
        if any(span["text"].strip() for span in line["spans"])
    )
    count, last = 0, None
    for c in centres:
        if last is None or c - last > 2:  # more than 2 pt apart = a new line
            count += 1
        last = c
    return count


def pdf_word_count(pdf_path, page_number=1):
    """Count words in the PDF's text layer ("word" = text between spaces)."""
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        return len(doc[page_number - 1].get_text("words"))


def main():
    parser = argparse.ArgumentParser(description="Find text lines and words; save debug images.")
    parser.add_argument("image", type=Path, help="rendered page PNG")
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--gap-ratio", type=float, default=0.2,
                        help="word gap threshold as a fraction of line height")
    parser.add_argument("--pdf", type=Path, help="source PDF, to cross-check the counts")
    parser.add_argument("--page", type=int, default=1, help="page of --pdf that was rendered")
    args = parser.parse_args()

    img = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"could not read {args.image} (did you run render.py first?)")
    layout = find_layout(img, dpi=args.dpi, gap_ratio=args.gap_ratio)
    line_boxes = [ln.box for ln in layout]
    word_boxes = [w for ln in layout for w in ln.words]

    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    lines_path = DEBUG_DIR / f"{args.image.stem}_lines.png"
    words_path = DEBUG_DIR / f"{args.image.stem}_words.png"
    profile_path = DEBUG_DIR / f"{args.image.stem}_profile.png"
    cv2.imwrite(str(lines_path), draw_boxes(img, line_boxes))
    words_img = draw_boxes(img, line_boxes, color=(0, 0, 255), thickness=2)
    cv2.imwrite(str(words_path), draw_boxes(img, word_boxes, color=(0, 160, 0), thickness=3,
                                            out=words_img))
    save_profile_plot(img, line_boxes, profile_path)

    print(f"{args.image.name}")
    pdf_lines = f"  (PDF: {pdf_line_count(args.pdf, args.page)})" if args.pdf else ""
    pdf_words = f"  (PDF: {pdf_word_count(args.pdf, args.page)})" if args.pdf else ""
    print(f"  lines: {len(line_boxes)}{pdf_lines}")
    print(f"  words: {len(word_boxes)}{pdf_words}")

    if line_boxes:
        threshold = word_gap_px(line_boxes, args.gap_ratio)
        ink = binarize(img)
        gaps = [g for b in line_boxes for g in column_gaps(ink, b)]
        letter_gaps = [g for g in gaps if g < threshold]
        word_gaps = [g for g in gaps if g >= threshold]
        print(f"  word-gap threshold: {threshold} px")
        if letter_gaps and word_gaps:
            # The bigger the space between these two numbers, the safer the threshold.
            print(f"  widest letter gap: {max(letter_gaps)} px,"
                  f" narrowest word gap: {min(word_gaps)} px")
    for p in (lines_path, words_path, profile_path):
        print(f"  saved {p}")


if __name__ == "__main__":
    main()
