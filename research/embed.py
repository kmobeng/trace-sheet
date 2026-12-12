"""Hide the code in the page by moving words slightly left or right.

Task 1.6: move one word.
    out = shift_word(img, box, shift_px)

Task 1.7: move every word to hide a whole code.
    marked, marks = embed_code(img, layout, bits, shift_px)
    bit 1 -> word moves right, bit 0 -> word moves left.
    Word n (in reading order) carries bit n mod len(bits), so the code repeats
    continuously and any len(bits) consecutive words hold the full code.

How one word is moved:
  1. Cut out the word, plus a few pixels of padding so its soft grey edges come too
     (the word box from layout.py only covers the dark pixels).
  2. Paint the old spot white.
  3. Paste the word shift_px to the right (negative = left), keeping the darker
     pixel wherever it overlaps something, so we never erase other ink.

Command line (from the repo root):
    # one word (task 1.6)
    python research/embed.py word data/renders/exam_page_p1_600dpi.png --line 10 --word 3 --shift-mm 0.2
    # a full code on the whole page (task 1.7)
    python research/embed.py code data/renders/exam_page_p1_600dpi.png --shift-mm 0.2
"""

import argparse
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from layout import Box, find_layout, mm_to_px

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEBUG_DIR = DATA_DIR / "debug"
MARKED_DIR = DATA_DIR / "marked"
WHITE = 255
EDGE_PAD = 2  # px around the word box, to carry anti-aliased grey edges along
MM_PER_INCH = 25.4


class WordMark(NamedTuple):
    """How one word was moved on a marked copy."""

    index: int  # word number in reading order, from 0
    box: Box  # word box on the ORIGINAL page
    bit: int  # 0 or 1
    shift_px: int  # signed: positive = moved right


def padded(box, pad, shape):
    """Grow a box by `pad` px on every side, clipped to the image."""
    h, w = shape
    return Box(max(0, box.x0 - pad), max(0, box.y0 - pad), min(w, box.x1 + pad), min(h, box.y1 + pad))


def shifted(box, dx):
    return Box(box.x0 + dx, box.y0, box.x1 + dx, box.y1)


def _paste(out, piece, src, dx):
    """Paste `piece` (cut from box `src`) dx px to the side, onto `out`, in place.

    Clipped to the page edges. Darker pixel wins: the word lands on white paper,
    and if it ever touches a neighbour, the neighbour's ink survives.
    """
    w = out.shape[1]
    x0, x1 = src.x0 + dx, src.x1 + dx
    cut_left = max(0, -x0)
    cut_right = max(0, x1 - w)
    x0, x1 = x0 + cut_left, x1 - cut_right
    piece = piece[:, cut_left : piece.shape[1] - cut_right]
    region = out[src.y0 : src.y1, x0:x1]
    out[src.y0 : src.y1, x0:x1] = np.minimum(region, piece)


def shift_word(img, box, shift_px, pad=EDGE_PAD):
    """Return a copy of the page with one word moved shift_px horizontally.

    The input image is never modified.
    """
    out = img.copy()
    if shift_px == 0:
        return out
    src = padded(box, pad, img.shape)
    piece = img[src.y0 : src.y1, src.x0 : src.x1]
    out[src.y0 : src.y1, src.x0 : src.x1] = WHITE  # rub out the old spot
    _paste(out, piece, src, shift_px)
    return out


def plan_marks(words, bits, shift_px):
    """Decide each word's bit and move. Word n gets bit n mod len(bits)."""
    if not bits:
        raise ValueError("bits must not be empty")
    marks = []
    for i, box in enumerate(words):
        bit = bits[i % len(bits)]
        marks.append(WordMark(i, box, bit, shift_px if bit else -shift_px))
    return marks


def embed_code(img, layout, bits, shift_px, pad=EDGE_PAD):
    """Move every word on the page by +shift_px (bit 1) or -shift_px (bit 0).

    layout: lines from layout.find_layout(), found on the ORIGINAL page.
    Returns (marked image, list of WordMark). The input image is never modified.
    """
    words = [w for line in layout for w in line.words]  # reading order
    marks = plan_marks(words, bits, shift_px)

    out = img.copy()
    srcs = [padded(m.box, pad, img.shape) for m in marks]
    # First rub out every word, then paste every word. Doing it in two passes means
    # rubbing out one word can never erase a neighbour that was already pasted.
    for src in srcs:
        out[src.y0 : src.y1, src.x0 : src.x1] = WHITE
    for m, src in zip(marks, srcs):
        piece = img[src.y0 : src.y1, src.x0 : src.x1]  # always cut from the original
        _paste(out, piece, src, m.shift_px)
    return out, marks


def smallest_gaps(layout, marks):
    """(smallest gap between neighbouring words before marking, and after), in px."""
    shift_of = {m.box: m.shift_px for m in marks}
    before, after = [], []
    for line in layout:
        for a, b in zip(line.words, line.words[1:]):
            gap = b.x0 - a.x1
            before.append(gap)
            after.append(gap + shift_of[b] - shift_of[a])
    if not before:
        return None, None
    return min(before), min(after)


def capacity(n_words, code_bits):
    """(full copies of the code that fit, leftover words)."""
    return divmod(n_words, code_bits)


# --- checks used by tests and the word demo --------------------------------


def changed_outside(before, after, allowed_boxes):
    """Number of changed pixels that are outside all of allowed_boxes."""
    changed = before != after
    for b in allowed_boxes:
        changed[b.y0 : b.y1, b.x0 : b.x1] = False
    return int(changed.sum())


def ghost_pixels(after, box, shift_px, pad=EDGE_PAD):
    """Non-white pixels left in the part of the old spot the word moved away from."""
    src = padded(box, pad, after.shape)
    dst = shifted(src, shift_px)
    if shift_px > 0:  # moved right: the strip on the left is now empty
        x0, x1 = src.x0, min(src.x1, dst.x0)
    else:  # moved left: the strip on the right is now empty
        x0, x1 = max(src.x0, dst.x1), src.x1
    if x1 <= x0:
        return 0
    return int((after[src.y0 : src.y1, x0:x1] < WHITE).sum())


# --- debug output -----------------------------------------------------------


def diff_image(before, after):
    """White background; red = ink removed, blue = ink added, grey = unchanged ink."""
    out = cv2.cvtColor(np.maximum(before, after), cv2.COLOR_GRAY2BGR)
    out[:] = np.where(out < WHITE, 200, WHITE).astype(np.uint8)  # faint unchanged ink
    removed = after > before
    added = after < before
    out[removed] = (0, 0, 255)
    out[added] = (255, 0, 0)
    return out


def marks_image(marked, marks):
    """Marked page with words that moved right boxed in blue, left in red."""
    out = cv2.cvtColor(marked, cv2.COLOR_GRAY2BGR)
    for m in marks:
        b = shifted(m.box, m.shift_px)
        color = (255, 0, 0) if m.shift_px > 0 else (0, 0, 255)
        cv2.rectangle(out, (b.x0, b.y0), (b.x1 - 1, b.y1 - 1), color, 3)
    return out


def read_image(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"could not read {path} (did you run render.py first?)")
    return img


def signed_px(shift_mm, dpi):
    return mm_to_px(abs(shift_mm), dpi) * (1 if shift_mm >= 0 else -1)


def cmd_word(args):
    img = read_image(args.image)
    layout = find_layout(img, dpi=args.dpi)
    box = layout[args.line].words[args.word]
    shift_px = signed_px(args.shift_mm, args.dpi)

    after = shift_word(img, box, shift_px)

    src = padded(box, EDGE_PAD, img.shape)
    outside = changed_outside(img, after, [src, shifted(src, shift_px)])
    ghost = ghost_pixels(after, box, shift_px)

    # Close-up around the word, enlarged 3x so a few pixels are visible.
    m = 120
    view = Box(max(0, box.x0 - 3 * m), max(0, box.y0 - m), box.x1 + 3 * m, box.y1 + m)

    def crop(a):
        c = a[view.y0 : view.y1, view.x0 : view.x1]
        return cv2.resize(c, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)

    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    paths = {
        "before": DEBUG_DIR / f"{stem}_shift_before.png",
        "after": DEBUG_DIR / f"{stem}_shift_after.png",
        "diff": DEBUG_DIR / f"{stem}_shift_diff.png",
    }
    cv2.imwrite(str(paths["before"]), crop(img))
    cv2.imwrite(str(paths["after"]), crop(after))
    cv2.imwrite(str(paths["diff"]), crop(diff_image(img, after)))

    print(f"word: line {args.line}, word {args.word}, box {tuple(box)}")
    print(f"shift: {args.shift_mm} mm = {shift_px} px "
          f"(actual {shift_px * MM_PER_INCH / args.dpi:.3f} mm)")
    print(f"changed pixels outside the word's old and new spot: {outside}")
    print(f"ghost pixels left behind: {ghost}")
    for p in paths.values():
        print(f"saved {p}")


def cmd_code(args):
    import os

    from ecc import encode
    from payload import KEY_ENV, make_payload, split_payload, to_bits

    img = read_image(args.image)
    layout = find_layout(img, dpi=args.dpi)
    shift_px = mm_to_px(args.shift_mm, args.dpi)

    key = os.environ.get(KEY_ENV, "demo-key-not-secret").encode()
    payload = make_payload(key)
    bits = to_bits(encode(payload))

    marked, marks = embed_code(img, layout, bits, shift_px)

    n_words = len(marks)
    copies, leftover = capacity(n_words, len(bits))
    gap_before, gap_after = smallest_gaps(layout, marks)
    px_mm = MM_PER_INCH / args.dpi

    MARKED_DIR.mkdir(parents=True, exist_ok=True)
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{args.shift_mm:g}mm".replace(".", "p")
    marked_path = MARKED_DIR / f"{args.image.stem}_marked_{tag}.png"
    debug_path = DEBUG_DIR / f"{args.image.stem}_marks_{tag}.png"
    cv2.imwrite(str(marked_path), marked)
    cv2.imwrite(str(debug_path), marks_image(marked, marks))

    print(f"{args.image.name}")
    print(f"  copy ID: {split_payload(payload)[0]}"
          f"{'' if os.environ.get(KEY_ENV) else '  (demo key: set ' + KEY_ENV + ' for real use)'}")
    print(f"  shift: {args.shift_mm} mm = {shift_px} px (actual {shift_px * px_mm:.3f} mm)")
    print(f"  code length: {len(bits)} bits (56 payload + {len(bits) - 56} repair)")
    print(f"  words / bits embedded: {n_words}")
    print(f"  full copies of the code: {copies}  (+{leftover} words of a partial copy)")
    if copies == 0:
        print("  WARNING: page has fewer words than the code; decoding will not be possible,"
              " only matching")
    print(f"  moved right (bit 1): {sum(m.bit for m in marks)},"
          f"  moved left (bit 0): {sum(1 - m.bit for m in marks)}")
    if gap_before is not None:
        print(f"  smallest gap between words: {gap_before} px before marking,"
              f" {gap_after} px after ({gap_after * px_mm:.2f} mm)")
    print(f"  saved {marked_path}")
    print(f"  saved {debug_path}")


def main():
    parser = argparse.ArgumentParser(description="Move words to hide a code.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("word", help="shift one word (task 1.6)")
    p.add_argument("image", type=Path, help="rendered page PNG")
    p.add_argument("--line", type=int, default=10, help="line index, from 0")
    p.add_argument("--word", type=int, default=3, help="word index in the line, from 0")
    p.add_argument("--shift-mm", type=float, default=0.2, help="positive = right")
    p.add_argument("--dpi", type=int, default=600)
    p.set_defaults(func=cmd_word)

    p = sub.add_parser("code", help="hide a full code on the page (task 1.7)")
    p.add_argument("image", type=Path, help="rendered page PNG")
    p.add_argument("--shift-mm", type=float, default=0.2, help="shift size")
    p.add_argument("--dpi", type=int, default=600)
    p.set_defaults(func=cmd_code)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
