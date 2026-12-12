from pathlib import Path

import cv2
import numpy as np
import pytest

from embed import EDGE_PAD, changed_outside, ghost_pixels, padded, shift_word, shifted
from layout import Box, find_layout

WHITE, BLACK, GREY = 255, 0, 180


def page_with_word(h=200, w=400):
    """White page with one 'word': a black block with a 1 px grey edge (like anti-aliasing)."""
    img = np.full((h, w), WHITE, dtype=np.uint8)
    img[49:91, 99:161] = GREY  # soft edge
    img[50:90, 100:160] = BLACK  # the dark part the word box covers
    return img, Box(100, 50, 160, 90)


@pytest.mark.parametrize("dx", [5, -5, 2, -7])
def test_word_moves_by_exact_amount(dx):
    img, box = page_with_word()
    out = shift_word(img, box, dx)
    assert np.array_equal(out[50:90, 100 + dx : 160 + dx], img[50:90, 100:160])


def test_input_image_is_not_modified():
    img, box = page_with_word()
    before = img.copy()
    shift_word(img, box, 5)
    assert np.array_equal(img, before)


@pytest.mark.parametrize("dx", [5, -5])
def test_nothing_changes_outside_old_and_new_spot(dx):
    img, box = page_with_word()
    img[150:170, 20:380] = BLACK  # another line elsewhere on the page
    out = shift_word(img, box, dx)
    src = padded(box, EDGE_PAD, img.shape)
    assert changed_outside(img, out, [src, shifted(src, dx)]) == 0


@pytest.mark.parametrize("dx", [5, -5])
def test_no_ghost_edges_left_behind(dx):
    img, box = page_with_word()
    out = shift_word(img, box, dx)
    assert ghost_pixels(out, box, dx) == 0


def test_grey_edges_move_with_the_word():
    img, box = page_with_word()
    out = shift_word(img, box, 5)
    assert out[70, 99 + 5] == GREY  # left grey edge is now 5 px further right


def test_neighbour_ink_is_never_erased():
    img, box = page_with_word()
    img[50:90, 164:200] = BLACK  # neighbour only 4 px away, closer than the 5 px shift
    out = shift_word(img, box, 5)
    assert (out[50:90, 164:200] == BLACK).all()


def test_zero_shift_changes_nothing():
    img, box = page_with_word()
    assert np.array_equal(shift_word(img, box, 0), img)


def test_word_at_page_edge_is_clipped_not_crashing():
    img = np.full((100, 100), WHITE, dtype=np.uint8)
    img[20:40, 0:10] = BLACK
    out = shift_word(img, Box(0, 20, 10, 40), -5)
    assert (out[20:40, 0:5] == BLACK).all() and (out[20:40, 5:10] == WHITE).all()


RENDER = Path(__file__).resolve().parents[2] / "data" / "renders" / "exam_page_p1_600dpi.png"


@pytest.mark.skipif(not RENDER.exists(), reason="run render.py on exam_page.pdf first")
def test_real_word_on_exam_page_shifts_cleanly():
    img = cv2.imread(str(RENDER), cv2.IMREAD_GRAYSCALE)
    lines = [ln for ln in find_layout(img) if len(ln.words) >= 3][::6]  # a spread of lines
    for dx in (2, 5, 7, -2, -5, -7):  # 0.1, 0.2, 0.3 mm each way
        for line in lines:
            box = line.words[2]
            out = shift_word(img, box, dx)
            src = padded(box, EDGE_PAD, img.shape)
            assert changed_outside(img, out, [src, shifted(src, dx)]) == 0
            assert ghost_pixels(out, box, dx) == 0


# --- full code (task 1.7) ---------------------------------------------------

from embed import capacity, embed_code, plan_marks, smallest_gaps  # noqa: E402
from layout import Line  # noqa: E402


def page_with_words(n_lines=2, words_per_line=4, h=400, w=1000):
    """Synthetic page: each word is a solid black block, 60 px wide, 30 px gaps."""
    img = np.full((h, w), WHITE, dtype=np.uint8)
    layout = []
    for li in range(n_lines):
        y0 = 50 + li * 100
        words = []
        for wi in range(words_per_line):
            x0 = 50 + wi * 90
            img[y0 : y0 + 40, x0 : x0 + 60] = BLACK
            words.append(Box(x0, y0, x0 + 60, y0 + 40))
        layout.append(Line(Box(words[0].x0, y0, words[-1].x1, y0 + 40), words))
    return img, layout


def test_plan_repeats_the_code_continuously():
    words = [Box(i, 0, i + 1, 1) for i in range(10)]
    marks = plan_marks(words, [1, 0, 0], shift_px=5)
    assert [m.bit for m in marks] == [1, 0, 0, 1, 0, 0, 1, 0, 0, 1]
    assert [m.shift_px for m in marks[:3]] == [5, -5, -5]


def test_any_window_of_code_length_holds_every_bit_position():
    code_len = 7
    words = [Box(i, 0, i + 1, 1) for i in range(30)]
    marks = plan_marks(words, list(range(code_len)), shift_px=1)  # bit value = its position
    for start in range(len(words) - code_len + 1):
        window = marks[start : start + code_len]
        assert sorted(m.bit for m in window) == list(range(code_len))


def test_each_word_moves_in_the_direction_of_its_bit():
    img, layout = page_with_words()
    bits = [1, 0, 1, 1, 0, 0, 1, 0]
    marked, marks = embed_code(img, layout, bits, shift_px=5)
    for m in marks:
        b = m.box
        expected = 5 if m.bit else -5
        assert m.shift_px == expected
        # the word's pixels are now exactly at the shifted position
        assert (marked[b.y0 : b.y1, b.x0 + expected : b.x1 + expected] == BLACK).all()


def test_embed_does_not_modify_the_input():
    img, layout = page_with_words()
    before = img.copy()
    embed_code(img, layout, [1, 0], shift_px=5)
    assert np.array_equal(img, before)


def test_ink_amount_is_unchanged():
    # words only move: no ink should appear or disappear
    img, layout = page_with_words()
    marked, _ = embed_code(img, layout, [1, 0, 0, 1, 1], shift_px=7)
    assert (marked < WHITE).sum() == (img < WHITE).sum()


def test_smallest_gaps_when_neighbours_move_together():
    img, layout = page_with_words(n_lines=1, words_per_line=2)  # gap 30 px
    _, marks = embed_code(img, layout, [1, 0], shift_px=5)  # first right, second left
    assert smallest_gaps(layout, marks) == (30, 20)


def test_capacity():
    assert capacity(297, 112) == (2, 73)
    assert capacity(34, 112) == (0, 34)


@pytest.mark.skipif(not RENDER.exists(), reason="run render.py on exam_page.pdf first")
def test_full_code_on_exam_page_moves_every_word_correctly():
    img = cv2.imread(str(RENDER), cv2.IMREAD_GRAYSCALE)
    layout = find_layout(img)
    rng = np.random.default_rng(0)
    bits = list(rng.integers(0, 2, 112))
    marked, marks = embed_code(img, layout, bits, shift_px=5)
    for m in marks:
        b = m.box
        # The word's dark core is found exactly at its new position.
        moved = marked[b.y0 : b.y1, b.x0 + m.shift_px : b.x1 + m.shift_px]
        assert np.array_equal(moved, img[b.y0 : b.y1, b.x0 : b.x1])
    _, gap_after = smallest_gaps(layout, marks)
    assert gap_after > 0  # words never touch
