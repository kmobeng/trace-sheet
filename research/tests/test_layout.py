import numpy as np

from layout import Box, binarize, find_layout, find_lines, find_words, merge_close, runs

WHITE, BLACK = 255, 0


def page(h=1000, w=800):
    return np.full((h, w), WHITE, dtype=np.uint8)


def test_runs_finds_true_stretches():
    mask = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1], dtype=bool)
    assert runs(mask) == [(1, 3), (5, 6), (7, 10)]


def test_merge_close_joins_only_small_gaps():
    assert merge_close([(0, 10), (12, 20), (40, 50)], min_gap=5) == [(0, 20), (40, 50)]


def test_binarize_marks_dark_pixels_as_ink():
    img = page(10, 10)
    img[2:4, 2:4] = BLACK
    ink = binarize(img)
    assert ink.sum() == 4 and ink[2, 2] == 1 and ink[0, 0] == 0


def test_blank_page_has_no_lines():
    assert find_lines(page()) == []


def test_finds_each_bar_as_a_line_with_exact_box():
    img = page()
    img[100:140, 50:700] = BLACK
    img[200:240, 80:500] = BLACK  # indented, shorter line
    img[300:340, 50:750] = BLACK
    assert find_lines(img) == [
        Box(50, 100, 700, 140),
        Box(80, 200, 500, 240),
        Box(50, 300, 750, 340),
    ]


def test_small_gap_inside_a_line_is_merged():
    img = page()
    img[100:106, 60:66] = BLACK  # "dot of an i", 3 px above the line
    img[109:140, 50:700] = BLACK
    assert find_lines(img) == [Box(50, 100, 700, 140)]


def test_tiny_speck_is_dropped():
    img = page()
    img[50:53, 400:403] = BLACK  # 3 px speck, well away from any line
    img[100:140, 50:700] = BLACK
    assert find_lines(img) == [Box(50, 100, 700, 140)]


# --- words ------------------------------------------------------------------


def draw_word(img, x, y0, y1, letters, letter_w=20, letter_gap=4):
    """Draw a fake word as `letters` black blocks with small gaps. Returns the end x."""
    for _ in range(letters):
        img[y0:y1, x : x + letter_w] = BLACK
        x += letter_w + letter_gap
    return x - letter_gap


def test_letters_stay_together_and_words_split():
    img = page()
    line = Box(50, 100, 500, 140)
    end1 = draw_word(img, 50, 100, 140, letters=3)  # 50..118
    end2 = draw_word(img, end1 + 30, 100, 140, letters=2)  # 30 px word gap
    end3 = draw_word(img, end2 + 30, 110, 140, letters=4)  # shorter word (no tall letters)
    words = find_words(img, line, min_word_gap=15)
    assert words == [
        Box(50, 100, end1, 140),
        Box(end1 + 30, 100, end2, 140),
        Box(end2 + 30, 110, end3, 140),  # box trimmed to the word's own ink
    ]


def test_gap_just_below_threshold_is_inside_a_word():
    img = page()
    line = Box(50, 100, 200, 140)
    img[100:140, 50:80] = BLACK
    img[100:140, 94:120] = BLACK  # 14 px gap, threshold 15
    assert find_words(img, line, min_word_gap=15) == [Box(50, 100, 120, 140)]


def test_gap_at_threshold_splits_words():
    img = page()
    line = Box(50, 100, 200, 140)
    img[100:140, 50:80] = BLACK
    img[100:140, 95:120] = BLACK  # 15 px gap, threshold 15
    assert find_words(img, line, min_word_gap=15) == [Box(50, 100, 80, 140), Box(95, 100, 120, 140)]


def test_single_word_line():
    img = page()
    line = Box(50, 100, 200, 140)
    draw_word(img, 50, 100, 140, letters=5)
    assert len(find_words(img, line, min_word_gap=15)) == 1


def test_find_layout_groups_words_by_line():
    img = page()
    # Two lines, 40 px tall, so the threshold is 0.2 * 40 = 8 px.
    end = draw_word(img, 50, 100, 140, letters=3, letter_gap=3)
    draw_word(img, end + 20, 100, 140, letters=3, letter_gap=3)
    draw_word(img, 50, 200, 240, letters=6, letter_gap=3)
    layout = find_layout(img)
    assert [len(line.words) for line in layout] == [2, 1]


def test_find_layout_on_blank_page():
    assert find_layout(page()) == []
