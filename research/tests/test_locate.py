import cv2
import numpy as np
import pytest

from locate import PageFinder, load_photo
from make_samples import make_exam_page, make_text_heavy
from render import render_page

DPI = 300


@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    """Two real-looking pages. (Made-up text that repeats a few words doesn't work: every
    spot has look-alikes, so the ratio test drops nearly all of them.)"""
    tmp = tmp_path_factory.mktemp("pages")
    make_exam_page(tmp / "exam.pdf")
    make_text_heavy(tmp / "report.pdf")
    return render_page(tmp / "exam.pdf", 1, DPI), render_page(tmp / "report.pdf", 1, DPI)


@pytest.fixture(scope="module")
def finder(pages):
    return PageFinder(pages[0], DPI)


def take_photo(page, corners, size=(1500, 2000)):
    """Fake photo: the page's 4 corners (TL, TR, BR, BL) land at `corners`. Returns (photo, H)."""
    h, w = page.shape
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
                                    np.float32(corners))
    photo = cv2.warpPerspective(page, H, size, flags=cv2.INTER_AREA, borderValue=90)
    return cv2.GaussianBlur(photo, (0, 0), 0.8), H


def position_error(loc, page_to_photo, page_points):
    """Largest distance (page px) between where points are and where locate puts them."""
    pts = np.float32(page_points).reshape(-1, 1, 2)
    back = cv2.perspectiveTransform(cv2.perspectiveTransform(pts, page_to_photo), loc.homography)
    return float(np.linalg.norm(back - pts, axis=2).max())


@pytest.mark.parametrize("name, corners", [
    ("flat", [(100, 100), (1400, 110), (1390, 1930), (110, 1940)]),
    ("tilted", [(350, 150), (1250, 250), (1400, 1800), (120, 1900)]),
    ("upside down", [(1390, 1930), (110, 1940), (100, 100), (1400, 110)]),
    ("sideways", [(1450, 300), (1440, 1400), (50, 1390), (60, 310)]),
])
def test_full_page_is_found_in_the_right_place(pages, finder, name, corners):
    photo, H = take_photo(pages[0], corners)
    loc = finder.locate(photo)
    assert loc.found, loc.reason
    assert loc.coverage > 0.98
    assert position_error(loc, H, [(400, 400), (2000, 400), (2000, 2000), (400, 2000)]) < 3


def test_partial_photo_covers_only_the_part_it_shows(pages, finder):
    # The top of the page fills the photo; the rest hangs below the frame.
    photo, H = take_photo(pages[0], [(0, 0), (1500, 0), (1500, 2122), (0, 2122)], size=(1500, 900))
    loc = finder.locate(photo)
    assert loc.found, loc.reason
    assert loc.coverage == pytest.approx(900 / 2122, abs=0.02)
    # 20 px in from the sides: the page edge sits exactly on the photo edge here.
    assert loc.visible[100, 20:-20].all() and not loc.visible[-100].any()


def test_homography_is_in_full_size_page_pixels(pages):
    # Same page given at 600 dpi: answers must come back in 600 dpi pixels.
    big = cv2.resize(pages[0], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    photo, H = take_photo(pages[0], [(100, 100), (1400, 110), (1390, 1930), (110, 1940)])
    loc = PageFinder(big, 600).locate(photo)
    x, y = 1000, 1000
    u, v = cv2.perspectiveTransform(np.float32([[[x, y]]]), H)[0, 0]
    got = cv2.perspectiveTransform(np.float32([[[u, v]]]), loc.homography)[0, 0]
    assert np.linalg.norm(got - [2 * x + 0.5, 2 * y + 0.5]) < 4


def test_a_different_document_is_not_found(pages, finder):
    photo, _ = take_photo(pages[1], [(100, 100), (1400, 110), (1390, 1930), (110, 1940)])
    loc = finder.locate(photo)
    assert not loc.found and loc.reason and loc.homography is None


def test_blank_photo_is_not_found(finder):
    loc = finder.locate(np.full((800, 600), 200, np.uint8))
    assert not loc.found and loc.reason


def test_noise_is_not_found(finder):
    noise = np.random.default_rng(0).integers(0, 256, (800, 600), dtype=np.uint8)
    assert not finder.locate(noise).found


def test_mirrored_page_is_not_found(pages, finder):
    photo, _ = take_photo(pages[0], [(100, 100), (1400, 110), (1390, 1930), (110, 1940)])
    assert not finder.locate(photo[:, ::-1].copy()).found


def test_unreadable_file_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        load_photo(tmp_path / "missing.jpeg")
