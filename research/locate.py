"""Find which part of the original page a photo shows (task 2.2).

Method: feature matching.
  1. SIFT finds distinctive spots (letter corners etc.) in the photo and the page.
  2. Each photo spot is paired with the most similar page spot. Lowe's ratio test drops
     pairs whose second-best candidate is almost as good (common: every "e" looks alike).
  3. RANSAC finds the one perspective transform (homography) most pairs agree on, and
     ignores the rest. Pairs that agree are called inliers.
  4. Too few inliers, or an impossible transform: "page not found". Never guess.

Usage:
    finder = PageFinder(cv2.imread("original/page_1.png", 0), dpi=600)
    loc = finder.locate(load_photo("photo.jpeg"))
    if loc.found: loc.homography    # photo pixels -> original page pixels

Command line (from the repo root):
    python research/locate.py data/photos --original data/copies/printed_exam_page/original/page_1.png
    -> data/debug/locate/<folder>/<photo>.jpg   (photo | original with the seen area outlined)
"""

import argparse
from pathlib import Path
from typing import NamedTuple, Optional

import cv2
import numpy as np

DEBUG_DIR = Path(__file__).resolve().parent.parent / "data" / "debug" / "locate"
PHOTO_TYPES = {".jpg", ".jpeg", ".png"}
WORK_DPI = 300  # the page is searched at this size: plenty of detail, 4x fewer pixels
MAX_FEATURES = 12000
RATIO = 0.75  # Lowe's ratio test
RANSAC_PX = 6  # how far (px at WORK_DPI) a pair may be off and still agree
MIN_INLIERS = 30  # fewer agreeing pairs than this: page not found


class Location(NamedTuple):
    found: bool
    reason: str  # why not found ("" if found)
    inliers: int  # pairs that agree on one position
    matches: int  # pairs before RANSAC
    homography: Optional[np.ndarray]  # 3x3, photo px -> original page px
    visible: Optional[np.ndarray]  # bool mask of the page at WORK_DPI: area in the photo

    @property
    def coverage(self):
        """Share of the page that the photo shows, 0.0 to 1.0."""
        return 0.0 if self.visible is None else float(self.visible.mean())


def load_photo(path):
    """Read a photo as grayscale, turned upright using its EXIF orientation."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"could not read {path}")
    return img


def visible_mask(page_to_photo, page_shape, photo_shape, inside_point):
    """Which page pixels land inside the photo.

    inside_point: a page point known to be in the photo. With a steep tilt, points
    behind the camera can also project into the frame; they get the opposite sign of
    w to inside_point, and are left out.
    """
    h, w = page_shape
    x, y = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    a = page_to_photo
    px = a[0, 0] * x + a[0, 1] * y + a[0, 2]
    py = a[1, 0] * x + a[1, 1] * y + a[1, 2]
    pw = a[2, 0] * x + a[2, 1] * y + a[2, 2]
    sign = np.sign(a[2, 0] * inside_point[0] + a[2, 1] * inside_point[1] + a[2, 2])
    ok = pw * sign > 1e-9
    pw = np.where(ok, pw, 1.0)
    u, v = px / pw, py / pw
    return ok & (u >= 0) & (v >= 0) & (u <= photo_shape[1] - 1) & (v <= photo_shape[0] - 1)


class PageFinder:
    """Holds one original page's features, so many photos can be checked against it."""

    def __init__(self, page_img, dpi=600):
        scale = WORK_DPI / dpi
        self.page = cv2.resize(page_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        # Small page px -> full-size page px, allowing for pixel centres.
        s, t = 1 / scale, (1 / scale - 1) / 2
        self.to_full = np.array([[s, 0, t], [0, s, t], [0, 0, 1]])
        self.sift = cv2.SIFT_create(MAX_FEATURES)
        self.points, self.features = self.sift.detectAndCompute(self.page, None)

    def locate(self, photo):
        def not_found(reason, inliers=0, matches=0):
            return Location(False, reason, inliers, matches, None, None)

        points, features = self.sift.detectAndCompute(photo, None)
        if self.features is None or features is None or min(len(points), len(self.points)) < 2:
            return not_found("no recognisable detail")
        pairs = cv2.BFMatcher().knnMatch(features, self.features, k=2)
        good = [a for a, b in pairs if a.distance < RATIO * b.distance]
        if len(good) < 4:  # a homography needs at least 4 pairs
            return not_found("too few matching points", matches=len(good))

        src = np.float32([points[m.queryIdx].pt for m in good])
        dst = np.float32([self.points[m.trainIdx].pt for m in good])
        cv2.setRNGSeed(0)  # RANSAC is random: same photo, same answer
        H, agree = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_PX, maxIters=10000,
                                      confidence=0.999)
        if H is None:
            return not_found("matching points don't agree", matches=len(good))
        agree = agree.ravel().astype(bool)
        # Count places, not pairs: many photo spots paired with one page spot is one clue.
        inliers = len(np.unique(dst[agree].round(), axis=0))
        if inliers < MIN_INLIERS:
            return not_found(f"only {inliers} matching points agree (need {MIN_INLIERS})",
                             inliers, len(good))
        if abs(np.linalg.det(H)) < 1e-12 or not self._same_way_round(H, src[agree]):
            return not_found("impossible page position", inliers, len(good))

        visible = visible_mask(np.linalg.inv(H), self.page.shape, photo.shape,
                               np.median(dst[agree], axis=0))
        return Location(True, "", inliers, len(good), self.to_full @ H, visible)

    @staticmethod
    def _same_way_round(H, pts):
        """A real photo can turn or tilt the page, but never mirror it."""
        w = H[2, 0] * pts[:, 0] + H[2, 1] * pts[:, 1] + H[2, 2]
        return bool((np.linalg.det(H) / w**3 > 0).all())


def debug_image(photo, finder, loc, height=1100):
    """Photo on the left; original on the right, with the part the photo shows outlined."""
    page = cv2.cvtColor(finder.page, cv2.COLOR_GRAY2BGR)
    if loc.found:
        page[~loc.visible] = (page[~loc.visible] * 0.45).astype(np.uint8)
        edges, _ = cv2.findContours(loc.visible.astype(np.uint8), cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(page, edges, -1, (0, 170, 0), 14)
    sides = [cv2.resize(i, (round(i.shape[1] * height / i.shape[0]), height),
                        interpolation=cv2.INTER_AREA)
             for i in (cv2.cvtColor(photo, cv2.COLOR_GRAY2BGR), page)]
    out = cv2.copyMakeBorder(np.hstack(sides), 40, 0, 0, 0, cv2.BORDER_CONSTANT,
                             value=(255, 255, 255))
    text = (f"FOUND: {loc.inliers} points agree, {loc.coverage:.0%} of page" if loc.found
            else f"PAGE NOT FOUND: {loc.reason}")
    cv2.putText(out, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 130, 0) if loc.found else (0, 0, 220), 2)
    return out


def main():
    parser = argparse.ArgumentParser(description="Find which part of a page each photo shows.")
    parser.add_argument("photos", type=Path, help="a photo, or a folder of photos")
    parser.add_argument("--original", type=Path, required=True, help="original page PNG")
    parser.add_argument("--dpi", type=int, default=600, help="dpi of the original PNG")
    args = parser.parse_args()

    page = cv2.imread(str(args.original), cv2.IMREAD_GRAYSCALE)
    if page is None:
        raise SystemExit(f"could not read {args.original}")
    finder = PageFinder(page, args.dpi)
    photos = [args.photos] if args.photos.is_file() else sorted(
        p for p in args.photos.rglob("*") if p.suffix.lower() in PHOTO_TYPES)
    if not photos:
        raise SystemExit(f"no photos in {args.photos}")

    found = 0
    for path in photos:
        photo = load_photo(path)
        loc = finder.locate(photo)
        found += loc.found
        out = DEBUG_DIR / path.parent.name / f"{path.stem}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), debug_image(photo, finder, loc))
        result = f"found, {loc.coverage:4.0%} of page" if loc.found else f"NOT FOUND: {loc.reason}"
        print(f"{path.name:<50} {loc.inliers:>4} of {loc.matches:>4} points agree  {result}")
    print(f"\n{found} of {len(photos)} found. Debug images in {DEBUG_DIR}")


if __name__ == "__main__":
    main()
