"""Decide whether a photo contains a known card design and warp it to canonical size.

Matching uses only the static artwork (title, emblem, captions); variable regions are
masked out. A positive answer means "this looks like the card design", it is NOT an
authenticity check.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

SIZE = (1011, 638)
MAX_SIDE = 1600
RETRY_MAX_SIDE = 2800
MIN_MATCHES = 12
MIN_INLIERS = 20
MIN_SIMILARITY = 0.25
VARIABLE_REGIONS = ((30, 150, 385, 550), (430, 120, 842, 540))
TEMPLATE_DIR = Path(__file__).parent


@dataclass(frozen=True)
class Registration:
    card: np.ndarray
    design: str
    inliers: int
    quad: np.ndarray  # card corners in the input image, TL TR BR BL
    similarity: float


@lru_cache(maxsize=4)
def _template(design: str):
    img = cv2.imread(str(TEMPLATE_DIR / f"{design}_template.png"), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"missing template for {design}")
    mask = np.full(img.shape, 255, np.uint8)
    for x0, y0, x1, y1 in VARIABLE_REGIONS:
        mask[y0 - 8 : y1 + 8, x0 - 8 : x1 + 8] = 0
    return cv2.SIFT_create(6000).detectAndCompute(img, mask)


def _plausible(quad: np.ndarray, image_area: float) -> bool:
    q = quad.astype(np.float32)
    if not cv2.isContourConvex(q):
        return False
    # oriented area must be positive (no mirroring) and not tiny
    area = cv2.contourArea(q, oriented=True)
    if area <= 0.03 * image_area:
        return False
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    return 1.0 < w / max(h, 1.0) < 2.6


def _similarity(card: np.ndarray, design: str) -> float:
    """Gradient correlation between the warped card and the template on static artwork."""
    tmpl = cv2.imread(str(TEMPLATE_DIR / f"{design}_template.png"), cv2.IMREAD_GRAYSCALE)
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    mask = np.ones(tmpl.shape, bool)
    for x0, y0, x1, y1 in VARIABLE_REGIONS:
        mask[y0:y1, x0:x1] = False

    def grad(img: np.ndarray) -> np.ndarray:
        img = cv2.GaussianBlur(img, (0, 0), 2.0).astype(np.float32)
        return cv2.magnitude(cv2.Sobel(img, cv2.CV_32F, 1, 0), cv2.Sobel(img, cv2.CV_32F, 0, 1))[mask]

    a, b = grad(gray), grad(tmpl)
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))


def _match(
    gray: np.ndarray, design: str, ratio: float, min_inliers: int, contrast: float = 0.02
):
    """Homography from ``gray`` to canonical card coordinates, with its inlier count."""
    keys, desc = cv2.SIFT_create(8000, contrastThreshold=contrast).detectAndCompute(gray, None)
    if desc is None or len(keys) < MIN_MATCHES:
        return None
    t_keys, t_desc = _template(design)
    good = [
        p[0]
        for p in cv2.BFMatcher().knnMatch(desc, t_desc, k=2)
        if len(p) == 2 and p[0].distance < ratio * p[1].distance
    ]
    if len(good) < MIN_MATCHES:
        return None
    src = np.float32([keys[m.queryIdx].pt for m in good])
    dst = np.float32([t_keys[m.trainIdx].pt for m in good])
    cv2.setRNGSeed(0)
    homography, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 4.0, maxIters=20000)
    if homography is None or int(mask.sum()) < min_inliers:
        return None
    return homography, int(mask.sum())


def register(image: np.ndarray, designs: tuple[str, ...] = ("new_front",)) -> Registration | None:
    """Like :func:`_register`, retrying at a higher resolution for small or tilted cards."""
    found = _register(image, designs, MAX_SIDE)
    if found is None and max(image.shape[:2]) > MAX_SIDE:
        found = _register(image, designs, RETRY_MAX_SIDE)
    return found


def _register(
    image: np.ndarray, designs: tuple[str, ...], max_side: int
) -> Registration | None:
    """Return the best registration over ``designs``, or ``None`` if no card is found.

    A first coarse match locates the card; the card region is then re-sampled from the
    input and matched again, which recovers small or strongly tilted cards. A result is
    accepted only if enough features agree and the static artwork also looks alike.
    """
    scale = min(1.0, max_side / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    w, h = SIZE
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    best: Registration | None = None
    for design in designs:
        # fast path: one direct match is enough for most photos
        coarse = _match(gray, design, 0.75, MIN_INLIERS, contrast=0.04)
        rounds = 0
        if coarse is None:
            coarse = _match(gray, design, 0.8, 8)
            rounds = 2
        if coarse is None:
            continue
        homography, inliers = coarse
        for _ in range(rounds):
            # warp the card with a margin and match again on the rectified view
            pad = np.array([[1, 0, 60], [0, 1, 60], [0, 0, 1]], dtype=np.float64)
            view = cv2.warpPerspective(gray, pad @ homography, (w + 120, h + 120))
            fine = _match(view, design, 0.8, 8)
            if fine is None or fine[1] < inliers:
                break
            homography, inliers = fine[0] @ pad @ homography, fine[1]
        if inliers < MIN_INLIERS or (best and inliers <= best.inliers):
            continue
        if abs(np.linalg.det(homography)) < 1e-9:
            continue
        quad = cv2.perspectiveTransform(corners, np.linalg.inv(homography)).reshape(4, 2)
        if not _plausible(quad, small.shape[0] * small.shape[1]):
            continue
        card = cv2.warpPerspective(small, homography, SIZE, flags=cv2.INTER_CUBIC)
        similarity = _similarity(card, design)
        if similarity < MIN_SIMILARITY:
            continue
        best = Registration(card, design, inliers, quad / scale, similarity)
    return best
