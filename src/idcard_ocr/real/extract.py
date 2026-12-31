"""Photo of a smart national card (front) -> verified card, portrait and text fields."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from idcard_ocr.real.layout import PHOTO
from idcard_ocr.real.recognizer import Recognizer
from idcard_ocr.real.register import register
from idcard_ocr.validation.dates import parse_jalali
from idcard_ocr.validation.national_id import is_valid_national_id

REVIEW_CONFIDENCE = 0.98
MIN_SHARPNESS = 40.0


@dataclass(frozen=True)
class Field:
    value: str
    confidence: float
    needs_review: bool
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class Extraction:
    is_national_card: bool
    design: str | None = None
    inliers: int = 0
    similarity: float = 0.0
    quad: list[list[float]] = field(default_factory=list)
    fields: dict[str, Field] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    photo: np.ndarray | None = None


def _issues(name: str, value: str) -> tuple[str, ...]:
    """Format checks only. Values are reported, never silently "repaired"."""
    if not value:
        return ("empty",)
    if name == "national_id":
        if len(value) != 10 or not value.isdigit():
            return ("wrong_length",)
        return () if is_valid_national_id(value) else ("checksum_failed",)
    if name in ("birth_date", "expiry_date"):
        return () if parse_jalali(value).valid else ("invalid_date",)
    return ()


class Extractor:
    def __init__(
        self, recognizer: Recognizer | None = None, *, review_confidence: float = REVIEW_CONFIDENCE
    ) -> None:
        self.recognizer = recognizer or Recognizer()
        self.review_confidence = review_confidence

    def extract(self, image: np.ndarray) -> Extraction:
        """``image`` is a BGR array with EXIF orientation already applied."""
        found = register(image)
        if found is None:
            return Extraction(is_national_card=False)
        warnings = []
        gray = cv2.cvtColor(found.card, cv2.COLOR_BGR2GRAY)
        if cv2.Laplacian(gray, cv2.CV_64F).var() < MIN_SHARPNESS:
            warnings.append("blurry")
        height, width = image.shape[:2]
        if (found.quad < -2).any() or (found.quad > [width + 2, height + 2]).any():
            warnings.append("card_partly_out_of_frame")
        fields = {}
        for name, reading in self.recognizer.read_card(found.card).items():
            issues = _issues(name, reading.text)
            fields[name] = Field(
                reading.text,
                round(reading.confidence, 4),
                reading.confidence < self.review_confidence or bool(issues),
                issues,
            )
        x0, y0, x1, y1 = PHOTO
        return Extraction(
            True,
            found.design,
            found.inliers,
            round(found.similarity, 3),
            found.quad.round(1).tolist(),
            fields,
            tuple(warnings),
            found.card[y0:y1, x0:x1].copy(),
        )
