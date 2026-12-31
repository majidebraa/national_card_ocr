"""Text-line recognizer (CRNN + CTC) for the fields of the smart card front.

Inference uses ONNX Runtime only; training lives in ``training/train_recognizer.py``.
The network reads left to right, so right-to-left names are learned and decoded in
visual order (reversed), while digit fields are kept as they are.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from idcard_ocr.real.layout import DIGIT_FIELDS, TEXT_FIELDS

HEIGHT, WIDTH = 40, 256
MODEL_PATH = Path(__file__).parent / "recognizer.onnx"


def prepare(crop: np.ndarray) -> np.ndarray:
    """Grayscale, resize to the network height, contrast-normalise and pad."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    width = min(WIDTH, max(8, round(gray.shape[1] * HEIGHT / gray.shape[0])))
    img = cv2.resize(gray, (width, HEIGHT), interpolation=cv2.INTER_AREA).astype(np.float32)
    background = float(np.median(img))
    img = (img - background) / max(float(img.std()), 12.0)
    out = np.zeros((HEIGHT, WIDTH), np.float32)
    out[:, :width] = img
    return out


@dataclass(frozen=True)
class Reading:
    text: str
    confidence: float  # lowest per-character probability


class Recognizer:
    def __init__(self, model_path: Path = MODEL_PATH, *, threads: int = 1) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )
        meta = self.session.get_modelmeta().custom_metadata_map
        self.charset: str = json.loads(meta["charset"])

    def _decode(self, probs: np.ndarray) -> Reading:
        chars: list[str] = []
        scores: list[float] = []
        previous = 0
        for step in probs:
            k = int(step.argmax())
            if k and k != previous:
                chars.append(self.charset[k - 1])
                scores.append(float(step[k]))
            elif k:
                scores[-1] = max(scores[-1], float(step[k]))
            previous = k
        return Reading("".join(chars), min(scores, default=0.0))

    def read_card(self, card: np.ndarray) -> dict[str, Reading]:
        """Read every text field of a canonical 1011x638 card image."""
        names = list(TEXT_FIELDS)
        batch = np.stack(
            [prepare(card[y0:y1, x0:x1]) for x0, y0, x1, y1 in TEXT_FIELDS.values()]
        )[:, None]
        probs = self.session.run(None, {"image": batch})[0]
        out: dict[str, Reading] = {}
        for name, p in zip(names, probs):
            r = self._decode(p)
            if name not in DIGIT_FIELDS:
                r = Reading(r.text[::-1].strip(), r.confidence)
            out[name] = r
        return out
