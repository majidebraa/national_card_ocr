# Real smart-card extraction (front side of the new card)

    pip install .
    idcard-ocr extract-card photo.jpg --photo-out portrait.jpg

Exit code 2 and `is_national_card: false` mean no card of the known design was found.
This is a design match, **not** an authenticity or liveness check.

## Measured (held-out test split, 401 photos, 2026-12)

| | detected cards (388) | all photos (401) |
|---|---|---|
| card detected | - | 96.8% |
| all six text fields exactly right | 97.7% | 94.5% |
| national id exactly right | 100% | 96.8% |

With review threshold 0.98 (chosen on the validation split): 2 wrong values among
2122 unflagged fields. CPU latency p50 0.26 s, p95 0.54 s per photo (40 photos).
No false accept on 40 unrelated images, 143 scenes with the card painted over and
80 rendered look-alike cards.

## Limits of these numbers

* The photos are of printed sample cards, not genuine national cards.
* Random split: test photos share backgrounds, devices and print run with training.
* About 94% of test names also occur in training; unseen names are a tiny sample.
* Only the front of the new card. The old card and card backs are not supported.
* Checksum failures are flagged for review, never auto-corrected.
* Zero-width non-joiners in names are not predicted.

## Retraining

`training/train_recognizer.py` (needs torch and onnx) on canonical card crops.
