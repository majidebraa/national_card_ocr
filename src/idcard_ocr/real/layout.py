"""Regions of the new smart card front, in canonical 1011x638 coordinates (x0, y0, x1, y1)."""

PHOTO = (55, 165, 355, 535)
TEXT_FIELDS = {
    "national_id": (460, 128, 840, 196),
    "first_name": (430, 194, 840, 262),
    "last_name": (430, 260, 840, 326),
    "birth_date": (460, 326, 840, 394),
    "father_name": (430, 394, 840, 460),
    "expiry_date": (460, 458, 840, 530),
}
DIGIT_FIELDS = ("national_id", "birth_date", "expiry_date")
