import cv2
import numpy as np
import pytest

from idcard_ocr.real import extract as ex
from idcard_ocr.real.recognizer import HEIGHT, MODEL_PATH, WIDTH, prepare
from idcard_ocr.real.register import SIZE, TEMPLATE_DIR, register


def _scene(angle: float = 12.0):
    card = cv2.imread(str(TEMPLATE_DIR / "new_front_template.png"))
    w, h = SIZE
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 0.9)
    dst = np.float32(cv2.transform(src[None], rot)[0] + [300, 350])
    matrix = cv2.getPerspectiveTransform(src, dst)
    background = np.full((1400, 1600, 3), 90, np.uint8)
    cv2.warpPerspective(card, matrix, (1600, 1400), background, borderMode=cv2.BORDER_TRANSPARENT)
    return background, dst


@pytest.mark.parametrize("angle", [0, 12, 95, 180])
def test_card_is_found_at_any_rotation(angle):
    image, corners = _scene(angle)
    found = register(image)
    assert found is not None
    assert np.abs(found.quad - corners).max() < 6


def test_noise_is_not_a_card():
    noise = np.random.default_rng(0).integers(0, 255, (900, 1200, 3), np.uint8)
    assert register(noise) is None
    assert not ex.Extractor(recognizer=object()).extract(noise).is_national_card


def test_prepare_shape():
    out = prepare(np.full((68, 380, 3), 200, np.uint8))
    assert out.shape == (HEIGHT, WIDTH)


def test_format_checks_do_not_repair():
    assert ex._issues("national_id", "1234567890") == ("checksum_failed",)
    assert ex._issues("national_id", "123") == ("wrong_length",)
    assert ex._issues("birth_date", "1378/13/01") == ("invalid_date",)
    assert ex._issues("birth_date", "1378/06/12") == ()


@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="recognizer model not present")
def test_extractor_returns_all_fields_and_portrait():
    image, _ = _scene()
    result = ex.Extractor().extract(image)
    assert result.is_national_card
    assert set(result.fields) >= {"national_id", "first_name", "expiry_date"}
    assert result.photo is not None
