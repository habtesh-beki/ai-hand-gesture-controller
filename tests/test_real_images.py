"""Real MediaPipe model on Google's sample photos (scripts/get_test_images.sh)."""
import cv2
import pytest

from src.config import ROOT, load_config, resolve
from src.gesture_recognition import features, rules
from src.hand_tracking.tracker import HandTracker

CFG = load_config()
IMAGES = ROOT / "tests" / "fixtures"
MODEL = resolve(CFG.tracking.model_path)


@pytest.mark.parametrize("name,expected", [
    ("pointing_up.jpg", "point"), ("pointing_up_rotated.jpg", "point"),
    ("victory.jpg", "scroll"), ("fist.jpg", "fist"),
    ("thumb_up.jpg", "thumb_up"), ("right_hands.jpg", "open_palm"),
])
def test_photo(name, expected):
    if not (IMAGES / name).exists() or not MODEL.exists():
        pytest.skip("run scripts/setup.sh and scripts/get_test_images.sh")
    tracker = HandTracker(MODEL, 4)
    try:
        hands = tracker.detect(cv2.imread(str(IMAGES / name)), 0.0)
    finally:
        tracker.close()
    assert hands
    for hand in hands:
        got, _ = rules.classify(features.extract(hand.world), CFG.gestures)
        assert got.value == expected
