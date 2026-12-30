import numpy as np
import pytest

from src.config import load_config
from src.gesture_recognition import features, rules
from src.gesture_recognition.gestures import Gesture
from src.gesture_recognition.stabilizer import Stabilizer
from src.ml import dataset
from tests import poses

CFG = load_config().gestures
ALL = ("index", "middle", "ring", "pinky")


def classify(world):
    return rules.classify(features.extract(world), CFG)[0]


@pytest.mark.parametrize("world,expected", [
    (poses.hand(("index",)), Gesture.POINT),
    (poses.hand(("index", "middle")), Gesture.SCROLL),
    (poses.hand(ALL, "out"), Gesture.OPEN_PALM),
    (poses.hand(()), Gesture.FIST),
    (poses.thumbs(True), Gesture.THUMB_UP),
    (poses.thumbs(False), Gesture.THUMB_DOWN),
    (poses.pinch(), Gesture.PINCH),
    (poses.right_pinch(), Gesture.RIGHT_PINCH),
])
def test_each_pose(world, expected):
    assert classify(world) == expected


def test_scale_and_position_do_not_matter():
    assert classify(poses.pinch() * 0.07 + [3, -2, 1]) == Gesture.PINCH


def test_thumb_resting_on_curled_middle_is_not_right_click():
    world = poses.hand(("index",))
    world[4] = world[12]
    assert classify(world) == Gesture.POINT


def test_pinch_hysteresis():
    world = poses.pinch()
    size = features.palm_size(world)
    world[4] = world[8] + [0, 0.35 * size, 0]  # between pinch_on and pinch_off
    f = features.extract(world)
    assert rules.pinch(f, CFG) == 0
    assert rules.pinch(f, CFG, active=True) > 0


def test_stabilizer_ignores_flicker():
    s = Stabilizer({"point": 0.05, "fist": 0.3}, 0.15)
    assert s.update(Gesture.POINT, 0.0) == Gesture.NONE
    assert s.update(Gesture.POINT, 0.06) == Gesture.POINT
    assert s.update(Gesture.FIST, 0.1) == Gesture.POINT
    assert s.update(Gesture.POINT, 0.2) == Gesture.POINT


def test_left_hand_is_mirrored_for_ml():
    right = poses.hand(("index",), "out")
    left = right * [-1, 1, 1]
    np.testing.assert_allclose(dataset.vector(right, "Right"), dataset.vector(left, "Left"))
