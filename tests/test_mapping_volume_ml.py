import struct

import numpy as np
import pytest

from src.ml import dataset, train
from src.ml.predictor import MLClassifier
from src.mouse_control.filters import OneEuro
from src.mouse_control.mapping import MARGIN, Calibrator, ScreenMapper
from src.system_control.volume import Volume
from tests import poses

REGION = [0.2, 0.2, 0.8, 0.7]


def test_mapping_and_clamp():
    m = ScreenMapper((1920, 1080), REGION)
    assert m.to_screen(0.5, 0.45) == pytest.approx((959.5, 539.5), abs=1)
    assert m.to_screen(0.0, 0.0) == (MARGIN, MARGIN)
    assert m.to_screen(1.0, 1.0) == (1919 - MARGIN, 1079 - MARGIN)


def test_calibration_persists_and_rejects_bad(tmp_path):
    path = tmp_path / "cal.yaml"
    m = ScreenMapper((1000, 1000), REGION, calibration_file=path)
    assert not m.calibrate([[0.5, 0.5]] * 4)
    assert m.calibrate([[0.3, 0.3], [0.7, 0.32], [0.72, 0.6], [0.28, 0.62]])
    again = ScreenMapper((1000, 1000), REGION, calibration_file=path)
    assert again.calibrated
    assert again.to_screen(0.7, 0.32) == pytest.approx((999 - MARGIN, MARGIN), abs=1)


def test_calibrator_needs_a_still_hand():
    cal, t = Calibrator(), 0.0
    for point in ([0.3, 0.3], [0.7, 0.3], [0.7, 0.6], [0.3, 0.6]):
        end = t + 2.5
        while t < end:
            cal.update(point, t)
            t += 0.05
    assert cal.done


def test_filter_reduces_jitter():
    f = OneEuro(1.0, 0.0)
    noise = np.random.default_rng(0).normal(500, 5, 200)
    out = [f(v, i / 30) for i, v in enumerate(noise)]
    assert np.std(out[30:]) < np.std(noise[30:]) / 2


def test_volume_parsing_and_commands(monkeypatch):
    calls = []

    def fake(self, *args):
        calls.append(args)
        return "Volume: 0.45 [MUTED]\n"

    monkeypatch.setattr(Volume, "_run", fake)
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/wpctl")
    v = Volume(5, 100)
    assert (v.level, v.muted) == (0.45, True)
    v.change(-1)
    assert ("set-volume", "-l", "1.0", "@DEFAULT_AUDIO_SINK@", "5%-") in calls


def test_uinput_struct_sizes():
    assert struct.calcsize("H2x6i") == 28
    assert struct.calcsize("4H80sI") == 92


def test_training_round_trip(tmp_path):
    rng = np.random.default_rng(1)
    worlds = {"point": poses.hand(("index",)), "fist": poses.hand(())}
    for label, world in worlds.items():
        for rec in range(3):
            rows = [[label, f"{label}{rec}", "Right",
                     *(world + rng.normal(0, 0.02, world.shape)).ravel()] for _ in range(15)]
            dataset.append(tmp_path / f"{label}{rec}.csv", rows)
    report = train.train(tmp_path, tmp_path / "m.joblib", tmp_path / "out")
    assert "point" in report and (tmp_path / "out" / "confusion_matrix.png").exists()
    clf = MLClassifier(tmp_path / "m.joblib", 0.6)
    assert clf.predict(worlds["fist"], "Right")[0].value == "fist"


def test_training_refuses_single_recording(tmp_path):
    for label in ("point", "fist"):
        dataset.append(tmp_path / f"{label}.csv",
                       [[label, label, "Right", *poses.hand(()).ravel() + len(label)]])
    with pytest.raises(ValueError, match="separate recordings"):
        train.train(tmp_path, tmp_path / "m.joblib", tmp_path / "out")
