"""Camera -> screen mapping: a rectangle by default, a homography once calibrated."""
from pathlib import Path

import cv2
import numpy as np
import yaml

CORNER_NAMES = ["TOP-LEFT", "TOP-RIGHT", "BOTTOM-RIGHT", "BOTTOM-LEFT"]
UNIT = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
MARGIN = 3  # keep our own motion out of the failsafe corners


def rect_corners(region):
    x0, y0, x1, y1 = region
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def valid_corners(corners):
    quad = np.float32(corners)
    return bool(cv2.isContourConvex(quad) and cv2.contourArea(quad, oriented=True) > 0.03)


class ScreenMapper:
    def __init__(self, screen, region, sensitivity=1.0, calibration_file=None):
        self.screen, self.region, self.sensitivity = screen, list(region), sensitivity
        self.file = Path(calibration_file) if calibration_file else None
        self.calibrated = False
        self._set(rect_corners(region))
        if self.file and self.file.exists():
            data = yaml.safe_load(self.file.read_text()) or {}
            corners = data.get("corners")
            if corners and len(corners) == 4 and valid_corners(corners):
                self._set(corners)
                self.calibrated = True

    def _set(self, corners):
        self.corners = [list(map(float, c)) for c in corners]
        self._h = cv2.getPerspectiveTransform(np.float32(self.corners), UNIT)

    def calibrate(self, corners):
        if not valid_corners(corners):
            return False
        self._set(corners)
        self.calibrated = True
        if self.file:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            self.file.write_text(yaml.safe_dump({"corners": self.corners}))
        return True

    def reset(self):
        if self.file:
            self.file.unlink(missing_ok=True)
        self.calibrated = False
        self._set(rect_corners(self.region))

    def to_screen(self, x, y):
        """Normalised camera point -> screen pixels."""
        u, v = cv2.perspectiveTransform(np.float32([[[x, y]]]), self._h)[0, 0]
        out = []
        for value, size in zip((u, v), self.screen):
            value = 0.5 + (float(value) - 0.5) * self.sensitivity
            out.append(min(max(value * (size - 1), MARGIN), size - 1 - MARGIN))
        return out[0], out[1]


class Calibrator:
    """Point at each corner of your comfortable area and hold still."""
    HOLD, STILL, SETTLE = 1.2, 0.02, 0.8

    def __init__(self):
        self.points = []
        self.progress = 0.0
        self._anchor = self._since = None
        self._wait_until = 0.0

    @property
    def done(self):
        return len(self.points) == 4

    @property
    def target(self):
        return CORNER_NAMES[min(len(self.points), 3)]

    def update(self, tip, now):
        if self.done or tip is None or now < self._wait_until:
            self._anchor, self.progress = None, 0.0
            return
        tip = np.asarray(tip, dtype=float)
        if self._anchor is None or np.linalg.norm(tip - self._anchor) > self.STILL:
            self._anchor, self._since = tip, now
        self.progress = min(1.0, (now - self._since) / self.HOLD)
        if self.progress >= 1.0:
            self.points.append(self._anchor.tolist())
            self._anchor, self.progress = None, 0.0
            self._wait_until = now + self.SETTLE
