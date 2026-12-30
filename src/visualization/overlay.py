"""OpenCV heads-up display. Colours are BGR."""
import math

import cv2
import numpy as np

from ..gesture_recognition.gestures import LABELS, Gesture
from ..hand_tracking.tracker import CONNECTIONS
from ..mouse_control.mapping import CORNER_NAMES

WHITE, GREY, DARK = (245, 245, 245), (150, 150, 150), (18, 14, 12)
CYAN, GREEN, AMBER, RED, PINK = (255, 220, 40), (90, 230, 90), (40, 180, 255), (70, 70, 255), (210, 80, 255)
FONT = cv2.FONT_HERSHEY_DUPLEX

COLORS = {Gesture.NONE: GREY, Gesture.POINT: CYAN, Gesture.PINCH: GREEN,
          Gesture.RIGHT_PINCH: PINK, Gesture.SCROLL: AMBER, Gesture.OPEN_PALM: WHITE,
          Gesture.FIST: RED, Gesture.THUMB_UP: GREEN, Gesture.THUMB_DOWN: AMBER}

GUIDE = [(Gesture.POINT, "index finger", "move"), (Gesture.PINCH, "thumb+index", "click"),
         (Gesture.RIGHT_PINCH, "thumb+middle", "right click"),
         (Gesture.SCROLL, "index+middle", "scroll"), (Gesture.FIST, "closed hand", "drag"),
         (Gesture.THUMB_UP, "thumb up", "volume +"),
         (Gesture.THUMB_DOWN, "thumb down", "volume -"),
         (Gesture.OPEN_PALM, "open (hold)", "pause/resume")]


def text(img, value, pos, scale=0.6, color=WHITE, thick=1):
    # Offset shadow, not a thicker outline: OpenCV 5 widens glyphs with thickness.
    cv2.putText(img, value, (pos[0] + 2, pos[1] + 2), FONT, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, value, pos, FONT, scale, color, thick, cv2.LINE_AA)


def panel(img, x0, y0, x1, y1, alpha=0.6):
    x0, y0 = max(x0, 0), max(y0, 0)
    roi = img[y0:y1, x0:x1]
    if roi.size:
        img[y0:y1, x0:x1] = cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, DARK), alpha, 0)


def _px(img, point):
    h, w = img.shape[:2]
    return int(point[0] * w), int(point[1] * h)


def draw_hand(img, hand, active, color=CYAN):
    color = color if active else GREY
    pts = [_px(img, p) for p in hand.image]
    if active:  # glow
        layer = img.copy()
        for a, b in CONNECTIONS:
            cv2.line(layer, pts[a], pts[b], color, 12, cv2.LINE_AA)
        cv2.addWeighted(layer, 0.3, img, 0.7, 0, dst=img)
    for a, b in CONNECTIONS:
        cv2.line(img, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        cv2.circle(img, p, 8 if i in (4, 8, 12, 16, 20) else 5, WHITE, -1, cv2.LINE_AA)
        cv2.circle(img, p, 4 if i in (4, 8, 12, 16, 20) else 2, color, -1, cv2.LINE_AA)


class Overlay:
    EVENT_TIME = 0.45

    def __init__(self, show_guide=True):
        self.show_guide = show_guide
        self.trail = []

    def draw(self, img, *, hands, active, obs, controller, fps, now, mapper,
             calibrator, mode, backend, brightness, low_light):
        h, w = img.shape[:2]
        gesture = controller.gesture if active is not None else Gesture.NONE
        color = COLORS[gesture]

        quad = np.int32([_px(img, c) for c in mapper.corners])
        cv2.polylines(img, [quad], True, (110, 90, 60), 1, cv2.LINE_AA)
        for hand in hands:
            draw_hand(img, hand, hand is active, color)
        self._pointer(img, active, gesture, obs, controller, color, now)

        # status bar
        panel(img, 0, 0, w, 74)
        paused = controller.paused
        badge, badge_color = ("PAUSED", AMBER) if paused else ("CONTROL ON", GREEN)
        pulse = 7 + int(2 * math.sin(now * 5))
        cv2.circle(img, (28, 37), pulse, badge_color, -1, cv2.LINE_AA)
        text(img, badge, (46, 45), 0.8, badge_color, 2)
        text(img, LABELS[gesture].upper(), (270, 48), 1.2, color, 2)
        text(img, controller.action, (640, 45), 0.8)
        text(img, f"FPS {fps:4.1f}", (w - 140, 32), 0.6, GREEN if fps >= 20 else AMBER)
        text(img, "HAND" if active is not None else "NO HAND", (w - 140, 62), 0.6,
             GREEN if active is not None else RED)

        # details
        panel(img, 0, h - 112, 560, h)
        hand_conf = f"{active.label} hand {active.score:.0%}" if active is not None else "-"
        pose_conf = f"{obs.confidence:.0%}" if obs is not None else "-"
        text(img, f"Tracking: {hand_conf}   pose: {pose_conf} ({mode})", (16, h - 82), 0.55)
        text(img, f"Cursor: {controller.cursor[0]}, {controller.cursor[1]}   mouse: {backend}"
                  f"   {'calibrated' if mapper.calibrated else 'default area'}", (16, h - 54), 0.55)
        text(img, "SPACE pause  C calibrate  X reset  G guide  ESC quit", (16, h - 22), 0.55, GREY)

        if self.show_guide:
            self._guide(img, gesture)
        self._volume(img, controller.volume)
        self._banners(img, controller, calibrator, now, brightness, low_light, obs)

    def _pointer(self, img, active, gesture, obs, controller, color, now):
        if active is None:
            self.trail.clear()
            return
        tip, thumb = _px(img, active.image[8]), _px(img, active.image[4])
        if gesture == Gesture.POINT:
            self.trail = [(p, t) for p, t in self.trail if now - t < 0.35] + [(tip, now)]
            for (a, _), (b, t) in zip(self.trail, self.trail[1:]):
                cv2.line(img, a, b, CYAN, max(1, int(9 * (1 - (now - t) / 0.35))), cv2.LINE_AA)
            cv2.circle(img, tip, 18, CYAN, 2, cv2.LINE_AA)
        else:
            self.trail.clear()
        if obs is not None and obs.closing:
            cv2.line(img, thumb, tip if obs.pinch < obs.right_pinch else _px(img, active.image[12]),
                     GREEN, 3, cv2.LINE_AA)
        for name, started in controller.events:
            age = (now - started) / self.EVENT_TIME
            if age < 1 and name.endswith(("click", "drag", "drop")):
                cv2.circle(img, thumb, int(15 + 70 * age), color, max(1, int(6 * (1 - age))), cv2.LINE_AA)
        controller.events[:] = [e for e in controller.events if now - e[1] < self.EVENT_TIME]

    def _guide(self, img, gesture):
        w = img.shape[1]
        x = w - 330
        panel(img, x, 90, w - 10, 110 + 34 * len(GUIDE))
        for i, (g, how, does) in enumerate(GUIDE):
            y = 122 + 34 * i
            on = g == gesture
            if on:
                cv2.rectangle(img, (x + 4, y - 23), (w - 14, y + 9), COLORS[g], 2, cv2.LINE_AA)
            text(img, how, (x + 14, y), 0.55, COLORS[g] if on else WHITE)
            text(img, does, (x + 170, y), 0.55, COLORS[g] if on else GREY)

    def _volume(self, img, volume):
        if volume.level is None:
            return
        h, w = img.shape[:2]
        panel(img, w - 300, h - 60, w - 10, h - 10)
        text(img, "MUTED" if volume.muted else f"VOL {volume.level:.0%}", (w - 290, h - 28), 0.55)
        cv2.rectangle(img, (w - 170, h - 42), (w - 25, h - 28), GREY, 1)
        cv2.rectangle(img, (w - 170, h - 42),
                      (w - 170 + int(145 * min(volume.level, 1.0)), h - 28), GREEN, -1)

    def _banners(self, img, controller, calibrator, now, brightness, low_light, obs):
        h, w = img.shape[:2]
        if brightness < low_light:
            text(img, "LOW LIGHT: add light in front of you", (16, 104), 0.7, AMBER, 2)
        progress = controller.palm_progress(now)
        if progress > 0:
            cv2.ellipse(img, (w // 2, h // 2), (55, 55), -90, 0, int(360 * progress), WHITE, 8, cv2.LINE_AA)
            text(img, "RESUME" if controller.paused else "PAUSE", (w // 2 - 45, h // 2 + 90), 0.8)
        if calibrator is not None:
            panel(img, w // 2 - 330, h - 210, w // 2 + 330, h - 126, 0.75)
            text(img, f"CALIBRATION {len(calibrator.points) + 1}/4: point at the {calibrator.target}"
                      " of your area, hold", (w // 2 - 310, h - 175), 0.6, CYAN)
            cv2.rectangle(img, (w // 2 - 310, h - 156),
                          (w // 2 - 310 + int(620 * calibrator.progress), h - 140), CYAN, -1)
            for name, point in zip(CORNER_NAMES, calibrator.points):
                cv2.circle(img, _px(img, point), 10, CYAN, 2, cv2.LINE_AA)
        elif controller.paused:
            text(img, "Press SPACE or hold an open palm to start", (w // 2 - 270, h - 135),
                 0.75, AMBER, 2)
