"""Turns debounced gestures into mouse and volume actions, with safety rules."""
from collections import deque

from .gesture_recognition.gestures import Gesture
from .gesture_recognition.stabilizer import Stabilizer
from .mouse_control.backends import FailSafe
from .mouse_control.filters import OneEuro, cutoff_from_smoothing


class Controller:
    def __init__(self, cfg, mouse, volume, mapper):
        self.cfg, self.mouse, self.volume, self.mapper = cfg, mouse, volume, mapper
        self.stabilizer = Stabilizer(cfg.gestures.hold, cfg.gestures.drag_release)
        cutoff = cutoff_from_smoothing(cfg.cursor.smoothing)
        beta = cfg.cursor.speed_response
        self._fx, self._fy = OneEuro(cutoff, beta), OneEuro(cutoff, beta)
        self.paused = cfg.control.start_paused
        self.dragging = False
        self.action = "Paused" if self.paused else "Ready"
        self.events = []  # (name, time) for visual feedback
        self.cursor = mouse.position()
        self._history = deque(maxlen=60)
        self._last_click = -1e9
        self._last_volume = -1e9
        self._last_seen = None
        self._palm_since = None
        self._palm_fired = False
        self._scroll_y = None
        self._scroll_acc = 0.0
        self._drag_anchor = None
        self._previous = Gesture.NONE

    @property
    def gesture(self):
        return self.stabilizer.current

    def set_paused(self, paused, reason=None):
        self.release()
        self.paused = paused
        self.action = reason or ("Paused" if paused else "Ready")
        self._history.clear()

    def toggle_pause(self):
        self.set_paused(not self.paused)

    def release(self):
        if self.dragging:
            self.mouse.up("left")
            self.dragging = False
        self._drag_anchor = None

    def shutdown(self):
        self.release()
        self.mouse.close()

    def update(self, obs, now):
        """obs: None when no hand is visible, else an object with raw (Gesture),
        tip and palm (normalised points), pinch and right_pinch (distances) and
        reach / ring flags used for the cursor freeze."""
        try:
            self._update(obs, now)
        except FailSafe:
            self.set_paused(True, "FAILSAFE: paused (SPACE to resume)")
            self.stabilizer.reset()

    def _update(self, obs, now):
        if obs is None:
            self._on_lost(now)
            return
        self._last_seen = now
        gesture = self.stabilizer.update(obs.raw, now)
        previous, self._previous = self._previous, gesture
        self._palm_toggle(gesture, now)

        if self.paused:
            if not self.action.startswith("FAILSAFE"):
                self.action = "Paused"
            return

        if self.dragging and gesture != Gesture.FIST:
            self.release()
            self.action = "Drop"
            self._event("drop", now)
        if gesture != Gesture.SCROLL:
            self._scroll_y = None
        if gesture != Gesture.POINT:
            self._fx.reset()
            self._fy.reset()

        if gesture == Gesture.POINT:
            self._point(obs, now)
        elif gesture in (Gesture.PINCH, Gesture.RIGHT_PINCH):
            if gesture != previous:
                self._click("left" if gesture == Gesture.PINCH else "right", now)
        elif gesture == Gesture.FIST:
            self._drag(obs, now)
        elif gesture == Gesture.SCROLL:
            self._scroll(obs, now)
        elif gesture in (Gesture.THUMB_UP, Gesture.THUMB_DOWN):
            self._change_volume(1 if gesture == Gesture.THUMB_UP else -1, now)
        elif gesture == Gesture.OPEN_PALM:
            self.action = "Neutral"
        else:
            self.action = "Ready"

    def _on_lost(self, now):
        self._scroll_y = None
        self._palm_since = None
        if self._last_seen is not None and now - self._last_seen < self.cfg.control.lost_grace:
            return  # brief dropout: do nothing, keep state
        self.release()
        self.stabilizer.reset()
        self._previous = Gesture.NONE
        self._history.clear()
        self._fx.reset()
        self._fy.reset()
        if not self.action.startswith("FAILSAFE"):
            self.action = "Paused" if self.paused else "No hand"

    def _palm_toggle(self, gesture, now):
        limit = self.cfg.control.palm_toggle_seconds
        if gesture != Gesture.OPEN_PALM or limit <= 0:
            self._palm_since, self._palm_fired = None, False
            return
        if self._palm_since is None:
            self._palm_since = now
        if not self._palm_fired and now - self._palm_since >= limit:
            self._palm_fired = True
            self.toggle_pause()
            self._event("resume" if not self.paused else "pause", now)

    def palm_progress(self, now):
        limit = self.cfg.control.palm_toggle_seconds
        if self._palm_since is None or self._palm_fired or limit <= 0:
            return 0.0
        return min(1.0, (now - self._palm_since) / limit)

    def _event(self, name, now):
        self.events.append((name, now))

    def _move(self, x, y):
        self.cursor = (int(round(x)), int(round(y)))
        self.mouse.move(*self.cursor)

    def _point(self, obs, now):
        # Only move while the live pose really is pointing, and hold still as the
        # fingers close in on a pinch.
        if obs.raw != Gesture.POINT or obs.closing:
            self.action = "Aiming" if obs.closing else "Ready"
            return
        x, y = self.mapper.to_screen(*obs.tip)
        self._move(self._fx(x, now), self._fy(y, now))
        self._history.append((now, self.cursor))
        self.action = "Moving cursor"

    def _rewound(self, now, gesture="pinch"):
        """Cursor position from just before the current gesture started forming."""
        cutoff = now - self.cfg.cursor.click_rewind - self.cfg.gestures.hold.get(gesture, 0.07)
        older = [pos for t, pos in self._history if t <= cutoff and now - t < 1.0]
        return older[-1] if older else None

    def _click(self, button, now):
        if now - self._last_click < self.cfg.cursor.click_cooldown:
            return
        self._last_click = now
        position = self._rewound(now)
        if position:
            self._move(*position)
        self.mouse.down(button)
        self.mouse.up(button)
        self.action = f"{button.title()} click"
        self._event(f"{button}_click", now)

    def _drag(self, obs, now):
        width, height = self.mapper.screen
        if not self.dragging:
            start = self._rewound(now, "fist") or self.cursor
            self._move(*start)
            self.mouse.down("left")
            self.dragging = True
            self._drag_anchor = (start, obs.palm)
            self._fx.reset()
            self._fy.reset()
            self._event("drag", now)
        # Relative motion: the fingertip is hidden in a fist.
        (sx, sy), palm = self._drag_anchor
        region = self.mapper.region
        gain = self.cfg.cursor.drag_gain
        x = sx + (obs.palm[0] - palm[0]) / (region[2] - region[0]) * width * gain
        y = sy + (obs.palm[1] - palm[1]) / (region[3] - region[1]) * height * gain
        x = min(max(x, 3), width - 4)
        y = min(max(y, 3), height - 4)
        self._move(self._fx(x, now), self._fy(y, now))
        self.action = "Dragging"

    def _scroll(self, obs, now):
        cfg = self.cfg.scroll
        self.action = "Scroll ready"
        if obs.raw != Gesture.SCROLL:
            self._scroll_y = None
            return
        y = obs.palm[1]
        if self._scroll_y is None:
            self._scroll_y, self._scroll_acc = y, 0.0
            return
        delta = self._scroll_y - y  # positive = hand moved up
        if abs(delta) < cfg.dead_zone:
            return
        self._scroll_y = y
        self._scroll_acc += delta * cfg.speed * (-1 if cfg.natural else 1)
        steps = int(self._scroll_acc)
        if steps:
            self._scroll_acc -= steps
            self.mouse.scroll(steps)
            self.action = "Scroll up" if steps > 0 else "Scroll down"
            self._event("scroll", now)

    def _change_volume(self, direction, now):
        if now - self._last_volume < self.cfg.volume.repeat_cooldown:
            return
        self._last_volume = now
        level = self.volume.change(direction)
        if level is None:
            self.action = "Volume control unavailable"
            return
        self.action = f"Volume {'up' if direction > 0 else 'down'}: {round(level * 100)}%"
        self._event("volume", now)
