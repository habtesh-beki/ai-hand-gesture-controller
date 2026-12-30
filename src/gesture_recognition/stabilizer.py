"""Debounce: a new gesture must persist before it replaces the current one."""
from .gestures import Gesture


class Stabilizer:
    def __init__(self, hold, drag_release):
        self.hold, self.drag_release = hold, drag_release
        self.reset()

    def reset(self):
        self.current = Gesture.NONE
        self._candidate = Gesture.NONE
        self._since = 0.0

    def update(self, raw, now):
        if raw != self._candidate:
            self._candidate, self._since = raw, now
        if raw != self.current:
            needed = self.hold.get(raw.value, 0.1)
            if self.current == Gesture.FIST:
                needed = max(needed, self.drag_release)
            if now - self._since >= needed:
                self.current = raw
        return self.current
