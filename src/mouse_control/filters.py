"""One Euro filter: heavy smoothing when the hand is still, little lag when fast."""
import math


class OneEuro:
    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self._x = self._dx = self._t = None

    @staticmethod
    def _alpha(cutoff, dt):
        return 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))

    def __call__(self, x, t):
        if self._t is None or t <= self._t:
            self._x, self._dx, self._t = x, 0.0, t
            return x
        dt, self._t = t - self._t, t
        a = self._alpha(self.d_cutoff, dt)
        self._dx += a * ((x - self._x) / dt - self._dx)
        a = self._alpha(self.min_cutoff + self.beta * abs(self._dx), dt)
        self._x += a * (x - self._x)
        return self._x


def cutoff_from_smoothing(smoothing):
    """Map the 0..1 config value to a cutoff frequency (8 Hz .. 0.3 Hz)."""
    s = min(max(smoothing, 0.0), 1.0)
    return 8.0 * (0.3 / 8.0) ** s
