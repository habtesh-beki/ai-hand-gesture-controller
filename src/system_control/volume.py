"""PipeWire volume through wpctl."""
import re
import shutil
import subprocess

SINK = "@DEFAULT_AUDIO_SINK@"


class Volume:
    def __init__(self, step_percent=5, max_percent=100):
        self.step, self.limit = int(step_percent), max_percent / 100
        self.available = shutil.which("wpctl") is not None
        self.level, self.muted = None, False
        self.refresh()
        self.available = self.available and self.level is not None

    def _run(self, *args):
        try:
            done = subprocess.run(["wpctl", *args], capture_output=True, text=True, timeout=1)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return done.stdout if done.returncode == 0 else None

    def refresh(self):
        out = self._run("get-volume", SINK) if self.available else None
        m = re.search(r"Volume:\s*([\d.]+)", out or "")
        if m:
            self.level, self.muted = float(m.group(1)), "MUTED" in out
        return self.level

    def change(self, direction):
        """direction: +1 or -1. Returns the new level (0..1) or None."""
        if not self.available:
            return None
        sign = "+" if direction > 0 else "-"
        if self._run("set-volume", "-l", str(self.limit), SINK, f"{self.step}%{sign}") is None:
            return None
        return self.refresh()
