"""Moves the real pointer in a small square so you can confirm injection works.
Run:  .venv/bin/python scripts/check_mouse.py   (watch the pointer; no clicks)"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.mouse_control.backends import create_backend  # noqa: E402

mouse = create_backend(load_config().control.backend)
w, h = mouse.screen
print(f"backend={mouse.name} screen={w}x{h}")
print("If GNOME asks to allow remote interaction, accept it. Drawing 3 squares...")
try:
    for _ in range(3):
        for x, y in ((0.35, 0.35), (0.65, 0.35), (0.65, 0.65), (0.35, 0.65)):
            mouse.move(int(w * x), int(h * y))
            time.sleep(0.6)
finally:
    mouse.close()
print("Did the pointer trace a square? If not, run scripts/setup_uinput.sh and retry.")
