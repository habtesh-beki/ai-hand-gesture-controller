"""Real mouse output.

PyAutoGUIBackend  X11; under GNOME Wayland events go through XWayland, which asks
                  for "remote interaction" permission the first time.
UInputBackend     kernel virtual pointer via /dev/uinput; works on any session but
                  needs a udev rule (scripts/setup_uinput.sh).
"""
import fcntl
import os
import re
import struct
import subprocess
import sys
import time
import types


class FailSafe(Exception):
    pass


def _import_pyautogui():
    # pyautogui imports mouseinfo, which calls sys.exit() without tkinter.
    try:
        import tkinter  # noqa: F401
    except ImportError:
        sys.modules.setdefault("mouseinfo", types.ModuleType("mouseinfo"))
    import pyautogui
    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0
    return pyautogui


class PyAutoGUIBackend:
    name = "pyautogui"

    def __init__(self):
        self._gui = _import_pyautogui()
        self.screen = tuple(self._gui.size())

    def position(self):
        return tuple(self._gui.position())

    def _call(self, fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
        except self._gui.FailSafeException as exc:
            raise FailSafe("mouse pushed into a screen corner") from exc

    def move(self, x, y):
        self._call(self._gui.moveTo, x, y)

    def down(self, button="left"):
        self._call(self._gui.mouseDown, button=button)

    def up(self, button="left"):
        # A release must always go through, even with the pointer in a corner.
        previous, self._gui.FAILSAFE = self._gui.FAILSAFE, False
        try:
            self._gui.mouseUp(button=button)
        finally:
            self._gui.FAILSAFE = previous

    def scroll(self, steps):
        self._call(self._gui.scroll, steps)

    def close(self):
        pass


# linux/input-event-codes.h and linux/uinput.h
EV_SYN, EV_KEY, EV_REL, EV_ABS = 0, 1, 2, 3
ABS_X, ABS_Y, REL_WHEEL = 0, 1, 8
BUTTONS = {"left": 0x110, "right": 0x111}
UI_SET_EVBIT, UI_SET_KEYBIT = 0x40045564, 0x40045565
UI_SET_RELBIT, UI_SET_ABSBIT = 0x40045566, 0x40045567
UI_DEV_SETUP, UI_ABS_SETUP = 0x405C5503, 0x401C5504
UI_DEV_CREATE, UI_DEV_DESTROY = 0x5501, 0x5502


def screen_size():
    try:
        out = subprocess.run(["xrandr", "--current"], capture_output=True,
                             text=True, timeout=3).stdout
        m = re.search(r"current (\d+) x (\d+)", out)
        if m:
            return int(m.group(1)), int(m.group(2))
    except (OSError, subprocess.TimeoutExpired):
        pass
    return 1920, 1080


class UInputBackend:
    name = "uinput"

    def __init__(self):
        self.screen = screen_size()
        self._pos = (self.screen[0] // 2, self.screen[1] // 2)
        self._fd = os.open("/dev/uinput", os.O_WRONLY | os.O_NONBLOCK)
        for ev in (EV_KEY, EV_REL, EV_ABS):
            fcntl.ioctl(self._fd, UI_SET_EVBIT, ev)
        for code in BUTTONS.values():
            fcntl.ioctl(self._fd, UI_SET_KEYBIT, code)
        fcntl.ioctl(self._fd, UI_SET_RELBIT, REL_WHEEL)
        for axis, size in ((ABS_X, self.screen[0]), (ABS_Y, self.screen[1])):
            fcntl.ioctl(self._fd, UI_SET_ABSBIT, axis)
            # struct uinput_abs_setup {u16 code; struct input_absinfo}
            fcntl.ioctl(self._fd, UI_ABS_SETUP,
                        struct.pack("H2x6i", axis, 0, 0, size - 1, 0, 0, 0))
        # struct uinput_setup {struct input_id; char name[80]; u32 ff_effects_max}
        fcntl.ioctl(self._fd, UI_DEV_SETUP, struct.pack(
            "4H80sI", 0x03, 0x1209, 0x0001, 1, b"hand-gesture-pointer", 0))
        fcntl.ioctl(self._fd, UI_DEV_CREATE)
        time.sleep(0.5)  # let the compositor pick the device up

    def _emit(self, etype, code, value):
        os.write(self._fd, struct.pack("llHHi", 0, 0, etype, code, value))

    def _sync(self):
        self._emit(EV_SYN, 0, 0)

    def position(self):
        return self._pos  # last commanded; Wayland does not expose the real one

    def move(self, x, y):
        self._pos = (int(x), int(y))
        self._emit(EV_ABS, ABS_X, self._pos[0])
        self._emit(EV_ABS, ABS_Y, self._pos[1])
        self._sync()

    def down(self, button="left"):
        self._emit(EV_KEY, BUTTONS[button], 1)
        self._sync()

    def up(self, button="left"):
        self._emit(EV_KEY, BUTTONS[button], 0)
        self._sync()

    def scroll(self, steps):
        self._emit(EV_REL, REL_WHEEL, int(steps))
        self._sync()

    def close(self):
        if self._fd is not None:
            for button in BUTTONS:
                self.up(button)
            fcntl.ioctl(self._fd, UI_DEV_DESTROY)
            os.close(self._fd)
            self._fd = None


def create_backend(kind="auto"):
    if kind == "uinput" or (kind == "auto" and os.access("/dev/uinput", os.W_OK)):
        return UInputBackend()
    return PyAutoGUIBackend()
